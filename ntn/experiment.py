import csv
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .agent import Agent
from .environment import Environment,make_scenario,baseline_actions

METRICS=['uav_gbps','network_gbps','backhaul_gbps','uav_users','hap_users','jain','overlap_pairs','threshold_uavs','energy_kj','ee_mbpj']


def rollout(cfg,scenario,policy='fixed',agent=None):
    env=Environment(cfg,agent.observe_cloud if agent else True)
    obs=env.reset(scenario);rng=np.random.default_rng(scenario.seed+987654)
    rows=[];frames=[];distance=0.
    for t in range(cfg.steps):
        decision_start=time.perf_counter()
        actions=agent.act(obs) if agent else baseline_actions(env,policy,rng)
        decision_ms=(time.perf_counter()-decision_start)*1000
        obs,reward,done,info=env.step(actions)
        distance+=info['distance_m'].sum()
        rows.append({'step':t+1,**{k:info[k] for k in METRICS},'reward_mean':float(reward.mean()),'distance_m':distance,'decision_ms':decision_ms})
        frames.append({'t':t+1,'uavs':env.uav_xy.tolist(),'users':scenario.users[t+1].tolist(),
                       'cloud':scenario.clouds[t+1].tolist(),'assigned':info['assigned'].tolist(),
                       'ruav_gbps':(info['ruav']/1e9).tolist(),'cfso_gbps':(info['cfso']/1e9).tolist(),
                       'actions':actions.tolist(),**rows[-1]})
    summary={k:float(np.mean([r[k] for r in rows])) for k in METRICS+['reward_mean']}
    summary['distance_m']=float(distance)
    summary['decision_ms']=float(np.mean([r['decision_ms'] for r in rows]))
    summary['policy']=policy;summary['scenario_seed']=scenario.seed
    return summary,rows,frames


def train(cfg,algorithm,episodes,out,backend,device,observe_cloud=True,validate_every=20,shared_network=False):
    if episodes<1:raise ValueError('episodes phải dương.')
    folder=Path(out)
    if (folder/'latest'/'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True,exist_ok=True)
    env=Environment(cfg,observe_cloud)
    agent=Agent(cfg,env.obs_dim,algorithm,observe_cloud,backend,device,shared_network=shared_network)
    # Dãy seed validation cố định và tách biệt với train; test dùng 20000 trở lên.
    validation_seeds=[10000,10001,10002]
    if set(validation_seeds)&set(range(cfg.seed+100,cfg.seed+100+episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder/'config.json').write_text(json.dumps(cfg.to_dict(),indent=2),encoding='utf-8')
    metadata={'purpose':'training','completed_episodes':0,'requested_episodes':episodes,'training_seed_start':cfg.seed+100,
              'validation_seeds':validation_seeds,'started_utc':datetime.now(timezone.utc).isoformat()}
    best=-np.inf;started=time.perf_counter();completed=0;status='complete'
    log_keys=['episode','epsilon','return_mean','uav_gbps','network_gbps','uav_users','loss','validation_reward','elapsed_s']
    with (folder/'training.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=log_keys);writer.writeheader()
        try:
            for ep in range(1,episodes+1):
                obs=env.reset(make_scenario(cfg,cfg.seed+100+ep-1))
                returns=np.zeros(cfg.uavs);metrics=[];losses=[]
                for t in range(cfg.steps):
                    eps=max(cfg.epsilon_min,1-(1-cfg.epsilon_min)*agent.steps/cfg.epsilon_decay_steps)
                    actions=agent.act(obs,eps)
                    ns,rewards,done,info=env.step(actions)
                    loss=agent.learn(obs,actions,rewards,ns,done)
                    if loss is not None:losses.append(loss)
                    obs=ns;returns+=rewards;metrics.append(info)
                completed=ep;val=None
                if ep%validate_every==0 or ep==episodes:
                    val=float(np.mean([rollout(cfg,make_scenario(cfg,s),'validation',agent)[0]['reward_mean'] for s in validation_seeds]))
                    if val>best:
                        best=val
                        agent.save(folder/'best',{**metadata,'completed_episodes':ep,'validation_reward':val,'selection':'max mean validation reward'})
                row={'episode':ep,'epsilon':round(eps,4),'return_mean':float(returns.mean()),
                     'uav_gbps':float(np.mean([m['uav_gbps'] for m in metrics])),
                     'network_gbps':float(np.mean([m['network_gbps'] for m in metrics])),
                     'uav_users':float(np.mean([m['uav_users'] for m in metrics])),
                     'loss':float(np.mean(losses)) if losses else '',
                     'validation_reward':val if val is not None else '',
                     'elapsed_s':round(time.perf_counter()-started,2)}
                writer.writerow(row);f.flush()
                if ep==1 or ep%10==0 or ep==episodes:
                    print(f'[{algorithm}] episode {ep}/{episodes} | epsilon={eps:.3f} | return={returns.mean():.2f} | UAV={row["uav_gbps"]:.3f} Gbps | {row["elapsed_s"]:.1f}s',flush=True)
        except KeyboardInterrupt:
            status='interrupted';print('Đã dừng. Lưu model hiện tại; episode đang chạy có thể chưa hoàn thành.',flush=True)
        finally:
            agent.save(folder/'latest',{**metadata,'completed_episodes':completed,'status':status,'elapsed_s':time.perf_counter()-started})
    return folder


def evaluate(cfg,models,seeds,out,include_greedy=True):
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    policies={'fixed':None,'random':None}
    if include_greedy:policies['greedy']=None
    model_meta={}
    for label,path in models.items():
        agent,meta=Agent.load(path)
        expected=Environment(cfg).obs_dim
        if agent.dims[0]!=expected:raise ValueError('Kích thước observation không khớp model.')
        # Giữ nguyên vật lý và định nghĩa observation; steps được phép đổi.
        fields=['area_m','uavs','users','uav_altitude_m','hap_altitude_m','radius_m','move_m','cloud_grid','user_grid','rate_threshold_bps']
        for key in fields:
            if getattr(cfg,key)!=getattr(agent.cfg,key):raise ValueError(f'Model {label}: cấu hình {key} không khớp.')
        if set(seeds)&set(meta.get('validation_seeds',[])):raise ValueError('Test seeds trùng validation.')
        train_start=meta.get('training_seed_start',-1)
        if any(train_start<=s<train_start+meta.get('completed_episodes',0) for s in seeds):raise ValueError('Test seeds trùng train.')
        policies[label]=agent;model_meta[label]={'path':str(path),'metadata':meta}
    all_rows=[];traces={}
    for seed in seeds:
        scenario=make_scenario(cfg,seed)
        for label,agent in policies.items():
            summary,rows,frames=rollout(cfg,scenario,label,agent)
            all_rows.append(summary)
            if seed==seeds[0]:
                traces[label]={'summary':summary,'rows':rows,'frames':frames}
            print(f'test seed={seed} {label}: network={summary["network_gbps"]:.3f} Gbps, UAV={summary["uav_gbps"]:.3f} Gbps',flush=True)
    fieldnames=list(all_rows[0])
    with (p/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(all_rows)
    aggregate=[]
    for label in policies:
        group=[r for r in all_rows if r['policy']==label]
        row={'policy':label,'n_scenarios':len(group)}
        for k in METRICS+['reward_mean','distance_m','decision_ms']:
            vals=np.array([r[k] for r in group])
            row[k+'_mean']=float(vals.mean());row[k+'_std']=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        aggregate.append(row)
    with (p/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    manifest={'config':cfg.to_dict(),'test_seeds':seeds,'models':model_meta,'policies':list(policies),
              'created_utc':datetime.now(timezone.utc).isoformat(),'note':'std giữa các scenario; không phải khoảng tin cậy.'}
    (p/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (p/'demo_traces.json').write_text(json.dumps({'config':cfg.to_dict(),'traces':traces},ensure_ascii=False),encoding='utf-8')
    from .visuals import comparison_plot,training_plot,export_gif
    comparison_plot(aggregate,p/'comparison.png')
    for label,path in models.items():
        log=Path(path).parent/'training.csv'
        if log.exists():training_plot(log,p/f'training_{label}.png')
    # GIF DQN nếu có, nếu không lấy greedy/fixed; tên ghi rõ policy.
    label=next((x for x in policies if policies[x] is not None),'greedy' if include_greedy else 'fixed')
    export_gif(cfg,traces[label]['frames'],p/f'simulation_{label}.gif')
    return aggregate

import csv
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .agent import Agent, load_any_agent
from .config import Config
from .ppo import CentralizedPPOAgent
from .marl import QMIXAgent, MADDPGAgent, MAPPOAgent, build_mappo_critic_inputs
from .physics import zeng_rotary_power_w
from .environment import Environment,make_scenario,baseline_actions

METRICS=['uav_gbps','network_gbps','backhaul_gbps','uav_users','hap_users','jain','overlap_pairs','threshold_uavs','energy_kj','ee_mbpj']


def _collect_bout_lengths(outage_matrix):
    """Đo độ dài từng đợt gián đoạn liên tiếp (outage bouts) trên ma trận (T, N)."""
    bouts = []
    t_len, n_users = outage_matrix.shape
    for u in range(n_users):
        cur = 0
        for t in range(t_len):
            if outage_matrix[t, u]:
                cur += 1
            elif cur > 0:
                bouts.append(cur)
                cur = 0
        if cur > 0:
            bouts.append(cur)
    return bouts


def compute_outage_metrics(frames, th_gbps=0.6, priority_mask=None, prolonged_window=10):
    """Tính tỷ lệ và chuỗi gián đoạn dịch vụ liên tiếp ở cấp UAV và từng người dùng (Mean, P95, Max)."""
    if not frames:
        return {
            'uav_outage_pct': 0.0,
            'max_uav_outage_streak': 0.0,
            'prolonged_user_outage_pct': 0.0,
            'max_user_outage_streak': 0.0,
            'sos_prolonged_outage_pct': 0.0,
            'user_qos_pct': 0.0,
            'user_outage_pct': 0.0,
            'user_outage_streak_mean': 0.0,
            'user_outage_streak_p95': 0.0,
            'user_outage_streak_max': 0.0,
            'user_outage_bout_mean': 0.0,
            'sos_qos_pct': 0.0,
            'sos_outage_pct': 0.0,
            'sos_outage_streak_mean': 0.0,
            'sos_outage_streak_p95': 0.0,
        }
    max_u = max(len(f['alive_mask']) for f in frames)
    n_users = len(frames[0]['assigned'])
    cur_u = np.zeros(max_u, dtype=np.int32)
    best_u = np.zeros(max_u, dtype=np.int32)
    cur_user = np.zeros(n_users, dtype=np.int32)
    best_user = np.zeros(n_users, dtype=np.int32)
    outage_entries = 0
    alive_entries = 0
    has_qos = 'user_qos_ok' in frames[0]
    out_mat = np.zeros((len(frames), n_users), dtype=bool)

    for idx_f, f in enumerate(frames):
        alive = np.asarray(f['alive_mask'], dtype=bool)
        ruav = np.asarray(f['ruav_gbps'], dtype=np.float64)
        u_len = len(alive)
        outage_u = alive & (ruav <= th_gbps)
        outage_entries += int(np.sum(outage_u))
        alive_entries += int(np.sum(alive))
        for i in range(max_u):
            if i < u_len and outage_u[i]:
                cur_u[i] += 1
                if cur_u[i] > best_u[i]:
                    best_u[i] = cur_u[i]
            else:
                cur_u[i] = 0

        if has_qos and 'user_qos_ok' in f:
            unserved = ~np.asarray(f['user_qos_ok'], dtype=bool)
        else:
            assigned = np.asarray(f['assigned'], dtype=np.int32)
            unserved = assigned < 0
        out_mat[idx_f] = unserved
        cur_user = np.where(unserved, cur_user + 1, 0)
        best_user = np.maximum(best_user, cur_user)

    win = int(prolonged_window)
    bouts = _collect_bout_lengths(out_mat)
    user_out_pct = float(100.0 * np.mean(out_mat))
    sos_prolonged = 0.0
    sos_qos_pct = 0.0
    sos_out_pct = 0.0
    sos_streak_mean = 0.0
    sos_streak_p95 = 0.0
    if priority_mask is not None:
        pm = np.asarray(priority_mask, dtype=bool)
        if pm.shape == best_user.shape and pm.any():
            sos_prolonged = float(100.0 * np.mean(best_user[pm] >= win))
            sos_out_pct = float(100.0 * np.mean(out_mat[:, pm]))
            sos_qos_pct = 100.0 - sos_out_pct
            sos_streak_mean = float(np.mean(best_user[pm]))
            sos_streak_p95 = float(np.percentile(best_user[pm], 95))

    return {
        'uav_outage_pct': float(100.0 * outage_entries / alive_entries) if alive_entries > 0 else 0.0,
        'max_uav_outage_streak': float(np.mean(best_u)),
        'prolonged_user_outage_pct': float(100.0 * np.mean(best_user >= win)),
        'max_user_outage_streak': float(np.mean(best_user)),
        'sos_prolonged_outage_pct': sos_prolonged,
        'user_qos_pct': 100.0 - user_out_pct,
        'user_outage_pct': user_out_pct,
        'user_outage_streak_mean': float(np.mean(best_user)),
        'user_outage_streak_p95': float(np.percentile(best_user, 95)),
        'user_outage_streak_max': float(np.max(best_user)),
        'user_outage_bout_mean': float(np.mean(bouts)) if bouts else 0.0,
        'sos_qos_pct': sos_qos_pct,
        'sos_outage_pct': sos_out_pct,
        'sos_outage_streak_mean': sos_streak_mean,
        'sos_outage_streak_p95': sos_streak_p95,
    }


def _weighted_kmeans_2d(pts, weights, k, init_centers, iters=12):
    """Phân cụm K-Means có trọng số SOS cho bài toán cận trên offline."""
    centers = np.asarray(init_centers, dtype=np.float64).copy()
    w = np.asarray(weights, dtype=np.float64)
    for _ in range(iters):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        new_centers = centers.copy()
        for idx in range(k):
            mask = labels == idx
            if mask.any():
                wm = w[mask]
                new_centers[idx] = np.average(pts[mask], axis=0, weights=wm)
            else:
                far = int(np.argmax(np.min(d2, axis=1) * w))
                new_centers[idx] = pts[far]
        if np.allclose(new_centers, centers, atol=1.0):
            centers = new_centers
            break
        centers = new_centers
    return centers


def _offline_kmeans_step(env, t_next, rng, prev_active_count=None):
    """Cận tối ưu tham chiếu offline từng khe thời gian: Weighted K-Means + tinh chỉnh 3D nhận thức mây/SINR."""
    c = env.cfg
    eff_alive = env.alive_mask & (~env.battery_depleted) if c.zeng_energy else env.alive_mask.copy()
    active_idx = np.flatnonzero(eff_alive)
    if not len(active_idx):
        return env.step(np.full(c.uavs, 4))

    users_next = env.scenario.users[t_next]
    prio = getattr(env.scenario, 'priority_mask', None)
    w_u = np.where(np.asarray(prio, dtype=bool), c.sos_bw_weight, 1.0) if prio is not None else np.ones(c.users)
    k = len(active_idx)
    if t_next == 1:
        centers = np.zeros((k, 2), dtype=np.float64)
        p0 = w_u / w_u.sum()
        centers[0] = users_next[int(rng.choice(c.users, p=p0))]
        for m in range(1, k):
            d2 = np.min(np.sum((users_next[:, None, :] - centers[None, :m, :]) ** 2, axis=2), axis=1) * w_u
            probs = d2 / max(float(d2.sum()), 1e-12)
            centers[m] = users_next[int(rng.choice(c.users, p=probs))]
    else:
        centers = env.uav_xy[active_idx].copy()

    do_full = (t_next == 1) or (t_next % 5 == 1) or (prev_active_count is not None and k != prev_active_count)
    centers = np.clip(_weighted_kmeans_2d(users_next, w_u, k, centers, iters=12 if do_full else 4), 0.0, c.area_m - 1.0)
    cand_xy = env.uav_xy.copy()
    cand_xy[active_idx] = centers
    cand_z = env.uav_z.copy()

    if do_full:
        xy_offsets = np.array([[0.0, 0.0], [90.0, 0.0], [-90.0, 0.0], [0.0, 90.0], [0.0, -90.0]], dtype=np.float64)
        z_cands = np.linspace(c.uav_alt_min_m + 15.0, c.uav_alt_max_m - 10.0, 5)
        for _ in range(2):
            for u_id in active_idx:
                base_xy = cand_xy[u_id].copy()
                best_xy = base_xy.copy()
                best_score = -np.inf
                for off in xy_offsets:
                    probe_xy = cand_xy.copy()
                    probe_xy[u_id] = np.clip(base_xy + off, 0.0, c.area_m - 1.0)
                    sc_val = float(env.measure(probe_xy, t_next, cand_z, env.alive_mask, env.battery_kj, env.user_outage_streak)['reward'].sum())
                    if sc_val > best_score:
                        best_score = sc_val
                        best_xy = probe_xy[u_id].copy()
                cand_xy[u_id] = best_xy
                if c.enable_3d:
                    best_z = cand_z[u_id]
                    best_z_score = best_score
                    for z_val in z_cands:
                        probe_z = cand_z.copy()
                        probe_z[u_id] = float(z_val)
                        sc_val = float(env.measure(cand_xy, t_next, probe_z, env.alive_mask, env.battery_kj, env.user_outage_streak)['reward'].sum())
                        if sc_val > best_z_score:
                            best_z_score = sc_val
                            best_z = float(z_val)
                    cand_z[u_id] = best_z
    elif c.enable_3d:
        for u_id in active_idx:
            cur_z = float(cand_z[u_id])
            best_z = cur_z
            best_z_score = -np.inf
            for z_val in (max(c.uav_alt_min_m, cur_z - 25.0), cur_z, min(c.uav_alt_max_m, cur_z + 25.0)):
                probe_z = cand_z.copy()
                probe_z[u_id] = float(z_val)
                sc_val = float(env.measure(cand_xy, t_next, probe_z, env.alive_mask, env.battery_kj, env.user_outage_streak)['reward'].sum())
                if sc_val > best_z_score:
                    best_z_score = sc_val
                    best_z = float(z_val)
            cand_z[u_id] = best_z

    env.uav_xy = cand_xy
    env.uav_z = cand_z
    env.t = t_next
    if c.zeng_energy:
        power_uav = np.where(eff_alive, zeng_rotary_power_w(np.zeros(c.uavs), np.zeros(c.uavs), p_comm_w=5.0), 0.0)
        step_uav_kj = power_uav * c.dt_s / 1000.0
        env.battery_kj = np.maximum(0.0, env.battery_kj - step_uav_kj)
        env.battery_depleted = env.alive_mask & (env.battery_kj <= c.battery_min_kj)
        step_energy_j = float(power_uav.sum()) * c.dt_s
    else:
        power_uav = np.where(env.alive_mask, 123.5, 0.0)
        step_energy_j = float(power_uav.sum()) * c.dt_s
    env.info = env.measure(env.uav_xy, env.t, env.uav_z, env.alive_mask, battery_kj=env.battery_kj, prev_outage_streak=env.user_outage_streak)
    if c.channel_v2 and 'user_qos_ok' in env.info:
        env.user_outage_streak = np.where(env.info['user_qos_ok'], 0, env.user_outage_streak + 1)
    env.info['distance_m'] = np.zeros(c.uavs, dtype=np.float64)
    env.info['uav_power_w'] = power_uav
    env.info['energy_kj'] = step_energy_j / 1000.0
    total_mbits = float(env.info['network_gbps'] * 1000.0 * c.dt_s) if c.channel_v2 else float(env.info['ruav'].sum() / 1e6)
    env.info['ee_mbpj'] = float(total_mbits / (step_energy_j + 1e-9))
    if c.energy_penalty > 0.0 and c.zeng_energy:
        env.info['reward'] = np.where(env.alive_mask, env.info['reward'] - c.energy_penalty * (power_uav / 200.0), 0.0)
    return env.observation(), env.info['reward'].copy(), env.t == c.steps, env.info


def _agent_obs(env, agent):
    if agent is None:
        return env.observation()
    mode = getattr(agent, 'obs_mode', '2d')
    if mode == 'central':
        return env.central_observation()
    if mode in ('flex', 'flex_mappo'):
        return env.central_observation_flex()
    if mode == '3d' or getattr(agent, 'action_dim', 5) == 7:
        return env.observation_3d()
    return env.observation()


def rollout(cfg,scenario,policy='fixed',agent=None,fault_step=None,fault_uav=0):
    env=Environment(cfg,agent.observe_cloud if agent else True)
    env.reset(scenario);rng=np.random.default_rng(scenario.seed+987654)
    is_central=bool(getattr(agent,'centralized',False))
    obs=_agent_obs(env,agent) if (agent is not None and not is_central) else env.observation()
    rows=[];frames=[];distance=0.;total_energy_kj=0.;prev_active_cnt=None
    for t in range(cfg.steps):
        if fault_step is not None and (t+1)==int(fault_step):
            env.set_uav_alive(fault_uav,False)
            if agent is not None and not is_central:
                obs=_agent_obs(env,agent)
        decision_start=time.perf_counter()
        if policy=='offline_kmeans' and agent is None:
            eff_now=int(np.sum(env.alive_mask&(~env.battery_depleted))) if cfg.zeng_energy else int(np.sum(env.alive_mask))
            obs,reward,done,info=_offline_kmeans_step(env,t+1,rng,prev_active_count=prev_active_cnt)
            prev_active_cnt=eff_now
            decision_ms=(time.perf_counter()-decision_start)*1000
            actions=np.zeros(cfg.uavs,dtype=np.int64)
        else:
            if agent is None:
                actions=baseline_actions(env,policy,rng)
            elif is_central:
                actions=agent.act(env.agent_central_obs(agent),deterministic=True)
            else:
                actions=agent.act(obs)
            decision_ms=(time.perf_counter()-decision_start)*1000
            obs,reward,done,info=env.step(actions)
            if agent is not None and not is_central:
                obs=_agent_obs(env,agent)
        distance+=info['distance_m'].sum()
        total_energy_kj+=float(info.get('energy_kj',0.0))
        rows.append({
            'step':t+1,**{k:info[k] for k in METRICS},
            'reward_mean':float(reward.mean()),'distance_m':distance,
            'decision_ms':decision_ms,'inference_ms':decision_ms,
            'user_qos_pct':float(info.get('user_qos_pct',0.0)),
            'sos_qos_pct':float(info.get('sos_qos_pct',0.0)),
            'min_battery_kj':float(info.get('min_battery_kj',cfg.battery_max_kj)),
            'battery_depleted_uavs':int(np.sum(info.get('battery_depleted',False))),
            'collision_pairs':int(info.get('collision_pairs',0)),
            'sos_cov_pct':float(info.get('sos_cov_pct',0.0)),
            'relay_gbps':float(info.get('relay_gbps',0.0)),
        })
        frames.append({'t':t+1,'uavs':env.uav_xy.tolist(),'uav_z':env.uav_z.tolist(),'uav_radii':info['uav_radii'].tolist(),'alive_mask':env.alive_mask.tolist(),
                       'users':scenario.users[t+1].tolist(),'cloud':scenario.clouds[t+1].tolist(),
                       'assigned':info['assigned'].tolist(),'ruav_gbps':(info['ruav']/1e9).tolist(),
                       'cfso_gbps':(info['cfso']/1e9).tolist(),'direct_cfso_gbps':(info.get('direct_cfso',info['cfso'])/1e9).tolist(),
                       'user_qos_ok':info.get('user_qos_ok',np.asarray(info['assigned'])>=0).tolist(),
                       'battery_kj':info.get('battery_kj',np.full(cfg.uavs,cfg.battery_max_kj)).tolist(),
                       'relay_links':info.get('relay_links',[]),'relay_gbps':float(info.get('relay_gbps',0.0)),
                       'sos_total':int(info.get('sos_total',0)),'sos_uav':int(info.get('sos_uav',0)),
                       'sos_cov_pct':float(info.get('sos_cov_pct',0.0)),'blocked_links':int(info.get('blocked_links',0)),
                       'explain':env.explain_vectors(),'actions':actions.tolist(),**rows[-1]})
    summary_keys=METRICS+['reward_mean','user_qos_pct','sos_qos_pct','min_battery_kj','sos_cov_pct','relay_gbps']
    summary={k:float(np.mean([r[k] for r in rows])) for k in summary_keys}
    summary['distance_m']=float(distance)
    summary['total_energy_kj']=float(total_energy_kj)
    summary['battery_depleted_uavs']=int(max(r['battery_depleted_uavs'] for r in rows))
    summary['collision_pairs_mean']=float(np.mean([r['collision_pairs'] for r in rows]))
    summary['decision_ms']=float(np.mean([r['decision_ms'] for r in rows]))
    summary['inference_ms']=summary['decision_ms']
    summary['policy']=policy;summary['scenario_seed']=scenario.seed
    outage = compute_outage_metrics(
        frames,
        th_gbps=cfg.rate_threshold_bps / 1e9,
        priority_mask=getattr(scenario, 'priority_mask', None),
        prolonged_window=getattr(cfg, 'prolonged_outage_steps', 10),
    )
    summary.update(outage)
    return summary,rows,frames


def train_ppo(cfg,episodes,out,backend,device,observe_cloud=True,validate_every=20,rollout_episodes=4):
    if episodes<1:raise ValueError('episodes phải dương.')
    folder=Path(out)
    if (folder/'latest'/'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True,exist_ok=True)
    env=Environment(cfg,observe_cloud)
    agent=CentralizedPPOAgent(cfg,env.central_obs_dim,observe_cloud,backend,device)
    base_actor_lr,base_critic_lr=agent.actor.lr,agent.critic.lr
    validation_seeds=[10000,10001,10002,10003,10004]
    if set(validation_seeds)&set(range(cfg.seed+100,cfg.seed+100+episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder/'config.json').write_text(json.dumps(cfg.to_dict(),indent=2),encoding='utf-8')
    metadata={'purpose':'training','completed_episodes':0,'requested_episodes':episodes,'training_seed_start':cfg.seed+100,
              'validation_seeds':validation_seeds,'started_utc':datetime.now(timezone.utc).isoformat()}
    best=-np.inf;started=time.perf_counter();completed=0;status='complete'
    log_keys=['episode','epsilon','return_mean','uav_gbps','network_gbps','uav_users','loss','validation_reward','elapsed_s']
    fault_rng=np.random.default_rng(cfg.seed+777)
    buf_obs,buf_raw,buf_logp,buf_val,buf_rew,buf_done,buf_nextv,buf_alive=[],[],[],[],[],[],[],[]
    ep_in_batch=0
    with (folder/'training.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=log_keys);writer.writeheader()
        try:
            for ep in range(1,episodes+1):
                env.reset(make_scenario(cfg,cfg.seed+100+ep-1))
                fault_step=None;fault_uav=0
                if cfg.fault_prob>0.0 and cfg.steps>=10 and fault_rng.random()<cfg.fault_prob:
                    lo=min(20,max(2,cfg.steps//4));hi=max(lo+1,cfg.steps-max(2,cfg.steps//4))
                    fault_step=int(fault_rng.integers(lo,hi))
                    fault_uav=int(fault_rng.integers(0,cfg.uavs))
                returns=np.zeros(cfg.uavs);metrics=[];ep_loss=''
                for t in range(cfg.steps):
                    if fault_step is not None and (t+1)==fault_step:
                        env.set_uav_alive(fault_uav,False)
                    alive_now=env.alive_mask.copy()
                    c_obs=env.central_observation()
                    actions,raw,logp,val=agent.act_with_info(c_obs,deterministic=False)
                    _,rewards,done,info=env.step(actions)
                    agent.steps+=1
                    next_v=np.zeros(cfg.uavs,dtype=np.float32) if done else agent.evaluate_value(env.central_observation())
                    train_rew=rewards.copy()
                    if not cfg.smooth_overlap:
                        # Tạo gradient tách vùng mượt chỉ trong lúc train PPO ở cấu hình gốc để tránh 3 UAV chụm lại
                        delta=np.linalg.norm(env.uav_xy[:,None,:]-env.uav_xy[None,:,:],axis=2)
                        radii=info['uav_radii']
                        pair_sum=radii[:,None]+radii[None,:]
                        alive_p=env.alive_mask[:,None]&env.alive_mask[None,:]&(~np.eye(cfg.uavs,dtype=bool))
                        pen=np.clip(1.0-delta/np.maximum(pair_sum,1.0),0.0,1.0)*alive_p
                        aux_cost=(pen**2).sum(axis=1)*0.55
                        train_rew=np.where(env.alive_mask,train_rew-aux_cost,0.0)
                    buf_obs.append(c_obs);buf_raw.append(raw);buf_logp.append(logp)
                    buf_val.append(val);buf_rew.append(train_rew.astype(np.float32));buf_done.append(done)
                    buf_nextv.append(next_v);buf_alive.append(alive_now)
                    returns+=rewards;metrics.append(info)
                ep_in_batch+=1
                if ep_in_batch>=rollout_episodes or ep==episodes:
                    frac=max(0.25,1.0-ep/float(episodes))
                    agent.actor.lr=base_actor_lr*frac
                    agent.critic.lr=base_critic_lr*frac
                    a_loss,c_loss=agent.update(buf_obs,buf_raw,buf_logp,buf_val,buf_rew,buf_done,buf_nextv,buf_alive)
                    ep_loss=round(float(abs(a_loss)+c_loss),6)
                    buf_obs.clear();buf_raw.clear();buf_logp.clear();buf_val.clear();buf_rew.clear()
                    buf_done.clear();buf_nextv.clear();buf_alive.clear()
                    ep_in_batch=0
                completed=ep;val=None
                if ep%validate_every==0 or ep==episodes:
                    val=float(np.mean([rollout(cfg,make_scenario(cfg,s),'validation',agent)[0]['reward_mean'] for s in validation_seeds]))
                    if val>best:
                        best=val
                        agent.save(folder/'best',{**metadata,'completed_episodes':ep,'validation_reward':val,'selection':'max mean validation reward'})
                std_mean=float(np.mean(np.exp(np.clip(agent.actor.extra[0],-2.2,0.0))))
                row={'episode':ep,'epsilon':round(std_mean,4),'return_mean':float(returns.mean()),
                     'uav_gbps':float(np.mean([m['uav_gbps'] for m in metrics])),
                     'network_gbps':float(np.mean([m['network_gbps'] for m in metrics])),
                     'uav_users':float(np.mean([m['uav_users'] for m in metrics])),
                     'loss':ep_loss,
                     'validation_reward':val if val is not None else '',
                     'elapsed_s':round(time.perf_counter()-started,2)}
                writer.writerow(row);f.flush()
                if ep==1 or ep%10==0 or ep==episodes:
                    print(f'[ppo] episode {ep}/{episodes} | std={std_mean:.3f} | return={returns.mean():.2f} | UAV={row["uav_gbps"]:.3f} Gbps | {row["elapsed_s"]:.1f}s',flush=True)
        except KeyboardInterrupt:
            status='interrupted';print('Đã dừng. Lưu model hiện tại; episode đang chạy có thể chưa hoàn thành.',flush=True)
        finally:
            agent.save(folder/'latest',{**metadata,'completed_episodes':completed,'status':status,'elapsed_s':time.perf_counter()-started})
    return folder


def _pad_ep_records(ep_steps, max_u, obs_dim, act_dim):
    t_len = len(ep_steps['obs'])
    obs = np.zeros((t_len, max_u, obs_dim), dtype=np.float32)
    raw = np.zeros((t_len, max_u, act_dim), dtype=np.float32)
    logp = np.zeros((t_len, max_u), dtype=np.float32)
    val = np.zeros((t_len, max_u), dtype=np.float32)
    rew = np.zeros((t_len, max_u), dtype=np.float32)
    nextv = np.zeros((t_len, max_u), dtype=np.float32)
    alive = np.zeros((t_len, max_u), dtype=bool)
    done = np.asarray(ep_steps['done'], dtype=bool)
    for t in range(t_len):
        u_t = ep_steps['obs'][t].shape[0]
        obs[t, :u_t] = ep_steps['obs'][t]
        raw[t, :u_t] = ep_steps['raw'][t]
        logp[t, :u_t] = ep_steps['logp'][t]
        val[t, :u_t] = ep_steps['val'][t]
        rew[t, :u_t] = ep_steps['rew'][t]
        nextv[t, :u_t] = ep_steps['nextv'][t]
        alive[t, :u_t] = ep_steps['alive'][t]
    return {'obs': obs, 'raw': raw, 'logp': logp, 'val': val, 'rew': rew, 'done': done, 'nextv': nextv, 'alive': alive}


def train_ppo_flex(cfg, episodes, out, backend, device, observe_cloud=True, validate_every=20,
                   rollout_episodes=4, fleet_sizes=(2, 3, 4, 5)):
    if episodes < 1:
        raise ValueError('episodes phải dương.')
    folder = Path(out)
    if (folder / 'latest' / 'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True, exist_ok=True)
    base_cfg = Config(**cfg.to_dict()).validate()
    probe_env = Environment(base_cfg, observe_cloud)
    agent = CentralizedPPOAgent(base_cfg, probe_env.flex_obs_dim, observe_cloud, backend, device, obs_mode='flex')
    base_actor_lr, base_critic_lr = agent.actor.lr, agent.critic.lr
    validation_seeds = [10000, 10001, 10002]
    if set(validation_seeds) & set(range(cfg.seed + 100, cfg.seed + 100 + episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder / 'config.json').write_text(json.dumps(base_cfg.to_dict(), indent=2), encoding='utf-8')
    metadata = {
        'purpose': 'training', 'completed_episodes': 0, 'requested_episodes': episodes,
        'training_seed_start': cfg.seed + 100, 'validation_seeds': validation_seeds,
        'fleet_sizes': list(fleet_sizes), 'started_utc': datetime.now(timezone.utc).isoformat(),
    }
    best = -np.inf
    started = time.perf_counter()
    completed = 0
    status = 'complete'
    log_keys = ['episode', 'epsilon', 'return_mean', 'uav_gbps', 'network_gbps', 'uav_users', 'loss', 'validation_reward', 'elapsed_s']
    evt_rng = np.random.default_rng(cfg.seed + 777)
    ep_records = []
    with (folder / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_keys)
        writer.writeheader()
        try:
            for ep in range(1, episodes + 1):
                n_start = int(fleet_sizes[(ep - 1) % len(fleet_sizes)])
                if ep % 5 == 0:
                    preset = 'disaster'
                elif ep % 6 == 0:
                    preset = 'islands'
                elif ep % 7 == 0:
                    preset = 'urban'
                else:
                    preset = 'standard'
                ep_cfg = Config(**base_cfg.to_dict())
                ep_cfg.uavs = n_start
                if preset in ('disaster', 'islands', 'urban'):
                    ep_cfg.enable_relay = True
                ep_cfg.validate()
                env = Environment(ep_cfg, observe_cloud)
                sc = make_scenario(ep_cfg, cfg.seed + 100 + ep - 1, preset=preset)
                env.reset(sc)

                fault_step = None
                fault_uav = 0
                if ep_cfg.fault_prob > 0.0 and n_start >= 3 and ep_cfg.steps >= 10 and evt_rng.random() < ep_cfg.fault_prob:
                    lo = min(20, max(2, ep_cfg.steps // 4))
                    hi = max(lo + 1, ep_cfg.steps - max(2, ep_cfg.steps // 4))
                    fault_step = int(evt_rng.integers(lo, hi))
                    fault_uav = int(evt_rng.integers(0, n_start))

                spawn_step = None
                if n_start < 5 and ep_cfg.steps >= 10 and evt_rng.random() < 0.20:
                    lo_s = min(24, max(3, ep_cfg.steps // 4))
                    hi_s = max(lo_s + 1, ep_cfg.steps - max(3, ep_cfg.steps // 4))
                    spawn_step = int(evt_rng.integers(lo_s, hi_s))

                ep_steps = {k: [] for k in ('obs', 'raw', 'logp', 'val', 'rew', 'done', 'nextv', 'alive')}
                ep_returns = []
                metrics = []
                ep_loss = ''
                for t in range(ep_cfg.steps):
                    if fault_step is not None and (t + 1) == fault_step:
                        env.set_uav_alive(fault_uav, False)
                    if spawn_step is not None and (t + 1) == spawn_step and env.cfg.uavs < 5:
                        unserved = env.info['assigned'] < 0
                        users_now = env.scenario.users[env.t]
                        if unserved.any():
                            c_xy = users_now[unserved].mean(axis=0)
                        else:
                            c_xy = np.array([0.5 * ep_cfg.area_m, 0.5 * ep_cfg.area_m])
                        env.spawn_uav(float(c_xy[0]), float(c_xy[1]))
                    alive_now = env.alive_mask.copy()
                    c_obs = env.central_observation_flex()
                    actions, raw, logp, val = agent.act_with_info(c_obs, deterministic=False)
                    _, rewards, done, info = env.step(actions)
                    agent.steps += 1
                    next_v = np.zeros(env.cfg.uavs, dtype=np.float32) if done else agent.evaluate_value(env.central_observation_flex())
                    ep_steps['obs'].append(c_obs)
                    ep_steps['raw'].append(raw)
                    ep_steps['logp'].append(logp)
                    ep_steps['val'].append(val)
                    ep_steps['rew'].append(rewards.astype(np.float32))
                    ep_steps['done'].append(done)
                    ep_steps['nextv'].append(next_v)
                    ep_steps['alive'].append(alive_now)
                    ep_returns.append(float(rewards[alive_now].mean()) if alive_now.any() else 0.0)
                    metrics.append(info)

                ep_records.append(_pad_ep_records(ep_steps, env.cfg.uavs, probe_env.flex_obs_dim, agent.per_uav_dim))
                if len(ep_records) >= rollout_episodes or ep == episodes:
                    frac = max(0.25, 1.0 - ep / float(episodes))
                    agent.actor.lr = base_actor_lr * frac
                    agent.critic.lr = base_critic_lr * frac
                    a_loss, c_loss = agent.update_episodes(ep_records)
                    ep_loss = round(float(abs(a_loss) + c_loss), 6)
                    ep_records.clear()

                completed = ep
                val_score = None
                if ep % validate_every == 0 or ep == episodes:
                    scores = []
                    for n_v in fleet_sizes:
                        cfg_v = Config(**base_cfg.to_dict())
                        cfg_v.uavs = int(n_v)
                        cfg_v.validate()
                        for s in validation_seeds:
                            scores.append(rollout(cfg_v, make_scenario(cfg_v, s), 'validation', agent)[0]['reward_mean'])
                    val_score = float(np.mean(scores))
                    if val_score > best:
                        best = val_score
                        agent.save(folder / 'best', {**metadata, 'completed_episodes': ep, 'validation_reward': val_score,
                                                     'selection': 'max mean multi-fleet validation reward'})

                std_mean = float(np.mean(np.exp(np.clip(agent.actor.extra[0], -2.2, 0.0))))
                ret_ep = float(np.sum(ep_returns))
                row = {
                    'episode': ep, 'epsilon': round(std_mean, 4), 'return_mean': ret_ep,
                    'uav_gbps': float(np.mean([m['uav_gbps'] for m in metrics])),
                    'network_gbps': float(np.mean([m['network_gbps'] for m in metrics])),
                    'uav_users': float(np.mean([m['uav_users'] for m in metrics])),
                    'loss': ep_loss, 'validation_reward': val_score if val_score is not None else '',
                    'elapsed_s': round(time.perf_counter() - started, 2),
                }
                writer.writerow(row)
                f.flush()
                if ep == 1 or ep % 10 == 0 or ep == episodes:
                    print(f'[ppo_flex] ep {ep}/{episodes} | std={std_mean:.3f} | ret={ret_ep:.2f} | UAV={row["uav_gbps"]:.3f} Gbps | {row["elapsed_s"]:.1f}s', flush=True)
        except KeyboardInterrupt:
            status = 'interrupted'
            print('Đã dừng. Lưu model hiện tại; episode đang chạy có thể chưa hoàn thành.', flush=True)
        finally:
            agent.save(folder / 'latest', {**metadata, 'completed_episodes': completed, 'status': status,
                                           'elapsed_s': time.perf_counter() - started})
    return folder


def _v2_episode_preset(ep):
    """Lịch bối cảnh công bằng dùng chung cho toàn bộ mô hình DRL trên môi trường v2.0."""
    if ep % 7 == 0:
        return 'urban'
    if ep % 6 == 0:
        return 'islands'
    if ep % 5 == 0:
        return 'disaster'
    return 'standard'


def _prepare_ep_cfg(base_cfg, preset, n_uavs=None):
    ep_cfg = Config(**base_cfg.to_dict())
    if n_uavs is not None:
        ep_cfg.uavs = int(n_uavs)
    if preset in ('disaster', 'islands', 'urban'):
        ep_cfg.enable_relay = True
    return ep_cfg.validate()


def _val_score_v2(base_cfg, agent, validation_seeds):
    presets = ['standard', 'standard', 'disaster', 'islands', 'urban']
    scores = []
    for idx, s in enumerate(validation_seeds):
        pr = presets[idx % len(presets)] if base_cfg.channel_v2 else 'standard'
        cfg_v = _prepare_ep_cfg(base_cfg, pr)
        scores.append(rollout(cfg_v, make_scenario(cfg_v, s, preset=pr), 'validation', agent)[0]['reward_mean'])
    return float(np.mean(scores))


def train_qmix(cfg, episodes, out, backend, device, observe_cloud=True, validate_every=20, multi_preset=None):
    if episodes < 1:
        raise ValueError('episodes phải dương.')
    folder = Path(out)
    if (folder / 'latest' / 'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True, exist_ok=True)
    use_multi = bool(cfg.channel_v2) if multi_preset is None else bool(multi_preset)
    base_cfg = Config(**cfg.to_dict()).validate()
    probe_env = Environment(base_cfg, observe_cloud)
    q_obs_mode = 'central' if base_cfg.channel_v2 else ('3d' if base_cfg.enable_3d else '2d')
    obs_dim = probe_env.central_obs_dim if q_obs_mode == 'central' else (probe_env.obs_3d_dim if q_obs_mode == '3d' else probe_env.obs_dim)
    action_dim = 7 if base_cfg.enable_3d else 5
    agent = QMIXAgent(base_cfg, obs_dim, probe_env.global_state_dim, observe_cloud, backend, device,
                      action_dim=action_dim, embed_dim=16, obs_mode=q_obs_mode)
    validation_seeds = [10000, 10001, 10002, 10003, 10004]
    if set(validation_seeds) & set(range(cfg.seed + 100, cfg.seed + 100 + episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder / 'config.json').write_text(json.dumps(base_cfg.to_dict(), indent=2), encoding='utf-8')
    metadata = {'purpose': 'training', 'completed_episodes': 0, 'requested_episodes': episodes,
                'training_seed_start': cfg.seed + 100, 'validation_seeds': validation_seeds,
                'started_utc': datetime.now(timezone.utc).isoformat()}
    best = -np.inf; started = time.perf_counter(); completed = 0; status = 'complete'
    log_keys = ['episode', 'epsilon', 'return_mean', 'uav_gbps', 'network_gbps', 'uav_users', 'loss', 'validation_reward', 'elapsed_s']
    fault_rng = np.random.default_rng(cfg.seed + 777)
    with (folder / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_keys); writer.writeheader()
        try:
            for ep in range(1, episodes + 1):
                preset = _v2_episode_preset(ep) if use_multi else 'standard'
                ep_cfg = _prepare_ep_cfg(base_cfg, preset)
                env = Environment(ep_cfg, observe_cloud)
                env.reset(make_scenario(ep_cfg, cfg.seed + 100 + ep - 1, preset=preset))
                obs = _agent_obs(env, agent)
                state = env.global_state()
                fault_step = None; fault_uav = 0
                if ep_cfg.fault_prob > 0.0 and ep_cfg.steps >= 10 and fault_rng.random() < ep_cfg.fault_prob:
                    lo = min(20, max(2, ep_cfg.steps // 4)); hi = max(lo + 1, ep_cfg.steps - max(2, ep_cfg.steps // 4))
                    fault_step = int(fault_rng.integers(lo, hi))
                    fault_uav = int(fault_rng.integers(0, ep_cfg.uavs))
                returns = np.zeros(ep_cfg.uavs); metrics = []; losses = []; eps = ep_cfg.epsilon_min
                for t in range(ep_cfg.steps):
                    if fault_step is not None and (t + 1) == fault_step:
                        env.set_uav_alive(fault_uav, False)
                        obs = _agent_obs(env, agent)
                        state = env.global_state()
                    alive_now = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    eps = max(ep_cfg.epsilon_min, 1.0 - (1.0 - ep_cfg.epsilon_min) * agent.steps / ep_cfg.epsilon_decay_steps)
                    actions = agent.act(obs, eps)
                    _, rewards, done, info = env.step(actions)
                    ns = _agent_obs(env, agent)
                    next_state = env.global_state()
                    next_alive = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    team_r = float(rewards[alive_now].mean()) if alive_now.any() else 0.0
                    loss = agent.learn(state, obs, actions, team_r, next_state, ns, done, alive_now, next_alive)
                    if loss is not None:
                        losses.append(loss)
                    obs = ns; state = next_state; returns += rewards; metrics.append(info)
                completed = ep; val = None
                if ep % validate_every == 0 or ep == episodes:
                    val = _val_score_v2(base_cfg, agent, validation_seeds)
                    allow_best = ep >= min(120, episodes) or best == -np.inf
                    if val > best and allow_best:
                        best = val
                        agent.save(folder / 'best', {**metadata, 'completed_episodes': ep, 'validation_reward': val, 'selection': 'max mean validation reward'})
                row = {'episode': ep, 'epsilon': round(eps, 4), 'return_mean': float(returns.mean()),
                       'uav_gbps': float(np.mean([m['uav_gbps'] for m in metrics])),
                       'network_gbps': float(np.mean([m['network_gbps'] for m in metrics])),
                       'uav_users': float(np.mean([m['uav_users'] for m in metrics])),
                       'loss': float(np.mean(losses)) if losses else '',
                       'validation_reward': val if val is not None else '',
                       'elapsed_s': round(time.perf_counter() - started, 2)}
                writer.writerow(row); f.flush()
                if ep == 1 or ep % 20 == 0 or ep == episodes:
                    print(f'[qmix] ep {ep}/{episodes} | eps={eps:.3f} | ret={returns.mean():.2f} | Net={row["network_gbps"]:.3f}G | {row["elapsed_s"]:.1f}s', flush=True)
        except KeyboardInterrupt:
            status = 'interrupted'
        finally:
            agent.save(folder / 'latest', {**metadata, 'completed_episodes': completed, 'status': status, 'elapsed_s': time.perf_counter() - started})
    return folder


def train_maddpg(cfg, episodes, out, backend, device, observe_cloud=True, validate_every=20, multi_preset=None):
    if episodes < 1:
        raise ValueError('episodes phải dương.')
    folder = Path(out)
    if (folder / 'latest' / 'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True, exist_ok=True)
    use_multi = bool(cfg.channel_v2) if multi_preset is None else bool(multi_preset)
    base_cfg = Config(**cfg.to_dict()).validate()
    probe_env = Environment(base_cfg, observe_cloud)
    agent = MADDPGAgent(base_cfg, probe_env.central_obs_dim, probe_env.global_state_dim, observe_cloud, backend, device)
    validation_seeds = [10000, 10001, 10002, 10003, 10004]
    if set(validation_seeds) & set(range(cfg.seed + 100, cfg.seed + 100 + episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder / 'config.json').write_text(json.dumps(base_cfg.to_dict(), indent=2), encoding='utf-8')
    metadata = {'purpose': 'training', 'completed_episodes': 0, 'requested_episodes': episodes,
                'training_seed_start': cfg.seed + 100, 'validation_seeds': validation_seeds,
                'started_utc': datetime.now(timezone.utc).isoformat()}
    best = -np.inf; started = time.perf_counter(); completed = 0; status = 'complete'
    log_keys = ['episode', 'epsilon', 'return_mean', 'uav_gbps', 'network_gbps', 'uav_users', 'loss', 'validation_reward', 'elapsed_s']
    fault_rng = np.random.default_rng(cfg.seed + 777)
    with (folder / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_keys); writer.writeheader()
        try:
            for ep in range(1, episodes + 1):
                preset = _v2_episode_preset(ep) if use_multi else 'standard'
                ep_cfg = _prepare_ep_cfg(base_cfg, preset)
                env = Environment(ep_cfg, observe_cloud)
                env.reset(make_scenario(ep_cfg, cfg.seed + 100 + ep - 1, preset=preset))
                c_obs = env.central_observation()
                state = env.global_state()
                fault_step = None; fault_uav = 0
                if ep_cfg.fault_prob > 0.0 and ep_cfg.steps >= 10 and fault_rng.random() < ep_cfg.fault_prob:
                    lo = min(20, max(2, ep_cfg.steps // 4)); hi = max(lo + 1, ep_cfg.steps - max(2, ep_cfg.steps // 4))
                    fault_step = int(fault_rng.integers(lo, hi))
                    fault_uav = int(fault_rng.integers(0, ep_cfg.uavs))
                returns = np.zeros(ep_cfg.uavs); metrics = []; losses = []; noise_std = 0.05
                for t in range(ep_cfg.steps):
                    if fault_step is not None and (t + 1) == fault_step:
                        env.set_uav_alive(fault_uav, False)
                        c_obs = env.central_observation()
                        state = env.global_state()
                    alive_now = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    noise_std = max(0.05, 0.35 - 0.30 * min(1.0, agent.steps / float(max(1, ep_cfg.epsilon_decay_steps))))
                    actions = agent.act(c_obs, deterministic=False, noise_std=noise_std)
                    _, rewards, done, info = env.step(actions)
                    next_cobs = env.central_observation()
                    next_state = env.global_state()
                    next_alive = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    team_r = float(rewards[alive_now].mean()) if alive_now.any() else 0.0
                    loss = agent.learn(state, c_obs, actions, team_r, next_state, next_cobs, done, alive_now, next_alive)
                    if loss is not None:
                        losses.append(loss)
                    c_obs = next_cobs; state = next_state; returns += rewards; metrics.append(info)
                completed = ep; val = None
                if ep % validate_every == 0 or ep == episodes:
                    val = _val_score_v2(base_cfg, agent, validation_seeds)
                    allow_best = ep >= min(80, episodes) or best == -np.inf
                    if val > best and allow_best:
                        best = val
                        agent.save(folder / 'best', {**metadata, 'completed_episodes': ep, 'validation_reward': val, 'selection': 'max mean validation reward'})
                row = {'episode': ep, 'epsilon': round(noise_std, 4), 'return_mean': float(returns.mean()),
                       'uav_gbps': float(np.mean([m['uav_gbps'] for m in metrics])),
                       'network_gbps': float(np.mean([m['network_gbps'] for m in metrics])),
                       'uav_users': float(np.mean([m['uav_users'] for m in metrics])),
                       'loss': float(np.mean(losses)) if losses else '',
                       'validation_reward': val if val is not None else '',
                       'elapsed_s': round(time.perf_counter() - started, 2)}
                writer.writerow(row); f.flush()
                if ep == 1 or ep % 20 == 0 or ep == episodes:
                    print(f'[maddpg] ep {ep}/{episodes} | std={noise_std:.3f} | ret={returns.mean():.2f} | Net={row["network_gbps"]:.3f}G | {row["elapsed_s"]:.1f}s', flush=True)
        except KeyboardInterrupt:
            status = 'interrupted'
        finally:
            agent.save(folder / 'latest', {**metadata, 'completed_episodes': completed, 'status': status, 'elapsed_s': time.perf_counter() - started})
    return folder


def train_mappo(cfg, episodes, out, backend, device, observe_cloud=True, validate_every=20,
                rollout_episodes=4, obs_mode='mappo', fleet_sizes=(2, 3, 4, 5), multi_preset=None):
    if episodes < 1:
        raise ValueError('episodes phải dương.')
    folder = Path(out)
    if (folder / 'latest' / 'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True, exist_ok=True)
    use_multi = bool(cfg.channel_v2) if multi_preset is None else bool(multi_preset)
    base_cfg = Config(**cfg.to_dict()).validate()
    probe_env = Environment(base_cfg, observe_cloud)
    is_flex = (obs_mode == 'flex_mappo')
    actor_dim = probe_env.flex_obs_dim if is_flex else probe_env.central_obs_dim
    critic_dim = (3 * probe_env.flex_obs_dim) if is_flex else (probe_env.global_state_dim + base_cfg.uavs)
    agent = MAPPOAgent(base_cfg, actor_dim, critic_dim, observe_cloud, backend, device, obs_mode=obs_mode)
    base_actor_lr, base_critic_lr = agent.actor.lr, agent.critic.lr
    validation_seeds = [10000, 10001, 10002, 10003, 10004]
    if set(validation_seeds) & set(range(cfg.seed + 100, cfg.seed + 100 + episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder / 'config.json').write_text(json.dumps(base_cfg.to_dict(), indent=2), encoding='utf-8')
    metadata = {'purpose': 'training', 'completed_episodes': 0, 'requested_episodes': episodes,
                'training_seed_start': cfg.seed + 100, 'validation_seeds': validation_seeds,
                'fleet_sizes': list(fleet_sizes) if is_flex else [base_cfg.uavs],
                'started_utc': datetime.now(timezone.utc).isoformat()}
    best = -np.inf; started = time.perf_counter(); completed = 0; status = 'complete'
    log_keys = ['episode', 'epsilon', 'return_mean', 'uav_gbps', 'network_gbps', 'uav_users', 'loss', 'validation_reward', 'elapsed_s']
    evt_rng = np.random.default_rng(cfg.seed + 777)
    ep_records = []
    with (folder / 'training.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=log_keys); writer.writeheader()
        try:
            for ep in range(1, episodes + 1):
                preset = _v2_episode_preset(ep) if use_multi else 'standard'
                n_start = int(fleet_sizes[(ep - 1) % len(fleet_sizes)]) if is_flex else base_cfg.uavs
                ep_cfg = _prepare_ep_cfg(base_cfg, preset, n_uavs=n_start)
                env = Environment(ep_cfg, observe_cloud)
                env.reset(make_scenario(ep_cfg, cfg.seed + 100 + ep - 1, preset=preset))

                fault_step = None; fault_uav = 0
                if ep_cfg.fault_prob > 0.0 and n_start >= 3 and ep_cfg.steps >= 10 and evt_rng.random() < ep_cfg.fault_prob:
                    lo = min(20, max(2, ep_cfg.steps // 4)); hi = max(lo + 1, ep_cfg.steps - max(2, ep_cfg.steps // 4))
                    fault_step = int(evt_rng.integers(lo, hi))
                    fault_uav = int(evt_rng.integers(0, n_start))

                spawn_step = None
                if is_flex and n_start < 5 and ep_cfg.steps >= 10 and evt_rng.random() < 0.20:
                    lo_s = min(24, max(3, ep_cfg.steps // 4)); hi_s = max(lo_s + 1, ep_cfg.steps - max(3, ep_cfg.steps // 4))
                    spawn_step = int(evt_rng.integers(lo_s, hi_s))

                ep_steps = {k: [] for k in ('obs', 'cin', 'raw', 'logp', 'val', 'rew', 'done', 'nextv', 'alive')}
                ep_returns = []; metrics = []; ep_loss = ''
                for t in range(ep_cfg.steps):
                    if fault_step is not None and (t + 1) == fault_step:
                        env.set_uav_alive(fault_uav, False)
                    if spawn_step is not None and (t + 1) == spawn_step and env.cfg.uavs < 5:
                        unserved = env.info['assigned'] < 0
                        users_now = env.scenario.users[env.t]
                        c_xy = users_now[unserved].mean(axis=0) if unserved.any() else np.array([0.5 * ep_cfg.area_m, 0.5 * ep_cfg.area_m])
                        env.spawn_uav(float(c_xy[0]), float(c_xy[1]))
                    alive_now = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    a_obs = env.central_observation_flex() if is_flex else env.central_observation()
                    c_in = build_mappo_critic_inputs(a_obs, env.global_state(), alive_now, obs_mode=obs_mode)
                    actions, raw, logp, val = agent.act_with_info(a_obs, c_in, deterministic=False)
                    _, rewards, done, info = env.step(actions)
                    agent.steps += 1
                    if done:
                        next_v = np.zeros(env.cfg.uavs, dtype=np.float32)
                    else:
                        na_obs = env.central_observation_flex() if is_flex else env.central_observation()
                        na_alive = (env.alive_mask & (~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                        nc_in = build_mappo_critic_inputs(na_obs, env.global_state(), na_alive, obs_mode=obs_mode)
                        next_v = agent.evaluate_value(nc_in)
                    ep_steps['obs'].append(a_obs); ep_steps['cin'].append(c_in)
                    ep_steps['raw'].append(raw); ep_steps['logp'].append(logp)
                    ep_steps['val'].append(val); ep_steps['rew'].append(rewards.astype(np.float32))
                    ep_steps['done'].append(done); ep_steps['nextv'].append(next_v)
                    ep_steps['alive'].append(alive_now)
                    ep_returns.append(float(rewards[alive_now].mean()) if alive_now.any() else 0.0)
                    metrics.append(info)

                max_u = env.cfg.uavs
                t_len = len(ep_steps['obs'])
                rec = {
                    'obs': np.zeros((t_len, max_u, actor_dim), dtype=np.float32),
                    'cin': np.zeros((t_len, max_u, critic_dim), dtype=np.float32),
                    'raw': np.zeros((t_len, max_u, agent.per_uav_dim), dtype=np.float32),
                    'logp': np.zeros((t_len, max_u), dtype=np.float32),
                    'val': np.zeros((t_len, max_u), dtype=np.float32),
                    'rew': np.zeros((t_len, max_u), dtype=np.float32),
                    'done': np.asarray(ep_steps['done'], dtype=bool),
                    'nextv': np.zeros((t_len, max_u), dtype=np.float32),
                    'alive': np.zeros((t_len, max_u), dtype=bool),
                }
                for ti in range(t_len):
                    u_t = ep_steps['obs'][ti].shape[0]
                    for k_name in ('obs', 'cin', 'raw', 'logp', 'val', 'rew', 'nextv', 'alive'):
                        rec[k_name][ti, :u_t] = ep_steps[k_name][ti]
                ep_records.append(rec)

                if len(ep_records) >= rollout_episodes or ep == episodes:
                    frac = max(0.25, 1.0 - ep / float(episodes))
                    agent.actor.lr = base_actor_lr * frac
                    agent.critic.lr = base_critic_lr * frac
                    a_loss, c_loss = agent.update_episodes(ep_records)
                    ep_loss = round(float(abs(a_loss) + c_loss), 6)
                    ep_records.clear()

                completed = ep; val_score = None
                if ep % validate_every == 0 or ep == episodes:
                    if is_flex:
                        scores = []
                        flex_evals = [(2, 'standard', validation_seeds[0]), (3, 'standard', validation_seeds[1]),
                                      (3, 'disaster', validation_seeds[2]), (4, 'islands', validation_seeds[3]),
                                      (5, 'urban', validation_seeds[4])]
                        for n_v, pr_v, s_v in flex_evals:
                            cfg_v = _prepare_ep_cfg(base_cfg, pr_v, n_uavs=n_v)
                            scores.append(rollout(cfg_v, make_scenario(cfg_v, s_v, preset=pr_v), 'validation', agent)[0]['reward_mean'])
                        val_score = float(np.mean(scores))
                    else:
                        val_score = _val_score_v2(base_cfg, agent, validation_seeds)
                    if val_score > best:
                        best = val_score
                        agent.save(folder / 'best', {**metadata, 'completed_episodes': ep, 'validation_reward': val_score, 'selection': 'max mean validation reward'})
                std_mean = float(np.mean(np.exp(np.clip(agent.actor.extra[0], -2.2, 0.0))))
                ret_ep = float(np.sum(ep_returns))
                row = {'episode': ep, 'epsilon': round(std_mean, 4), 'return_mean': ret_ep,
                       'uav_gbps': float(np.mean([m['uav_gbps'] for m in metrics])),
                       'network_gbps': float(np.mean([m['network_gbps'] for m in metrics])),
                       'uav_users': float(np.mean([m['uav_users'] for m in metrics])),
                       'loss': ep_loss, 'validation_reward': val_score if val_score is not None else '',
                       'elapsed_s': round(time.perf_counter() - started, 2)}
                writer.writerow(row); f.flush()
                if ep == 1 or ep % 20 == 0 or ep == episodes:
                    print(f'[{obs_mode}] ep {ep}/{episodes} | std={std_mean:.3f} | ret={ret_ep:.2f} | Net={row["network_gbps"]:.3f}G | {row["elapsed_s"]:.1f}s', flush=True)
        except KeyboardInterrupt:
            status = 'interrupted'
        finally:
            agent.save(folder / 'latest', {**metadata, 'completed_episodes': completed, 'status': status, 'elapsed_s': time.perf_counter() - started})
    return folder


def train(cfg,algorithm,episodes,out,backend,device,observe_cloud=True,validate_every=20,shared_network=False,multi_preset=None):
    if algorithm=='ppo':
        return train_ppo(cfg,episodes,out,backend,device,observe_cloud,validate_every)
    if algorithm=='ppo_flex':
        return train_ppo_flex(cfg,episodes,out,backend,device,observe_cloud,validate_every)
    if algorithm=='qmix':
        return train_qmix(cfg,episodes,out,backend,device,observe_cloud,validate_every,multi_preset=multi_preset)
    if algorithm=='maddpg':
        return train_maddpg(cfg,episodes,out,backend,device,observe_cloud,validate_every,multi_preset=multi_preset)
    if algorithm=='mappo':
        return train_mappo(cfg,episodes,out,backend,device,observe_cloud,validate_every,obs_mode='mappo',multi_preset=multi_preset)
    if algorithm=='flex_mappo':
        return train_mappo(cfg,episodes,out,backend,device,observe_cloud,validate_every,obs_mode='flex_mappo',multi_preset=multi_preset)
    if episodes<1:raise ValueError('episodes phải dương.')
    folder=Path(out)
    if (folder/'latest'/'metadata.json').exists():
        raise ValueError(f'{folder} đã có model. Chọn --out khác để giữ kết quả trước.')
    folder.mkdir(parents=True,exist_ok=True)
    use_multi=bool(cfg.channel_v2) if multi_preset is None else bool(multi_preset)
    base_cfg=Config(**cfg.to_dict()).validate()
    env=Environment(base_cfg,observe_cloud)
    use_3d_discrete=bool(base_cfg.enable_3d and algorithm=='d3qn')
    if use_3d_discrete and base_cfg.channel_v2:
        agent=Agent(base_cfg,env.central_obs_dim,algorithm,observe_cloud,backend,device,shared_network=shared_network,action_dim=7,obs_mode='central')
    elif use_3d_discrete:
        agent=Agent(base_cfg,env.obs_3d_dim,algorithm,observe_cloud,backend,device,shared_network=shared_network,action_dim=7,obs_mode='3d')
    else:
        agent=Agent(base_cfg,env.obs_dim,algorithm,observe_cloud,backend,device,shared_network=shared_network)
    # Dãy seed validation cố định và tách biệt với train; test dùng 20000 trở lên.
    validation_seeds=[10000,10001,10002,10003,10004] if (use_multi or not use_3d_discrete) else list(range(10000,10010))
    if set(validation_seeds)&set(range(cfg.seed+100,cfg.seed+100+episodes)):
        raise ValueError('Seed train bị trùng validation; đổi --seed hoặc giảm episodes.')
    (folder/'config.json').write_text(json.dumps(base_cfg.to_dict(),indent=2),encoding='utf-8')
    metadata={'purpose':'training','completed_episodes':0,'requested_episodes':episodes,'training_seed_start':cfg.seed+100,
              'validation_seeds':validation_seeds,'started_utc':datetime.now(timezone.utc).isoformat()}
    best=-np.inf;started=time.perf_counter();completed=0;status='complete'
    log_keys=['episode','epsilon','return_mean','uav_gbps','network_gbps','uav_users','loss','validation_reward','elapsed_s']
    fault_rng=np.random.default_rng(cfg.seed+777)
    with (folder/'training.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=log_keys);writer.writeheader()
        try:
            for ep in range(1,episodes+1):
                preset=_v2_episode_preset(ep) if use_multi else 'standard'
                ep_cfg=_prepare_ep_cfg(base_cfg,preset)
                env=Environment(ep_cfg,observe_cloud)
                env.reset(make_scenario(ep_cfg,cfg.seed+100+ep-1,preset=preset))
                obs=_agent_obs(env,agent)
                fault_step=None;fault_uav=0
                if use_3d_discrete and ep_cfg.fault_prob>0.0 and ep_cfg.steps>=10 and fault_rng.random()<ep_cfg.fault_prob:
                    lo=min(20,max(2,ep_cfg.steps//4));hi=max(lo+1,ep_cfg.steps-max(2,ep_cfg.steps//4))
                    fault_step=int(fault_rng.integers(lo,hi))
                    fault_uav=int(fault_rng.integers(0,ep_cfg.uavs))
                returns=np.zeros(ep_cfg.uavs);metrics=[];losses=[];eps=ep_cfg.epsilon_min
                for t in range(ep_cfg.steps):
                    if fault_step is not None and (t+1)==fault_step:
                        env.set_uav_alive(fault_uav,False)
                        obs=_agent_obs(env,agent)
                    alive_now=(env.alive_mask&(~env.battery_depleted)) if ep_cfg.zeng_energy else env.alive_mask.copy()
                    eps=max(ep_cfg.epsilon_min,1-(1-ep_cfg.epsilon_min)*agent.steps/ep_cfg.epsilon_decay_steps)
                    actions=agent.act(obs,eps)
                    ns,rewards,done,info=env.step(actions)
                    ns=_agent_obs(env,agent)
                    loss=agent.learn(obs,actions,rewards,ns,done,alive_mask=alive_now if use_3d_discrete else None)
                    if loss is not None:losses.append(loss)
                    obs=ns;returns+=rewards;metrics.append(info)
                completed=ep;val=None
                if ep%validate_every==0 or ep==episodes:
                    val=_val_score_v2(base_cfg,agent,validation_seeds)
                    allow_best=(not use_3d_discrete) or ep>=min(120,episodes) or best==-np.inf
                    if val>best and allow_best:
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
                if ep==1 or ep%20==0 or ep==episodes:
                    print(f'[{algorithm}] episode {ep}/{episodes} | epsilon={eps:.3f} | return={returns.mean():.2f} | Net={row["network_gbps"]:.3f}G | {row["elapsed_s"]:.1f}s',flush=True)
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
        agent,meta=load_any_agent(path)
        tmp_env=Environment(cfg)
        if getattr(agent,'centralized',False):
            expected_dim=tmp_env.flex_obs_dim if getattr(agent,'obs_mode','legacy') in ('flex','flex_mappo') else tmp_env.central_obs_dim
            if agent.central_obs_dim!=expected_dim:raise ValueError('Kích thước central_observation không khớp model.')
        else:
            mode=getattr(agent,'obs_mode','2d')
            expected_dim=tmp_env.central_obs_dim if mode=='central' else (tmp_env.obs_3d_dim if mode=='3d' else tmp_env.obs_dim)
            if getattr(agent,'obs_dim',getattr(agent,'dims',[0])[0])!=expected_dim:raise ValueError('Kích thước observation không khớp model.')
        # Giữ nguyên vật lý và định nghĩa observation; steps được phép đổi.
        fields=['area_m','uavs','users','uav_altitude_m','hap_altitude_m','radius_m','move_m','cloud_grid','user_grid','rate_threshold_bps','use_sinr','enable_3d','realistic_channel','beamwidth_deg']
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

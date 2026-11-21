"""Chạy nghiên cứu nhiều seed sau khi đã hiểu demo và các lệnh đơn lẻ.

Đây là batch chạy tại máy theo yêu cầu; không có lịch hay tiến trình nền.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse
import csv
from pathlib import Path
import numpy as np
from ntn.config import Config
from ntn.network import choose_backend
from ntn.experiment import train,evaluate


def main():
    parser=argparse.ArgumentParser(description='Train DQN / Double DQN / D3QN với nhiều seed và test scenarios chung.')
    parser.add_argument('--algorithms',default='dqn,double,d3qn',help='Danh sách thuật toán, ngăn cách bởi dấu phẩy')
    parser.add_argument('--episodes',type=int,default=500)
    parser.add_argument('--training-seeds',default='42,43,44')
    parser.add_argument('--test-start',type=int,default=30000)
    parser.add_argument('--test-count',type=int,default=20)
    parser.add_argument('--config',default='configs/default.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--backend',choices=['auto','numpy','torch'],default='auto')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--skip-greedy',action='store_true')
    args=parser.parse_args()
    if args.test_count<2 or args.episodes<1:raise ValueError('Cần ít nhất 2 scenario test và số episode dương.')
    train_seeds=[int(s) for s in args.training_seeds.split(',')]
    if len(set(train_seeds))!=len(train_seeds):raise ValueError('Training seeds bị trùng.')
    algorithms=[a.strip() for a in args.algorithms.split(',') if a.strip()]
    base=Config.load(args.config)
    backend,device=choose_backend(args.backend,args.device)
    folder=Path(args.out)
    if folder.exists():raise ValueError('Chọn --out chưa tồn tại để giữ nguyên các thực nghiệm trước.')
    folder.mkdir(parents=True)
    all_rows=[]
    for seed in train_seeds:
        cfg=Config(**base.to_dict());cfg.seed=seed;cfg.validate()
        models={}
        for algorithm in algorithms:
            path=folder/f'seed_{seed}'/algorithm
            train(cfg,algorithm,args.episodes,path,backend,device)
            models[algorithm]=path/'best'
        rows=evaluate(cfg,models,list(range(args.test_start,args.test_start+args.test_count)),
                      folder/f'seed_{seed}'/'evaluation',not args.skip_greedy)
        all_rows.extend([{'training_seed':seed,**r} for r in rows])
    with (folder/'all_training_seeds.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    aggregated=[]
    for policy in sorted(set(r['policy'] for r in all_rows)):
        group=[r for r in all_rows if r['policy']==policy]
        row={'policy':policy,'n_training_seeds':len(group),'n_test_scenarios_per_seed':args.test_count}
        for key in ['network_gbps','uav_gbps','reward_mean','distance_m','decision_ms']:
            values=np.array([r[key+'_mean'] for r in group])
            row[key+'_mean']=float(values.mean())
            row[key+'_std_between_training_seeds']=float(values.std(ddof=1)) if len(values)>1 else 0.
        aggregated.append(row)
    with (folder/'summary_between_training_seeds.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregated[0]));w.writeheader();w.writerows(aggregated)
    print('Đã lưu:',folder,'| std ở bảng cuối là biến động giữa các training seed, không coi các lần lặp cùng test scenario là độc lập.')


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError) as exc:raise SystemExit(str(exc))

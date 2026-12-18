#!/usr/bin/env python3
"""Một điểm vào chung cho Windows và Linux."""
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description='NTN UAV-HAP: demo, DQN, Double DQN, đánh giá.')
    sub=parser.add_subparsers(dest='command',required=True)
    doctor=sub.add_parser('doctor',help='Kiểm tra môi trường')
    test=sub.add_parser('test',help='Chạy kiểm thử chức năng')
    train=sub.add_parser('train',help='Huấn luyện model mới')
    train.add_argument('--algorithm',choices=['dqn','double','dueling','d3qn','ppo','ppo_flex'],default='dqn')
    train.add_argument('--shared-network',action='store_true',help='Chia sẻ trọng số Q giữa các UAV')
    train.add_argument('--episodes',type=int,default=200)
    train.add_argument('--config',default=str(ROOT/'configs'/'default.json'))
    train.add_argument('--steps',type=int)
    train.add_argument('--seed',type=int)
    train.add_argument('--out',required=True)
    train.add_argument('--backend',choices=['auto','numpy','torch'],default='auto')
    train.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    train.add_argument('--no-cloud',action='store_true',help='Ẩn thông tin mây ở observation; mây vẫn ảnh hưởng FSO')
    train.add_argument('--validate-every',type=int,default=20)
    evaluate=sub.add_parser('evaluate',help='So sánh trên cùng test scenarios')
    evaluate.add_argument('--config',default=str(ROOT/'configs'/'default.json'))
    evaluate.add_argument('--dqn',default=str(ROOT/'models'/'dqn_demo'/'best'))
    evaluate.add_argument('--double',default=str(ROOT/'models'/'double_demo'/'best'))
    evaluate.add_argument('--dueling')
    evaluate.add_argument('--d3qn')
    evaluate.add_argument('--no-cloud-model')
    evaluate.add_argument('--ppo')
    evaluate.add_argument('--seeds',default='20000,20001,20002,20003,20004')
    evaluate.add_argument('--steps',type=int)
    evaluate.add_argument('--out',default=str(ROOT/'outputs'/'evaluation_new'))
    evaluate.add_argument('--skip-greedy',action='store_true')
    d3qn_default=ROOT/'models'/'d3qn_1000'/'best' if (ROOT/'models'/'d3qn_1000'/'best'/'metadata.json').is_file() else ROOT/'models'/'d3qn_demo'/'best'
    ppo_default=ROOT/'models'/'ppo_2d_default'/'best' if (ROOT/'models'/'ppo_2d_default'/'best'/'metadata.json').is_file() else None
    enh_double_default=ROOT/'models'/'double_enhanced'/'best' if (ROOT/'models'/'double_enhanced'/'best'/'metadata.json').is_file() else None
    enh_d3qn_default=ROOT/'models'/'d3qn_3d_enhanced'/'best' if (ROOT/'models'/'d3qn_3d_enhanced'/'best'/'metadata.json').is_file() else None
    enh_ppo_default=ROOT/'models'/'ppo_3d_enhanced'/'best' if (ROOT/'models'/'ppo_3d_enhanced'/'best'/'metadata.json').is_file() else None
    if (ROOT/'models'/'ppo_3d_flex_300'/'best'/'metadata.json').is_file():
        enh_ppo_flex_default=ROOT/'models'/'ppo_3d_flex_300'/'best'
    elif (ROOT/'models'/'ppo_3d_flex'/'best'/'metadata.json').is_file():
        enh_ppo_flex_default=ROOT/'models'/'ppo_3d_flex'/'best'
    else:
        enh_ppo_flex_default=None
    def _v2_path(name):
        p=ROOT/'models_v2'/name/'best'
        return str(p) if (p/'metadata.json').is_file() else None
    demo=sub.add_parser('demo',help='Mở giao diện mô phỏng tại localhost hoặc cloud')
    demo.add_argument('--host',default=None)
    demo.add_argument('--port',type=int,default=int(os.environ.get('PORT','8765')))
    demo.add_argument('--no-browser',action='store_true')
    demo.add_argument('--dqn',default=str(ROOT/'models'/'dqn_demo'/'best'))
    demo.add_argument('--double',default=str(ROOT/'models'/'double_demo'/'best'))
    demo.add_argument('--dueling')
    demo.add_argument('--d3qn',default=str(d3qn_default))
    demo.add_argument('--ppo',default=str(ppo_default) if ppo_default else None)
    demo.add_argument('--enhanced-double',default=str(enh_double_default) if enh_double_default else None)
    demo.add_argument('--enhanced-d3qn',default=str(enh_d3qn_default) if enh_d3qn_default else None)
    demo.add_argument('--enhanced-ppo',default=str(enh_ppo_default) if enh_ppo_default else None)
    demo.add_argument('--enhanced-ppo-flex',default=str(enh_ppo_flex_default) if enh_ppo_flex_default else None)
    demo.add_argument('--v2-d3qn',default=_v2_path('d3qn_3d'))
    demo.add_argument('--v2-qmix',default=_v2_path('qmix_3d'))
    demo.add_argument('--v2-maddpg',default=_v2_path('maddpg_3d'))
    demo.add_argument('--v2-mappo',default=_v2_path('mappo_3d'))
    demo.add_argument('--v2-flex-mappo',default=_v2_path('flex_mappo'))
    args=parser.parse_args()
    if args.command=='doctor':
        import importlib,platform
        print('Python:',sys.version.split()[0], '| OS:',platform.system())
        missing=[]
        for name in ['numpy','scipy','matplotlib','PIL']:
            try:m=importlib.import_module(name);print(name,getattr(m,'__version__','OK'))
            except ImportError:missing.append(name);print(name,'MISSING')
        try:
            import torch
            print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())
        except ImportError:print('PyTorch: tùy chọn, chưa cài. CPU NumPy vẫn chạy đầy đủ.')
        if missing:raise ValueError('Thiếu thư viện. Chạy: python -m pip install -r requirements.txt')
        return
    if args.command=='test':
        import unittest
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
        return
    from ntn.config import Config
    if args.command=='train':
        from ntn.network import choose_backend
        from ntn.experiment import train as fit
        cfg=Config.load(args.config)
        if args.steps is not None:cfg.steps=args.steps
        if args.seed is not None:cfg.seed=args.seed
        if args.validate_every<1:raise ValueError('validate-every phải dương.')
        cfg.validate();backend,device=choose_backend(args.backend,args.device)
        print(f'Backend: {backend} | device: {device} | {cfg.users} users | {cfg.steps} steps/episode',flush=True)
        result=fit(cfg,args.algorithm,args.episodes,args.out,backend,device,not args.no_cloud,args.validate_every,args.shared_network)
        print('Đã lưu:',result,'| best = chọn theo validation; latest = model cuối.')
    elif args.command=='evaluate':
        from ntn.experiment import evaluate as compare
        cfg=Config.load(args.config)
        if args.steps is not None:cfg.steps=args.steps
        cfg.validate();models={}
        for name,path in [('dqn',args.dqn),('double',args.double),('dueling',args.dueling),('d3qn',args.d3qn),('no_cloud',args.no_cloud_model),('ppo',args.ppo)]:
            if path:
                if not (Path(path)/'metadata.json').is_file():raise ValueError(f'Không thấy model {path}. Huấn luyện trước hoặc chỉ đúng thư mục best/latest.')
                models[name]=path
        seeds=[int(s) for s in args.seeds.split(',') if s.strip()]
        if not seeds or len(seeds)!=len(set(seeds)):raise ValueError('Seeds cần khác nhau và không được rỗng.')
        compare(cfg,models,seeds,args.out,not args.skip_greedy)
        print('Đã lưu bảng CSV, biểu đồ, GIF và manifest tại:',args.out)
    elif args.command=='demo':
        from ntn.server import serve
        serve(
            ROOT,args.port,args.no_browser or bool(os.environ.get('PORT')),
            {'dqn':args.dqn,'double':args.double,'dueling':args.dueling,'d3qn':args.d3qn,'ppo':args.ppo},
            {'double':args.enhanced_double,'d3qn':args.enhanced_d3qn,'ppo':args.enhanced_ppo,'ppo_flex':args.enhanced_ppo_flex},
            {'d3qn_3d':args.v2_d3qn,'qmix_3d':args.v2_qmix,'maddpg_3d':args.v2_maddpg,'mappo_3d':args.v2_mappo,'flex_mappo':args.v2_flex_mappo},
            host=args.host,
        )


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,ImportError) as exc:
        print(f'LỖI: {exc}',file=sys.stderr);raise SystemExit(2)

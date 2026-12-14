"""Huấn luyện công bằng song song 5 mô hình DRL/MARL trên cùng cấu hình configs/v2.json."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models_v2'

TARGETS = [
    ('d3qn_3d', 'd3qn', True),
    ('qmix_3d', 'qmix', False),
    ('maddpg_3d', 'maddpg', False),
    ('mappo_3d', 'mappo', False),
    ('flex_mappo', 'flex_mappo', False),
]


def _run_worker(algo, out_dir, episodes, shared_network):
    sys.path.insert(0, str(ROOT))
    from ntn.config import Config
    from ntn.experiment import train

    cfg = Config.load(ROOT / 'configs' / 'v2.json')
    t0 = time.perf_counter()
    train(
        cfg,
        algo,
        episodes,
        out_dir,
        backend='numpy',
        device='cpu',
        observe_cloud=True,
        validate_every=20,
        shared_network=shared_network,
        multi_preset=True,
    )
    print(f'[DONE] {algo} -> {out_dir} in {time.perf_counter() - t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Huấn luyện song song bộ 5 mô hình v2.0 trên configs/v2.json.')
    ap.add_argument('--worker-algo', default=None)
    ap.add_argument('--worker-out', default=None)
    ap.add_argument('--worker-shared', action='store_true')
    ap.add_argument('--episodes', type=int, default=400)
    ap.add_argument('--clean', action='store_true')
    args = ap.parse_args()

    if args.worker_algo:
        _run_worker(args.worker_algo, args.worker_out, args.episodes, args.worker_shared)
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[var] = '1'

    t_start = time.perf_counter()
    procs = []
    for name, algo, shared in TARGETS:
        out_dir = MODELS_DIR / name
        if args.clean and out_dir.exists():
            shutil.rmtree(out_dir)
        if (out_dir / 'best' / 'metadata.json').exists():
            print(f'[SKIP] {name} đã có checkpoint tại {out_dir}')
            continue
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            '--worker-algo', algo,
            '--worker-out', str(out_dir),
            '--episodes', str(args.episodes),
        ]
        if shared:
            cmd.append('--worker-shared')
        log_path = MODELS_DIR / f'{name}.log'
        log_f = open(log_path, 'w', encoding='utf-8')
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((name, p, log_f, log_path))
        print(f'[SPAWN] {name} (pid={p.pid}, log={log_path.name})', flush=True)

    failed = []
    for name, p, log_f, log_path in procs:
        rc = p.wait()
        log_f.close()
        if rc != 0:
            failed.append((name, rc, log_path))
            print(f'[FAIL] {name} exit={rc}', flush=True)
        else:
            meta = json.loads((MODELS_DIR / name / 'best' / 'metadata.json').read_text(encoding='utf-8'))
            print(
                f'[OK] {name}: best_ep={meta.get("completed_episodes")} | '
                f'val_rew={meta.get("validation_reward", 0.0):.4f} | '
                f'steps={meta.get("environment_steps")}',
                flush=True,
            )

    print(f'[SUMMARY] Tổng thời gian huấn luyện song song: {time.perf_counter() - t_start:.1f}s', flush=True)
    if failed:
        for name, rc, lp in failed:
            print(f'--- LOG {name} ---')
            print(lp.read_text(encoding='utf-8')[-1500:])
        sys.exit(1)


if __name__ == '__main__':
    main()

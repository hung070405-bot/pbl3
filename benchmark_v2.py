"""Đánh giá công bằng v2.0 song song trên 8 CPU cores, 10 seeds tách biệt, 4 bối cảnh, kiểm định thống kê & vẽ biểu đồ."""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ntn.agent import load_any_agent
from ntn.config import Config
from ntn.environment import make_scenario
from ntn.experiment import rollout

OUT_DIR = ROOT / 'outputs' / 'eval_v2'
MODELS_DIR = ROOT / 'models_v2'
SEEDS = list(range(30000, 30010))
PRESETS = ['standard', 'disaster', 'islands', 'urban']
T_CRIT_9 = float(stats.t.ppf(0.975, df=len(SEEDS) - 1))

POLICIES = [
    ('fixed', None, 'Fixed'),
    ('greedy_3d', None, 'Greedy 3D'),
    ('offline_kmeans', None, 'Offline K-Means+3D'),
    ('d3qn_3d', MODELS_DIR / 'd3qn_3d' / 'best', 'D3QN 3D'),
    ('qmix_3d', MODELS_DIR / 'qmix_3d' / 'best', 'QMIX 3D'),
    ('maddpg_3d', MODELS_DIR / 'maddpg_3d' / 'best', 'MADDPG 3D'),
    ('mappo_3d', MODELS_DIR / 'mappo_3d' / 'best', 'MAPPO 3D'),
    ('flex_mappo', MODELS_DIR / 'flex_mappo' / 'best', 'Flex-MAPPO'),
]

POL_NAMES = {k: name for k, _, name in POLICIES}

KEY_METRICS = [
    'network_gbps', 'uav_gbps', 'backhaul_gbps', 'uav_users',
    'user_qos_pct', 'user_outage_pct', 'user_outage_streak_mean', 'user_outage_streak_p95',
    'user_outage_streak_max', 'user_outage_bout_mean', 'prolonged_user_outage_pct',
    'sos_qos_pct', 'sos_cov_pct', 'sos_outage_streak_mean', 'sos_outage_streak_p95',
    'total_energy_kj', 'min_battery_kj', 'ee_mbpj', 'reward_mean', 'inference_ms', 'relay_gbps',
]

_W_CFG = None
_W_AGENTS = {}


def _worker_init():
    global _W_CFG, _W_AGENTS
    _W_CFG = Config.load(ROOT / 'configs' / 'v2.json')
    _W_AGENTS = {}
    for pol_key, ckpt, _ in POLICIES:
        if ckpt is not None and Path(ckpt).exists():
            agent, _ = load_any_agent(ckpt)
            _W_AGENTS[pol_key] = agent


def _run_preset_task(task):
    preset, seed, pol_key = task
    cfg_p = Config(**_W_CFG.to_dict())
    cfg_p.enable_relay = (preset != 'standard')
    cfg_p.validate()
    sc = make_scenario(cfg_p, seed, preset=preset)
    summ, _, _ = rollout(cfg_p, sc, policy=pol_key, agent=_W_AGENTS.get(pol_key))
    summ['preset'] = preset
    summ['policy_name'] = POL_NAMES[pol_key]
    return summ


def _run_fault_task(task):
    seed, pol_key = task
    cfg_f = Config(**_W_CFG.to_dict())
    cfg_f.enable_relay = False
    cfg_f.validate()
    sc = make_scenario(cfg_f, seed, preset='standard')
    ag = _W_AGENTS.get(pol_key)
    _, r_nf, _ = rollout(cfg_f, sc, policy=pol_key, agent=ag, fault_step=None)
    _, r_ft, f_ft = rollout(cfg_f, sc, policy=pol_key, agent=ag, fault_step=40, fault_uav=0)
    w_nf = r_nf[39:]
    w_ft = r_ft[39:]
    qos_mat = np.array([f['user_qos_ok'] for f in f_ft[39:]], dtype=bool)
    cur = np.zeros(qos_mat.shape[1], dtype=np.int32)
    best = np.zeros(qos_mat.shape[1], dtype=np.int32)
    for row_q in qos_mat:
        cur = np.where(~row_q, cur + 1, 0)
        best = np.maximum(best, cur)
    return {
        'policy': pol_key,
        'seed': seed,
        'nf_net': float(np.mean([x['network_gbps'] for x in w_nf])),
        'ft_net': float(np.mean([x['network_gbps'] for x in w_ft])),
        'nf_uav': float(np.mean([x['uav_gbps'] for x in w_nf])),
        'ft_uav': float(np.mean([x['uav_gbps'] for x in w_ft])),
        'nf_qos': float(np.mean([x['user_qos_pct'] for x in w_nf])),
        'ft_qos': float(np.mean([x['user_qos_pct'] for x in w_ft])),
        'ft_p95': float(np.percentile(best, 95)),
        'ft_rew': float(np.mean([x['reward_mean'] for x in w_ft])),
        'ft_ee': float(np.mean([x['ee_mbpj'] for x in w_ft])),
    }


def _run_relay_task(task):
    pol_key, relay_on, seed = task
    cfg_r = Config(**_W_CFG.to_dict())
    cfg_r.enable_relay = relay_on
    cfg_r.validate()
    summ, _, _ = rollout(cfg_r, make_scenario(cfg_r, seed, preset='disaster'), policy=pol_key, agent=_W_AGENTS[pol_key])
    return {'policy': pol_key, 'enable_relay': relay_on, 'seed': seed, **summ}


def _run_fleet_task(task):
    preset, n_uav, pol_key, seed = task
    cfg_f = Config(**_W_CFG.to_dict())
    cfg_f.uavs = n_uav
    cfg_f.enable_relay = (preset == 'disaster')
    cfg_f.validate()
    summ, _, _ = rollout(cfg_f, make_scenario(cfg_f, seed, preset=preset), policy=pol_key, agent=_W_AGENTS.get(pol_key))
    return {'preset': preset, 'uavs': n_uav, 'policy': pol_key, 'seed': seed, **summ}


def _ci_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(T_CRIT_9 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return mean, std, ci95


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _paired_tests(rows, ref_policies=('mappo_3d', 'flex_mappo'), metrics=('network_gbps', 'user_qos_pct', 'user_outage_streak_p95', 'sos_qos_pct', 'ee_mbpj')):
    stats_rows = []
    for preset in PRESETS:
        sub = [r for r in rows if r['preset'] == preset]
        by_pol = {p: [r for r in sub if r['policy'] == p] for p, _, _ in POLICIES}
        for ref_p in ref_policies:
            ref_list = sorted(by_pol[ref_p], key=lambda x: x['scenario_seed'])
            for cand_p, _, _ in POLICIES:
                if cand_p == ref_p:
                    continue
                cand_list = sorted(by_pol[cand_p], key=lambda x: x['scenario_seed'])
                for m in metrics:
                    a = np.array([r[m] for r in ref_list], dtype=np.float64)
                    b = np.array([r[m] for r in cand_list], dtype=np.float64)
                    diff = a - b
                    if np.allclose(diff, 0.0):
                        t_p, w_p = 1.0, 1.0
                    else:
                        _, t_p = stats.ttest_rel(a, b)
                        try:
                            _, w_p = stats.wilcoxon(a, b, zero_method='wilcox')
                        except ValueError:
                            w_p = 1.0
                    stats_rows.append({
                        'preset': preset,
                        'ref_policy': ref_p,
                        'cand_policy': cand_p,
                        'metric': m,
                        'ref_mean': round(float(a.mean()), 4),
                        'cand_mean': round(float(b.mean()), 4),
                        'diff_mean': round(float(diff.mean()), 4),
                        'ttest_p': float(t_p) if np.isfinite(t_p) else 1.0,
                        'wilcoxon_p': float(w_p) if np.isfinite(w_p) else 1.0,
                        'sig_005_t': bool(np.isfinite(t_p) and t_p < 0.05),
                        'sig_005_w': bool(np.isfinite(w_p) and w_p < 0.05),
                    })
    return stats_rows


def _plot_all(agg_rows, relay_rows, fleet_rows):
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    styles = [
        ('d3qn_3d', 'D3QN 3D', '#64748b', '--'),
        ('qmix_3d', 'QMIX 3D', '#d97706', '-.'),
        ('maddpg_3d', 'MADDPG 3D', '#e11d48', ':'),
        ('mappo_3d', 'MAPPO 3D', '#0d9488', '-'),
        ('flex_mappo', 'Flex-MAPPO', '#2563eb', '-'),
    ]
    for folder_name, label, color, ls in styles:
        csv_p = MODELS_DIR / folder_name / 'training.csv'
        if not csv_p.exists():
            continue
        with csv_p.open('r', encoding='utf-8') as f:
            recs = list(csv.DictReader(f))
        ep = np.array([int(r['episode']) for r in recs]) * 120 / 1000.0
        net = np.array([float(r['network_gbps']) for r in recs])
        win = 15
        smooth = np.convolve(net, np.ones(win) / win, mode='valid')
        axes[0].plot(ep[win - 1:], smooth, label=label, color=color, linestyle=ls, linewidth=1.8)
        v_ep = [int(r['episode']) * 120 / 1000.0 for r in recs if r['validation_reward'] != '']
        v_rw = [float(r['validation_reward']) for r in recs if r['validation_reward'] != '']
        if v_ep:
            axes[1].plot(v_ep, v_rw, marker='o', markersize=3.2, label=label, color=color, linestyle=ls, linewidth=1.6)
    axes[0].set_title('Thông lượng toàn mạng khi train (v2.0 3D, 60k bước)')
    axes[0].set_xlabel('Bước tương tác (×1.000)')
    axes[0].set_ylabel('Network Throughput (Gbps)')
    axes[0].legend(fontsize=8)
    axes[1].set_title('Validation Reward định kỳ (5 seeds tách biệt)')
    axes[1].set_xlabel('Bước tương tác (×1.000)')
    axes[1].set_ylabel('Mean Step Reward')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'training_curves_v2.png')
    plt.close(fig)

    std_rows = [r for r in agg_rows if r['preset'] == 'standard']
    labels = [r['policy_name'] for r in std_rows]
    colors = ['#94a3b8', '#64748b', '#475569', '#0ea5e9', '#d97706', '#e11d48', '#0d9488', '#2563eb']
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    x = np.arange(len(labels))
    for ax, metric, title, ylabel in [
        (axes[0], 'network_gbps', 'Thông lượng toàn mạng (Standard)', 'Gbps (Mean ± 95% CI)'),
        (axes[1], 'user_qos_pct', 'Tỷ lệ User đạt QoS ≥ 5 Mbps', 'User QoS (%)'),
        (axes[2], 'user_outage_streak_p95', 'Chuỗi gián đoạn User P95', 'Số bước liên tiếp (thấp hơn = tốt hơn)'),
    ]:
        vals = [r[f'{metric}_mean'] for r in std_rows]
        errs = [r[f'{metric}_ci95'] for r in std_rows]
        bars = ax.bar(x, vals, yerr=errs, capsize=3, color=colors, edgecolor='#1e293b', linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha='right', fontsize=7.5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{v:.2f}' if 'gbps' in metric else f'{v:.1f}',
                    ha='center', va='bottom', fontsize=6.8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'main_comparison_v2.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)
    sel = ['greedy_3d', 'd3qn_3d', 'qmix_3d', 'maddpg_3d', 'mappo_3d', 'flex_mappo', 'offline_kmeans']
    sel_names = ['Greedy 3D', 'D3QN 3D', 'QMIX 3D', 'MADDPG 3D', 'MAPPO 3D', 'Flex-MAPPO', 'Offline KM']
    sel_colors = ['#64748b', '#0ea5e9', '#d97706', '#e11d48', '#0d9488', '#2563eb', '#334155']
    xp = np.arange(len(PRESETS))
    w = 0.11
    for idx_m, (metric, title, ylabel) in enumerate([
        ('user_qos_pct', 'User đạt QoS ≥ 5 Mbps (%)', 'User QoS (%)'),
        ('sos_qos_pct', 'User SOS đạt QoS (%)', 'SOS QoS (%)'),
        ('user_outage_streak_p95', 'Chuỗi gián đoạn P95 (bước)', 'P95 Streak (bước)'),
    ]):
        ax = axes[idx_m]
        for j, (pk, pn, pc) in enumerate(zip(sel, sel_names, sel_colors)):
            ys = [next(r[f'{metric}_mean'] for r in agg_rows if r['preset'] == pr and r['policy'] == pk) for pr in PRESETS]
            ax.bar(xp + (j - 3) * w, ys, width=w, label=pn, color=pc)
        ax.set_xticks(xp)
        ax.set_xticklabels(['Standard', 'Disaster', 'Islands', 'Urban'])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if idx_m == 0:
            ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'preset_qos_outage_v2.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    r_pols = ['d3qn_3d', 'qmix_3d', 'maddpg_3d', 'mappo_3d', 'flex_mappo']
    r_names = ['D3QN 3D', 'QMIX 3D', 'MADDPG 3D', 'MAPPO 3D', 'Flex-MAPPO']
    xr = np.arange(len(r_pols))
    off_vals = [next(r['sos_qos_pct_mean'] for r in relay_rows if r['policy'] == k and not r['enable_relay']) for k in r_pols]
    on_vals = [next(r['sos_qos_pct_mean'] for r in relay_rows if r['policy'] == k and r['enable_relay']) for k in r_pols]
    axes[0].bar(xr - 0.18, off_vals, width=0.35, label='Relay OFF', color='#94a3b8')
    axes[0].bar(xr + 0.18, on_vals, width=0.35, label='Relay ON (+Pointing Error)', color='#0d9488')
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(r_names, fontsize=8)
    axes[0].set_title('Tác động UAV–UAV Relay (Disaster SOS QoS %)')
    axes[0].set_ylabel('SOS QoS (%)')
    axes[0].legend(fontsize=8)

    us = [2, 3, 4, 5]
    for pk, pn, pc, ls in [
        ('fixed', 'Fixed', '#94a3b8', ':'),
        ('greedy_3d', 'Greedy 3D', '#64748b', '--'),
        ('flex_mappo', 'Flex-MAPPO', '#2563eb', '-'),
        ('offline_kmeans', 'Offline K-Means+3D', '#1e293b', '-.'),
    ]:
        ys = [next(r['user_qos_pct_mean'] for r in fleet_rows if r['preset'] == 'disaster' and r['uavs'] == u and r['policy'] == pk) for u in us]
        axes[1].plot(us, ys, marker='o', label=pn, color=pc, linestyle=ls, linewidth=1.8)
    axes[1].set_xticks(us)
    axes[1].set_title('Mở rộng đội bay 2–5 UAV (Disaster User QoS %)')
    axes[1].set_xlabel('Số lượng UAV')
    axes[1].set_ylabel('User QoS ≥ 5 Mbps (%)')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fleet_relay_v2.png')
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pol_key, ckpt, _ in POLICIES:
        if ckpt is not None:
            _, meta = load_any_agent(ckpt)
            print(f'[LOAD] {pol_key}: algo={meta["algorithm"]}, best_ep={meta.get("completed_episodes")}, steps={meta["environment_steps"]}, best_val={meta.get("validation_reward", 0):.4f}', flush=True)

    n_workers = min(8, os.cpu_count() or 4)
    print(f'[POOL] Khởi chạy {n_workers} worker song song...', flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
        # 1. Presets (4 * 10 * 8 = 320 rollouts)
        p_tasks = [(pr, s, pk) for pr in PRESETS for s in SEEDS for pk, _, _ in POLICIES]
        per_seed = list(ex.map(_run_preset_task, p_tasks, chunksize=4))
        print(f'[EVAL] Done 4 presets ({len(per_seed)} runs) @ {time.perf_counter()-t0:.1f}s', flush=True)

        # 2. Fault tolerance (8 * 10 * 2 = 160 rollouts)
        f_tasks = [(s, pk) for pk, _, _ in POLICIES for s in SEEDS]
        fault_raw = list(ex.map(_run_fault_task, f_tasks, chunksize=4))
        print(f'[EVAL] Done fault tolerance @ {time.perf_counter()-t0:.1f}s', flush=True)

        # 3. Relay ablation (5 * 2 * 10 = 100 rollouts)
        r_pols = ['d3qn_3d', 'qmix_3d', 'maddpg_3d', 'mappo_3d', 'flex_mappo']
        r_tasks = [(pk, r_on, s) for pk in r_pols for r_on in (False, True) for s in SEEDS]
        relay_raw = list(ex.map(_run_relay_task, r_tasks, chunksize=4))
        print(f'[EVAL] Done relay ablation @ {time.perf_counter()-t0:.1f}s', flush=True)

        # 4. Fleet scaling (2 * 4 * 4 * 10 = 320 rollouts)
        fl_pols = ['fixed', 'greedy_3d', 'offline_kmeans', 'flex_mappo']
        fl_tasks = [(pr, nu, pk, s) for pr in ('standard', 'disaster') for nu in (2, 3, 4, 5) for pk in fl_pols for s in SEEDS]
        fleet_raw = list(ex.map(_run_fleet_task, fl_tasks, chunksize=4))
        print(f'[EVAL] Done fleet scaling @ {time.perf_counter()-t0:.1f}s', flush=True)

    # Aggregate presets
    agg_rows = []
    for preset in PRESETS:
        for pol_key, _, pol_name in POLICIES:
            grp = [r for r in per_seed if r['preset'] == preset and r['policy'] == pol_key]
            row = {'preset': preset, 'policy': pol_key, 'policy_name': pol_name, 'n_seeds': len(grp)}
            for k in KEY_METRICS:
                m, s, c95 = _ci_stats([r[k] for r in grp])
                row[f'{k}_mean'] = round(m, 4)
                row[f'{k}_std'] = round(s, 4)
                row[f'{k}_ci95'] = round(c95, 4)
            agg_rows.append(row)

    _write_csv(OUT_DIR / 'per_seed_v2.csv', per_seed)
    _write_csv(OUT_DIR / 'preset_benchmark_v2.csv', agg_rows)
    _write_csv(OUT_DIR / 'stats_tests_v2.csv', _paired_tests(per_seed))

    # Aggregate fault tolerance
    fault_rows = []
    for pol_key, _, pol_name in POLICIES:
        grp = [r for r in fault_raw if r['policy'] == pol_key]
        m_nf_net, _, _ = _ci_stats([x['nf_net'] for x in grp])
        m_ft_net, s_ft_net, c_ft_net = _ci_stats([x['ft_net'] for x in grp])
        m_nf_uav, _, _ = _ci_stats([x['nf_uav'] for x in grp])
        m_ft_uav, _, _ = _ci_stats([x['ft_uav'] for x in grp])
        m_nf_qos, _, _ = _ci_stats([x['nf_qos'] for x in grp])
        m_ft_qos, s_ft_qos, _ = _ci_stats([x['ft_qos'] for x in grp])
        m_p95, _, _ = _ci_stats([x['ft_p95'] for x in grp])
        m_rew, _, _ = _ci_stats([x['ft_rew'] for x in grp])
        m_ee, _, _ = _ci_stats([x['ft_ee'] for x in grp])
        fault_rows.append({
            'policy': pol_key, 'policy_name': pol_name,
            'no_fault_post_network_gbps_mean': round(m_nf_net, 4),
            'post_fault_network_gbps_mean': round(m_ft_net, 4),
            'post_fault_network_gbps_std': round(s_ft_net, 4),
            'post_fault_network_gbps_ci95': round(c_ft_net, 4),
            'true_net_drop_pct': round(100.0 * (m_ft_net - m_nf_net) / max(m_nf_net, 1e-9), 2),
            'no_fault_post_uav_gbps_mean': round(m_nf_uav, 4),
            'post_fault_uav_gbps_mean': round(m_ft_uav, 4),
            'true_uav_drop_pct': round(100.0 * (m_ft_uav - m_nf_uav) / max(m_nf_uav, 1e-9), 2),
            'no_fault_post_user_qos_pct': round(m_nf_qos, 2),
            'post_fault_user_qos_pct': round(m_ft_qos, 2),
            'post_fault_user_qos_std': round(s_ft_qos, 2),
            'post_fault_outage_p95': round(m_p95, 2),
            'post_fault_reward_mean': round(m_rew, 4),
            'post_fault_ee_mbpj': round(m_ee, 4),
        })
    _write_csv(OUT_DIR / 'fault_tolerance_v2.csv', fault_rows)

    # Aggregate relay
    relay_rows = []
    for pk in r_pols:
        for r_on in (False, True):
            grp = [x for x in relay_raw if x['policy'] == pk and x['enable_relay'] == r_on]
            net_m, net_s, _ = _ci_stats([x['network_gbps'] for x in grp])
            relay_rows.append({
                'policy': pk, 'policy_name': POL_NAMES[pk], 'enable_relay': r_on,
                'network_gbps_mean': round(net_m, 4), 'network_gbps_std': round(net_s, 4),
                'uav_gbps_mean': round(_ci_stats([x['uav_gbps'] for x in grp])[0], 4),
                'relay_gbps_mean': round(_ci_stats([x['relay_gbps'] for x in grp])[0], 4),
                'user_qos_pct_mean': round(_ci_stats([x['user_qos_pct'] for x in grp])[0], 2),
                'sos_qos_pct_mean': round(_ci_stats([x['sos_qos_pct'] for x in grp])[0], 2),
                'user_outage_p95_mean': round(_ci_stats([x['user_outage_streak_p95'] for x in grp])[0], 2),
                'reward_mean': round(_ci_stats([x['reward_mean'] for x in grp])[0], 4),
            })
    _write_csv(OUT_DIR / 'relay_ablation_v2.csv', relay_rows)

    # Aggregate fleet scaling
    fleet_rows = []
    for pr in ('standard', 'disaster'):
        for nu in (2, 3, 4, 5):
            for pk in fl_pols:
                grp = [x for x in fleet_raw if x['preset'] == pr and x['uavs'] == nu and x['policy'] == pk]
                net_m, net_s, _ = _ci_stats([x['network_gbps'] for x in grp])
                qos_m, qos_s, _ = _ci_stats([x['user_qos_pct'] for x in grp])
                fleet_rows.append({
                    'preset': pr, 'uavs': nu, 'policy': pk, 'policy_name': POL_NAMES[pk],
                    'network_gbps_mean': round(net_m, 4), 'network_gbps_std': round(net_s, 4),
                    'user_qos_pct_mean': round(qos_m, 2), 'user_qos_pct_std': round(qos_s, 2),
                    'user_outage_p95_mean': round(_ci_stats([x['user_outage_streak_p95'] for x in grp])[0], 2),
                    'sos_qos_pct_mean': round(_ci_stats([x['sos_qos_pct'] for x in grp])[0], 2),
                    'ee_mbpj_mean': round(_ci_stats([x['ee_mbpj'] for x in grp])[0], 4),
                })
    _write_csv(OUT_DIR / 'fleet_scaling_v2.csv', fleet_rows)

    _plot_all(agg_rows, relay_rows, fleet_rows)
    print(f'[COMPLETE] Xuất toàn bộ benchmark v2.0 tại {OUT_DIR} trong {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()

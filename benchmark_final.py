"""Đánh giá tổng hợp 4 bối cảnh & chỉ số hạn chế gián đoạn dịch vụ kéo dài (10 seeds)."""
import os
for var in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[var] = '1'

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ntn.agent import load_any_agent
from ntn.config import Config
from ntn.experiment import compute_outage_metrics, rollout
from ntn.environment import make_scenario
from ntn.server import InteractiveSession

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'outputs' / 'eval_step1_enhanced'
SEEDS = list(range(30000, 30010))


def run_preset_session(cfg, seed, policy, loaded_models, preset, enable_relay):
    """Chạy 1 episode qua InteractiveSession để kích hoạt đầy đủ sự kiện theo lịch (bão mây, mất UAV)."""
    sess = InteractiveSession(
        cfg, seed, cfg.steps, policy, loaded_models,
        preset=preset, enable_relay=enable_relay, auto_schedule=True, uavs=cfg.uavs,
    )
    while sess.env.t < cfg.steps:
        sess.step(30)
    rows = sess.rows[1:]
    frames = sess.frames[1:]
    outage = compute_outage_metrics(
        frames,
        th_gbps=cfg.rate_threshold_bps / 1e9,
        priority_mask=sess.scenario.priority_mask,
    )
    return {
        'uav_users': float(np.mean([r['uav_users'] for r in rows])),
        'network_gbps': float(np.mean([r['network_gbps'] for r in rows])),
        'uav_gbps': float(np.mean([r['uav_gbps'] for r in rows])),
        'sos_cov_pct': float(np.mean([f.get('sos_cov_pct', 0.0) for f in frames])),
        'ee_mbpj': float(np.mean([r['ee_mbpj'] for r in rows])),
        'decision_ms': float(np.mean([r['decision_ms'] for r in rows])),
        'reward_mean': float(np.mean([r['reward_mean'] for r in rows])),
        'overlap_pairs': float(np.mean([r['overlap_pairs'] for r in rows])),
        'backhaul_gbps': float(np.mean([r['backhaul_gbps'] for r in rows])),
        'relay_gbps': float(np.mean([fr.get('relay_gbps', 0.0) for fr in frames])),
        **outage,
    }


def evaluate_model_comparison(cfg, agent_a, agent_b, label_a='ppo_flex_v1', label_b='ppo_flex_v2'):
    """So sánh hai model PPO Linh hoạt trên 2-5 UAV và 4 bối cảnh (10 seeds)."""
    print(f'=== SO SÁNH {label_a} vs {label_b} (2-5 UAV & 4 bối cảnh, {len(SEEDS)} seeds) ===', flush=True)
    loaded_map = {label_a: (agent_a, {'name': label_a}), label_b: (agent_b, {'name': label_b})}
    wins = {label_a: 0, label_b: 0}
    for n_u in (2, 3, 4, 5):
        c_u = Config(**cfg.to_dict())
        c_u.uavs = n_u
        c_u.validate()
        for pol in (label_a, label_b):
            vals = [rollout(c_u, make_scenario(c_u, s), pol, loaded_map[pol][0])[0] for s in SEEDS]
            usr = float(np.mean([v['uav_users'] for v in vals]))
            net = float(np.mean([v['network_gbps'] for v in vals]))
            out = float(np.mean([v['prolonged_user_outage_pct'] for v in vals]))
            rew = float(np.mean([v['reward_mean'] for v in vals]))
            print(f'  [{n_u} UAV][{pol}] users={usr:.1f} | net={net:.3f} Gbps | user_outage>=10={out:.1f}% | rew={rew:.4f}', flush=True)
    scores = {label_a: [], label_b: []}
    for preset, relay in [('standard', False), ('disaster', True), ('islands', True), ('urban', True)]:
        for pol in (label_a, label_b):
            vals = [run_preset_session(cfg, s, pol, loaded_map, preset, relay) for s in SEEDS]
            usr = float(np.mean([v['uav_users'] for v in vals]))
            net = float(np.mean([v['network_gbps'] for v in vals]))
            out = float(np.mean([v['prolonged_user_outage_pct'] for v in vals]))
            u_out = float(np.mean([v['uav_outage_pct'] for v in vals]))
            sos = float(np.mean([v['sos_cov_pct'] for v in vals]))
            rew = float(np.mean([v['reward_mean'] for v in vals]))
            scores[pol].append((usr, net, -out, rew))
            print(f'  [preset={preset:8s}][{pol}] users={usr:.1f} | net={net:.3f} | u_out={u_out:.1f}% | usr_out>=10={out:.1f}% | sos={sos:.1f}% | rew={rew:.4f}', flush=True)
    mean_a = np.mean(scores[label_a], axis=0)
    mean_b = np.mean(scores[label_b], axis=0)
    print(f'  Tổng hợp 4 bối cảnh {label_a}: users={mean_a[0]:.2f}, net={mean_a[1]:.3f}, -out={mean_a[2]:.2f}, rew={mean_a[3]:.4f}', flush=True)
    print(f'  Tổng hợp 4 bối cảnh {label_b}: users={mean_b[0]:.2f}, net={mean_b[1]:.3f}, -out={mean_b[2]:.2f}, rew={mean_b[3]:.4f}', flush=True)
    return mean_a, mean_b


def plot_preset_outage(preset_rows, out_path):
    presets = ['standard', 'disaster', 'islands', 'urban']
    preset_labels = ['Chuẩn', 'Thiên tai SOS', 'Biển đảo', 'Đô thị 3D']
    pols = ['fixed', 'd3qn', 'ppo', 'ppo_flex']
    pol_names = {
        'fixed': 'Fixed',
        'double': 'Double DQN (2D)',
        'd3qn': 'D3QN (3D)',
        'ppo': 'Centralized PPO',
        'ppo_flex': 'PPO Linh hoạt',
    }
    colors = {
        'fixed': '#94a3b8',
        'double': '#fb923c',
        'd3qn': '#f59e0b',
        'ppo': '#0f766e',
        'ppo_flex': '#2563eb',
    }

    lookup = {(r['preset'], r['policy']): r for r in preset_rows}
    x = np.arange(len(presets))
    width = 0.19

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=180)

    for idx, pol in enumerate(pols):
        offset = (idx - 1.5) * width
        users_vals = [float(lookup[(p, pol)]['uav_users_mean']) for p in presets]
        out_vals = [float(lookup[(p, pol)]['uav_outage_pct_mean']) for p in presets]

        b1 = ax1.bar(x + offset, users_vals, width, label=pol_names[pol], color=colors[pol], edgecolor='none')
        b2 = ax2.bar(x + offset, out_vals, width, label=pol_names[pol], color=colors[pol], edgecolor='none')
        for bar, val in zip(b1, users_vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f'{val:.0f}', ha='center', va='bottom', fontsize=7)
        for bar, val in zip(b2, out_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.3, f'{val:.0f}%', ha='center', va='bottom', fontsize=7)

    ax1.set_title('A. Số user UAV phục vụ TB (càng cao càng tốt)', fontweight='bold', color='#1b365d', fontsize=9.5, pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(preset_labels)
    ax1.set_ylabel('Số user UAV phục vụ (trên 200)')
    ax1.set_ylim(0, max(float(lookup[(p, pol)]['uav_users_mean']) for p in presets for pol in pols) * 1.20)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    ax2.set_title('B. Tỷ lệ gián đoạn dưới ngưỡng R ≤ 0.6 Gbps (%)', fontweight='bold', color='#1b365d', fontsize=9.5, pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(preset_labels)
    ax2.set_ylabel('Tỷ lệ bước UAV gián đoạn (%)')
    ax2.set_ylim(0, min(115, max(float(lookup[(p, pol)]['uav_outage_pct_mean']) for p in presets for pol in pols) * 1.22))
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(frameon=True, facecolor='white', edgecolor='#e2e8e6', fontsize=8, loc='upper right', ncol=2)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fleet_relay(relay_rows, fleet_rows, out_path):
    """Vẽ 2 biểu đồ tổng hợp Relay (Thiên tai SOS) và Mở rộng đội bay 2-5 UAV."""
    plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': '#cbd5e1', 'axes.linewidth': 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), dpi=180)

    # Panel A: Relay ablation
    relay_map = {r['variant']: r for r in relay_rows}
    plot_variants = [relay_map['ppo_no_relay'], relay_map['ppo_relay'], relay_map['d3qn_relay']]
    r_labels = ['PPO\n(No Relay)', 'PPO\n(+ Relay)', 'D3QN 3D\n(+ Relay)']
    r_net = [float(r['network_gbps_mean']) for r in plot_variants]
    r_sos = [float(r['sos_cov_pct_mean']) for r in plot_variants]
    x1 = np.arange(len(r_labels))
    w1 = 0.34
    ax1_r = ax1.twinx()
    b_net = ax1.bar(x1 - w1 / 2, r_net, w1, label='Toàn mạng (Gbps)', color='#0B7285')
    b_sos = ax1_r.bar(x1 + w1 / 2, r_sos, w1, label='Độ phủ SOS (%)', color='#B45309')
    for b, v in zip(b_net, r_net):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f'{v:.2f}G', ha='center', va='bottom', fontsize=7, fontweight='bold', color='#0B7285')
    for b, v in zip(b_sos, r_sos):
        ax1_r.text(b.get_x() + b.get_width() / 2, v + 2.0, f'{v:.1f}%', ha='center', va='bottom', fontsize=7, fontweight='bold', color='#B45309')
    ax1.set_title('A. UAV-UAV Relay (Thiên tai SOS · 10 seed)', fontweight='bold', color='#1b365d', fontsize=9, pad=8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(r_labels)
    ax1.set_ylabel('Thông lượng (Gbps)')
    ax1.set_ylim(0, max(r_net) * 1.28)
    ax1_r.set_ylabel('Độ phủ SOS (%)')
    ax1_r.set_ylim(0, 118)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.spines['top'].set_visible(False)
    ax1_r.spines['top'].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=True, facecolor='white', edgecolor='#e2e8e6', fontsize=7.5, loc='upper right')

    # Panel B: Fleet scaling 2-5 UAV
    f_labels = [f'{r["uavs"]} UAV' for r in fleet_rows]
    f_net = [float(r['network_gbps_mean']) for r in fleet_rows]
    f_usr = [float(r['uav_users_mean']) for r in fleet_rows]
    x2 = np.arange(len(f_labels))
    w2 = 0.34
    ax2_r = ax2.twinx()
    b_fnet = ax2.bar(x2 - w2 / 2, f_net, w2, label='Toàn mạng (Gbps)', color='#1B365D')
    b_fusr = ax2_r.bar(x2 + w2 / 2, f_usr, w2, label='User UAV phủ', color='#1E6F5C')
    for b, v in zip(b_fnet, f_net):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f'{v:.2f}G', ha='center', va='bottom', fontsize=7, fontweight='bold', color='#1B365D')
    for b, v in zip(b_fusr, f_usr):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 2.5, f'{v:.1f}', ha='center', va='bottom', fontsize=7, fontweight='bold', color='#1E6F5C')
    ax2.set_title('B. Đội bay PPO Linh hoạt (2–5 UAV · 10 seed)', fontweight='bold', color='#1b365d', fontsize=9, pad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(f_labels)
    ax2.set_ylabel('Thông lượng (Gbps)')
    ax2.set_ylim(0, max(f_net) * 1.24)
    ax2_r.set_ylabel('Số User UAV phục vụ')
    ax2_r.set_ylim(0, max(f_usr) * 1.24)
    ax2.grid(axis='y', linestyle='--', alpha=0.35)
    ax2.spines['top'].set_visible(False)
    ax2_r.spines['top'].set_visible(False)
    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_r.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, frameon=True, facecolor='white', edgecolor='#e2e8e6', fontsize=7.5, loc='upper left')

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(ROOT / 'configs' / 'enhanced.json')
    double_agent, double_meta = load_any_agent(ROOT / 'models' / 'double_enhanced' / 'best')
    d3qn_agent, d3qn_meta = load_any_agent(ROOT / 'models' / 'd3qn_3d_enhanced' / 'best')
    ppo_agent, ppo_meta = load_any_agent(ROOT / 'models' / 'ppo_3d_enhanced' / 'best')
    flex_path = (
        ROOT / 'models' / 'ppo_3d_flex_300' / 'best'
        if (ROOT / 'models' / 'ppo_3d_flex_300' / 'best' / 'metadata.json').is_file()
        else ROOT / 'models' / 'ppo_3d_flex' / 'best'
    )
    print('Loading ppo_flex checkpoint:', flex_path, flush=True)
    flex_agent, flex_meta = load_any_agent(flex_path)
    loaded_models = {
        'double': (double_agent, double_meta),
        'd3qn': (d3qn_agent, d3qn_meta),
        'ppo': (ppo_agent, ppo_meta),
        'ppo_flex': (flex_agent, flex_meta),
    }

    # 1. Benchmark 4 bối cảnh × 6 chính sách (10 seeds)
    presets = [
        ('standard', False),
        ('disaster', True),
        ('islands', True),
        ('urban', True),
    ]
    policies = ['fixed', 'greedy', 'double', 'd3qn', 'ppo', 'ppo_flex']
    preset_rows = []
    for preset, relay in presets:
        for pol in policies:
            samples = [run_preset_session(cfg, s, pol, loaded_models, preset, relay) for s in SEEDS]
            row = {
                'preset': preset,
                'policy': pol,
                'n_scenarios': len(SEEDS),
                'enable_relay': relay,
            }
            for k in [
                'uav_users', 'network_gbps', 'uav_gbps',
                'uav_outage_pct', 'max_uav_outage_streak',
                'prolonged_user_outage_pct', 'max_user_outage_streak',
                'sos_cov_pct', 'sos_prolonged_outage_pct',
                'ee_mbpj', 'decision_ms', 'reward_mean',
            ]:
                vals = np.array([x[k] for x in samples], dtype=np.float64)
                row[k + '_mean'] = round(float(vals.mean()), 4)
                row[k + '_std'] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
            preset_rows.append(row)
            print(
                f'[{preset:8s}][{pol:8s}] users={row["uav_users_mean"]:5.1f} | net={row["network_gbps_mean"]:5.3f}G | '
                f'uav_out={row["uav_outage_pct_mean"]:5.1f}% | usr_out>=10={row["prolonged_user_outage_pct_mean"]:5.1f}% | sos={row["sos_cov_pct_mean"]:5.1f}%',
                flush=True,
            )

    with (OUT_DIR / 'preset_benchmark.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(preset_rows[0]))
        w.writeheader()
        w.writerows(preset_rows)

    # 2. Refresh fleet_scaling.csv (2-5 UAVs với PPO Linh hoạt + outage metrics)
    fleet_rows = []
    for n_u in (2, 3, 4, 5):
        c_u = Config(**cfg.to_dict())
        c_u.uavs = n_u
        c_u.validate()
        samples = [rollout(c_u, make_scenario(c_u, s), 'ppo_flex', flex_agent)[0] for s in SEEDS]
        row = {'uavs': n_u}
        for k in [
            'network_gbps', 'uav_gbps', 'backhaul_gbps', 'uav_users',
            'overlap_pairs', 'ee_mbpj', 'reward_mean',
            'uav_outage_pct', 'prolonged_user_outage_pct',
        ]:
            vals = np.array([x[k] for x in samples], dtype=np.float64)
            row[k + '_mean'] = round(float(vals.mean()), 4)
            row[k + '_std'] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
        fleet_rows.append(row)
        print(f'[fleet {n_u} UAV] net={row["network_gbps_mean"]:.3f}G | users={row["uav_users_mean"]:.1f} | usr_out>=10={row["prolonged_user_outage_pct_mean"]:.1f}%', flush=True)

    with (OUT_DIR / 'fleet_scaling.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(fleet_rows[0]))
        w.writeheader()
        w.writerows(fleet_rows)

    # 3. Refresh relay_ablation.csv (bổ sung outage metrics & ppo_flex_relay)
    relay_rows = []
    for variant, pol, relay in [
        ('ppo_no_relay', 'ppo', False),
        ('ppo_relay', 'ppo', True),
        ('ppo_flex_relay', 'ppo_flex', True),
        ('d3qn_relay', 'd3qn', True),
        ('double_relay', 'double', True),
    ]:
        samples = [run_preset_session(cfg, s, pol, loaded_models, 'disaster', relay) for s in SEEDS]
        row = {
            'variant': variant,
            'preset': 'disaster',
            'n_scenarios': len(SEEDS),
            'enable_relay': relay,
            'network_gbps_mean': round(float(np.mean([x['network_gbps'] for x in samples])), 4),
            'uav_gbps_mean': round(float(np.mean([x['uav_gbps'] for x in samples])), 4),
            'relay_gbps_mean': round(float(np.mean([x['relay_gbps'] for x in samples])), 4),
            'sos_cov_pct_mean': round(float(np.mean([x['sos_cov_pct'] for x in samples])), 2),
            'reward_mean_mean': round(float(np.mean([x['reward_mean'] for x in samples])), 4),
            'uav_outage_pct_mean': round(float(np.mean([x['uav_outage_pct'] for x in samples])), 2),
            'prolonged_user_outage_pct_mean': round(float(np.mean([x['prolonged_user_outage_pct'] for x in samples])), 2),
            'sos_prolonged_outage_pct_mean': round(float(np.mean([x['sos_prolonged_outage_pct'] for x in samples])), 2),
        }
        relay_rows.append(row)

    with (OUT_DIR / 'relay_ablation.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(relay_rows[0]))
        w.writeheader()
        w.writerows(relay_rows)

    # 4. Refresh fault_tolerance.csv (đối chứng Không lỗi B40-120 vs Ngắt UAV 1 tại bước 40 trên 10 seeds)
    fault_rows = []
    fault_step = 40
    fault_uav = 0
    for pol in ['fixed', 'greedy', 'double', 'd3qn', 'ppo', 'ppo_flex']:
        ag = loaded_models[pol][0] if pol in loaded_models else None
        pre_nets, nf_post_nets, post_nets = [], [], []
        nf_post_uavs, post_uavs = [], []
        post_rews, nets, uavs, ovs, ees = [], [], [], [], []
        for s in SEEDS:
            _, nf_rows, _ = rollout(cfg, make_scenario(cfg, s), pol, ag)
            summ, rows, _ = rollout(cfg, make_scenario(cfg, s), pol, ag, fault_step=fault_step, fault_uav=fault_uav)
            pre_nets.append(float(np.mean([r['network_gbps'] for r in rows[:fault_step - 1]])))
            nf_post_nets.append(float(np.mean([r['network_gbps'] for r in nf_rows[fault_step - 1:]])))
            post_nets.append(float(np.mean([r['network_gbps'] for r in rows[fault_step - 1:]])))
            nf_post_uavs.append(float(np.mean([r['uav_gbps'] for r in nf_rows[fault_step - 1:]])))
            post_uavs.append(float(np.mean([r['uav_gbps'] for r in rows[fault_step - 1:]])))
            post_rews.append(float(np.mean([r['reward_mean'] for r in rows[fault_step - 1:]])))
            nets.append(summ['network_gbps'])
            uavs.append(summ['uav_gbps'])
            ovs.append(summ['overlap_pairs'])
            ees.append(summ['ee_mbpj'])
        f_row = {
            'policy': pol,
            'n_scenarios': len(SEEDS),
            'fault_step': fault_step,
            'fault_uav': fault_uav,
            'pre_fault_network_gbps_mean': round(float(np.mean(pre_nets)), 4),
            'no_fault_post_network_gbps_mean': round(float(np.mean(nf_post_nets)), 4),
            'post_fault_network_gbps_mean': round(float(np.mean(post_nets)), 4),
            'no_fault_post_uav_gbps_mean': round(float(np.mean(nf_post_uavs)), 4),
            'post_fault_uav_gbps_mean': round(float(np.mean(post_uavs)), 4),
            'true_uav_drop_pct': round(float(100.0 * (np.mean(post_uavs) / max(1e-9, np.mean(nf_post_uavs)) - 1.0)), 2),
            'post_fault_reward_mean': round(float(np.mean(post_rews)), 4),
            'network_gbps_mean': round(float(np.mean(nets)), 4),
            'uav_gbps_mean': round(float(np.mean(uavs)), 4),
            'overlap_pairs_mean': round(float(np.mean(ovs)), 4),
            'ee_mbpj_mean': round(float(np.mean(ees)), 4),
        }
        fault_rows.append(f_row)
        print(
            f'[fault {pol:8s}] nf_B40={f_row["no_fault_post_network_gbps_mean"]:.3f}G -> '
            f'post={f_row["post_fault_network_gbps_mean"]:.3f}G | uav_drop={f_row["true_uav_drop_pct"]:+.1f}% | rew={f_row["post_fault_reward_mean"]:+.4f}',
            flush=True,
        )

    with (OUT_DIR / 'fault_tolerance.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(fault_rows[0]))
        w.writeheader()
        w.writerows(fault_rows)

    plot_preset_outage(preset_rows, OUT_DIR / 'preset_outage_summary.png')
    plot_fleet_relay(relay_rows, fleet_rows, OUT_DIR / 'fleet_relay_summary.png')
    print('Hoàn tất benchmark_final.py ->', OUT_DIR, flush=True)


if __name__ == '__main__':
    main()

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image

LABELS={'fixed':'Fixed','random':'Random','greedy':'Greedy','dqn':'DQN','double':'Double DQN','d3qn':'D3QN','no_cloud':'DQN no cloud','ppo':'Centralized PPO'}


def comparison_plot(rows,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
    colors=['#94a3b8','#f59e0b','#8b5cf6','#0ea5a4','#2563eb','#ec4899','#10b981','#ef4444'][:len(rows)]
    for ax,(key,title) in zip(axes.flat,[('network_gbps','Total network throughput (Gbps)'),('uav_gbps','UAV throughput (Gbps)'),('uav_users','Users associated with UAVs'),('reward_mean','Mean reward per UAV / step')]):
        ax.bar([LABELS.get(r['policy'],r['policy']) for r in rows],[r[key+'_mean'] for r in rows],
               yerr=[r[key+'_std'] for r in rows],capsize=4,color=colors)
        ax.set_title(title,loc='left',fontweight='bold');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle(f"Held-out scenarios: n={rows[0]['n_scenarios']} | bars: mean; error bars: sample std",fontsize=13)
    fig.savefig(path,dpi=160);plt.close(fig)


def training_plot(csv_path,path):
    with open(csv_path,encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:return
    ep=np.array([int(r['episode']) for r in rows]);ret=np.array([float(r['return_mean']) for r in rows])
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
    axes[0].plot(ep,ret,color='#14b8a6',alpha=.35,label='Raw')
    n=min(10,len(ret));axes[0].plot(ep[n-1:],np.convolve(ret,np.ones(n)/n,'valid'),color='#0f766e',label=f'Mean {n}')
    axes[0].set_title('Episode return');axes[0].legend()
    is_ppo = 'ppo' in str(path).lower() or 'ppo' in str(csv_path).lower()
    axes[1].plot(ep,[float(r['epsilon']) for r in rows],color='#2563eb')
    axes[1].set_title('Action std' if is_ppo else 'Exploration epsilon')
    loss=[(int(r['episode']),float(r['loss'])) for r in rows if r['loss']]
    if loss:axes[2].plot(*zip(*loss),color='#8b5cf6')
    axes[2].set_title('PPO loss' if is_ppo else 'Huber loss')
    for ax in axes:ax.set_xlabel('Episode');ax.grid(alpha=.2)
    fig.savefig(path,dpi=160);plt.close(fig)


def export_gif(cfg,frames,path,max_frames=30):
    images=[];colors=['#0d9488','#2563eb','#e11d48','#d97706','#0e7490']
    for i in np.unique(np.linspace(0,len(frames)-1,min(max_frames,len(frames)),dtype=int)):
        frame=frames[i];fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
        ax.imshow(frame['cloud'],origin='lower',extent=[0,cfg.area_m,0,cfg.area_m],cmap='Blues',vmin=.5,vmax=7.5,alpha=.6)
        users=np.asarray(frame['users']);uavs=np.asarray(frame['uavs']);assigned=np.asarray(frame['assigned'])
        ax.scatter(users[:,0],users[:,1],s=8,c=['#64748b' if a<0 else colors[a%len(colors)] for a in assigned],alpha=.65)
        radii=frame.get('uav_radii')
        for j,(x,y) in enumerate(uavs):
            c_u=colors[j%len(colors)]
            rad_j=float(radii[j]) if radii is not None and j<len(radii) else cfg.radius_m
            ax.add_patch(Circle((x,y),rad_j,fill=False,color=c_u,lw=1.4))
            trail=np.asarray([f['uavs'][j] for f in frames[:i+1] if j<len(f['uavs'])])
            ax.plot(trail[:,0],trail[:,1],c=c_u,lw=1.5)
            ax.scatter(x,y,c=c_u,marker='^',s=100);ax.text(x+20,y+20,f'UAV {j+1}')
        ax.scatter(cfg.area_m/2,cfg.area_m/2,c='#0f172a',marker='*',s=130,label='HAP ground projection')
        ax.set(xlim=(0,cfg.area_m),ylim=(0,cfg.area_m),xlabel='x (m)',ylabel='y (m)',aspect='equal')
        ax.set_title(f"Step {frame['t']} | UAV: {frame['uav_gbps']:.2f} Gbps | users: {frame['uav_users']}")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB'))
        plt.close(fig)
    images[0].save(path,save_all=True,append_images=images[1:],duration=150,loop=0)

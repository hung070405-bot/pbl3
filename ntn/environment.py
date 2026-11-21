from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .physics import FSOModel, rf_rates


@dataclass
class Scenario:
    seed: int
    users: np.ndarray
    clouds: np.ndarray
    initial_uavs: np.ndarray


def make_scenario(cfg, seed):
    rng = np.random.default_rng(seed)
    center = rng.uniform(350, cfg.area_m-350, 2)
    users = np.empty((cfg.steps+1, cfg.users, 2), dtype=np.float64)
    users[0] = np.clip(rng.normal(center, 300, (cfg.users,2)), 0, cfg.area_m-1)
    mobile = rng.choice(cfg.users, int(cfg.mobile_fraction*cfg.users), replace=False)
    speed = np.zeros(len(mobile))
    mean_dir = rng.uniform(0, 2*np.pi, len(mobile))
    direction = mean_dir.copy()
    for t in range(cfg.steps):
        users[t+1] = users[t]
        speed = np.maximum(0, .5*speed+.5*.67+np.sqrt(.75)*rng.normal(0,1,len(mobile)))
        direction = .5*direction+.5*mean_dir+np.sqrt(.75)*rng.normal(0,np.pi/4,len(mobile))
        users[t+1,mobile] += np.column_stack([speed*np.cos(direction),speed*np.sin(direction)])
        users[t+1] = np.clip(users[t+1],0,cfg.area_m-1)
    g = cfg.cloud_grid
    # Một dải mây 5 lần chiều rộng vùng mô phỏng; dịch liên tục, tuần hoàn.
    strip = gaussian_filter(rng.uniform(0,1,(g,5*g)), sigma=.9, mode="wrap")
    strip = cfg.cloud_min+(strip-strip.min())/(strip.max()-strip.min()+1e-12)*(cfg.cloud_max-cfg.cloud_min)
    yy,xx = np.meshgrid(np.arange(g),np.arange(g),indexing="ij")
    clouds = np.stack([map_coordinates(strip,[yy,xx+t*cfg.cloud_speed_m/(cfg.area_m/g)],order=1,mode="grid-wrap")
                       for t in range(cfg.steps+1)])
    initial = rng.uniform(150,cfg.area_m-150,(cfg.uavs,2))
    return Scenario(seed,users,clouds,initial)


class Environment:
    ACTIONS = np.array([[1,0],[-1,0],[0,1],[0,-1],[0,0]])
    def __init__(self,cfg,observe_cloud=True):
        self.cfg = cfg.validate()
        self.observe_cloud = observe_cloud
        self.fso = FSOModel(cfg)
        self.obs_dim = 2*cfg.uavs+cfg.user_grid**2+cfg.cloud_grid**2
        self.hap = np.array([[cfg.area_m/2,cfg.area_m/2,cfg.hap_altitude_m]])

    def reset(self,scenario):
        if scenario.users.shape != (self.cfg.steps+1,self.cfg.users,2):
            raise ValueError("Scenario không khớp cấu hình.")
        self.scenario,self.t = scenario,0
        self.uav_xy = scenario.initial_uavs.copy()
        self.hap_rates = rf_rates(scenario.users.reshape(-1,2),self.hap,self.cfg.users).reshape(self.cfg.steps+1,self.cfg.users)
        self.info = self.measure(self.uav_xy,0)
        return self.observation()

    def cloud_at(self,xy,t):
        cell = self.cfg.area_m/self.cfg.cloud_grid
        ij = np.floor(xy/cell).astype(int).clip(0,self.cfg.cloud_grid-1)
        return self.scenario.clouds[t,ij[:,1],ij[:,0]]

    def move(self,xy,actions):
        actions = np.asarray(actions,dtype=int)
        if actions.shape != (self.cfg.uavs,) or (actions<0).any() or (actions>4).any():
            raise ValueError("Mỗi UAV phải có một action nguyên trong [0,4].")
        return np.clip(xy+self.ACTIONS[actions]*self.cfg.move_m,0,self.cfg.area_m-1)

    def measure(self,xy,t):
        c = self.cfg
        user_xy = self.scenario.users[t]
        node = np.column_stack([xy,np.full(c.uavs,c.uav_altitude_m)])
        rates = rf_rates(user_xy,node,c.users)
        capacity = self.fso.capacity(xy,self.cloud_at(xy,t))
        remaining = capacity.copy()
        alpha = np.zeros((c.users,c.uavs),dtype=bool)
        assigned = np.full(c.users,-1,dtype=int)
        user_rate = self.hap_rates[t].copy()
        valid = (np.linalg.norm(user_xy[:,None,:]-xy[None,:,:],axis=2)<=c.radius_m)&(rates>user_rate[:,None])
        # Thứ tự user được giữ giống source. Đây là greedy association, không phải action DRL.
        for n in range(c.users):
            candidates = np.flatnonzero(valid[n])
            for i in candidates[np.argsort(rates[n,candidates])[::-1]]:
                if remaining[i]>=rates[n,i]:
                    remaining[i]-=rates[n,i]
                    alpha[n,i]=True
                    assigned[n]=i
                    user_rate[n]=rates[n,i]
                    break
        ruav = (rates*alpha).sum(axis=0)
        delta = np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)
        overlaps = (delta<2*c.radius_m)&(~np.eye(c.uavs,dtype=bool))
        nc = overlaps.sum(axis=1)
        th = c.rate_threshold_bps
        r_global = np.sqrt(ruav.sum()*capacity.sum()/(c.uavs*th)**2)-float(not np.all(ruav>th))
        r_local = np.sqrt((ruav/th)*(capacity/th))-nc*c.overlap_penalty-(ruav<=th)
        reward = c.reward_global_weight*r_global+(1-c.reward_global_weight)*r_local
        return {"reward":reward,"ruav":ruav,"cfso":capacity,"alpha":alpha,"assigned":assigned,
                "user_rates":user_rate,"uav_users":int(alpha.sum()),"hap_users":int((assigned<0).sum()),
                "uav_gbps":float(ruav.sum()/1e9),"network_gbps":float(user_rate.sum()/1e9),
                "backhaul_gbps":float(capacity.sum()/1e9),"overlap_pairs":int(overlaps.sum()/2),
                "jain":float(user_rate.sum()**2/(c.users*np.square(user_rate).sum()+1e-12)),
                "threshold_uavs":int((ruav>th).sum()),
                "energy_kj":0.0,"ee_mbpj":0.0}

    def observation(self):
        c=self.cfg
        obs=[]
        for i in range(c.uavs):
            order=[i]+[j for j in range(c.uavs) if j!=i]
            # Như source: user do UAV i hoặc HAP phục vụ có mặt trong heatmap.
            mask=(self.info['assigned']==i)|(self.info['assigned']<0)
            heat,_,_=np.histogram2d(self.scenario.users[self.t,mask,1],self.scenario.users[self.t,mask,0],
                                  bins=c.user_grid,range=[[0,c.area_m],[0,c.area_m]])
            heat/=c.users
            cloud = self.scenario.clouds[self.t]/7.5 if self.observe_cloud else np.zeros((c.cloud_grid,c.cloud_grid))
            obs.append(np.concatenate([self.uav_xy[order].ravel()/c.area_m,heat.ravel(),cloud.ravel()]))
        return np.asarray(obs,dtype=np.float32)

    def step(self,actions):
        if self.t>=self.cfg.steps:raise RuntimeError("Episode đã kết thúc; hãy reset.")
        old=self.uav_xy.copy()
        self.uav_xy=self.move(self.uav_xy,actions)
        self.t+=1
        self.info=self.measure(self.uav_xy,self.t)
        self.info['distance_m']=np.linalg.norm(self.uav_xy-old,axis=1)
        # Mô hình công suất UAV: hover 120W (action 4), di chuyển 160W (action 0..3), mạch truyền thông 3.5W
        is_hover = (np.asarray(actions) == 4)
        power_uav = np.where(is_hover, 120.0 + 3.5, 160.0 + 3.5)
        step_energy_j = float(power_uav.sum())
        self.info['energy_kj'] = step_energy_j / 1000.0
        total_uav_mbits = float(self.info['ruav'].sum() / 1e6)
        self.info['ee_mbpj'] = float(total_uav_mbits / (step_energy_j + 1e-9))
        return self.observation(),self.info['reward'].copy(),self.t==self.cfg.steps,self.info


def baseline_actions(env,name,rng):
    if name=='fixed':return np.full(env.cfg.uavs,4)
    if name=='random':return rng.integers(0,5,env.cfg.uavs)
    if name=='greedy':
        # Tìm từng action theo user/mây hiện tại, không đọc scenario tương lai.
        actions=np.full(env.cfg.uavs,4)
        for i in range(env.cfg.uavs):
            values=[]
            for a in range(5):
                probe=actions.copy();probe[i]=a
                values.append(env.measure(env.move(env.uav_xy,probe),env.t)['reward'].sum())
            actions[i]=int(np.argmax(values))
        return actions
    raise ValueError(f"Baseline không tồn tại: {name}")

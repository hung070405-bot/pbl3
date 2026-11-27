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
        self.central_obs_dim = 6+(cfg.uavs-1)*5+2+6+6+cfg.user_grid**2+cfg.cloud_grid**2+cfg.uavs
        cell_u = cfg.area_m/cfg.user_grid
        centers_u = (np.arange(cfg.user_grid)+0.5)*cell_u
        self._u_gy,self._u_gx = np.meshgrid(centers_u,centers_u,indexing='ij')
        self.hap = np.array([[cfg.area_m/2,cfg.area_m/2,cfg.hap_altitude_m]])
        self.uav_z = np.full(cfg.uavs,cfg.uav_altitude_m,dtype=np.float64)
        self.alive_mask = np.ones(cfg.uavs,dtype=bool)
        self.scenario = None
        self.t = 0

    def reset(self,scenario):
        if scenario.users.shape != (self.cfg.steps+1,self.cfg.users,2):
            raise ValueError("Scenario không khớp cấu hình.")
        self.scenario,self.t = scenario,0
        self.uav_xy = scenario.initial_uavs.copy()
        self.uav_z = np.full(self.cfg.uavs,self.cfg.uav_altitude_m,dtype=np.float64)
        self.alive_mask = np.ones(self.cfg.uavs,dtype=bool)
        self.hap_rates = rf_rates(scenario.users.reshape(-1,2),self.hap,self.cfg.users).reshape(self.cfg.steps+1,self.cfg.users)
        self.info = self.measure(self.uav_xy,0,self.uav_z,self.alive_mask)
        return self.observation()

    def set_uav_alive(self,uav_idx,alive=False):
        idx = int(uav_idx)
        if not 0 <= idx < self.cfg.uavs:
            raise ValueError(f"Chỉ số UAV không hợp lệ: {uav_idx}")
        self.alive_mask[idx] = bool(alive)
        if self.scenario is not None:
            prev_energy = self.info.get('energy_kj',0.0)
            prev_dist = self.info.get('distance_m',np.zeros(self.cfg.uavs,dtype=np.float64))
            self.info = self.measure(self.uav_xy,self.t,self.uav_z,self.alive_mask)
            self.info['distance_m'] = prev_dist
            self.info['energy_kj'] = prev_energy
            if prev_energy > 0:
                self.info['ee_mbpj'] = float((self.info['ruav'].sum()/1e6)/(prev_energy*1000.0+1e-9))

    def cloud_at(self,xy,t):
        cell = self.cfg.area_m/self.cfg.cloud_grid
        ij = np.floor(xy/cell).astype(int).clip(0,self.cfg.cloud_grid-1)
        return self.scenario.clouds[t,ij[:,1],ij[:,0]]

    def move_3d(self,xy,z,actions):
        c = self.cfg
        arr = np.asarray(actions)
        xy = np.asarray(xy,dtype=np.float64)
        z_cur = np.full(c.uavs,c.uav_altitude_m,dtype=np.float64) if z is None else np.asarray(z,dtype=np.float64)
        if arr.ndim == 1 and np.issubdtype(arr.dtype,np.integer):
            if arr.shape != (c.uavs,) or (arr<0).any() or (arr>4).any():
                raise ValueError("Mỗi UAV phải có một action nguyên trong [0,4].")
            dxy = self.ACTIONS[arr]*c.move_m
            dz = np.zeros(c.uavs,dtype=np.float64)
        elif arr.ndim == 2 and arr.shape[0] == c.uavs and arr.shape[1] in (2,3):
            raw = np.clip(arr.astype(np.float64),-1.0,1.0)
            xy_vec = raw[:,:2]
            norms = np.linalg.norm(xy_vec,axis=1,keepdims=True)
            xy_vec = np.where(norms>1.0,xy_vec/np.maximum(norms,1e-12),xy_vec)
            dxy = xy_vec*c.move_m
            dz = raw[:,2]*c.move_z_m if (arr.shape[1]==3 and c.enable_3d) else np.zeros(c.uavs,dtype=np.float64)
        else:
            raise ValueError("Action phải là mảng nguyên (uavs,) trong [0,4] hoặc liên tục (uavs, 2/3).")
        dxy = np.where(self.alive_mask[:,None],dxy,0.0)
        dz = np.where(self.alive_mask,dz,0.0)
        new_xy = np.clip(xy+dxy,0.0,c.area_m-1.0)
        new_z = np.clip(z_cur+dz,c.uav_alt_min_m,c.uav_alt_max_m)
        return new_xy,new_z

    def move(self,xy,actions):
        return self.move_3d(xy,None,actions)[0]

    def uav_radii(self,z=None):
        c=self.cfg
        if not c.enable_3d:
            return np.full(c.uavs,c.radius_m,dtype=np.float64)
        z_cur=self.uav_z if z is None else np.asarray(z,dtype=np.float64)
        # Bán kính vùng phủ 3D phụ thuộc độ cao: thu hẹp ở 150 m (210 m) để đánh đổi SNR/coverage, mở rộng tới 295 m ở 400 m
        return c.radius_m*np.clip(0.84+0.16*(z_cur-150.0)/100.0,0.84,1.18)

    def measure(self,xy,t,z=None,alive_mask=None):
        c = self.cfg
        user_xy = self.scenario.users[t]
        z_cur = self.uav_z if z is None else np.asarray(z,dtype=np.float64)
        alive = self.alive_mask if alive_mask is None else np.asarray(alive_mask,dtype=bool)
        radii = self.uav_radii(z_cur)
        node = np.column_stack([xy,z_cur])
        rates = rf_rates(user_xy,node,c.users,use_sinr=c.use_sinr,interference_factor=c.interference_factor,active_mask=alive,beam_radius_m=radii)
        capacity = self.fso.capacity(xy,self.cloud_at(xy,t),uav_z=z_cur if c.enable_3d else None)
        capacity = np.where(alive,capacity,0.0)
        remaining = capacity.copy()
        alpha = np.zeros((c.users,c.uavs),dtype=bool)
        assigned = np.full(c.users,-1,dtype=int)
        user_rate = self.hap_rates[t].copy()
        valid = (np.linalg.norm(user_xy[:,None,:]-xy[None,:,:],axis=2)<=radii[None,:])&(rates>user_rate[:,None])&alive[None,:]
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
        pair_sum = radii[:,None]+radii[None,:]
        alive_pairs = alive[:,None]&alive[None,:]&(~np.eye(c.uavs,dtype=bool))
        overlaps = (delta<pair_sum)&alive_pairs
        if c.smooth_overlap:
            pen = np.clip(1.0-delta/np.maximum(pair_sum,1.0),0.0,1.0)*alive_pairs
            overlap_cost = (pen**2+0.3*pen).sum(axis=1)*c.overlap_penalty
        else:
            overlap_cost = overlaps.sum(axis=1)*c.overlap_penalty
        th = c.rate_threshold_bps
        n_alive = max(1,int(alive.sum()))
        r_global = np.sqrt(ruav[alive].sum()*capacity[alive].sum()/(n_alive*th)**2)-float(not np.all(ruav[alive]>th))
        r_local = np.where(alive,np.sqrt((ruav/th)*(capacity/th))-overlap_cost-(ruav<=th),0.0)
        reward = np.where(alive,c.reward_global_weight*r_global+(1-c.reward_global_weight)*r_local,0.0)
        return {"reward":reward,"ruav":ruav,"cfso":capacity,"alpha":alpha,"assigned":assigned,
                "user_rates":user_rate,"uav_users":int(alpha.sum()),"hap_users":int((assigned<0).sum()),
                "uav_gbps":float(ruav.sum()/1e9),"network_gbps":float(user_rate.sum()/1e9),
                "backhaul_gbps":float(capacity.sum()/1e9),"overlap_pairs":int(overlaps.sum()/2),
                "overlap_cost":overlap_cost,"uav_z":z_cur.copy(),"uav_radii":radii.copy(),"alive_mask":alive.copy(),
                "jain":float(user_rate.sum()**2/(c.users*np.square(user_rate).sum()+1e-12)),
                "threshold_uavs":int((ruav[alive]>th).sum()),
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

    def central_observation(self):
        c=self.cfg
        L=c.area_m
        alt_span=max(1.0,c.uav_alt_max_m-c.uav_alt_min_m)
        z_norm=(self.uav_z-c.uav_alt_min_m)/alt_span
        th=c.rate_threshold_bps
        ruav_n=np.clip(self.info['ruav']/th,0.0,2.0)-1.0
        cfso_n=np.clip(self.info['cfso']/th,0.0,2.0)-1.0
        users_t=self.scenario.users[self.t]
        assigned=self.info['assigned']
        unserved_frac=float((assigned<0).sum())/c.users
        g_c=c.cloud_grid
        cell_c=L/g_c
        if self.observe_cloud:
            c_span=max(1e-6,c.cloud_max-c.cloud_min)
            cloud_norm=(self.scenario.clouds[self.t]-c.cloud_min)/c_span
        else:
            cloud_norm=np.zeros((g_c,g_c),dtype=np.float64)
        cloud_flat=cloud_norm.ravel()
        radii=self.uav_radii(self.uav_z)
        rows=[]
        for i in range(c.uavs):
            xi,yi=float(self.uav_xy[i,0]),float(self.uav_xy[i,1])
            self_feat=np.array([xi/L,yi/L,z_norm[i],float(self.alive_mask[i]),ruav_n[i],cfso_n[i]],dtype=np.float64)
            peers=[]
            rep_x=0.0;rep_y=0.0
            for j in range(c.uavs):
                if j==i:continue
                dx=(self.uav_xy[j,0]-xi)/L
                dy=(self.uav_xy[j,1]-yi)/L
                dist_ij=float(np.hypot(self.uav_xy[j,0]-xi,self.uav_xy[j,1]-yi))
                pair_sum_ij=max(1.0,float(radii[i]+radii[j]))
                d_norm=np.clip(dist_ij/pair_sum_ij,0.0,2.0)-1.0
                peers.extend([dx,dy,d_norm,float(self.alive_mask[j]),ruav_n[j]])
                if self.alive_mask[j]:
                    safe_d=pair_sum_ij*1.1
                    if dist_ij<safe_d:
                        mag=1.0-dist_ij/max(safe_d,1.0)
                        if dist_ij>1e-6:
                            rep_x+=mag*(xi-self.uav_xy[j,0])/dist_ij
                            rep_y+=mag*(yi-self.uav_xy[j,1])/dist_ij
                        else:
                            ang=2.0*np.pi*i/max(1,c.uavs)
                            rep_x+=mag*np.cos(ang)
                            rep_y+=mag*np.sin(ang)
            rep_feat=np.clip(np.array([rep_x,rep_y],dtype=np.float64),-2.0,2.0)
            mask_i=(assigned==i)|(assigned<0)
            heat_i,_,_=np.histogram2d(users_t[mask_i,1],users_t[mask_i,0],bins=c.user_grid,range=[[0,L],[0,L]])
            heat_i/=c.users
            peer_clear=np.ones_like(heat_i)
            for j in range(c.uavs):
                if j==i or not self.alive_mask[j]:continue
                d_peer=np.hypot(self._u_gx-self.uav_xy[j,0],self._u_gy-self.uav_xy[j,1])
                peer_clear*=np.clip((d_peer-0.65*radii[j])/max(1.35*radii[j],1.0),0.08,1.0)
            dist_cells=np.hypot(self._u_gx-xi,self._u_gy-yi)
            w=heat_i*peer_clear/(dist_cells/max(float(radii[i]),1.0)+0.5)
            w_sum=float(w.sum())
            if w_sum>1e-12:
                tx=float((w*self._u_gx).sum()/w_sum)
                ty=float((w*self._u_gy).sum()/w_sum)
            else:
                tx,ty=xi,yi
            v_norm=np.hypot(tx-xi,ty-yi)
            ux=(tx-xi)/v_norm if v_norm>1e-6 else 0.0
            uy=(ty-yi)/v_norm if v_norm>1e-6 else 0.0
            local_dens=float((np.hypot(users_t[mask_i,0]-xi,users_t[mask_i,1]-yi)<=radii[i]).sum())/c.users
            user_feat=np.array([(tx-xi)/L,(ty-yi)/L,ux,uy,local_dens,unserved_frac],dtype=np.float64)
            if self.observe_cloud:
                ix=int(np.clip(np.floor(xi/cell_c),0,g_c-1))
                iy=int(np.clip(np.floor(yi/cell_c),0,g_c-1))
                clwc_i=float(cloud_norm[iy,ix])
                cgx=-float(cloud_norm[iy,min(g_c-1,ix+1)]-cloud_norm[iy,max(0,ix-1)])
                cgy=-float(cloud_norm[min(g_c-1,iy+1),ix]-cloud_norm[max(0,iy-1),ix])
            else:
                clwc_i=cgx=cgy=0.0
            dx_h=(0.5*L-xi)/L
            dy_h=(0.5*L-yi)/L
            d_h=np.hypot(0.5*L-xi,0.5*L-yi)/(0.7071*L)
            cloud_hap_feat=np.array([clwc_i,cgx,cgy,dx_h,dy_h,d_h],dtype=np.float64)
            one_hot=np.zeros(c.uavs,dtype=np.float64)
            one_hot[i]=1.0
            rows.append(np.concatenate([self_feat,np.asarray(peers),rep_feat,user_feat,cloud_hap_feat,
                                        np.clip(heat_i.ravel()*5.0,0.0,2.0),cloud_flat,one_hot]))
        return np.asarray(rows,dtype=np.float32)

    def step(self,actions):
        c=self.cfg
        if self.t>=c.steps:raise RuntimeError("Episode đã kết thúc; hãy reset.")
        old_xy=self.uav_xy.copy()
        old_z=self.uav_z.copy()
        self.uav_xy,self.uav_z=self.move_3d(self.uav_xy,self.uav_z,actions)
        self.t+=1
        self.info=self.measure(self.uav_xy,self.t,self.uav_z,self.alive_mask)
        dist_xy=np.linalg.norm(self.uav_xy-old_xy,axis=1)
        dist_z=np.abs(self.uav_z-old_z)
        self.info['distance_m']=dist_xy
        speed_frac=np.clip(dist_xy/c.move_m,0.0,1.0)
        climb_frac=np.maximum(0.0,self.uav_z-old_z)/c.move_z_m
        # Mô hình công suất UAV: hover 120W, bay ngang +40W theo tốc độ, leo cao +20W, mạch truyền thông 3.5W
        power_uav=np.where(self.alive_mask,120.0+40.0*speed_frac+20.0*climb_frac+3.5,0.0)
        step_energy_j=float(power_uav.sum())
        self.info['energy_kj']=step_energy_j/1000.0
        total_uav_mbits=float(self.info['ruav'].sum()/1e6)
        self.info['ee_mbpj']=float(total_uav_mbits/(step_energy_j+1e-9))
        if c.energy_penalty>0.0:
            e_pen=c.energy_penalty*(speed_frac+0.5*dist_z/c.move_z_m)
            self.info['reward']=np.where(self.alive_mask,self.info['reward']-e_pen,0.0)
        return self.observation(),self.info['reward'].copy(),self.t==c.steps,self.info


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

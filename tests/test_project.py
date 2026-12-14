import unittest
import tempfile
from pathlib import Path
import importlib.util
import numpy as np
from ntn.config import Config
from ntn.physics import FSOModel, compute_building_occlusion, relay_fso_capacity, rf_rates
from ntn.environment import Environment,make_scenario
from ntn.network import NumpyNetwork
from ntn.agent import Agent,td_targets,ReplayBuffer,load_any_agent
from ntn.ppo import CentralizedPPOAgent
from ntn.experiment import train,rollout
from ntn.server import InteractiveSession, ArenaSession


class PhysicsTests(unittest.TestCase):
    def test_cloud_attenuation_and_finite_capacity(self):
        fso=FSOModel(Config())
        cap=fso.capacity(np.tile([750.,750.],(5,1)),[.5,1,3,5,7.5])
        self.assertTrue(np.isfinite(cap).all());self.assertTrue((cap>0).all())
        self.assertTrue((np.diff(cap)<0).all())

    def test_quadrature_convergence(self):
        a=FSOModel(Config(fso_samples=200)).capacity([[500,700]],[3.])
        b=FSOModel(Config(fso_samples=800)).capacity([[500,700]],[3.])
        np.testing.assert_allclose(a,b,rtol=.01)

    def test_rf_dynamic_user_count(self):
        u=np.array([[750.,750.]])
        nodes=np.array([[750,750,250.]])
        np.testing.assert_allclose(rf_rates(u,nodes,100),2*rf_rates(u,nodes,200))


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg=Config(steps=5,users=30)
        self.scene=make_scenario(self.cfg,333)
        self.env=Environment(self.cfg)
        self.obs=self.env.reset(self.scene)

    def test_reproducible_scenario(self):
        other=make_scenario(self.cfg,333)
        np.testing.assert_array_equal(self.scene.users,other.users)
        np.testing.assert_array_equal(self.scene.clouds,other.clouds)

    def test_backhaul_and_association_conservation(self):
        for t in range(5):
            _,r,d,info=self.env.step([0,1,4])
            self.assertTrue((info['ruav']<=info['cfso']+1e-4).all())
            self.assertTrue((info['alpha'].sum(axis=1)<=1).all())
            self.assertEqual(info['uav_users']+info['hap_users'],self.cfg.users)
            self.assertGreaterEqual(info['network_gbps'],info['uav_gbps'])
            self.assertTrue(np.isfinite(r).all())
        self.assertTrue(d)
        with self.assertRaises(RuntimeError):self.env.step([4,4,4])

    def test_next_observation_time_consistency(self):
        ns,_,_,_=self.env.step([4,4,4])
        np.testing.assert_allclose(ns[0,-100:],self.scene.clouds[1].ravel()/7.5,rtol=1e-6)
        self.assertEqual(ns.shape,(3,142))

    def test_no_cloud_is_observation_ablation(self):
        env=Environment(self.cfg,False);obs=env.reset(self.scene)
        self.assertTrue((obs[:,-100:]==0).all())
        np.testing.assert_allclose(env.info['cfso'],self.env.info['cfso'])

    def test_moves_and_bounds(self):
        xy=np.array([[1499.,0.],[0.,0.],[700.,700.]])
        out=self.env.move(xy,[0,1,4])
        np.testing.assert_array_equal(out,xy)

    def test_energy_metrics_computed(self):
        _,r,d,info=self.env.step([0,1,4])
        self.assertIn('energy_kj',info)
        self.assertIn('ee_mbpj',info)
        self.assertGreater(info['energy_kj'],0)
        self.assertGreaterEqual(info['ee_mbpj'],0)

    def test_interactive_session_cloud_and_hotspot(self):
        sess=InteractiveSession(Config(steps=6,users=40),seed=30000,steps=6,policy='greedy',loaded_models={})
        self.assertEqual(len(sess.frames),1)
        u0x,u0y=sess.env.uav_xy[0]
        # Tạo bão mây ngay trên UAV 0 -> CLWC tăng và FSO giảm (hoặc chạm ngưỡng thấp)
        sess.apply_event('cloud_clear',u0x,u0y,radius_m=500.0)
        clear_fso=float(sess.env.info['cfso'][0])
        sess.apply_event('cloud_storm',u0x,u0y,radius_m=400.0)
        storm_fso=float(sess.env.info['cfso'][0])
        self.assertLess(storm_fso,clear_fso)
        # Dời cụm user đến (1200, 1200) -> mật độ user quanh điểm đó tăng rõ rệt
        before_near=int((np.linalg.norm(sess.scenario.users[0]-[1200.,1200.],axis=1)<300).sum())
        sess.apply_event('move_hotspot',1200.0,1200.0,radius_m=120.0,fraction=0.5)
        after_near=int((np.linalg.norm(sess.scenario.users[0]-[1200.,1200.],axis=1)<300).sum())
        self.assertGreater(after_near,before_near)
        # Tiến 2 bước và đổi policy
        res=sess.step(2)
        self.assertEqual(res['step'],2)
        self.assertEqual(len(sess.frames),3)
        sess.switch_policy('fixed')
        self.assertEqual(sess.policy,'fixed')


class LearningTests(unittest.TestCase):
    def test_double_target_and_terminal(self):
        online=np.array([[10.,0.],[10.,0.]])
        target=np.array([[1.,20.],[1.,20.]])
        rewards=np.array([2.,2.]);done=np.array([False,True])
        np.testing.assert_allclose(td_targets(rewards,done,.5,online,target,'double'),[2.5,2.])
        np.testing.assert_allclose(td_targets(rewards,done,.5,online,target,'dqn'),[12.,2.])
        np.testing.assert_allclose(td_targets(rewards,done,.5,online,target,'d3qn'),[2.5,2.])
        np.testing.assert_allclose(td_targets(rewards,done,.5,online,target,'dueling'),[12.,2.])

    def test_dueling_gradient_against_finite_difference(self):
        net=NumpyNetwork([3,4,2],seed=4,dueling=True)
        x=np.array([[.3,.8,-.2],[.4,.6,.9]],np.float32)
        actions=np.array([0,1]);targets=np.array([.2,.5],np.float32)
        _,grads=net.gradients(x,actions,targets)
        for pi in range(len(net.parameters())):
            p=net.parameters()[pi]
            for ij in np.ndindex(p.shape):
                old=float(p[ij]);eps=.001
                p[ij]=old+eps;plus=net.gradients(x,actions,targets)[0]
                p[ij]=old-eps;minus=net.gradients(x,actions,targets)[0];p[ij]=old
                self.assertAlmostEqual(float(grads[pi][ij]),(plus-minus)/(2*eps),delta=.003)

    def test_d3qn_training_roundtrip_rollout(self):
        c=Config(users=20,steps=4,batch_size=4,warmup_steps=4,replay_size=20,train_every=1,target_every=2,hidden=(8,),epsilon_decay_steps=10)
        with tempfile.TemporaryDirectory() as tmp:
            train(c,'d3qn',3,tmp,'numpy','cpu',validate_every=3)
            agent,meta=Agent.load(Path(tmp)/'latest')
            self.assertTrue(meta['dueling']);self.assertEqual(meta['algorithm'],'d3qn')
            summary,rows,frames=rollout(c,make_scenario(c,20000),'d3qn',agent)
            self.assertEqual(len(frames),4);self.assertTrue(np.isfinite(summary['reward_mean']))

    def test_shared_network_training_roundtrip(self):
        c=Config(users=20,steps=4,batch_size=4,warmup_steps=4,replay_size=20,train_every=1,target_every=2,hidden=(8,),epsilon_decay_steps=10)
        with tempfile.TemporaryDirectory() as tmp:
            train(c,'dqn',3,tmp,'numpy','cpu',validate_every=3,shared_network=True)
            agent,meta=Agent.load(Path(tmp)/'latest')
            self.assertTrue(meta['shared_network'])
            summary,rows,frames=rollout(c,make_scenario(c,20000),'dqn',agent)
            self.assertEqual(len(frames),4);self.assertTrue(np.isfinite(summary['reward_mean']))

    def test_gradient_against_finite_difference(self):
        net=NumpyNetwork([3,4,2],4)
        x=np.array([[.3,.8,-.2],[.4,.6,.9]],np.float32)
        actions=np.array([0,1]);targets=np.array([.2,.5],np.float32)
        _,grads=net.gradients(x,actions,targets)
        for pi,ij in [(0,(1,2)),(1,(2,)),(2,(1,0)),(3,(0,))]:
            p=net.parameters()[pi];old=float(p[ij]);eps=.001
            p[ij]=old+eps;plus=net.gradients(x,actions,targets)[0]
            p[ij]=old-eps;minus=net.gradients(x,actions,targets)[0];p[ij]=old
            self.assertAlmostEqual(float(grads[pi][ij]),(plus-minus)/(2*eps),delta=.002)

    def test_optimizer_reduces_fixed_batch_loss(self):
        net=NumpyNetwork([3,8,2],7,learning_rate=.01)
        x=np.array([[.3,.8,-.2],[.4,.6,.9]],np.float32);actions=np.array([0,1]);target=np.array([.2,.5],np.float32)
        before=net.gradients(x,actions,target)[0]
        for _ in range(30):net.train_batch(x,actions,target)
        self.assertLess(net.gradients(x,actions,target)[0],before)

    def test_replay_wraparound(self):
        b=ReplayBuffer(3,2)
        for i in range(5):b.add([i,i],i%5,i,[i+1,i+1],i==4)
        self.assertEqual(b.count,3);self.assertEqual(set(b.rewards),{2,3,4})

    def test_training_roundtrip_rollout(self):
        c=Config(users=20,steps=4,batch_size=4,warmup_steps=4,replay_size=20,train_every=1,target_every=2,hidden=(8,),epsilon_decay_steps=10)
        with tempfile.TemporaryDirectory() as tmp:
            train(c,'double',3,tmp,'numpy','cpu',validate_every=3)
            agent,meta=Agent.load(Path(tmp)/'latest')
            self.assertGreater(meta['gradient_updates'],0);self.assertEqual(meta['environment_steps'],12)
            summary,rows,frames=rollout(c,make_scenario(c,20000),'double',agent)
            self.assertEqual(len(frames),4);self.assertTrue(np.isfinite(summary['reward_mean']))
            obs=Environment(c).reset(make_scenario(c,99))
            out=agent.online[0].predict(obs)
            agent.save(Path(tmp)/'again',{})
            other,_=Agent.load(Path(tmp)/'again')
            np.testing.assert_allclose(out,other.online[0].predict(obs),atol=0)

    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch tùy chọn chưa cài')
    def test_torch_numpy_weight_compatibility(self):
        from ntn.network import TorchNetwork
        n=NumpyNetwork([3,8,5],3);t=TorchNetwork([3,8,5],3)
        t.set_weights(n.get_weights());x=np.ones((2,3),np.float32)
        np.testing.assert_allclose(n.predict(x),t.predict(x),atol=1e-6)


class EnhancedAndPPOTests(unittest.TestCase):
    def test_sinr_reduces_rate_when_uavs_overlap(self):
        users=np.array([[750.,750.]])
        close_nodes=np.array([[750.,750.,250.],[760.,750.,250.],[1300.,1300.,250.]])
        apart_nodes=np.array([[750.,750.,250.],[1250.,750.,250.],[1300.,1300.,250.]])
        r_snr=rf_rates(users,close_nodes,100,use_sinr=False)
        r_close=rf_rates(users,close_nodes,100,use_sinr=True)
        r_apart=rf_rates(users,apart_nodes,100,use_sinr=True)
        self.assertLess(r_close[0,0],r_snr[0,0])
        self.assertLess(r_close[0,0],r_apart[0,0])

    def test_fso_3d_altitude_finite_and_smooth(self):
        c=Config(enable_3d=True,uav_alt_min_m=150.,uav_alt_max_m=400.)
        fso=FSOModel(c)
        xy=np.tile([500.,700.],(3,1))
        cap=fso.capacity(xy,np.array([3.,3.,3.]),uav_z=np.array([150.,250.,400.]))
        self.assertTrue(np.isfinite(cap).all());self.assertTrue((cap>0).all())
        np.testing.assert_allclose(cap[1],fso.capacity(xy[:1],[3.])[0],rtol=1e-4)

    def test_smooth_overlap_has_repulsive_gradient(self):
        c=Config(users=30,steps=4,smooth_overlap=True,overlap_penalty=1.0)
        env=Environment(c);env.reset(make_scenario(c,123))
        m_close=env.measure(np.array([[700.,700.],[800.,700.],[1400.,1400.]]),0)
        m_mid=env.measure(np.array([[700.,700.],[1050.,700.],[1400.,1400.]]),0)
        m_far=env.measure(np.array([[700.,700.],[1220.,700.],[1400.,1400.]]),0)
        self.assertGreater(m_close['overlap_cost'][0],m_mid['overlap_cost'][0])
        self.assertGreater(m_mid['overlap_cost'][0],m_far['overlap_cost'][0])
        self.assertEqual(m_far['overlap_cost'][0],0.0)

    def test_uav_fault_tolerance_mask(self):
        c=Config(users=40,steps=5,use_sinr=True,smooth_overlap=True)
        env=Environment(c);env.reset(make_scenario(c,55))
        env.uav_xy=np.array([[750.,750.],[760.,750.],[1300.,1300.]])
        env.set_uav_alive(0,False)
        info=env.info
        self.assertEqual(info['cfso'][0],0.0)
        self.assertEqual(info['ruav'][0],0.0)
        self.assertEqual(int((info['assigned']==0).sum()),0)
        self.assertEqual(info['overlap_pairs'],0)
        self.assertEqual(info['overlap_cost'][1],0.0)
        r_alive_only=env.measure(env.uav_xy,0,alive_mask=np.array([False,True,True]))['ruav'][1]
        r_no_interf=rf_rates(env.scenario.users[0],np.column_stack([env.uav_xy,env.uav_z]),c.users,use_sinr=True,active_mask=np.array([False,True,True]))
        self.assertTrue((r_no_interf[:,0]==0).all())
        self.assertGreater(r_alive_only,0.0)

    def test_ppo_gradients_finite_difference(self):
        c=Config(hidden=(4,),seed=11)
        agent=CentralizedPPOAgent(c,central_obs_dim=3,observe_cloud=True)
        obs=np.array([[0.2,-0.5,0.4],[-0.3,0.7,-0.1],[0.6,0.1,-0.4]],np.float32)
        raw=np.array([[0.1,-0.2],[0.0,0.4],[-0.2,0.1]],np.float32)
        mu0=agent._actor_mean(obs)
        inv_var=np.exp(-2.0*agent.actor.extra[0])
        old_logp=(-0.5*np.sum((raw-mu0)**2*inv_var+2.0*agent.actor.extra[0]+np.log(2.0*np.pi),axis=1)).astype(np.float32)+np.array([0.03,-0.02,0.01],np.float32)
        adv=np.array([0.8,-1.1,0.5],np.float32)
        _,a_grads=agent.actor_loss_and_grads(obs,raw,old_logp,adv)
        for pi,p in enumerate(agent.actor.parameters()):
            for ij in np.ndindex(p.shape):
                old=float(p[ij]);eps=1e-3
                p[ij]=old+eps;plus=agent.actor_loss_and_grads(obs,raw,old_logp,adv)[0]
                p[ij]=old-eps;minus=agent.actor_loss_and_grads(obs,raw,old_logp,adv)[0];p[ij]=old
                self.assertAlmostEqual(float(a_grads[pi][ij]),(plus-minus)/(2*eps),delta=0.005)
        ret=np.array([1.2,-0.5,0.7],np.float32)
        _,c_grads=agent.critic_loss_and_grads(obs,ret)
        for pi,p in enumerate(agent.critic.parameters()):
            for ij in np.ndindex(p.shape):
                old=float(p[ij]);eps=1e-3
                p[ij]=old+eps;plus=agent.critic_loss_and_grads(obs,ret)[0]
                p[ij]=old-eps;minus=agent.critic_loss_and_grads(obs,ret)[0];p[ij]=old
                self.assertAlmostEqual(float(c_grads[pi][ij]),(plus-minus)/(2*eps),delta=0.005)

    def test_ppo_training_roundtrip_2d_and_3d(self):
        for cfg_kwargs in [
            dict(users=20,steps=4,batch_size=4,hidden=(16,),use_sinr=False,enable_3d=False),
            dict(users=20,steps=4,batch_size=4,hidden=(16,),use_sinr=True,smooth_overlap=True,energy_penalty=0.08,enable_3d=True,fault_prob=0.5),
        ]:
            c=Config(**cfg_kwargs)
            env=Environment(c);env.reset(make_scenario(c,99))
            self.assertEqual(env.central_observation().shape,(3,env.central_obs_dim))
            with tempfile.TemporaryDirectory() as tmp:
                train(c,'ppo',4,tmp,'numpy','cpu',validate_every=4)
                agent,meta=load_any_agent(Path(tmp)/'latest')
                self.assertEqual(meta['algorithm'],'ppo')
                self.assertTrue(meta['centralized'])
                summary,rows,frames=rollout(c,make_scenario(c,20000),'ppo',agent,fault_step=2,fault_uav=0)
                self.assertEqual(len(frames),4)
                self.assertTrue(np.isfinite(summary['reward_mean']))
                self.assertFalse(frames[-1]['alive_mask'][0])
                zs=np.array(frames[-1]['uav_z'])
                self.assertTrue((zs>=c.uav_alt_min_m).all() and (zs<=c.uav_alt_max_m).all())

    def test_directional_beam_sinr_and_altitude_radii(self):
        users=np.array([[500.,500.],[520.,500.]])
        nodes_close=np.array([[500.,500.,250.],[540.,500.,250.],[1300.,1300.,250.]])
        nodes_sep=np.array([[500.,500.,250.],[1100.,500.,250.],[1300.,1300.,250.]])
        radii=np.array([250.,250.,250.])
        rate_overlap=rf_rates(users,nodes_close,200,use_sinr=True,beam_radius_m=radii)[0,0]
        rate_sep=rf_rates(users,nodes_sep,200,use_sinr=True,beam_radius_m=radii)[0,0]
        self.assertGreater(rate_sep,rate_overlap*2.0)

        c2d=Config(users=24,steps=4,enable_3d=False)
        e2d=Environment(c2d);e2d.reset(make_scenario(c2d,77))
        np.testing.assert_allclose(e2d.uav_radii(np.array([150.,250.,400.])),[250.,250.,250.])

        c3d=Config(users=24,steps=4,enable_3d=True,use_sinr=True,smooth_overlap=True)
        e3d=Environment(c3d);e3d.reset(make_scenario(c3d,77))
        r3d=e3d.uav_radii(np.array([150.,250.,400.]))
        np.testing.assert_allclose(r3d,[210.,250.,295.],rtol=1e-6)
        m=e3d.measure(np.array([[500.,500.],[1000.,500.],[1400.,1400.]]),0,z=np.array([150.,400.,250.]))
        np.testing.assert_allclose(m['uav_radii'],[210.,295.,250.],rtol=1e-6)
        # r1 + r2 = 210 + 295 = 505 > 500 -> overlap_pairs == 1
        self.assertEqual(m['overlap_pairs'],1)

    def test_central_observation_repulsion_and_shape(self):
        c=Config(users=30,steps=4,enable_3d=False)
        env=Environment(c);env.reset(make_scenario(c,88))
        env.uav_xy=np.array([[700.,700.],[750.,700.],[1350.,1350.]])
        env.info=env.measure(env.uav_xy,0)
        obs=env.central_observation()
        self.assertEqual(obs.shape,(3,env.central_obs_dim))
        # rep_feat tại index 6 + (uavs - 1)*5 = 16: UAV 0 bị đẩy theo -x khi UAV 1 ở x=750
        self.assertLess(float(obs[0,16]),0.0)
        self.assertGreater(float(obs[1,16]),0.0)

    def test_interactive_session_toggle_uav_fault(self):
        c=Config(users=24,steps=10,enable_3d=True,use_sinr=True)
        sess=InteractiveSession(c,30000,10,'greedy',{})
        sess.step(1)
        ev1=sess.apply_event('toggle_uav',uav_idx=0)
        self.assertFalse(ev1['frame']['alive_mask'][0])
        self.assertEqual(ev1['frame']['ruav_gbps'][0],0.0)
        self.assertIn('Ngắt UAV 1',ev1['event']['label'])
        pos_faulted=np.array(ev1['frame']['uavs'][0])
        st2=sess.step(1)
        self.assertFalse(st2['frames'][-1]['alive_mask'][0])
        self.assertTrue(np.allclose(st2['frames'][-1]['uavs'][0],pos_faulted))
        ev2=sess.apply_event('toggle_uav',uav_idx=0)
        self.assertTrue(ev2['frame']['alive_mask'][0])
        self.assertIn('Khôi phục UAV 1',ev2['event']['label'])

    def test_arena_session_synchronized_events(self):
        c=Config(users=24,steps=8,enable_3d=True,use_sinr=True)
        arena=ArenaSession(c,30000,8,'greedy','fixed',{},profile='enhanced')
        start=arena.start_payload({})
        self.assertEqual(start['profile'],'enhanced')
        st=arena.step(2)
        self.assertEqual(st['step'],2)
        self.assertFalse(np.allclose(arena.left.env.uav_xy,arena.right.env.uav_xy))
        ev_cloud=arena.apply_event('cloud_storm',x=750.0,y=750.0,radius_m=340.0)
        self.assertTrue(np.allclose(arena.left.scenario.clouds,arena.right.scenario.clouds))
        self.assertEqual(ev_cloud['step'],2)
        arena.apply_event('move_hotspot',x=600.0,y=800.0,fraction=0.45)
        self.assertTrue(np.allclose(arena.left.scenario.users,arena.right.scenario.users))
        self.assertTrue(np.allclose(arena.left.env.hap_rates,arena.right.env.hap_rates))
        ev_fault=arena.apply_event('toggle_uav',uav_idx=1)
        self.assertFalse(ev_fault['left']['frame']['alive_mask'][1])
        self.assertFalse(ev_fault['right']['frame']['alive_mask'][1])

    def test_uav_relay_conservation_and_storm_recovery(self):
        c_off=Config(users=60,steps=5,use_sinr=True,enable_3d=True,enable_relay=False)
        c_on=Config(users=60,steps=5,use_sinr=True,enable_3d=True,enable_relay=True,relay_range_m=950.0,relay_capacity_bps=1.8e9)
        sc=make_scenario(c_on,30000,preset='disaster')
        # Mây bão dày chỉ che UAV 0 tại (520,840), còn UAV 1 ở (960,640) trời quang (d ≈ 483m <= 950m)
        sc.clouds[0]=0.5
        sc.clouds[0,5,3]=7.5
        xy=np.array([[520.,840.],[960.,640.],[1350.,1350.]])
        e_off=Environment(c_off);e_off.reset(sc)
        e_on=Environment(c_on);e_on.reset(sc)
        m_off=e_off.measure(xy,0)
        m_on=e_on.measure(xy,0)
        self.assertEqual(m_off['relay_links'],[])
        self.assertTrue(len(m_on['relay_links'])>=1)
        self.assertGreater(m_on['relay_gbps'],0.0)
        np.testing.assert_allclose(m_on['cfso'].sum(),m_on['direct_cfso'].sum(),rtol=1e-6)
        self.assertGreater(m_on['uav_gbps'],m_off['uav_gbps'])

    def test_mission_presets_sos_and_urban_building_occlusion(self):
        from ntn.physics import compute_building_occlusion
        c=Config(users=50,steps=30,use_sinr=True,enable_3d=True,enable_relay=True)
        for preset in ['disaster','islands','urban']:
            sc=make_scenario(c,30000,preset=preset)
            self.assertEqual(sc.users.shape,(31,50,2))
            self.assertIsNotNone(sc.priority_mask)
            self.assertGreater(int(sc.priority_mask.sum()),0)
            env=Environment(c);env.reset(sc)
            self.assertEqual(env.info['sos_total'],int(sc.priority_mask.sum()))
            self.assertEqual(len(env.explain_vectors()),3)

        # Kiểm tra vật cản 3D: user (260,720) bị Tháp A (460,720,w=120,h=110m) che khi UAV ở z=150m (75m<110m), thoáng khi UAV lên z=390m (195m>110m)
        blds=[{'x':460.,'y':720.,'w':120.,'d':100.,'h':110.}]
        u=np.array([[260.,720.]])
        occ_low=compute_building_occlusion(u,np.array([[540.,720.,150.]]),blds)
        occ_high=compute_building_occlusion(u,np.array([[540.,720.,390.]]),blds)
        self.assertTrue(bool(occ_low[0,0]))
        self.assertFalse(bool(occ_high[0,0]))

    def test_interactive_and_arena_mission_relay_toggle(self):
        c=Config(users=30,steps=25,enable_3d=True,use_sinr=True)
        sess=InteractiveSession(c,30000,25,'greedy',{},preset='disaster',enable_relay=True)
        self.assertEqual(sess.preset,'disaster')
        self.assertTrue(sess.cfg.enable_relay)
        self.assertGreater(sess.frames[0]['sos_total'],0)
        self.assertEqual(len(sess.frames[0]['explain']),3)
        ev_r=sess.apply_event('toggle_relay',enable_relay=False)
        self.assertFalse(sess.cfg.enable_relay)
        self.assertIn('Tắt UAV–UAV Relay',ev_r['event']['label'])
        st=sess.step(10)
        self.assertEqual(len(st['frames']),10)

        arena=ArenaSession(c,30000,25,'greedy','fixed',{},profile='enhanced',preset='urban',enable_relay=True)
        sp=arena.start_payload({})
        self.assertEqual(sp['preset'],'urban')
        self.assertTrue(sp['buildings'] is not None and len(sp['buildings'])==6)
        ev_ar=arena.apply_event('toggle_relay',enable_relay=False)
        self.assertFalse(ev_ar['enable_relay'])
        self.assertFalse(arena.left.cfg.enable_relay)
        self.assertFalse(arena.right.cfg.enable_relay)

    def test_flex_observation_permutation_invariance_and_shape(self):
        for n_uav in (2,3,4,5):
            c=Config(uavs=n_uav,users=40,steps=10,enable_3d=True,use_sinr=True)
            env=Environment(c);env.reset(make_scenario(c,2026+n_uav,preset='disaster'))
            obs=env.central_observation_flex()
            self.assertEqual(obs.shape,(n_uav,env.flex_obs_dim))
            self.assertEqual(env.flex_obs_dim,179)

        # Kiểm tra bất biến hoán vị: đổi thứ tự các UAV thì vector quan sát của cùng 1 UAV phải giữ nguyên
        c=Config(uavs=4,users=40,steps=10,enable_3d=True,use_sinr=True)
        sc=make_scenario(c,777)
        sc.initial_uavs=np.array([[310.,410.],[890.,430.],[520.,980.],[1140.,1070.]])
        env=Environment(c);env.reset(sc)
        obs_orig=env.central_observation_flex()

        perm=[2,0,3,1]
        env_p=Environment(c);env_p.reset(sc)
        env_p.uav_xy=env.uav_xy[perm].copy()
        env_p.uav_z=np.array([180.,240.,310.,370.])[perm]
        env.uav_z=np.array([180.,240.,310.,370.])
        env.info=env.measure(env.uav_xy,0,env.uav_z,env.alive_mask)
        env_p.info=env_p.measure(env_p.uav_xy,0,env_p.uav_z,env_p.alive_mask)
        obs_a=env.central_observation_flex()
        obs_b=env_p.central_observation_flex()
        np.testing.assert_allclose(obs_b,obs_a[perm],atol=1e-5)

    def test_spawn_uav_and_flex_ppo_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=Config(users=30,steps=12,enable_3d=True,use_sinr=True,smooth_overlap=True,energy_penalty=0.05,fault_prob=0.2)
            out=train(cfg,'ppo_flex',4,Path(d)/'flex',backend='numpy',device='cpu',validate_every=2)
            loaded,meta=load_any_agent(out/'best')
            self.assertEqual(meta['obs_mode'],'flex')
            self.assertEqual(loaded.obs_mode,'flex')

            for n_uav in (2,4,5):
                cn=Config(**{**cfg.to_dict(),'uavs':n_uav})
                summ,_,frames=rollout(cn,make_scenario(cn,3000+n_uav,preset='disaster'),'ppo_flex',loaded)
                self.assertEqual(len(frames[-1]['uavs']),n_uav)
                self.assertGreater(summ['network_gbps'],0.0)

            sess=InteractiveSession(cfg,30000,20,'ppo_flex',{'ppo_flex':(loaded,meta)},preset='disaster',enable_relay=True,uavs=3)
            sess.step(3)
            r4=sess.apply_event('spawn_uav',x=520.,y=840.)
            self.assertEqual(r4['uavs'],4)
            self.assertEqual(len(r4['frame']['uavs']),4)
            st4=sess.step(3)
            self.assertEqual(len(st4['frames'][-1]['uavs']),4)
            r5=sess.apply_event('spawn_uav',x=960.,y=640.)
            self.assertEqual(r5['uavs'],5)
            with self.assertRaises(ValueError):
                sess.apply_event('spawn_uav',x=750.,y=750.)

    def test_outage_metrics_and_flex_4presets(self):
        c=Config(users=40,steps=20,enable_3d=True,use_sinr=True,enable_relay=True)
        sc=make_scenario(c,30001,preset='disaster')
        summ,_,_=rollout(c,sc,'greedy',None)
        for key in ('uav_outage_pct','prolonged_user_outage_pct','sos_prolonged_outage_pct'):
            self.assertGreaterEqual(summ[key],0.0)
            self.assertLessEqual(summ[key],100.0)
        for key in ('max_uav_outage_streak','max_user_outage_streak'):
            self.assertGreaterEqual(summ[key],0.0)
            self.assertLessEqual(summ[key],float(c.steps))

        with tempfile.TemporaryDirectory() as d:
            cfg=Config(users=30,steps=10,enable_3d=True,use_sinr=True,smooth_overlap=True,energy_penalty=0.05)
            out=train(cfg,'ppo_flex',7,Path(d)/'flex4',backend='numpy',device='cpu',validate_every=7)
            self.assertTrue((out/'best'/'metadata.json').is_file())

    def test_physical_channel_fso_norm_conical_beam_and_relay(self):
        c=Config(enable_3d=True,use_sinr=True,realistic_channel=True,beamwidth_deg=90.0,noise_figure_db=9.0)
        fso=FSOModel(c)
        pts=np.array([[750.,750.],[300.,750.],[750.,300.],[1200.,1200.]])
        norms=fso.pdf_norm(pts,[0.5,2.0,5.0,7.5],uav_z=[150.,250.,320.,400.])
        np.testing.assert_allclose(norms,np.ones(4),atol=1e-3)

        env=Environment(c)
        radii=env.uav_radii(np.array([150.,250.,400.]))
        np.testing.assert_allclose(radii,np.array([150.,250.,400.]),atol=1e-6)

        # Kiểm tra độ lợi búp sóng đối xứng (trong búp vs ngoài búp) và nhiễu SINR khi 2 UAV trùng búp
        u_in=np.array([[750.,750.]])
        u_out=np.array([[1200.,750.]])  # ngoài búp 250m của UAV tại (750,750,250)
        node=np.array([[750.,750.,250.]])
        r_in=rf_rates(u_in,node,200,use_sinr=True,realistic_channel=True,beamwidth_deg=90.,noise_figure_db=9.)[0,0]
        r_out=rf_rates(u_out,node,200,use_sinr=True,realistic_channel=True,beamwidth_deg=90.,noise_figure_db=9.)[0,0]
        self.assertGreater(r_in,r_out)

        two_overlap=np.array([[750.,750.,250.],[760.,750.,250.]])
        r_sinr=rf_rates(u_in,two_overlap,200,use_sinr=True,realistic_channel=True,beamwidth_deg=90.,noise_figure_db=9.)[0,0]
        self.assertLess(r_sinr,r_in)

        caps=[relay_fso_capacity(d) for d in (150.,350.,600.,950.)]
        self.assertTrue(all(0.0<=v<=1.8e9 for v in caps))
        self.assertTrue(all(caps[i]>=caps[i+1] for i in range(len(caps)-1)))
        self.assertGreater(caps[1],caps[-1])

    def test_d3qn_3d_discrete_actions_obs_and_roundtrip(self):
        c2d=Config(steps=4,users=20,enable_3d=False)
        env2d=Environment(c2d)
        env2d.reset(make_scenario(c2d,1234))
        with self.assertRaises(ValueError):
            env2d.move_3d(env2d.uav_xy,env2d.uav_z,np.array([5,4,6]))

        c3d=Config(steps=6,users=25,enable_3d=True,use_sinr=True,smooth_overlap=True,realistic_channel=True,beamwidth_deg=70.0,
                   batch_size=4,warmup_steps=4,replay_size=30,train_every=1,target_every=2,hidden=(16,),epsilon_decay_steps=12,fault_prob=0.5)
        env3d=Environment(c3d)
        sc3d=make_scenario(c3d,1235)
        env3d.reset(sc3d)
        obs3d=env3d.observation_3d()
        self.assertEqual(obs3d.shape,(c3d.uavs,154))
        new_xy,new_z=env3d.move_3d(env3d.uav_xy,env3d.uav_z,np.array([5,6,4]))
        np.testing.assert_allclose(new_xy,env3d.uav_xy)
        np.testing.assert_allclose(new_z,[c3d.uav_altitude_m+c3d.move_z_m,c3d.uav_altitude_m-c3d.move_z_m,c3d.uav_altitude_m])
        env3d.set_uav_alive(1,False)
        obs_fault=env3d.observation_3d()
        self.assertEqual(obs_fault[0,6+3],1.0)
        self.assertEqual(obs_fault[0,6+4],0.0)

        with tempfile.TemporaryDirectory() as d:
            out=train(c3d,'d3qn',3,Path(d)/'d3qn3d','numpy','cpu',validate_every=3,shared_network=True)
            loaded,meta=load_any_agent(out/'latest')
            self.assertEqual(meta['action_dim'],7)
            self.assertEqual(meta['obs_mode'],'3d')
            self.assertEqual(meta['dims'][-1],7)
            self.assertEqual(meta['dims'][0],154)
            self.assertTrue(meta['shared_network'])
            summ,_,frames=rollout(c3d,make_scenario(c3d,20005),'d3qn',loaded)
            self.assertEqual(len(frames),6)
            self.assertTrue(np.isfinite(summ['network_gbps']))
            sess=InteractiveSession(c3d,30001,6,'d3qn',{'d3qn':(loaded,meta)})
            res=sess.step(2)
            self.assertEqual(res['step'],2)


if __name__=='__main__':unittest.main()

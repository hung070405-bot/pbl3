import unittest
import tempfile
from pathlib import Path
import importlib.util
import numpy as np
from ntn.config import Config
from ntn.physics import FSOModel,rf_rates
from ntn.environment import Environment,make_scenario
from ntn.network import NumpyNetwork
from ntn.agent import Agent,td_targets,ReplayBuffer
from ntn.experiment import train,rollout
from ntn.server import InteractiveSession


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


if __name__=='__main__':unittest.main()

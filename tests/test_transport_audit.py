"""Independent checks of audit masking and the sampled-action likelihood ratio."""

import unittest
import numpy as np
import jax.numpy as jnp
from scipy.stats import multivariate_normal

from crazyflow_experiments.cooperative_transport.audit import summarize
from crazyflow_experiments.cooperative_transport.mappo import normal_logprob
from crazyflow_experiments.cooperative_transport.model import load_config
from crazyflow_experiments.cooperative_transport.train import TRAIN_CONFIG


class AuditContracts(unittest.TestCase):
    def test_first_episode_return_does_not_include_autoreset_rewards(self):
        cfg=load_config(TRAIN_CONFIG)
        cfg['mappo']['gamma']=.9
        reward=np.array([[1.,3.],[2.,4.],[100.,5.],[100.,6.]],dtype=np.float32)
        active=np.array([[1,1],[1,1],[0,1],[0,1]],dtype=bool)
        done=np.array([[0,0],[1,0],[0,0],[0,1]],dtype=bool)
        values=np.array([[2.8,15.024],[2.,13.36],[0.,10.4],[0.,6.]],dtype=np.float32)*.01
        zeros=np.zeros_like(reward)
        trace=dict(active=active,done=done,reward=reward,value=values,next_value=zeros,
            initial_distance=zeros,distance=zeros,speed=zeros,held=zeros,
            components=np.stack((reward,zeros,zeros,zeros),-1),
            success=done,crash=np.zeros_like(done),timeout=np.zeros_like(done),invalid=np.zeros_like(done),
            failure_flags=np.zeros((4,2,4),bool),payload_velocity=np.zeros((4,2,3)),closing_speed=zeros,
            applied=np.zeros((4,2,2,3)),motor_saturated=zeros,
            positions=np.full((4,2,3,3),.5))
        result=summarize(trace,cfg)
        self.assertAlmostEqual(result['mean_return'],10.5)
        self.assertAlmostEqual(result['mean_discounted_return'],(2.8+15.024)/2,places=5)
        self.assertAlmostEqual(result['critic_mc_explained_variance'],1.,places=6)
        self.assertLess(result['critic_mc_rmse'],1e-5)
        self.assertEqual(result['max_reward_component_sum_error'],0.)

    def test_raw_normal_ratio_matches_squashed_filtered_density_ratio(self):
        raw=np.array([.3,-.4,.2])
        old_mean=np.array([.1,-.2,.3]);new_mean=np.array([.15,-.18,.31])
        old_std=np.array([.2,.3,.1]);new_std=np.array([.21,.28,.12])
        alpha=.2
        logjac=np.log(alpha*(1-np.tanh(raw)**2)).sum()
        expected=(multivariate_normal.logpdf(raw,new_mean,np.diag(new_std**2))-logjac)-(
            multivariate_normal.logpdf(raw,old_mean,np.diag(old_std**2))-logjac)
        actual=normal_logprob(jnp.asarray(raw),jnp.asarray(new_mean),jnp.log(jnp.asarray(new_std)))-normal_logprob(
            jnp.asarray(raw),jnp.asarray(old_mean),jnp.log(jnp.asarray(old_std)))
        self.assertAlmostEqual(float(actual),float(expected),places=5)


if __name__=='__main__':
    unittest.main()

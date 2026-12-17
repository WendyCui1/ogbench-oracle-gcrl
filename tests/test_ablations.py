"""Contracts for the two-environment state_q1 ablations."""

import unittest

import jax
import numpy as np
from agents.ablations import AblationAgent, get_config
from agents.dynamics import PredictiveFQL
from agents.dynamics import get_config as original
from utils.datasets import Dataset, GCDataset

HUM = 'humanoidmaze-medium-navigate-oraclerep-v0'
PUZZLE = 'puzzle-3x3-play-oraclerep-v0'


def fixture(name, task=HUM):
    cfg = get_config(f'{name},{task}')
    cfg.update(
        {
            'hidden_dim': 8,
            'num_heads': 2,
            'num_layers': 1,
            'num_latents': 3,
            'actor_hidden_dims': (16,),
            'state_bins': 8,
        }
    )
    rng = np.random.default_rng(2)
    valid = np.ones(32, 'f')
    valid[-1] = 0
    dataset = Dataset.create(
        observations=rng.normal(size=(32, 14)).astype('f'),
        actions=rng.uniform(-1, 1, size=(32, 4)).astype('f'),
        oracle_reps=rng.integers(2, size=(32, 9 if task == PUZZLE else 2)).astype('f'),
        valids=valid,
        terminals=np.maximum(1 - valid, 1 - np.roll(valid, -1)),
    )
    np.random.seed(10)
    b = GCDataset(dataset, cfg).sample(4, idxs=np.arange(4))
    agent = AblationAgent.create(0, b['observations'], b['actions'], cfg, training_dataset=dataset)
    return agent, b, dataset


class Ablations(unittest.TestCase):
    def test_environment_specific_protocol(self):
        for env, gamma, alpha in [(HUM, 0.995, 0.1), (PUZZLE, 0.99, 3.0)]:
            for i in range(8):
                c = get_config(f'e{i},{env}')
                self.assertEqual(c.discount, gamma)
                self.assertEqual(c.inverse_weight, 1.0 if i in (4, 5) else 0.1)
                self.assertEqual(c.value_p_trajgoal, 1.0 if i in (3, 4, 7) else 0.5)
                self.assertEqual((c.actor_p_trajgoal, c.actor_geom_sample), (1.0, False))
                if i == 2:
                    self.assertEqual(c.bc_coef, alpha)

    def test_e0_matches_state_q1(self):
        a, b, ds = fixture('e0')
        cfg = original('state_q1')
        for k in ('hidden_dim', 'num_heads', 'num_layers', 'num_latents', 'actor_hidden_dims', 'state_bins'):
            cfg[k] = a.config[k]
        ref = PredictiveFQL.create(0, b['observations'], b['actions'], cfg, training_dataset=ds)
        for agent in (a, ref):
            self.assertEqual(agent.config['targets'], ('critic',))
        np.testing.assert_allclose(a.total_loss(b, None)[0], ref.total_loss(b, None)[0], rtol=1e-5)
        new, _ = a.update(b)
        expected, _ = ref.update(b)
        for x, y in zip(jax.tree.leaves(new.network.params), jax.tree.leaves(expected.network.params), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-6)

    def test_crl_has_no_goal_leakage_or_td_bootstrap(self):
        for name in ('e3', 'e7'):
            a, b, _ = fixture(name, PUZZLE)
            self.assertNotIn('modules_target_critic', a.network.params)

            def forward(g, a=a, b=b):
                x = np.concatenate((b['observations'], g), -1)
                return a.network.select('critic')(x, b['actions'], x)

            (phi, psi), fwd, inv = forward(b['value_goals'])
            (p, s), f, i = forward(1 - b['value_goals'])
            for x, y in [(phi, p), (fwd, f), (inv, i)]:
                np.testing.assert_array_equal(x, y)
            self.assertFalse(np.allclose(psi, s))
            scores = phi @ psi.T / np.sqrt(phi.shape[-1])
            expected = np.mean(np.logaddexp(0, scores) - np.eye(4) * scores)
            np.testing.assert_allclose(a.total_loss(b, None)[1]['crl'], expected, rtol=1e-5)

    def test_agents_train_and_log_shared_gradients(self):
        for i in range(8):
            with self.subTest(i=i):
                a, b, _ = fixture(f'e{i}', PUZZLE)
                self.assertEqual(b['value_goals'].shape, (4, 9))
                g = a.gradients(b)
                for key in ('value_l2', 'fwd_l2', 'inv_l2', 'aux_over_value'):
                    self.assertGreater(float(g['grad/' + key]), 0)
                np.testing.assert_allclose(
                    g['grad/weighted_inv_l2'], g['grad/inv_l2'] * (1 if i in (4, 5) else 0.1), rtol=1e-5
                )
                nxt, info = a.update(b)
                self.assertTrue(np.isfinite(float(info['loss'])))
                act = nxt.sample_actions(b['observations'][0], b['actor_goals'][0], jax.random.PRNGKey(7))
                self.assertEqual(act.shape, (4,))
                self.assertTrue(np.all(np.abs(act) <= 1))

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from agents import agents, gciql
from utils.datasets import Dataset, GCDataset


def fixture():
    # Two trajectories. Rows 6 and 10 are final observations, never actions.
    valid = np.ones(11, np.float32)
    valid[[6, 10]] = 0
    obs = np.arange(319, dtype=np.float32).reshape(11, 29)
    return Dataset.create(
        observations=obs,
        actions=np.zeros((11, 8), np.float32),
        oracle_reps=obs[:, :2] + 100,
        valids=valid,
        terminals=np.maximum(1 - valid, 1 - np.roll(valid, -1)),
    )


class OracleTest(unittest.TestCase):
    def test_goals_follow_official_indices(self):
        data = fixture()
        cfg = gciql.get_config()
        np.random.seed(22)
        official = GCDataset(data, cfg).sample(128)
        cfg.oracle_xy = True
        cfg.horizon = 1
        np.random.seed(22)
        oracle = GCDataset(data, cfg).sample(128)
        for key in ('observations', 'next_observations', 'actions', 'rewards', 'masks'):
            np.testing.assert_array_equal(oracle[key], official[key])
        for key in ('value_goals', 'actor_goals'):
            np.testing.assert_array_equal(oracle[key], official[key][:, :2] + 100)
        np.testing.assert_allclose(oracle['discounts'], cfg.discount * official['masks'])

    def test_four_step(self):
        from utils.oracle import nstep

        data = fixture()
        # Current, next, t+3, boundary t+4, other trajectory, short tail.
        batch = nstep(data, np.array([0, 0, 0, 0, 0, 5]), np.array([0, 1, 3, 4, 7, 7]), np.array([5] * 6), 4, 0.5)
        np.testing.assert_allclose(batch['rewards'], [0, -1, -1.75, -1.875, -1.875, -1])
        np.testing.assert_allclose(batch['discounts'], [0, 0, 0, 0.0625, 0.0625, 0.5])
        np.testing.assert_array_equal(batch['next_observations'][3:], data['observations'][[4, 4, 6]])

    def test_full_training_batches(self):
        from agents import lac, pac_fql, pac_fql_4, scaling_crl

        for module in (scaling_crl, lac, pac_fql, pac_fql_4):
            with self.subTest(method=module.__name__):
                cfg = module.get_config()
                batch = GCDataset(fixture(), cfg).sample(cfg.batch_size)
                self.assertEqual(batch['observations'].shape, (1024, 29))
                self.assertEqual(batch['actor_goals'].shape, (1024, 2))

    def test_pac_pair(self):
        from agents import pac_fql, pac_fql_4

        a, b = pac_fql.get_config(), pac_fql_4.get_config()
        self.assertEqual((a.horizon, b.horizon), (1, 4))
        b.horizon = 1
        b.agent_name = a.agent_name  # registry key, not a training parameter
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_distribution(self):
        from agents.oracle_common import project

        z = jnp.array([-2.0, -1.0, 0.0])
        p = jnp.array([[0.4, 0.2, 0.4]] * 3)
        actual = project(p, jnp.array([-1.0, 0.0, -2.0]), jnp.array([0.5, 0.0, 0.9]), z)
        np.testing.assert_allclose(actual, [[0.5, 0.5, 0], [0, 0, 1], [1, 0, 0]], atol=1e-6)

    def test_registered(self):
        self.assertTrue({'scaling_crl', 'lac', 'pac_fql', 'pac_fql_4'} <= set(agents))


class AgentTest(unittest.TestCase):
    def test_update_and_policy(self):
        from agents import lac, pac_fql, pac_fql_4, scaling_crl

        pair = []
        for module in (scaling_crl, lac, pac_fql, pac_fql_4):
            with self.subTest(module=module.__name__):
                cfg = module.get_config()
                np.random.seed(0)
                data = GCDataset(fixture(), cfg)
                batch = data.sample(8)
                agent = agents[cfg.agent_name].create(0, batch['observations'][:1], batch['actions'][:1], cfg)
                if module in (pac_fql, pac_fql_4):
                    pair.append((agent, batch))
                updated, stats = agent.update(batch)
                self.assertTrue(np.isfinite(list(stats.values())).all())
                self.assertGreater(float(stats['grad/norm']), 0)

                def act(g, updated=updated):
                    return updated.sample_actions(
                        np.zeros(29, 'f'), np.array(g, 'f'), seed=jax.random.PRNGKey(42), temperature=0.0
                    )

                self.assertEqual(act([1, 2]).shape, (8,))
                self.assertFalse(np.array_equal(act([1, 2]), act([20, 30])))
        self.assertEqual(len(pair), 2)
        for field in ('observations', 'actions', 'actor_goals', 'value_goals'):
            np.testing.assert_array_equal(pair[0][1][field], pair[1][1][field])
        self.assertFalse(np.array_equal(pair[0][1]['discounts'], pair[1][1]['discounts']))
        for a, b in zip(*(jax.tree.leaves(item[0].network.params) for item in pair), strict=True):
            np.testing.assert_array_equal(a, b)

import unittest

import numpy as np

import ogbench


class ProtocolTest(unittest.TestCase):
    def test_oracle_evaluation(self):
        env = ogbench.make_env_and_datasets('antmaze-giant-navigate-oraclerep-v0', env_only=True)
        self.addCleanup(env.close)
        self.assertEqual(len(env.unwrapped.task_infos), 5)
        for task in range(1, 6):
            goals = []
            for seed in (0, 1):
                np.random.seed(seed)
                obs, info = env.reset(seed=seed, options={'task_id': task})
                self.assertEqual(obs.shape, (29,))
                np.testing.assert_array_equal(info['goal'], env.unwrapped.cur_goal_xy)
                goals.append(info['goal'])
            self.assertFalse(np.array_equal(*goals))

    def test_summary(self):
        from oracle import final_score

        self.assertAlmostEqual(final_score({1: 1.0, 700000: 1.0, 800000: 0.1, 900000: 0.2, 1000000: 0.3}), 0.2)
        with self.assertRaises(ValueError):
            final_score({800000: 0.1, 1000000: 0.3})

    def test_invalid_metric(self):
        from oracle import final_score

        with self.assertRaises(ValueError):
            final_score({800000: 0.0, 900000: float('nan'), 1000000: 1.0})

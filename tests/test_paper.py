import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ANT = 'antmaze-giant-navigate-oraclerep-v0'
HUM = 'humanoidmaze-medium-navigate-oraclerep-v0'
METHODS = ('crl', 'iql', 'trl', 'dcrl')


class PaperTests(unittest.TestCase):
    def test_launch_matrix(self):
        def commands(group):
            return subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / 'oracle.py'),
                    group,
                    '--dry-run',
                    '--env',
                    'both',
                ],
                text=True,
            ).splitlines()

        new = commands('new')
        self.assertEqual(len(new), 8)
        for task in [ANT, HUM]:
            for method in METHODS:
                (match,) = [cmd for cmd in new if f'--env_name={task} ' in cmd and f'--run_group={method} ' in cmd]
                for flag in (
                    '--eval_interval=100000',
                    '--save_interval=100000',
                    '--eval_episodes=50',
                    '--train_steps=1000000',
                    '--seed=0',
                ):
                    self.assertIn(flag, match)
        self.assertEqual(sorted(commands('matrix')), sorted(new + commands('all')))

    def test_gpu_plan(self):
        script = Path(__file__).resolve().parents[1] / 'run_new_8gpu.sh'
        lines = subprocess.check_output(['bash', str(script), '--dry-run'], text=True).splitlines()
        self.assertEqual(len(lines), 8)
        for i, line in enumerate(lines):
            env = 'antmaze' if i < 4 else 'humanoidmaze'
            self.assertIn(f'CUDA_VISIBLE_DEVICES={i} python oracle.py {METHODS[i % 4]} --env {env} ', line)

    def test_settings(self):
        from agents.references import get_config

        for task, alpha in [(ANT, 0.7), (HUM, 0.1)]:
            for method in METHODS:
                cfg = get_config(f'{method},{task}')
                self.assertEqual(cfg.batch_size, 1024)
                self.assertEqual(cfg.discount, 0.995)
                self.assertEqual(cfg.actor_hidden_dims, (512,) * 3)
                self.assertEqual(cfg.value_hidden_dims, (512,) * 3)
                self.assertFalse(cfg.dataset.actor_geom_sample)
                self.assertEqual(cfg.dataset.actor_p_trajgoal, 1.0)
                if method in ('trl', 'dcrl'):
                    self.assertEqual(cfg.pe_type, 'rpg')
                    self.assertEqual(cfg.rpg.alpha, alpha)
                    self.assertEqual(cfg.expectile, 0.7)
                    self.assertEqual(cfg.oracle_distill, method == 'trl')
                if method == 'dcrl':
                    self.assertTrue(cfg.use_oracle_rep_goals)
                    self.assertEqual(cfg.dataset.n_slots, 128)
                    self.assertEqual(cfg.dataset.distill_n_step, 25)
                    self.assertEqual(cfg.ensemble_op, 'mean')
                if method in ('crl', 'trl'):
                    self.assertTrue(cfg.dataset.value_geom_sample)
                    self.assertEqual(cfg.dataset.value_p_trajgoal, 1.0)
                if method == 'iql':
                    self.assertTrue(cfg.dataset.value_geom_sample)
                    self.assertEqual(cfg.dataset.value_p_curgoal, 0.2)
                    self.assertEqual(cfg.alpha, 0.3 if task == ANT else 0.1)

    def test_sample_and_train(self):
        import jax
        from agents.references import build_dataset, create_agent, get_config, log_metrics

        for method in METHODS:
            with self.subTest(method=method):
                cfg = get_config(f'{method},{ANT}')
                rng = np.random.default_rng(5)
                obs = rng.normal(size=(802, 29)).astype('f')
                terminals = np.zeros(len(obs), 'f')
                terminals[[399, 400, 800, 801]] = 1
                valid = np.ones(len(obs), 'f')
                valid[[400, 801]] = 0
                data = {
                    'observations': obs,
                    'oracle_reps': obs[:, :2],
                    'terminals': terminals,
                    'valids': valid,
                    'actions': np.ones((len(obs), 8), 'f'),
                }
                np.random.seed(0)
                sampler = build_dataset(data, cfg)
                initial = sampler.sample(1)
                agent = create_agent(0, initial, cfg)
                batch = sampler.sample(64)
                self.assertEqual(batch['actor_goals'].shape, (64, 2))
                self.assertEqual(batch['value_goals'].shape, (64, 2))
                self.assertLess(batch['actions'].max(), 1.0)
                if method == 'trl':
                    self.assertEqual(batch['value_goal_observations'].shape, (64, 29))
                    self.assertTrue(np.all(batch['value_offsets'] > 0))
                    self.assertIn('modules_oracle_critic', agent.network.params)
                if method == 'dcrl':
                    self.assertEqual(batch['distill_goals'].shape, (64, 2))
                    self.assertNotIn('modules_oracle_critic', agent.network.params)
                after, info = agent.update(batch)
                for value in info.values():
                    self.assertTrue(np.all(np.isfinite(value)))
                logged = log_metrics(info)
                self.assertEqual(info.keys(), logged.keys())
                self.assertTrue(all(np.ndim(x) == 0 for x in logged.values()))
                if method == 'trl':
                    self.assertAlmostEqual(float(logged['critic/q_loss']), float(info['critic/q_loss'].mean()))
                self.assertGreater(float(info['grad/norm']), 0.0)
                action = after.sample_actions(
                    obs[0], batch['actor_goals'][0], seed=jax.random.PRNGKey(0), temperature=0.0
                )
                self.assertEqual(action.shape, (8,))

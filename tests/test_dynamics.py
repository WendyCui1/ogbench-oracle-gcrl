"""Both diagrams must run under the existing Oracle protocol without leaking labels."""

import functools
import operator
import subprocess
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from agents import agents
from oracle_tasks import TASKS

METHODS = tuple(
    f'{layout}_{suffix}'
    for layout in ('shared', 'state')
    for suffix in ('q1', 'q4', 'c51_1', 'c51_4', 'c201_1', 'c201_4')
)


class DynamicsTest(unittest.TestCase):
    def test_launcher(self):
        root = Path(__file__).resolve().parents[1]

        def launch(group):
            return subprocess.check_output(
                [sys.executable, str(root / 'oracle.py'), group, '--env', 'both', '--dry-run'], text=True
            ).splitlines()

        self.assertTrue(set(METHODS) <= set(agents))
        jobs = launch('dynamics')
        self.assertEqual(len(jobs), 24)
        rounds = [launch(key) for key in ('dyn_q', 'dyn_c51', 'dyn_c201')]
        self.assertEqual([len(group) for group in rounds], [8, 8, 8])
        self.assertEqual(sorted(jobs), sorted(functools.reduce(operator.iadd, rounds, [])))
        for env in TASKS.values():
            for method in METHODS:
                (job,) = [c for c in jobs if f'--env_name={env} ' in c and f'--run_group={method} ' in c]
                for flag in [
                    f'--agent=agents/dynamics.py:{method}',
                    '--train_steps=1000000',
                    '--eval_interval=100000',
                    '--eval_episodes=50',
                    '--eval_tasks=5',
                    '--seed=0',
                ]:
                    self.assertIn(flag, job)
        self.assertEqual(len(launch('matrix')), 16)
        self.assertEqual(sorted(launch('combined')), sorted(jobs + launch('matrix')))

    def test_distinct_successors(self):
        from agents.dynamics import get_config
        from utils.datasets import Dataset, GCDataset

        obs = np.arange(11 * 29, dtype=np.float32).reshape(11, 29)
        valid = np.ones(11, 'f')
        valid[[6, 10]] = 0
        data = Dataset.create(
            observations=obs,
            actions=np.zeros((11, 8), 'f'),
            oracle_reps=obs[:, :2],
            valids=valid,
            terminals=np.maximum(1 - valid, 1 - np.roll(valid, -1)),
        )
        for suffix in ('q4', 'c51_1'):
            cfg = get_config('shared_' + suffix)
            indices = np.array([0, 4, 5, 7, 9])
            b = GCDataset(data, cfg).sample(len(indices), idxs=indices)
            np.testing.assert_array_equal(b['dynamics_next'], obs[indices + 1])
            end = np.array([4, 6, 6, 10, 10]) if cfg.horizon == 4 else indices + 1
            np.testing.assert_array_equal(b['next_observations'], obs[end])
            self.assertEqual(b['value_goals'].shape, (5, 2))

    def test_head_isolation_and_sharing(self):
        from agents.dynamics import DynamicsCritic

        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 31)).astype('f')
        a = rng.normal(size=(3, 8)).astype('f')
        nx = rng.normal(size=(3, 31)).astype('f')
        for layout in ('shared', 'state'):
            with self.subTest(layout=layout):
                model = DynamicsCritic(layout, 16, 2, 2, 32, 51, 16)
                params = model.init(jax.random.PRNGKey(1), x, a, nx)['params']

                def predict(p, action=a, future=nx, model=model):
                    return model.apply({'params': p}, x, action, future)

                v, f, inv = predict(params)
                self.assertEqual(v.shape, (3, 51))
                self.assertEqual(f.shape, (3, 29, 16))
                self.assertEqual(inv.shape, (3, 16))
                np.testing.assert_array_equal(model.apply({'params': params}, x, a), v)
                v2, f2, inv2 = predict(params, future=nx[::-1])
                np.testing.assert_array_equal(v, v2)
                np.testing.assert_array_equal(f, f2)
                self.assertFalse(np.allclose(inv, inv2))
                va, fa, ia = predict(params, action=a[::-1])
                np.testing.assert_array_equal(inv, ia)
                self.assertFalse(np.allclose(v, va))
                self.assertFalse(np.allclose(f, fa))

                def probes(p):
                    return jnp.stack([jnp.square(z).mean() for z in predict(p)])

                _, pullback = jax.vjp(probes, params)
                for i, head in enumerate(('value', 'forward', 'inverse')):
                    (grad,) = pullback(jnp.eye(3)[i])
                    paths = {k for k, h in grad.items() if any(np.any(g) for g in jax.tree.leaves(h))}
                    expected = {'encoder', 'transformer', head}
                    if i != 2:
                        expected.add('action_encoder')
                    if layout == 'state':
                        expected.update(('inverse_read', 'inverse_norm') if i == 2 else ('action_read', 'action_norm'))
                    self.assertEqual(paths, expected)

    def test_batch_and_head_settings(self):
        from agents.dynamics import get_config

        for method in METHODS:
            config = get_config(method)
            self.assertEqual(config.horizon, int(method[-1]))
            self.assertEqual(config.batch_size, 1024)
            self.assertEqual(config.discount, 0.995)
            self.assertEqual(config.num_atoms, 201 if 'c201' in method else (51 if 'c51' in method else 1))
            self.assertEqual(config.num_latents, 32 if method.startswith('state') else 0)
            self.assertEqual(config.layout, method.split('_')[0])

    def test_delta_quantiles_ignore_resets_and_keep_last_actions(self):
        from agents.dynamics import fit_delta_edges
        from utils.datasets import Dataset

        # Valid deltas [1, -2], [3, -4], [5, -6], [7, -8]. Never connect rows 2 and 3.
        obs = np.array([[0, 0], [1, -2], [4, -6], [100, 200], [105, 194], [112, 186]], dtype='f')
        valid = np.array([1, 1, 0, 1, 1, 0], dtype='f')
        compact = Dataset.create(observations=obs, valids=valid)
        indices = np.flatnonzero(valid)
        explicit = Dataset.create(observations=obs[indices], next_observations=obs[indices + 1])
        for data in (compact, explicit):
            np.testing.assert_array_equal(fit_delta_edges(data, 2), [[4], [-5]])
        with self.assertRaises(ValueError):
            fit_delta_edges(Dataset.create(observations=obs), 2)

    def test_joint_loss_uses_one_step_deltas_and_preserves_weights(self):
        from agents.dynamics import PredictiveFQL, get_config
        from agents.oracle_common import condition
        from utils.datasets import Dataset

        cfg = get_config('shared_c51_4')
        cfg.update({'hidden_dim': 8, 'actor_hidden_dims': (16,), 'state_bins': 8})
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(4, 29)).astype('f')
        actions = rng.uniform(-1, 1, size=(4, 8)).astype('f')
        data = Dataset.create(observations=obs, valids=np.array([1, 1, 1, 0]))
        agent = PredictiveFQL.create(0, obs, actions, cfg, training_dataset=data)
        batch = {
            'observations': obs,
            'actions': actions,
            'value_goals': obs[:, :2],
            'actor_goals': obs[::-1, :2],
            'next_observations': obs[::-1],
            'dynamics_next': np.roll(obs, -1, axis=0),
            'rewards': np.zeros(4, 'f'),
            'discounts': np.zeros(4, 'f'),
        }
        total, metrics = agent.total_loss(batch, agent.network.params)
        # Compute the supervision independently, using the physical next state, never the TD successor.
        x = condition(obs, batch['value_goals'])
        nx = condition(batch['dynamics_next'], batch['value_goals'])
        _, logits, _ = agent.network.select('critic')(x, actions, nx)
        boundaries = np.quantile(np.diff(obs, axis=0), np.arange(1, 8) / 8, axis=0).T.astype('f')
        np.testing.assert_array_equal(agent.delta_edges, boundaries)
        delta = batch['dynamics_next'] - obs
        labels = (delta[..., None] > boundaries).sum(axis=-1)
        ce = -np.take_along_axis(np.asarray(jax.nn.log_softmax(logits)), labels[..., None], axis=-1).mean()
        np.testing.assert_allclose(metrics['forward_ce'], ce, rtol=1e-5)
        policy = metrics['flow_loss'] + 10 * metrics['distill'] - metrics['q']
        expected = metrics['td'] + metrics['forward_ce'] + 0.1 * metrics['inverse_nll']
        np.testing.assert_allclose(total - policy, expected, rtol=1e-5)

    def test_losses(self):
        from agents.dynamics import PredictiveFQL, auxiliary_losses, fit_edges, get_config
        from flax.core import FrozenDict

        edges = fit_edges(np.array([[-10.0, 0.0], [10.0, 2.0]]), 2)
        np.testing.assert_array_equal(edges, [[0.0], [1.0]])
        f, i = auxiliary_losses(
            jnp.array([[[4.0, 0.0], [0.0, 4.0]]]), jnp.zeros((1, 4)), jnp.array([[-1.0, 1.5]]), jnp.zeros((1, 2)), edges
        )
        self.assertAlmostEqual(float(f), np.log1p(np.exp(-4)), places=5)
        self.assertAlmostEqual(float(i), 0.5 * np.log(2 * np.pi), places=5)
        a = PredictiveFQL(None, None, FrozenDict(get_config('shared_q4')), edges)
        current = jnp.array([[-3.0], [1.0]])
        target = jnp.array([[-2.0], [5.0]])
        r, g = jnp.array([-1.0, 0.0]), jnp.array([0.5, 0.0])
        self.assertEqual(float(a.td_loss(current, target, r, g)), 1.0)
        np.testing.assert_array_equal(jax.grad(a.td_loss, argnums=1)(current, target, r, g), 0.0)
        for n in (51, 201):
            a = a.replace(config=FrozenDict(get_config(f'state_c{n}_1')))
            pred = jnp.zeros((1, n)).at[0, 0].set(5.0)
            target = jnp.full((1, n), -100.0).at[0, 0].set(0.0)
            loss = a.td_loss(pred, target, jnp.array([-1.0]), jnp.array([0.995]))
            self.assertAlmostEqual(float(loss), float(-jax.nn.log_softmax(pred)[0, 0]), places=5)
            self.assertAlmostEqual(float(a.action_value(target)[0]), -200.0, places=4)
            np.testing.assert_array_equal(jax.grad(a.td_loss, argnums=1)(pred, target, r[:1], g[:1]), 0.0)

    def test_eight_gpu_schedule(self):
        script = Path(__file__).resolve().parents[1] / 'run_dynamics_8gpu.sh'
        plan = subprocess.check_output(['bash', str(script), '--dry-run'], text=True).splitlines()
        self.assertEqual(len(plan), 24)
        for i, line in enumerate(plan):
            self.assertTrue(line.startswith(f'CUDA_VISIBLE_DEVICES={i % 8} '))
        for method in METHODS:
            for task in TASKS:
                self.assertEqual(sum(f' {method} --env {task} ' in line for line in plan), 1)

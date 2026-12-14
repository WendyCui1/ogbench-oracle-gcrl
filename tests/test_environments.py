import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from agents.oracle_common import condition
from agents.pac_fql import get_config
from utils.datasets import Dataset, GCDataset

import ogbench

HUM = 'humanoidmaze-medium-navigate-oraclerep-v0'
ANT = 'antmaze-giant-navigate-oraclerep-v0'


def launch(*args):
    return subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve().parents[1] / 'oracle.py'), *args], text=True
    )


class Environments(unittest.TestCase):
    def test_same_four_jobs(self):
        commands = launch('--env', 'both', '--dry-run').splitlines()
        self.assertEqual(len(commands), 8)
        for method in ('scaling_crl', 'lac', 'pac_fql', 'pac_fql_4'):
            pair = [line for line in commands if f'--agent=agents/{method}.py' in line]
            self.assertEqual(len(pair), 2)
            a, b = pair
            self.assertIn(f'--env_name={ANT}', a)
            self.assertIn(f'--env_name={HUM}', b)
            self.assertNotEqual(a.split('--save_dir=')[1], b.split('--save_dir=')[1])
            self.assertEqual(a.split('--save_dir=')[0].replace(ANT, HUM), b.split('--save_dir=')[0])
            self.assertEqual(a.split('--eval_tasks=')[1], b.split('--eval_tasks=')[1])
            for opt in ('--train_steps=1000000', '--eval_interval=100000', '--eval_episodes=50', '--seed=0'):
                self.assertIn(opt, b)

    def test_humanoid_shapes(self):
        env = ogbench.make_env_and_datasets(HUM, env_only=True)
        self.addCleanup(env.close)
        self.assertEqual(env.spec.max_episode_steps, 2000)
        for i in range(1, 6):
            obs, info = env.reset(seed=0, options={'task_id': i})
            self.assertEqual(condition(obs, info['goal']).shape, (71,))
            self.assertEqual(env.action_space.shape, (21,))
        data = Dataset.create(
            observations=np.stack([obs, obs, obs]),
            actions=np.zeros((3, 21)),
            oracle_reps=np.tile(info['goal'], (3, 1)),
            terminals=np.array([0, 1, 1]),
            valids=np.array([1, 1, 0]),
        )
        batch = GCDataset(data, get_config()).sample(6)
        self.assertEqual(batch['value_goals'].shape, (6, 2))
        self.assertEqual(batch['observations'].shape, (6, 69))

    def test_intermediate_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'oracle-1m/OGBench/lac/sd000_x'
            path.mkdir(parents=True)
            header = ','.join(f'evaluation/task{i}_success' for i in range(1, 6))
            (path / 'eval.csv').write_text(
                header
                + ',evaluation/overall_success,step\n0,0,0,0,0,0,1\n0,0,.1,.2,.2,.1,100000\n.2,.2,.2,.2,.2,.2,200000\n'
            )
            out = launch('--output', tmp, '--progress', '--env', 'both')
            self.assertIn('100k', out)
            self.assertIn('10.00%', out)
            self.assertIn('20.00%', out)
            self.assertIn(HUM, out)
            self.assertFalse((path.parents[2] / 'lac.json').exists())

    def test_live_rates_ignore_csv_step(self):
        from impls.oracle_tasks import format_rates

        rates = {'evaluation/task1_success': 0.42, 'evaluation/overall_success': 0.38, 'step': 100000}
        self.assertEqual(format_rates(rates), 'task1_success=42.00% overall_success=38.00%')

    def test_progress_all_16_jobs(self):
        names = ['scaling_crl', 'lac', 'pac_fql', 'pac_fql_4', 'crl', 'iql', 'trl', 'dcrl']
        header = ','.join(f'evaluation/task{i}_success' for i in range(1, 6))
        with tempfile.TemporaryDirectory() as tmp:
            expected = []
            for env_index, env in enumerate((ANT, HUM)):
                base = Path(tmp) if env == ANT else Path(tmp) / HUM
                expected.extend([[env], ['step', *names]])
                for index, name in enumerate(names):
                    path = base / 'oracle-1m/OGBench' / name / 'sd000_x'
                    path.mkdir(parents=True)
                    with (path / 'eval.csv').open('w') as f:
                        print(header + ',evaluation/overall_success,step', file=f)
                        print('0,0,0,0,0,0,1', file=f)
                        for k in range(1, 11):
                            rate = (env_index * 40 + 2 * index + 2 * k) / 100
                            print((f'{rate},' * 6) + str(100000 * k), file=f)
                for k in range(1, 11):
                    rates = [f'{env_index * 40 + 2 * i + 2 * k}.00%' for i in range(8)]
                    expected.append([f'{100 * k}k', *rates])
            out = launch('matrix', '--output', tmp, '--env', 'both', '--progress')
            self.assertEqual([row.split() for row in out.splitlines()], expected)

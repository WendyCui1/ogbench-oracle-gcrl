import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUZZLE = 'puzzle-3x3-play-oraclerep-v0'


def flags(path, task, name, seed=0):
    (path / 'flags.json').write_text(
        json.dumps(
            {
                'seed': seed,
                'eval_episodes': 50,
                'eval_tasks': 5,
                'env_name': task,
                'run_group': name,
                'agent': {'agent_name': name, 'ablation_task': task, 'batch_size': 1024},
            }
        )
    )


def command(*args):
    return subprocess.run(
        [sys.executable, 'oracle.py', 'ablations', *args], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout


class AblationRuns(unittest.TestCase):
    def test_launcher_covers_only_humanoid_and_puzzle(self):
        rows = command('--dry-run').splitlines()
        self.assertEqual(len(rows), 16)
        for task in ['humanoidmaze-medium-navigate-oraclerep-v0', PUZZLE]:
            for i in range(8):
                (row,) = [line for line in rows if f'--agent=agents/ablations.py:e{i},{task} ' in line]
                self.assertIn('--seed=0', row)
                self.assertIn('--eval_episodes=50', row)
                self.assertIn('--eval_interval=100000', row)
                self.assertIn('--train_steps=1000000', row)
        with self.assertRaises(subprocess.CalledProcessError):
            command('--env', 'antmaze', '--dry-run')

    def test_partial_exports_keep_all_five_tasks(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / PUZZLE / 'oracle-1m/OGBench/e1/sd000_x'
            path.mkdir(parents=True)
            flags(path, PUZZLE, 'e1')
            header = ','.join(f'evaluation/task{i}_success' for i in range(1, 6))
            (path / 'eval.csv').write_text(
                header + ',evaluation/overall_success,step\n0,0,0,0,0,0,1\n0,.02,.04,.06,.08,.04,100000\n'
            )
            command('--output', root, '--progress')
            with (Path(root) / 'ablations-success-every-100k.csv').open() as f:
                (row,) = list(csv.DictReader(f))
            self.assertEqual(float(row['task5_percent']), 8.0)
            self.assertEqual(float(row['success_rate_percent']), 4.0)
            self.assertEqual(row['method'], 'e1')
            with self.assertRaises(subprocess.CalledProcessError):
                command('--output', root, '--summary-only')

    def test_rejects_mismatched_run_or_seed(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / PUZZLE / 'oracle-1m/OGBench/e0/sd000_x'
            path.mkdir(parents=True)
            flags(path, PUZZLE, 'e0', seed=1)
            (path / 'eval.csv').write_text('step\n')
            with self.assertRaises(subprocess.CalledProcessError):
                command('--output', root, '--progress')
            flags(path, PUZZLE, 'e0')
            other = path.with_name('sd000_second')
            other.mkdir()
            (other / 'gradients.csv').write_text('step\n')
            with self.assertRaises(subprocess.CalledProcessError):
                command('--output', root, '--progress')

    def test_two_round_launch_and_complete_summary(self):
        cmds = subprocess.check_output(['bash', 'run_ablations_8gpu.sh', '--dry-run'], cwd=ROOT, text=True).splitlines()
        self.assertEqual(len(cmds), 16)
        for i, line in enumerate(cmds):
            self.assertIn(f'CUDA_VISIBLE_DEVICES={i % 8} python oracle.py e{i % 8} ', line)
            self.assertIn('--env humanoidmaze' if i < 8 else '--env puzzle', line)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for task in ('humanoidmaze-medium-navigate-oraclerep-v0', PUZZLE):
                for i in range(8):
                    path = root / task / 'oracle-1m/OGBench' / f'e{i}/sd000_x'
                    path.mkdir(parents=True)
                    flags(path, task, f'e{i}')
                    header = ','.join(f'evaluation/task{k}_success' for k in range(1, 6))
                    (path / 'eval.csv').write_text(
                        header
                        + ',evaluation/overall_success,step\n0,0,0,0,0,0,1\n'
                        + ''.join(f'0,0,0,0,{j / 10},{j / 50},{j * 100000}\n' for j in range(1, 11))
                    )
                    (path / 'gradients.csv').write_text(
                        'grad/value_l2,grad/fwd_l2,grad/inv_l2,grad/weighted_fwd_l2,grad/weighted_inv_l2,grad/aux_over_value,step\n'
                        + ''.join(f'1,2,3,2,0.3,2.1,{j * 5000}\n' for j in range(201))
                    )
            command('--output', temp, '--summary-only')
            for suffix, count in [('success-every-100k', 160), ('gradients', 3216), ('final', 16)]:
                with (root / f'ablations-{suffix}.csv').open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), count)
            self.assertEqual(float(rows[-1]['task5_percent']), 90.0)
            self.assertEqual(float(rows[-1]['success_rate_percent']), 18.0)
            (path / 'gradients.csv').write_text('grad/value_l2,step\n1,0\n')
            with self.assertRaises(subprocess.CalledProcessError):
                command('--output', temp, '--summary-only')

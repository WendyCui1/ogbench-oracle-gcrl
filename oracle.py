"""Launch OGBench impls/main.py with one locked AntMaze Oracle protocol."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ('scaling_crl', 'lac', 'pac_fql', 'pac_fql_4')
TASK = 'antmaze-giant-navigate-oraclerep-v0'
STEPS = (800000, 900000, 1000000)


def final_score(scores):
    if not all(step in scores for step in STEPS):
        raise ValueError('Missing one or more of 800k, 900k, 1M')
    if any(not 0.0 <= value <= 1.0 for value in scores.values()):
        raise ValueError('Expected finite success rates in [0, 1]')
    return statistics.mean(scores[step] for step in STEPS)


def summarize(base, methods, smoke):
    for name in methods:
        logs = list((base / 'OGBench' / name).glob('*/eval.csv'))
        if len(logs) != 1:
            raise ValueError(f'Expected exactly one eval.csv for {name} in {base}, found {len(logs)}')
        with logs[0].open() as f:
            rows = list(csv.DictReader(f))
        expected = [1, 2] if smoke else [1, *range(100000, 1000001, 100000)]
        if [int(row['step']) for row in rows] != expected:
            raise ValueError(f'{name}: incomplete or duplicate evaluations')
        scores = {}
        for row in rows:
            rates = [float(row[f'evaluation/task{i}_success']) for i in range(1, 6)]
            if any(not 0.0 <= rate <= 1.0 for rate in [*rates, float(row['evaluation/overall_success'])]):
                raise ValueError('Invalid per-task success rate')
            scores[int(row['step'])] = statistics.mean(rates)
            if abs(scores[int(row['step'])] - float(row['evaluation/overall_success'])) > 1e-6:
                raise ValueError('Inconsistent aggregate')
        if smoke:
            print(f'{name}: smoke only, both five-task evaluations complete')
        else:
            result = {'agent': name, 'seed': 0, 'success_by_step': scores, 'final_success': final_score(scores)}
            (base / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
            print(f'{name}: mean success over 800k/900k/1M = {final_score(scores):.2%}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('agent', choices=(*METHODS, 'all'), nargs='?', default='all')
    p.add_argument('--dataset-dir', type=Path, default=Path.home() / '.ogbench/data')
    p.add_argument('--output', type=Path, default=Path('runs'))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--summary-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    methods = METHODS if args.agent == 'all' else [args.agent]
    base = args.output.resolve() / ('smoke' if args.smoke else 'oracle-1m')
    for name in methods:
        if args.summary_only:
            break
        cmd = [
            sys.executable,
            'main.py',
            '--local_csv',
            '--video_episodes=0',
            '--seed=0',
            f'--env_name={TASK}',
            f'--run_group={name}',
            f'--agent=agents/{name}.py',
            f'--dataset_dir={args.dataset_dir.resolve()}',
            f'--save_dir={base}',
            '--eval_tasks=5',
            '--eval_temperature=0',
        ]
        if args.smoke:
            cmd += [
                '--train_steps=2',
                '--eval_interval=2',
                '--save_interval=2',
                '--eval_episodes=1',
                '--log_interval=1',
                '--agent.batch_size=8',
            ]
        else:
            cmd += ['--train_steps=1000000', '--eval_interval=100000', '--save_interval=100000', '--eval_episodes=50']
        print(' '.join(cmd), flush=True)
        if args.dry_run:
            continue
        if (base / 'OGBench' / name).exists():
            raise FileExistsError(f'{name}: choose a new --output to preserve previous runs')
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        subprocess.run(cmd, check=True, env=env, cwd=ROOT / 'impls')
    if not args.dry_run:
        summarize(base, methods, args.smoke)


if __name__ == '__main__':
    main()

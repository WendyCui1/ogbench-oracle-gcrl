"""Launch OGBench Oracle GCRL experiments, or report completed evaluations."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from impls.oracle_tasks import ABLATION_TASKS, ABLATIONS, DYNAMICS, DYNAMICS_HEADS, TASKS

ROOT = Path(__file__).resolve().parent
METHODS = ('scaling_crl', 'lac', 'pac_fql', 'pac_fql_4')
ADDED = ('crl', 'iql', 'trl', 'dcrl')
ROUNDS = {
    f'dyn_{head}': tuple(name for name, (_, n, _) in DYNAMICS.items() if n == atoms)
    for head, atoms in DYNAMICS_HEADS.items()
}
GROUPS = {
    'ablations': ABLATIONS,
    'all': METHODS,
    'new': ADDED,
    'matrix': METHODS + ADDED,
    **ROUNDS,
    'dynamics': tuple(DYNAMICS),
    'combined': METHODS + ADDED + tuple(DYNAMICS),
}
CHECKPOINTS = tuple(range(100000, 1000001, 100000))
STEPS = (800000, 900000, 1000000)


def final_score(scores):
    if not all(step in scores for step in STEPS):
        raise ValueError('Missing one or more of 800k, 900k, 1M')
    if any(not 0.0 <= value <= 1.0 for value in scores.values()):
        raise ValueError('Expected finite success rates in [0, 1]')
    return statistics.mean(scores[step] for step in STEPS)


def summarize(base, methods, smoke, task, progress=False):
    print(task)
    table = {}
    expected = [1, 2] if smoke else [1, *CHECKPOINTS]
    for name in methods:
        logs = list((base / 'OGBench' / name).glob('*/eval.csv'))
        if progress and not logs:
            continue
        if len(logs) != 1:
            raise ValueError(f'Expected exactly one eval.csv for {name} in {base}, found {len(logs)}')
        with logs[0].open() as f:
            rows = list(csv.DictReader(f))
        if progress:
            expected_rows = expected[: len(rows)]
        else:
            expected_rows = expected
        if [int(row['step']) for row in rows] != expected_rows:
            raise ValueError(f'{name}: incomplete or duplicate evaluations')
        scores = {}
        for row in rows:
            rates = [float(row[f'evaluation/task{i}_success']) for i in range(1, 6)]
            if any(not 0.0 <= rate <= 1.0 for rate in [*rates, float(row['evaluation/overall_success'])]):
                raise ValueError('Invalid per-task success rate')
            scores[int(row['step'])] = statistics.mean(rates)
            if abs(scores[int(row['step'])] - float(row['evaluation/overall_success'])) > 1e-6:
                raise ValueError('Inconsistent aggregate')
        table[name] = scores
        if progress:
            continue
        if smoke:
            print(f'{name}: smoke only, both five-task evaluations complete')
        else:
            result = {
                'env_name': task,
                'agent': name,
                'seed': 0,
                'success_by_step': scores,
                'final_success': final_score(scores),
            }
            (base / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
            print(f'{name}: mean success over 800k/900k/1M = {final_score(scores):.2%}')

    if not smoke or progress:
        print(f'{"step":>8}' + ''.join(f'{name:>15}' for name in methods))
        for step in [1, 2] if smoke else CHECKPOINTS:
            label = str(step) if smoke else f'{step // 1000}k'
            row = [table.get(name, {}).get(step) for name in methods]
            print(f'{label:>8}' + ''.join(f'{value:>15.2%}' if value is not None else f'{"—":>15}' for value in row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        'agent',
        choices=(*METHODS, *ADDED, *DYNAMICS, *ABLATIONS, *GROUPS),
        nargs='?',
        default='all',
        help=(
            'all (default): original four, new: CRL/IQL/TRL/DCRL, matrix: original eight, '
            'dynamics: 12 predictive variants, combined: 20 per maze, '
            'ablations: E0-E7 per environment (HumanoidMaze and Puzzle)'
        ),
    )
    p.add_argument('--dataset-dir', type=Path, default=Path.home() / '.ogbench/data')
    p.add_argument('--output', type=Path, default=Path('runs'))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--env', choices=(*TASKS, *TASKS.values(), 'puzzle', ABLATION_TASKS['puzzle'], 'both'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--summary-only', action='store_true')
    mode.add_argument('--progress', action='store_true', help='Show completed evaluations during training')
    mode.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    methods = GROUPS.get(args.agent, (args.agent,))
    ablation = methods[0] in ABLATIONS
    choices = ABLATION_TASKS if ablation else TASKS
    env = args.env or ('both' if ablation else 'antmaze')
    tasks = tuple(choices.values()) if env == 'both' else (choices.get(env, env),)
    if not set(tasks) <= set(choices.values()):
        p.error(f'{args.agent} supports only {tuple(choices)}')
    for task in tasks:
        run_task(args, methods, task)
    if args.agent == 'ablations' and env == 'both' and not args.dry_run and not args.smoke:
        from impls.ablation_results import export_ablations

        export_ablations(args.output, args.progress)


def run_task(args, methods, task):
    # Preserve existing AntMaze paths and isolate HumanoidMaze jobs.
    root = args.output.resolve()
    if task != TASKS['antmaze']:
        root = root / task
    base = root / ('smoke' if args.smoke else 'oracle-1m')
    for name in methods:
        if args.summary_only or args.progress:
            break
        if name in ABLATIONS:
            agent_file = f'agents/ablations.py:{name},{task}'
        elif name in DYNAMICS:
            agent_file = f'agents/dynamics.py:{name}'
        elif name in ADDED:
            agent_file = f'agents/references.py:{name},{task}'
        else:
            agent_file = f'agents/{name}.py'
        cmd = [
            sys.executable,
            'main.py',
            '--local_csv',
            '--video_episodes=0',
            '--seed=0',
            f'--env_name={task}',
            f'--run_group={name}',
            f'--agent={agent_file}',
            f'--dataset_dir={args.dataset_dir.resolve()}',
            f'--save_dir={base}',
            '--eval_tasks=5',
            '--eval_temperature=0',
        ]
        if name in ABLATIONS and args.smoke:
            cmd.append('--agent.gradient_interval=1')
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
        if args.agent in ('combined', 'dynamics'):
            if args.agent == 'combined':
                summarize(base, GROUPS['matrix'], args.smoke, task, args.progress)
            for group in ROUNDS.values():
                summarize(base, group, args.smoke, task, args.progress)
        else:
            summarize(base, methods, args.smoke, task, args.progress)


if __name__ == '__main__':
    main()

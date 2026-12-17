"""Export the two-environment comparison without importing JAX on reporting hosts."""

import csv
import json
import math
import os
import statistics
from pathlib import Path

from .oracle_tasks import ABLATION_TASKS, ABLATIONS

GRADS = ('value_l2', 'fwd_l2', 'inv_l2', 'weighted_fwd_l2', 'weighted_inv_l2', 'aux_over_value')
TASK_COLS = [f'task{i}_percent' for i in range(1, 6)]


def write_csv(path, header, rows):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def export_ablations(output, progress):
    """Export all tasks only, so single-job workers cannot overwrite the combined table."""
    root = Path(output)
    success, diagnostics, final = [], [], []
    for env in ABLATION_TASKS.values():
        for method in ABLATIONS:
            base = root / env / 'oracle-1m' / 'OGBench' / method
            runs = {p.parent for filename in ('eval.csv', 'gradients.csv') for p in base.glob(f'*/{filename}')}
            if not runs and progress:
                continue
            if len(runs) != 1:
                raise ValueError(f'Expected one common run for evaluation and gradients in {base}')
            (run,) = runs
            flags = json.loads((run / 'flags.json').read_text())
            expected = {'seed': 0, 'eval_episodes': 50, 'eval_tasks': 5, 'env_name': env, 'run_group': method}
            agent = {'agent_name': method, 'ablation_task': env, 'batch_size': 1024}
            for actual, required in ((flags, expected), (flags['agent'], agent)):
                for key, wanted in required.items():
                    if actual.get(key) != wanted:
                        raise ValueError(f'Expected {key}={wanted} in {run}/flags.json')
            meta = [env, method, flags['seed']]
            for filename, steps in (
                ('eval.csv', [1, *range(100000, 1000001, 100000)]),
                ('gradients.csv', list(range(0, 1000001, 5000))),
            ):
                log = run / filename
                if not log.exists() and progress:
                    continue
                with log.open() as f:
                    rows = list(csv.DictReader(f))
                if [int(r['step']) for r in rows] != (steps[: len(rows)] if progress else steps):
                    raise ValueError(f'Incomplete or duplicate steps in {log}')
                for row in rows:
                    step = int(row['step'])
                    if filename == 'gradients.csv':
                        norms = [float(row['grad/' + key]) for key in GRADS]
                        if not all(math.isfinite(x) and x >= 0 for x in norms):
                            raise ValueError(f'Invalid gradients in {log} at {step}')
                        diagnostics.append([*meta, step, *norms])
                    elif step > 1:
                        rates = [float(row[f'evaluation/task{i}_success']) for i in range(1, 6)]
                        success.append(
                            [
                                *meta,
                                step,
                                *(round(100 * x, 6) for x in rates),
                                round(100 * statistics.mean(rates), 6),
                                flags['eval_tasks'],
                                flags['eval_episodes'],
                            ]
                        )
                if filename == 'eval.csv' and len(rows) == len(steps):
                    means = [round(statistics.mean(col), 6) for col in zip(*(r[4:10] for r in success[-3:]))]
                    final.append([*meta, *means])
    if not root.exists() and progress:
        return
    prefix = ['environment', 'method', 'seed']
    scores = [*TASK_COLS, 'success_rate_percent']
    write_csv(
        root / 'ablations-success-every-100k.csv',
        [*prefix, 'training_step', *scores, 'num_goals', 'episodes_per_goal'],
        success,
    )
    write_csv(root / 'ablations-gradients.csv', [*prefix, 'training_step', *GRADS], diagnostics)
    write_csv(root / 'ablations-final.csv', [*prefix, *scores], final)

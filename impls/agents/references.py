"""TRL Table 4/5 baselines and DCRL's standard-horizon OGBench agent.

Keep the source agents' nested configs and batch schemas isolated from the
existing OGBench agents. The launcher passes method and exact dataset ID.
"""

import numpy as np
from oracle_tasks import TASKS
from reference.dcrl import datasets as dc_data
from reference.dcrl import dcrl_nstep
from reference.trl import crl, gciql, trl
from reference.trl import datasets as trl_data

MODELS = {
    'crl': (crl, crl.CRLAgent),
    'iql': (gciql, gciql.GCIQLAgent),
    'trl': (trl, trl.TRLAgent),
    'dcrl': (dcrl_nstep, dcrl_nstep.DCRLNStepAgent),
}


def get_config(spec):
    method, task = spec.split(',')
    if task not in TASKS.values():
        raise ValueError(f'Unsupported reference dataset: {task}')
    humanoid = task == TASKS['humanoidmaze']
    config = MODELS[method][0].get_config()
    config.reference_method = method
    config.reference_task = task
    config.oracle_xy = True
    config.frame_stack = None
    config.actor_hidden_dims = config.value_hidden_dims = (512,) * 3
    config.discount = 0.995  # User-selected Giant override; official Medium value.
    config.batch_size = 1024
    config.lr = 3e-4
    ds = config.dataset
    ds.actor_p_curgoal, ds.actor_p_trajgoal, ds.actor_p_randomgoal = 0.0, 1.0, 0.0
    ds.actor_geom_sample = False
    if method != 'dcrl':
        ds.value_geom_sample = True
        ds.gc_negative = True
    if method == 'crl':
        config.latent_dim = 512
        config.alpha = 0.1
    elif method == 'iql':
        config.alpha = 0.1 if humanoid else 0.3
    else:
        config.pe_type = 'rpg'
        config.rpg.alpha = 0.1 if humanoid else 0.7
        config.rpg.const_std = True
        config.expectile = 0.7
        config.lam = 0.0
        config.oracle_distill = method == 'trl'
        if method == 'dcrl':
            config.use_oracle_rep_goals = True
            config.ensemble_op = 'mean'
            config.dc_expectile = 0.5
            config.first_factor_source = 'online'
            config.second_factor_source = 'target'
            ds.n_slots = 128
            ds.slot_split_rule = 'midpoint'
            ds.emit_order = 'deep_first'
            ds.precompute_schedule = False
            ds.distill_n_step = 25
            ds.include_base_cases = False
    return config


def build_dataset(raw, config):
    if raw['oracle_reps'].shape != (len(raw['observations']), 2):
        raise ValueError('Oracle XY coordinates are required for every observation')
    data = dict(raw)
    data['actions'] = np.clip(data['actions'], -1 + 1e-5, 1 - 1e-5)
    if config.reference_method == 'dcrl':
        return dc_data.ConquerTRLDataset(dc_data.Dataset.create(**data), config)
    return trl_data.GCDataset(trl_data.Dataset.create(**data), config)


def create_agent(seed, batch, config):
    return MODELS[config.reference_method][1].create(seed, batch, config)


def log_metrics(metrics):
    """Reduce per-example TRL losses only for the scalar CSV writer."""
    return {key: value.mean() if np.ndim(value) else value for key, value in metrics.items()}

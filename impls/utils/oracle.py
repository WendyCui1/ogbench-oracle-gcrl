"""Oracle representation and finite-window returns for compact OGBench data."""

import numpy as np


def nstep(data, starts, goals, last_valid, horizon, gamma):
    """Sum pre-action index rewards. Timeout keeps bootstrap at the last observation."""
    width = np.minimum(horizon, last_valid - starts + 1)
    delta = goals - starts
    hit = (delta >= 0) & (delta < width)
    costs = np.where(hit, delta, width)
    powers = gamma ** np.arange(horizon + 1, dtype=np.float64)
    rewards = -np.r_[0.0, np.cumsum(powers[:-1])][costs]
    return {
        'rewards': rewards.astype(np.float32),
        'masks': (~hit).astype(np.float32),
        'discounts': np.where(hit, 0.0, powers[width]).astype(np.float32),
        'next_observations': data['observations'][starts + width],
    }


def oracle_batch(sampler, batch, idxs, value_idxs, actor_idxs):
    data, cfg = sampler.dataset, sampler.config
    goals = data['oracle_reps']
    if goals.shape[-1] != cfg.get('goal_dim', 2):
        raise ValueError('Oracle goal dimension does not match task')
    batch['value_goals'] = goals[value_idxs]
    batch['actor_goals'] = goals[actor_idxs]
    if cfg.get('state_bins'):
        # Auxiliary labels always describe the physical next step, even for 4-step TD.
        batch['dynamics_next'] = batch['next_observations']
    if cfg['horizon'] == 1:
        batch['discounts'] = cfg['discount'] * batch['masks']
    else:
        last = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, idxs)]
        batch.update(nstep(data, idxs, value_idxs, last, cfg['horizon'], cfg['discount']))

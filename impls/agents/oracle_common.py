"""Shared plumbing for the two categorical critics."""

from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field


def project(prob, reward, discount, support):
    """C51 projection with exact atom hits assigned once."""
    target = reward[:, None] + discount[:, None] * support
    scale = (support.size - 1) / (support[-1] - support[0])
    position = jnp.clip((target - support[0]) * scale, 0, support.size - 1)
    lower = jnp.floor(position).astype(jnp.int32)
    weight = position - lower
    rows = jnp.arange(prob.shape[0])[:, None]
    result = jnp.zeros_like(prob).at[rows, lower].add(prob * (1 - weight))
    return result.at[rows, jnp.minimum(lower + 1, support.size - 1)].add(prob * weight)


def init_network(seed, modules, inputs, optimizer, targets):
    rng, key = jax.random.split(jax.random.PRNGKey(seed))
    model = ModuleDict(modules)
    params = model.init(key, **inputs)['params']
    for name in targets:
        params['modules_target_' + name] = params['modules_' + name]
    return rng, TrainState.create(model, params, optimizer)


def condition(obs, goal):
    if obs.shape[-1] != 29 or goal.shape[-1] != 2:
        raise ValueError('Expected AntMaze observation and XY goal')
    return jnp.concatenate((obs, goal), axis=-1).astype(jnp.float32)


class OracleAgent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @jax.jit
    def update(self, batch):
        rng, key = jax.random.split(self.rng)
        net, metrics = self.network.apply_loss_fn(lambda p: self.total_loss(batch, p, key))
        for name in self.config['targets']:
            # Match both source learners, which use the pre-gradient online weights.
            target = 'modules_target_' + name
            net.params[target] = optax.incremental_update(
                self.network.params['modules_' + name], self.network.params[target], self.config['tau']
            )
        return self.replace(rng=rng, network=net), metrics

    @property
    def support(self):
        return jnp.linspace(self.config['v_min'], 0.0, self.config['num_atoms'])


def td_config(agent_name, **kwargs):
    import ml_collections

    from agents import gciql

    reference = gciql.get_config()
    cfg = {
        k: v
        for k, v in reference.items()
        if k.startswith(('actor_p_', 'value_p_'))
        or k.endswith('_geom_sample')
        or k in ('dataset_class', 'gc_negative', 'p_aug', 'frame_stack', 'discrete')
    }
    cfg.update(agent_name=agent_name, oracle_xy=True, discount=0.995, tau=0.005, batch_size=256, v_min=-200.0, **kwargs)
    return ml_collections.ConfigDict(cfg)

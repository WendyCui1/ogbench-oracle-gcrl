"""One-step state-delta PAC-FQL critics with shared-query or shared-state attention."""

import math

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from oracle_tasks import DYNAMICS

from agents.oracle_common import condition, project
from agents.pac_fql import PACFQL, AttentionBlock
from agents.pac_fql import get_config as pac_config


class StateTokens(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x):
        tokens = nn.Dense(self.width)(x[..., None])
        return tokens + self.param('positions', nn.initializers.normal(0.02), tokens.shape[-2:])


class ActionQuery(nn.Module):
    """Encode a full continuous action vector as a single PAC query."""

    width: int

    @nn.compact
    def __call__(self, actions):
        tokens = nn.Dense(self.width)(actions[..., None])
        query = nn.Dense(self.width)(tokens.reshape((len(actions), -1)))
        return nn.LayerNorm()(query)[:, None, :]


class Transformer(nn.Module):
    width: int
    heads: int
    layers: int
    slots: int

    @nn.compact
    def __call__(self, context, queries=None):
        if queries is None:
            latents = self.param('latents', nn.initializers.normal(0.02), (self.slots, self.width))
            queries = jnp.broadcast_to(latents, (len(context), *latents.shape))
        hidden = AttentionBlock(self.heads, name='cross')(queries, context)
        for i in range(self.layers):
            hidden = AttentionBlock(self.heads, name=f'self_{i}')(hidden)
        return nn.LayerNorm()(hidden)


class Decoder(nn.Module):
    hidden: int
    outputs: int

    @nn.compact
    def __call__(self, hidden):
        return nn.Dense(self.outputs)(nn.gelu(nn.Dense(self.hidden)(hidden)))


class DynamicsCritic(nn.Module):
    layout: str
    width: int
    heads: int
    layers: int
    slots: int
    atoms: int
    bins: int
    goal_dim: int = 2
    contrastive: bool = False

    @nn.compact
    def __call__(self, state_goal, action, future_goal=None):
        obs_dim = state_goal.shape[-1] - self.goal_dim
        # The CRL state-action tower must never see the matched goal, even during training.
        def state_input(x):
            return x[..., :obs_dim] if self.contrastive else x

        if self.layout == 'residual':
            from agents.scaling_crl import ResidualTower

            encode = ResidualTower(512, 4, name='encoder')
            z = encode(state_input(state_goal))
            h = Decoder(512, self.width, name='action_read')(jnp.concatenate([z, action], -1))
        else:
            encode = StateTokens(self.width, name='encoder')
            transformer = Transformer(self.width, self.heads, self.layers, self.slots, name='transformer')
            z = encode(state_input(state_goal))
            query = ActionQuery(self.width, name='action_encoder')(action)
            if self.layout == 'shared':
                h = transformer(z, query)[:, 0]
            elif self.layout == 'state':
                z = transformer(z)
                h = AttentionBlock(self.heads, name='action_read')(query, z)
                h = nn.LayerNorm(name='action_norm')(h)[:, 0]
            else:
                raise ValueError(f'Unknown layout {self.layout}')

        if self.contrastive:
            from utils.networks import MLP

            phi = Decoder(self.width // 2, 512, name='phi')(h)
            psi = MLP((512, 512, 512, 512), layer_norm=True, name='psi')(state_goal[..., obs_dim:])
            # FQL needs only the matching logits. Training also needs all in-batch pairs.
            value = (phi, psi) if future_goal is not None else (phi * psi).sum(-1, keepdims=True) / math.sqrt(512)
        else:
            value = Decoder(self.width // 2, self.atoms, name='value')(h)
        if future_goal is None:
            return value

        logits = Decoder(self.width, obs_dim * self.bins, name='forward')(h)
        z_next = encode(state_input(future_goal))
        if self.layout == 'residual':
            pair = Decoder(512, self.width, name='inverse_read')(jnp.concatenate([z, z_next], -1))
        elif self.layout == 'shared':
            pair = transformer(z, z_next).mean(axis=1)
        else:
            pair = AttentionBlock(self.heads, name='inverse_read')(transformer(z_next), z)
            pair = nn.LayerNorm(name='inverse_norm')(pair).mean(axis=1)
        gaussian = Decoder(self.width, 2 * action.shape[-1], name='inverse')(pair)
        return value, logits.reshape((len(h), obs_dim, self.bins)), gaussian


def fit_edges(values, bins):
    """Compute per-coordinate quantile boundaries from an array of examples."""
    if bins < 2 or len(values) < 2:
        raise ValueError('Need at least two training examples and two bins')
    edges = np.quantile(values, np.arange(1, bins) / bins, axis=0).T
    if not np.isfinite(edges).all():
        raise ValueError('Non-finite quantile boundaries')
    return jnp.asarray(edges, dtype=jnp.float32)


def fit_delta_edges(dataset, bins):
    """Fit on physical one-step training transitions before goal or TD relabeling."""
    if 'valids' not in dataset and 'next_observations' not in dataset:
        raise ValueError('Compact data requires valids to exclude trajectory resets')
    # A final action with a valid successor is useful. Only the terminal observation is invalid.
    valid = dataset.valid_idxs if 'valids' in dataset else np.arange(dataset.size)
    if 'next_observations' not in dataset and len(valid) and valid[-1] >= dataset.size - 1:
        raise ValueError('Last compact observation has no successor')
    idx = valid[np.linspace(0, len(valid) - 1, min(len(valid), 65536), dtype=int)]
    batch = dataset.get_subset(idx)
    return fit_edges(batch['next_observations'] - batch['observations'], bins)


def auxiliary_losses(logits, gaussian, delta, action, edges):
    labels = (delta[..., None] > edges).sum(axis=-1)
    forward = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    mean, raw_scale = jnp.split(gaussian, 2, axis=-1)
    log_std = jnp.clip(raw_scale, -5.0, 2.0)
    residual = (action - mean) * jnp.exp(-log_std)
    inverse = (0.5 * (jnp.square(residual) + math.log(2 * math.pi)) + log_std).mean()
    return forward, inverse


class PredictiveFQL(PACFQL):
    delta_edges: jax.Array

    @classmethod
    def create(cls, seed, obs, actions, config, *, training_dataset):
        cfg = dict(config, action_dim=actions.shape[-1])
        edges = fit_delta_edges(training_dataset, cfg['state_bins'])
        x = condition(obs, jnp.zeros_like(obs[..., :2]))
        critic = DynamicsCritic(
            cfg['layout'],
            cfg['hidden_dim'],
            cfg['num_heads'],
            cfg['num_layers'],
            cfg['num_latents'],
            cfg['num_atoms'],
            cfg['state_bins'],
        )
        rng, net = cls.init_fql(seed, x, actions, cfg, critic, (x, actions, x))
        return cls(rng, net, flax.core.FrozenDict(cfg), edges)

    def action_value(self, prediction):
        if self.config['num_atoms'] == 1:
            return prediction[..., 0]
        return super().action_value(prediction)

    def td_loss(self, prediction, target, rewards, discounts):
        target = jax.lax.stop_gradient(target)
        if self.config['num_atoms'] == 1:
            y = rewards + discounts * target[:, 0]
            return jnp.square(prediction[:, 0] - y).mean()
        label = project(nn.softmax(target), rewards, discounts, self.support)
        return optax.softmax_cross_entropy(prediction, label).mean()

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        keys = jax.random.split(self.rng if rng is None else rng, 4)
        obs, action, goal = batch['observations'], batch['actions'], batch['value_goals']
        successor = batch['next_observations']
        bootstrap = self.network.select('target_critic')(
            condition(successor, goal), self.sample_actions(successor, goal, keys[0])
        )
        one_step = batch['dynamics_next']
        prediction, logits, gaussian = self.network.select('critic')(
            condition(obs, goal), action, condition(one_step, goal), params=grad_params
        )
        td = self.td_loss(prediction, bootstrap, batch['rewards'], batch['discounts'])
        # Only the forward target is a delta. Inverse dynamics still sees both absolute states.
        fwd, inv = auxiliary_losses(logits, gaussian, one_step - obs, action, self.delta_edges)
        critic = td + self.config['forward_weight'] * fwd + self.config['inverse_weight'] * inv
        flow, distill, value = self.policy_terms(batch, grad_params, keys)
        loss = critic + flow + self.config['alpha'] * distill - value
        return loss, {
            'loss': loss,
            'td': td,
            'forward_ce': fwd,
            'inverse_nll': inv,
            'flow_loss': flow,
            'distill': distill,
            'q': value,
        }


def get_config(name):
    layout, atoms, horizon = DYNAMICS[name]
    config = pac_config()
    config.update(
        {
            'agent_name': name,
            'layout': layout,
            'num_atoms': atoms,
            'horizon': horizon,
            'num_latents': 32 if layout == 'state' else 0,
            'forward_target': 'state_delta',
            'state_bins': 64,
            'forward_weight': 1.0,
            'inverse_weight': 0.1,
        }
    )
    return config

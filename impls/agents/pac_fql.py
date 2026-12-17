"""Oracle PAC-FQL. Architecture and objectives follow pd-perry/TQL 430e0a4."""

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from utils.networks import MLP

from agents.oracle_common import OracleAgent, condition, init_network, project, td_config


class AttentionBlock(nn.Module):
    heads: int

    @nn.compact
    def __call__(self, tokens, context=None):
        q = nn.LayerNorm()(tokens)
        kv = q if context is None else nn.LayerNorm()(context)
        width = q.shape[-1]
        dims = (self.heads, width // self.heads)
        q, k, v = [nn.DenseGeneral(dims)(x) for x in (q, kv, kv)]
        attended = nn.dot_product_attention(q, k, v)
        x = tokens + nn.Dense(width)(attended.reshape(tokens.shape))
        hidden = nn.gelu(nn.Dense(4 * width)(nn.LayerNorm()(x)))
        return x + nn.Dense(width)(hidden)


class PerceiverQ(nn.Module):
    width: int
    heads: int
    latents: int
    layers: int
    atoms: int

    @nn.compact
    def __call__(self, state_goal, action):
        # A coordinate is a token. Positional parameters distinguish state and goal.
        init = nn.initializers.normal(0.02)
        token = nn.Dense(self.width)(state_goal[..., None])
        token += self.param('positions', init, token.shape[-2:])
        slots = self.param('latents', init, (self.latents, self.width))
        hidden = AttentionBlock(self.heads)(jnp.broadcast_to(slots, (len(token), *slots.shape)), token)
        for _ in range(self.layers):
            hidden = AttentionBlock(self.heads)(hidden)
        hidden = nn.LayerNorm()(hidden)

        # Preserve the learned projection of all action tokens into one query.
        a = nn.Dense(self.width)(action[..., None]).reshape((len(action), -1))
        query = nn.LayerNorm()(nn.Dense(self.width)(a))
        answer = AttentionBlock(self.heads)(query[:, None, :], hidden)
        x = nn.LayerNorm()(answer)[:, 0]
        return nn.Dense(self.atoms)(nn.gelu(nn.Dense(self.width // 2)(x)))


class PACFQL(OracleAgent):
    @classmethod
    def create(cls, seed, obs, actions, config):
        x = condition(obs, jnp.zeros_like(obs[..., :2]))
        cfg = dict(config, action_dim=actions.shape[-1])
        q = PerceiverQ(cfg['hidden_dim'], cfg['num_heads'], cfg['num_latents'], cfg['num_layers'], cfg['num_atoms'])
        rng, net = cls.init_fql(seed, x, actions, cfg, q, (x, actions))
        return cls(rng, net, flax.core.FrozenDict(cfg))

    @staticmethod
    def init_fql(seed, x, actions, cfg, q, critic_inputs):
        """Share the policy, optimizer and target initialization with predictive critics."""
        dims = (*cfg['actor_hidden_dims'], cfg['action_dim'])
        pair = jnp.concatenate((x, actions), -1)
        modules = {'critic': q, 'target_critic': q.clone(), 'field': MLP(dims), 'actor': MLP(dims)}
        inputs = {
            'critic': critic_inputs,
            'target_critic': critic_inputs,
            'actor': (pair,),
            'field': (jnp.concatenate((pair, actions[:, :1]), -1),),
        }
        return init_network(seed, modules, inputs, PACFQL.optimizer(cfg), cfg['targets'])

    @staticmethod
    def optimizer(cfg):
        # Both optimizers have identical rates and advance on every update.
        lr, warmup = cfg['lr'], cfg['warmup_steps']
        schedule = optax.warmup_cosine_decay_schedule(lr * 0.01, lr, warmup, cfg['train_steps'] - warmup, lr * 0.1)

        def decay_mask(params):
            def decays(path, leaf):
                return leaf.ndim > 1 and not path[0].key.startswith('modules_target_') and path[-1].key != 'latents'

            return jax.tree_util.tree_map_with_path(decays, params)

        return optax.adamw(schedule, weight_decay=cfg['weight_decay'], mask=decay_mask)

    def propose(self, x, noise, params=None):
        return self.network.select('actor')(jnp.concatenate((x, noise), -1), params=params)

    def velocity(self, x, sample, t, params=None):
        return self.network.select('field')(jnp.concatenate((x, sample, t), -1), params=params)

    @jax.jit
    def sample_actions(self, observations, goals, seed, temperature=0.0):
        # FQL always samples Gaussian latent noise, even during evaluation.
        x = condition(observations, goals)
        noise = jax.random.normal(seed, (*x.shape[:-1], self.config['action_dim']))
        return jnp.clip(self.propose(x, noise), -1, 1)

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        keys = jax.random.split(self.rng if rng is None else rng, 4)
        net = self.network.select
        obs, action, goal = batch['observations'], batch['actions'], batch['value_goals']
        next_obs = batch['next_observations']
        next_action = self.sample_actions(next_obs, goal, keys[0])
        next_logits = net('target_critic')(condition(next_obs, goal), next_action)
        label = project(nn.softmax(next_logits), batch['rewards'], batch['discounts'], self.support)
        logits = net('critic')(condition(obs, goal), action, params=grad_params)
        ce = optax.softmax_cross_entropy(logits, label).mean()

        flow_loss, distill, value = self.policy_terms(batch, grad_params, keys)
        loss = ce + flow_loss + self.config['alpha'] * distill - value
        return loss, {'ce': ce, 'flow_loss': flow_loss, 'distill': distill, 'q': value}

    def policy_terms(self, batch, grad_params, keys):
        action = batch['actions']
        x = condition(batch['observations'], batch['actor_goals'])
        start = jax.random.normal(keys[1], action.shape)
        t = jax.random.uniform(keys[2], (len(action), 1))
        velocity = self.velocity(x, (1 - t) * start + t * action, t, grad_params)
        flow_loss = jnp.square(velocity - (action - start)).mean()

        steps = self.config['flow_steps']
        noise = jax.random.normal(keys[3], action.shape)

        def advance(i, sample):
            time = jnp.full_like(t, i / steps)
            return sample + self.velocity(x, sample, time) / steps

        teacher = jnp.clip(jax.lax.fori_loop(0, steps, advance, noise), -1, 1)
        student = self.propose(x, noise, grad_params)
        distill = jnp.square(student - teacher).mean()
        prediction = self.network.select('critic')(x, jnp.clip(student, -1, 1))
        value = self.action_value(prediction).mean()
        return flow_loss, distill, value

    def action_value(self, prediction):
        return nn.softmax(prediction) @ self.support


def get_config():
    return td_config(
        'pac_fql',
        horizon=1,
        num_atoms=201,
        hidden_dim=64,
        num_latents=16,
        num_layers=2,
        num_heads=4,
        targets=('critic',),
        alpha=10.0,
        flow_steps=10,
        actor_hidden_dims=(512,) * 4,
        lr=1e-4,
        weight_decay=0.001,
        warmup_steps=10000,
        train_steps=1000000,
    )

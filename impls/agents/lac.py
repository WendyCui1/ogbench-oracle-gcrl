"""Oracle-conditioned LAC-L, following 9hyeon1225/LAC a2c9039."""

import flax
import jax
import jax.numpy as jnp
import optax
from utils.networks import MLP

from agents.lac_resmlp import ResMLPValue
from agents.oracle_common import OracleAgent, condition, init_network, project


class LAC(OracleAgent):
    @classmethod
    def create(cls, seed, obs, actions, config):
        x = condition(obs, jnp.zeros_like(obs[..., :2]))
        critic = ResMLPValue(
            num_ensembles=1,
            num_atoms=config['num_atoms'],
            embed_dim=256,
            num_layers=config['critic_depth'],
            sub_layers=4,
        )
        actor = MLP((*config['actor_hidden_dims'], actions.shape[-1]))
        modules = {'actor': actor, 'target_actor': actor.clone(), 'critic': critic, 'target_critic': critic.clone()}
        inputs = {'actor': (x,), 'target_actor': (x,), 'critic': (x, actions), 'target_critic': (x, actions)}
        rng, net = init_network(seed, modules, inputs, optax.adam(config['lr']), config['targets'])
        return cls(rng, net, flax.core.FrozenDict(config))

    @jax.jit
    def sample_actions(self, observations, goals, seed=None, temperature=0.0):
        return jnp.clip(self.network.select('actor')(condition(observations, goals)), -1, 1)

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        net = self.network.select
        s = condition(batch['observations'], batch['value_goals'])
        successor = condition(batch['next_observations'], batch['value_goals'])
        a_next = jnp.clip(net('target_actor')(successor), -1, 1)
        probs = net('target_critic')(successor, a_next)[0]
        labels = project(probs, batch['rewards'], batch['discounts'], self.support)
        pred = net('critic')(s, batch['actions'], params=grad_params)[0]
        ce = -jnp.mean(jnp.sum(labels * jnp.log(pred + 1e-8), axis=-1))

        actor_s = condition(batch['observations'], batch['actor_goals'])
        mu = jnp.clip(net('actor')(actor_s, params=grad_params), -1, 1)
        value = (net('critic')(actor_s, mu)[0] @ self.support).mean()
        bc = jnp.mean(jnp.square(mu - batch['actions']))
        actor_loss = self.config['lmbda'] * bc - value
        return ce + actor_loss, {'ce': ce, 'actor_loss': actor_loss, 'bc': bc, 'q': value}


def get_config():
    from agents.oracle_common import td_config

    return td_config(
        'lac',
        horizon=4,
        num_atoms=51,
        lr=3e-4,
        lmbda=10.0,
        critic_depth=32,
        actor_hidden_dims=(512,) * 4,
        targets=('actor', 'critic'),
    )

"""OGBench CRL loss and policy extraction with Scaling CRL residual backbones."""

import flax
import flax.linen as nn
import jax.numpy as jnp
import optax
from utils.networks import GCActor, GCBilinearValue, default_init, ensemblize

from agents import crl
from agents.oracle_common import init_network


class ResidualTower(nn.Module):
    width: int
    depth: int
    output: int = 0

    @nn.compact
    def __call__(self, x):
        if self.depth < 4 or self.depth % 4:
            raise ValueError('Residual depth must be a positive multiple of four')
        init = nn.initializers.variance_scaling(1 / 3, 'fan_in', 'uniform')

        def layer(x):
            return nn.swish(nn.LayerNorm()(nn.Dense(self.width, kernel_init=init)(x)))

        x = layer(x)
        for _ in range(self.depth // 4):
            x = x + layer(layer(layer(layer(x))))
        if self.output:
            x = nn.Dense(self.output, kernel_init=init)(x)
        return x


class Actor(GCActor):
    depth: int = 4

    def setup(self):
        self.actor_net = ResidualTower(self.hidden_dims[0], self.depth)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))


class Critic(GCBilinearValue):
    depth: int = 4

    def setup(self):
        tower = ensemblize(ResidualTower, 2)
        self.phi = tower(self.hidden_dims[0], self.depth, self.latent_dim)
        self.psi = tower(self.hidden_dims[0], self.depth, self.latent_dim)


class ScalingCRL(crl.CRLAgent):
    @classmethod
    def create(cls, seed, obs, actions, config):
        xy = jnp.zeros_like(obs[..., :2])
        actor = Actor(config['actor_hidden_dims'], actions.shape[-1], depth=config['depth'])
        critic = Critic(config['value_hidden_dims'], config['latent_dim'], depth=config['depth'])
        rng, network = init_network(
            seed,
            {'actor': actor, 'critic': critic},
            {'actor': (obs, xy), 'critic': (obs, xy, actions)},
            optax.adam(config['lr']),
            (),
        )
        return cls(rng, network, flax.core.FrozenDict(config))


def get_config():
    cfg = crl.get_config()
    cfg.update(
        {
            'agent_name': 'scaling_crl',
            'oracle_xy': True,
            'horizon': 1,
            'discount': 0.995,
            'actor_hidden_dims': (512,),
            'value_hidden_dims': (512,),
            'depth': 4,
        }
    )
    return cfg

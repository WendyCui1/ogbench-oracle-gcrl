"""One-step state_q1 ablations. The two CRL towers meet only in the score."""

import flax
import jax
import jax.numpy as jnp
import optax
from oracle_tasks import ABLATION_TASKS, ABLATIONS
from utils.networks import MLP, GCActor

from agents.dynamics import DynamicsCritic, PredictiveFQL, auxiliary_losses
from agents.dynamics import get_config as dynamics_config
from agents.oracle_common import condition, init_network


def get_config(spec):
    name, task = spec.split(',')
    if name not in ABLATIONS or task not in ABLATION_TASKS.values():
        raise ValueError(f'Unknown ablation {spec}')
    puzzle = task == ABLATION_TASKS['puzzle']
    crl = name in ('e3', 'e4', 'e7')
    policy = {'e1': 'lac', 'e2': 'ddpgbc'}.get(name, 'fql')
    cfg = dynamics_config('state_q1')
    cfg.update(
        {
            'agent_name': name,
            'ablation_task': task,
            'gradient_interval': 5000,
            'goal_dim': 9 if puzzle else 2,
            'discount': 0.99 if puzzle else 0.995,
            'policy': policy,
            'contrastive': crl,
            'layout': 'residual' if name in ('e6', 'e7') else 'state',
            'inverse_weight': 1.0 if name in ('e4', 'e5') else 0.1,
            'targets': () if crl else (('critic', 'actor') if policy == 'lac' else ('critic',)),
        }
    )
    if policy != 'fql':
        cfg.bc_coef = 10.0 if policy == 'lac' else (3.0 if puzzle else 0.1)
    if crl:
        cfg.update(
            {'value_p_curgoal': 0.0, 'value_p_trajgoal': 1.0, 'value_p_randomgoal': 0.0, 'value_geom_sample': True}
        )
    return cfg


class AblationAgent(PredictiveFQL):
    @classmethod
    def create(cls, seed, obs, actions, config, *, training_dataset):
        from agents.dynamics import fit_delta_edges

        cfg = dict(config, action_dim=actions.shape[-1])
        edges = fit_delta_edges(training_dataset, cfg['state_bins'])
        x = condition(obs, jnp.zeros((*obs.shape[:-1], cfg['goal_dim'])))
        critic = DynamicsCritic(
            cfg['layout'],
            cfg['hidden_dim'],
            cfg['num_heads'],
            cfg['num_layers'],
            cfg['num_latents'],
            1,
            cfg['state_bins'],
            goal_dim=cfg['goal_dim'],
            contrastive=cfg['contrastive'],
        )
        inputs = {'critic': (x, actions, x)}
        modules = {'critic': critic}
        if not cfg['contrastive']:
            modules['target_critic'] = critic.clone()
            inputs['target_critic'] = inputs['critic']
        dims = (*cfg['actor_hidden_dims'], actions.shape[-1])
        if cfg['policy'] == 'fql':
            # Preserve the module names, order and shapes of the original state_q1 learner.
            pair = jnp.concatenate([x, actions], -1)
            modules.update(field=MLP(dims), actor=MLP(dims))
            inputs.update(actor=(pair,), field=(jnp.concatenate([pair, actions[:, :1]], -1),))
        elif cfg['policy'] == 'lac':
            modules.update(actor=MLP(dims), target_actor=MLP(dims))
            inputs.update(actor=(x,), target_actor=(x,))
        else:
            modules['actor'] = GCActor((512, 512, 512), actions.shape[-1], const_std=True)
            inputs['actor'] = (x,)
        rng, net = init_network(seed, modules, inputs, cls.optimizer(cfg), cfg['targets'])
        return cls(rng, net, flax.core.FrozenDict(cfg), edges)

    @jax.jit
    def sample_actions(self, observations, goals, seed, temperature=0.0):
        if self.config['policy'] == 'fql':
            return super().sample_actions(observations, goals, seed, temperature)
        out = self.network.select('actor')(condition(observations, goals))
        if self.config['policy'] == 'ddpgbc':
            out = out.mode()
        return jnp.clip(out, -1, 1)

    def critic_terms(self, batch, params, key):
        obs, a, g = batch['observations'], batch['actions'], batch['value_goals']
        nxt = batch['dynamics_next']
        prediction, logits, gaussian = self.network.select('critic')(
            condition(obs, g), a, condition(nxt, g), params=params
        )
        if self.config['contrastive']:
            phi, psi = prediction
            scores = phi @ psi.T / jnp.sqrt(phi.shape[-1])
            value = optax.sigmoid_binary_cross_entropy(scores, jnp.eye(len(obs))).mean()
        else:
            successor = batch['next_observations']
            x = condition(successor, g)
            if self.config['policy'] == 'lac':
                action = jnp.clip(self.network.select('target_actor')(x), -1, 1)
            else:
                action = self.sample_actions(successor, g, key)
            target = self.network.select('target_critic')(x, action)
            value = self.td_loss(prediction, target, batch['rewards'], batch['discounts'])
        fwd, inv = auxiliary_losses(logits, gaussian, nxt - obs, a, self.delta_edges)
        return value, fwd, inv

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        keys = jax.random.split(self.rng if rng is None else rng, 4)
        cfg = self.config
        value, fwd, inv = self.critic_terms(batch, grad_params, keys[0])
        critic = value + cfg['forward_weight'] * fwd + cfg['inverse_weight'] * inv
        info = {'crl' if cfg['contrastive'] else 'td': value, 'forward_ce': fwd, 'inverse_nll': inv}
        if cfg['policy'] == 'fql':
            flow, distill, q = self.policy_terms(batch, grad_params, keys)
            loss = critic + flow + cfg['alpha'] * distill - q
            info.update(flow_loss=flow, distill=distill, q=q)
        else:
            x = condition(batch['observations'], batch['actor_goals'])
            actor = self.network.select('actor')(x, params=grad_params)
            lac = cfg['policy'] == 'lac'
            mu = jnp.clip(actor if lac else actor.mode(), -1, 1)
            # Freeze critic parameters, but preserve the action derivative.
            q = self.network.select('critic')(x, mu)[..., 0]
            if lac:
                bc = jnp.square(mu - batch['actions']).mean()
                q_loss = -q.mean()
            else:
                bc = -actor.log_prob(batch['actions']).mean()
                q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            loss = critic + q_loss + cfg['bc_coef'] * bc
            info.update(q=q.mean(), q_loss=q_loss, bc=bc)
        return loss, dict(info, loss=loss)

    @jax.jit
    def gradients(self, batch):
        """VJPs for three unweighted losses at identical parameters, minibatch and bootstrap noise."""
        params = self.network.params['modules_critic']
        shared = {k: params[k] for k in ('encoder', 'transformer') if k in params}
        _, update_key = jax.random.split(self.rng)
        key = jax.random.split(update_key, 4)[0]

        def terms(p):
            critic = {'modules_critic': {**params, **p}}
            return jnp.stack(self.critic_terms(batch, critic, key))

        grads = jax.jacrev(terms)(shared)
        value, fwd, inv = [jax.tree.map(lambda g, i=i: g[i], grads) for i in range(3)]
        wf, wi = self.config['forward_weight'], self.config['inverse_weight']
        combined = jax.tree.map(lambda f, i: wf * f + wi * i, fwd, inv)
        v, f, i = map(optax.global_norm, (value, fwd, inv))
        return {
            'grad/value_l2': v,
            'grad/fwd_l2': f,
            'grad/inv_l2': i,
            'grad/weighted_fwd_l2': wf * f,
            'grad/weighted_inv_l2': wi * i,
            'grad/aux_over_value': optax.global_norm(combined) / jnp.maximum(v, 1e-12),
        }

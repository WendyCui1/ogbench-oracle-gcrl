import json
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
from absl import app, flags
from agents import agents
from ml_collections import config_flags
from oracle_tasks import ABLATION_TASKS, TASKS, format_rates
from utils.datasets import Dataset, GCDataset, HGCDataset
from utils.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb, wandb

FLAGS = flags.FLAGS

flags.DEFINE_bool('local_csv', False, 'Log locally only, with no W&B connection.')
flags.DEFINE_string('dataset_dir', None, 'OGBench dataset directory.')
flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'antmaze-large-navigate-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('train_steps', 1000000, 'Number of training steps.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')

flags.DEFINE_integer('eval_tasks', None, 'Number of tasks to evaluate (None for all).')
flags.DEFINE_integer('eval_episodes', 20, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Action Gaussian noise for evaluation.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('eval_on_cpu', 1, 'Whether to evaluate on CPU.')

config_flags.DEFINE_config_file('agent', 'agents/gciql.py', lock_config=False)


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    if not FLAGS.local_csv:
        setup_wandb(project='OGBench', group=FLAGS.run_group, name=exp_name)
    elif FLAGS.video_episodes:
        raise ValueError('Use --video_episodes=0 with --local_csv')

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, 'OGBench' if FLAGS.local_csv else wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=not FLAGS.local_csv)
    print('Run directory:', FLAGS.save_dir, flush=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Set up environment and dataset.
    config = FLAGS.agent
    oracle = config.get('oracle_xy', False)
    reference = config.get('reference_method')
    if reference and config.reference_task != FLAGS.env_name:
        raise ValueError('The reference configuration must match --env_name')
    ablation = config.get('ablation_task')
    if ablation and (ablation != FLAGS.env_name or ablation not in ABLATION_TASKS.values()):
        raise ValueError('The ablation configuration must match --env_name')
    if oracle and not ablation and FLAGS.env_name not in TASKS.values():
        raise ValueError(f'Expected an Oracle dataset in {tuple(TASKS.values())}')
    env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name, frame_stack=config['frame_stack'], dataset_dir=FLAGS.dataset_dir
    )

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    if reference:
        from agents import references

        # DCRL initializes its recursion schedule in the dataset constructor.
        train_dataset = references.build_dataset(train_dataset, config)
        val_dataset = references.build_dataset(val_dataset, config) if val_dataset is not None else None
    else:
        dataset_class = {
            'GCDataset': GCDataset,
            'HGCDataset': HGCDataset,
        }[config['dataset_class']]
        train_dataset = dataset_class(Dataset.create(**train_dataset), config)
        if val_dataset is not None:
            val_dataset = dataset_class(Dataset.create(**val_dataset), config)

    if oracle:
        for split in (train_dataset, val_dataset):
            if split is not None and (
                split.dataset['observations'].shape[1:] != env.observation_space.shape
                or split.dataset['actions'].shape[1:] != env.action_space.shape
            ):
                raise ValueError(f'Dataset dimensions do not match {FLAGS.env_name}')
        env.action_space.seed(FLAGS.seed)
        _, reset_info = env.reset(seed=FLAGS.seed)
        if reset_info['goal'].shape != (config.get('goal_dim', 2),) or len(env.unwrapped.task_infos) != 5:
            raise ValueError('Expected five tasks with the configured Oracle goal shape')
        # Separate evaluation randomness so differing batch sizes do not change test goals.
        eval_rng = np.random.RandomState(FLAGS.seed).get_state()

    example_batch = train_dataset.sample(1)
    if reference:
        agent = references.create_agent(FLAGS.seed, example_batch, config)
    else:
        if config['discrete']:
            # Fill with the maximum action to let the agent know the action space size.
            example_batch['actions'] = np.full_like(example_batch['actions'], env.action_space.n - 1)

        agent_class = agents[config['agent_name']]
        kwargs = {}
        if config.get('forward_target') == 'state_delta':
            kwargs['training_dataset'] = train_dataset.dataset
        agent = agent_class.create(
            FLAGS.seed,
            example_batch['observations'],
            example_batch['actions'],
            config,
            **kwargs,
        )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    if ablation:
        gradient_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'gradients.csv'))
        # Preserve the sampler stream. Measure the next training minibatch at each checkpoint.
        def record_gradients(step):
            state = np.random.get_state()
            probe = train_dataset.sample(config['batch_size'])
            np.random.set_state(state)
            gradient_logger.log(agent.gradients(probe), step=step)

        record_gradients(0)
    first_time = time.time()
    last_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        # Update agent.
        batch = train_dataset.sample(config['batch_size'])
        agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            if reference:
                train_metrics = references.log_metrics(train_metrics)
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            if not FLAGS.local_csv:
                wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        if ablation and i % config['gradient_interval'] == 0:
            record_gradients(i)

        # Evaluate agent.
        if i == 1 or i % FLAGS.eval_interval == 0:
            if oracle:
                train_rng = np.random.get_state()
                np.random.set_state(eval_rng)
            if FLAGS.eval_on_cpu:
                eval_agent = jax.device_put(agent, device=jax.devices('cpu')[0])
            else:
                eval_agent = agent
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)
            task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
            num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
            for task_id in tqdm.trange(1, num_tasks + 1):
                task_name = task_infos[task_id - 1]['task_name']
                eval_info, _, cur_renders = evaluate(
                    agent=eval_agent,
                    env=env,
                    task_id=task_id,
                    # TRL's 'discrete' is an unused nested head configuration.
                    config={'discrete': False} if reference else config,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    eval_temperature=FLAGS.eval_temperature,
                    eval_gaussian=FLAGS.eval_gaussian,
                )
                renders.extend(cur_renders)
                metric_names = ['success']
                eval_metrics.update(
                    {f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k in metric_names}
                )
                for k, v in eval_info.items():
                    if k in metric_names:
                        overall_metrics[k].append(v)
            for k, v in overall_metrics.items():
                eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders, n_cols=num_tasks)
                eval_metrics['video'] = video

            if not FLAGS.local_csv:
                wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)
            if oracle:
                rates = format_rates(eval_metrics)
                print(f'[{FLAGS.env_name} {config["agent_name"]} step={i}] {rates}', flush=True)
                eval_rng = np.random.get_state()
                np.random.set_state(train_rng)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    if ablation:
        gradient_logger.close()
    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)

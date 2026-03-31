"""Data collection script."""

import os
import hydra
import numpy as np
import random

from cliport import tasks
from cliport.dataset import RavensDataset
from cliport.environments.environment import Environment
from gem.parser import *


@hydra.main(config_path='./cfg', config_name='data')
def main(cfg):
    # Initialize environment and task.
    env = Environment(
        cfg['assets_root'],
        disp=cfg['disp'],
        shared_memory=cfg['shared_memory'],
        hz=480,
        record_cfg=cfg['record']
    )
    task = tasks.names[cfg['task']]()
    task.mode = cfg['mode']
    record = cfg['record']['save_video']
    save_data = cfg['save_data']

    # Initialize scripted oracle agent and dataset.
    agent = task.oracle(env)
    data_path = os.path.join(cfg['data_dir'], "{}-{}".format(cfg['task'], task.mode))
    dataset = RavensDataset(data_path, cfg, n_demos=0, augment=False)

    visual_prompt_dict = np.load(os.path.join(cfg['data_dir'], 'object_images.npy'), allow_pickle=True)[()]

    print(f"Saving to: {data_path}")
    print(f"Mode: {task.mode}")

    # Train seeds are even and val/test seeds are odd. Test seeds are offset by 10000
    seed = dataset.max_seed
    if seed < 0:
        if task.mode == 'train':
            seed = -2
        elif task.mode == 'val': # NOTE: beware of increasing val set to >100
            seed = -1
        elif task.mode == 'test':
            seed = -1 + 10000
        else:
            raise Exception("Invalid mode. Valid options: train, val, test")

    # Collect training data from oracle demonstrations.
    while dataset.n_episodes < cfg['n']:
        episode, total_reward = [], 0
        seed += 2

        # Set seeds.
        np.random.seed(seed)
        random.seed(seed)

        print('Oracle demo: {}/{} | Seed: {}'.format(dataset.n_episodes + 1, cfg['n'], seed))

        env.set_task(task)
        obs = env.reset()
        info = env.info
        tmp = info.copy()
        tmp.pop('lang_goal')
        info['obj_id_to_info'] = tmp
        info['n_objects'] = len(info['obj_id_to_info'])
        info['end_effector_type'] = 'suction'
        info['difficulty'] = 'easy'
        info['views'] = ['front', 'top']
        info['modalities'] = ['rgb', 'segm']
        info['action_bounds'] = {'low': np.array([ 0.25, -0.5 ], dtype=np.float32), 'high': np.array([ 0.75, 0.5 ], dtype=np.float32)}
        info['robot_components'] = [2, 3, 4]
        
        info['steps'] = 1
        info['success'] = True
        info['failure'] = False
        prompt, prompt_assets = process_vima_prompt(cfg['task'], info['lang_goal'], visual_prompt_dict)
        info['prompt'] = prompt
        info['prompt_assets'] = prompt_assets
        reward = 0

        # Unlikely, but a safety check to prevent leaks.
        if task.mode == 'val' and seed > (-1 + 10000):
            raise Exception("!!! Seeds for val set will overlap with the test set !!!")

        # Start video recording (NOTE: super slow)
        if record:
            env.start_rec(f'{dataset.n_episodes+1:06d}')

        # Rollout expert policy
        for _ in range(task.max_steps):
            act = agent.act(obs, info)
            episode.append((obs, act, reward, info))
            
    
            obs, reward, done, info = env.step(act)

            tmp = info.copy()
            tmp.pop('lang_goal')
            info['obj_id_to_info'] = tmp
            info['n_objects'] = len(info['obj_id_to_info'])
            info['end_effector_type'] = 'suction'
            info['difficulty'] = 'easy'
            info['views'] = ['front', 'top']
            info['modalities'] = ['rgb', 'segm']
            info['action_bounds'] = {'low': np.array([ 0.25, -0.5 ], dtype=np.float32), 'high': np.array([ 0.75, 0.5 ], dtype=np.float32)}
            info['robot_components'] = [2, 3, 4]
            
            info['steps'] = 1
            info['success'] = True
            info['failure'] = False

            info['seed'] = seed
            lang_goal = info['lang_goal']
            if ('done' not in lang_goal) and ('solved' not in lang_goal):
                prompt, prompt_assets = process_vima_prompt(cfg['task'], lang_goal, visual_prompt_dict)
                
            else:
                prompt, prompt_assets = None, None
            info['prompt'] = prompt
            info['prompt_assets'] = prompt_assets

            total_reward += reward
            print(f'Total Reward: {total_reward:.3f} | Done: {done} | Goal: {lang_goal}')
            if done:
                break
        
        episode.append((obs, None, reward, info))

        # End video recording
        if record:
            env.end_rec()

        # Only save completed demonstrations.
        if save_data and total_reward > 0.99:
            dataset.add_vima(seed, episode, cfg['n'])
            



if __name__ == '__main__':
    main()

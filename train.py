"""Main training script."""

import os
from pathlib import Path
import numpy as np
import shutil
import re  # 用于从文件名中解析 step 数

import torch
from cliport import agents
from cliport.dataset import RavensDataset, RavensMultiTaskDataset
from cliport.dataset_real import RealDataset

import hydra
import wandb
import time
import torch.backends.cudnn as cudnn
cudnn.benchmark = True


def move_semantic_database_to_exp(dataset_path, exp_path):
    copy_list = ['visual_database', 'visual_database.npy', 'text_database.npy', 'extrinsics.yaml', 'intrinsics.yaml']
    for name in copy_list:
        src = os.path.join(dataset_path, name)
        dst = os.path.join(exp_path, name)
        # Remove the destination if it exists
        if os.path.exists(dst):
            if os.path.isdir(dst):  # If it's a directory
                shutil.rmtree(dst)  # Remove the directory and its contents
            else:  # If it's a file
                os.remove(dst)  # Remove the file

        if os.path.isdir(src):  # Check if it's a directory
            shutil.copytree(src, dst)  # Copy entire folder
        else:  # It's a file
            shutil.copy2(src, dst)  # Copy file with metadata


def train(self, dataset, lan_key=None, show_lan=False):
    time_0 = time.time()
    img, p0, p0_theta, lan, checker = self.get_sample(dataset, augment=True, lan_key=lan_key)
    step = self.total_steps + 1
    if show_lan:
        print(lan)
    loss = self.attention.train(img, lan, p0, p0_theta)
    time_0 = time.time() - time_0
    self.local_log.append(loss)
    print(f'Train Iter: {step} Loss: {loss:.4f} time: {time_0:.4f}')
    self.total_steps = step


@hydra.main(config_path="./cliport/cfg", config_name='train')
def main(cfg):
    # Logger
    np.random.seed(cfg['gem']['seed'])  # make sure the training data is same among methods

    # Checkpoint saver (原始代码里有 last.ckpt 逻辑，这里保持但不使用)
    hydra_dir = Path(os.getcwd())
    checkpoint_path = os.path.join(cfg['train']['train_dir'], 'checkpoints')
    last_checkpoint_path = os.path.join(checkpoint_path, 'last.ckpt')
    last_checkpoint = last_checkpoint_path if os.path.exists(last_checkpoint_path) and cfg['train']['load_from_last_ckpt'] else None

    max_epochs = cfg['train']['n_steps'] // cfg['train']['n_demos']
    data_root = cfg['train']['data_root']
    data_dir = cfg['train']['data_dir']
    task = cfg['train']['task']
    agent_type = cfg['train']['agent']
    n_demos = cfg['train']['n_demos']
    n_val = cfg['train']['n_val']
    name = '{}-{}-{}'.format(task, agent_type, n_demos)
    n_steps = cfg['train']['n_steps']
    save_freq_step = cfg['train']['save_freq_step']
    val_freq_step = save_freq_step
    augment = cfg['dataset']['augment']['use_augment']
    dataset_type = cfg['dataset']['type']
    print(cfg['train']['exp_folder'])

    # Dataset
    if 'real' in dataset_type:
        move_semantic_database_to_exp(data_root, cfg['train']['train_dir'])
        train_ds = RealDataset(data_root, task, cfg, n_demos=n_demos, augment=augment)
    else:
        if 'multi' in dataset_type:
            train_ds = RavensMultiTaskDataset(
                data_dir, cfg, group=task, mode='train',
                n_demos=n_demos, augment=augment
            )
            # val_ds = RavensMultiTaskDataset(data_dir, cfg, group=task, mode='val', n_demos=n_val, augment=False)
        else:
            train_ds = RavensDataset(
                os.path.join(data_dir, '{}-train'.format(task)),
                cfg, n_demos=n_demos, augment=augment
            )
            # val_ds = RavensDataset(os.path.join(data_dir, '{}-val'.format(task)), cfg, n_demos=n_val, augment=False)

    # Initialize agent
    agent = agents.names[agent_type](name, cfg, train_ds, None)

    # ---------- Resume from checkpoint (optional) ----------.
    resume_path = cfg['train'].get('resume_path', "")
    if resume_path:
        # 现在命令行传入的是绝对路径，直接用即可
        resume_path_abs = resume_path
        print(f"[train] Resuming from checkpoint: {resume_path_abs}")
        agent.load(resume_path_abs)

        base = os.path.basename(resume_path_abs)
        # 支持 steps=370000.pt 或 steps_370000.pt
        m = re.search(r"steps[=_](\d+)", base)
        if m:
            agent.total_steps = int(m.group(1))
            print(f"[train] Set agent.total_steps = {agent.total_steps}")
        else:
            print("[train] WARNING: cannot parse steps from filename; keeping agent.total_steps =", agent.total_steps)
    # ------------------------------------------------------

    # Initialize wandb
    wandb.init(project="lepp real")

    log = {}  # Ensure log is initialized if not already

    # train agent and save snapshot
    pick_loss_list = []
    place_loss_list = []
    loss_list = []

    while agent.total_steps < n_steps:

        time0 = time.time()
        step, total_loss, losses = agent.train_new()

        pick_loss_list.append(losses[0])
        place_loss_list.append(losses[1])
        loss_list.append(total_loss)

        # Log metrics to wandb
        wandb.log({
            'step': step,
            'pick_loss': losses[0],
            'place_loss': losses[1],
            'total_loss': total_loss,
            'step_time': time.time() - time0
        })
        print(f'Train Iter: {step} PickLoss: {losses[0]:.7f} PlaceLoss: {losses[1]:.7f} '
              f'Loss: {total_loss:.7f} Step time: {time.time()-time0}')

        if (step != 0) and (step % save_freq_step) == 0:
            agent.save(models_dir=cfg['train']['log_dir'])
            log['pick_loss'] = pick_loss_list
            log['place_loss'] = place_loss_list
            log['total_loss'] = loss_list
            np.save(os.path.join(cfg['train']['log_dir'], 'log.npy'), log)

    wandb.finish()


if __name__ == '__main__':
    main()
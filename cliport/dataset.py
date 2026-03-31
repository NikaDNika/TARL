"""Image dataset."""

import os
import pickle
import warnings
import copy
import time 

import numpy as np
from torch.utils.data import Dataset
import cv2
import glob

from cliport import tasks
from cliport.tasks import cameras
from cliport.utils import utils

from PIL import Image

from gem.parser import parse_instruction
from gem.configs import preprocess_topdown_rgbd, organize_topdown_img

# See transporter.py, regression.py, dummy.py, task.py, etc.
PIXEL_SIZE = 0.003125
CAMERA_CONFIG = cameras.RealSenseD415.CONFIG
BOUNDS = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])

# Names as strings, REVERSE-sorted so longer (more specific) names are first.
TASK_NAMES = (tasks.names).keys()
TASK_NAMES = sorted(TASK_NAMES)[::-1]


class RavensDataset(Dataset):
    """A simple image dataset class."""

    def __init__(self, path, cfg, n_demos=0, augment=False, subtask=None):
        """A simple RGB-D image dataset."""
        self._path = path
        self.root_path = "/" + os.path.join(*path.split("/")[:-1])

        self.cfg = cfg
        self.sample_set = []
        self.max_seed = -1
        self.n_episodes = 0
        self.images = self.cfg['dataset']['images']
        self.cache = self.cfg['dataset']['cache']
        self.num_cameras = self.cfg['dataset']['num_cameras']
        self.camera_id = self.cfg['dataset']['camera_id']
        self.n_demos = n_demos
        self.augment = augment

        self.clip_type = self.cfg['dataset']['clip_type']
        self.task = self.cfg['task']
        self.use_image_goal = self.cfg['dataset']['use_image_goal']
        self.topdown = self.cfg['dataset']['topdown']
        self.image_text_ratio = cfg['dataset']['image_text_ratio']
        self.type = cfg['dataset']['type']

        self.subtask = subtask

        self.aug_theta_sigma = self.cfg['dataset']['augment']['theta_sigma'] if 'augment' in self.cfg['dataset'] else 60  # legacy code issue: theta_sigma was newly added
        if self.clip_type == 'vima':
            self.pix_size = 0.00390625
            self.in_shape = (128, 256, 6)
            self.bounds = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.3]])
        else:
            self.pix_size = 0.003125
            self.in_shape = (320, 160, 6)
            self.cam_config = cameras.RealSenseD415.CONFIG
            self.bounds = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])

        # Track existing dataset if it exists.
        color_path = os.path.join(self._path, 'action')
        if os.path.exists(color_path):
            for fname in sorted(os.listdir(color_path)):
                if '.pkl' in fname:
                    seed = int(fname[(fname.find('-') + 1):-4])
                    self.n_episodes += 1
                    self.max_seed = max(self.max_seed, seed)
                elif '.npy' in fname:
                    # vima data
                    seed = int(fname.split('.')[0])
                    self.n_episodes += 1
                    self.max_seed = max(self.max_seed, seed)

        color_path = os.path.join(self._path, '000000')
        if os.path.exists(color_path):
            file_list = os.listdir(self._path)
            if 'metadata.pkl' in file_list:
                file_list.remove('metadata.pkl')
            self.n_episodes = np.max(np.array(file_list).astype(int))
            self.max_seed = 2*self.n_episodes


        self._cache = {}

        if self.n_demos > 0:

            self.images = self.cfg['dataset']['images']
            self.cache = self.cfg['dataset']['cache']

            # Check if there sufficient demos in the dataset
            if self.n_demos > self.n_episodes:
                raise Exception(f"Requested training on {self.n_demos} demos, but only {self.n_episodes} demos exist in the dataset path: {self._path}.")

            episodes = np.random.choice(range(self.n_episodes), self.n_demos, False)
            self.set(episodes)


    def add(self, seed, episode):
        """Add an episode to the dataset.

        Args:
          seed: random seed used to initialize the episode.
          episode: list of (obs, act, reward, info) tuples.
        """
        color, depth, action, reward, info = [], [], [], [], []
        segm = []
        for obs, act, r, i in episode:
            color.append(obs['color'])
            depth.append(obs['depth'])
            segm.append(obs['segm'])
            action.append(act)
            reward.append(r)
            info.append(i)

        color = np.uint8(color)
        depth = np.float32(depth)
        segm = np.uint8(segm)

        def dump(data, field):
            field_path = os.path.join(self._path, field)
            if not os.path.exists(field_path):
                os.makedirs(field_path)
            fname = f'{self.n_episodes:06d}-{seed}.pkl'  # -{len(episode):06d}
            with open(os.path.join(field_path, fname), 'wb') as f:
                pickle.dump(data, f)

        dump(color, 'color')
        dump(depth, 'depth')
        dump(segm, 'segm')
        dump(action, 'action')
        dump(reward, 'reward')
        dump(info, 'info')

        self.n_episodes += 1
        self.max_seed = max(self.max_seed, seed)

    def add_vima(self, seed, episode, max_episode_n):
        """Add an episode to the dataset.

        Args:
          seed: random seed used to initialize the episode.
          episode: list of (obs, act, reward, info) tuples.
        """
        demo_folder_path = os.path.join(self._path, str(self.n_episodes).zfill(6))
        if not os.path.exists(demo_folder_path):
            os.makedirs(demo_folder_path)
        total_step_num = len(episode)
        for step in range(total_step_num-1):
            step_folder_path = os.path.join(demo_folder_path, str(step).zfill(6))
            obs, action, reward, info = episode[step]
            next_obs, _, _, _ = episode[step+1]


            obs_data = {'segm': {'front': obs['segm'][0][None, ...], 'top': obs['segm'][-1][None, ...]}, 
                        'ee': np.array([0])}
            action_data = {'pose0_position': action['pose0'][0][:2][None, ...],
                            'pose0_rotation': action['pose0'][1][None, ...],
                            'pose1_position': action['pose0'][0][:2][None, ...],
                            'pose1_rotation': action['pose0'][1][None, ...],}

            if not os.path.exists(step_folder_path):
                os.makedirs(step_folder_path)
            with open(os.path.join(step_folder_path, 'obs.pkl'), 'wb') as f:
                pickle.dump(obs_data, f)
            with open(os.path.join(step_folder_path, 'action.pkl'), 'wb') as f:
                pickle.dump(action_data, f)
            with open(os.path.join(step_folder_path, 'trajectory.pkl'), 'wb') as f:
                pickle.dump(info, f)
            
            rgb_top_path = os.path.join(step_folder_path, 'rgb_top')
            if not os.path.exists(rgb_top_path):
                os.makedirs(rgb_top_path)
            # if key == 'segm':
            #         interpolation_method = cv2.INTER_NEAREST
            #     else:
            #         interpolation_method = cv2.INTER_AREA
            # cv2.resize(
            #             obs[key][-1][80:400,:],
            #             (320, 160),
            #             interpolation=interpolation_method,
            #         )
            im = Image.fromarray(obs['color'][-1])
            im.save(os.path.join(rgb_top_path, "0.jpg"))
            
            im = Image.fromarray(next_obs['color'][-1])
            im.save(os.path.join(rgb_top_path, "1.jpg"))

            rgb_front_path = os.path.join(step_folder_path, 'rgb_front')
            if not os.path.exists(rgb_front_path):
                os.makedirs(rgb_front_path)
            im = Image.fromarray(obs['color'][0])
            im.save(os.path.join(rgb_front_path, "0.jpg"))

            im = Image.fromarray(next_obs['color'][0])
            im.save(os.path.join(rgb_front_path, "1.jpg"))

            

        self.n_episodes += 1
        self.max_seed = max(self.max_seed, seed)
        if self.n_episodes == max_episode_n-1:
            metadata = {'n_steps_min': 1, 'n_steps_max': 5, 'n_steps_mean': 3.0, 'seed_min': 0, 'seed_max': self.max_seed}
            with open(os.path.join(self._path, 'metadata.pkl'), 'wb') as f:
                pickle.dump(metadata, f)


    def set(self, episodes):
        """Limit random samples to specific fixed set."""
        self.sample_set = episodes

    def _load_field(self, episode_id, field, fname, cache):

        # Check if sample is in cache.
        if cache:
            if episode_id in self._cache:
                if field in self._cache[episode_id]:
                    return self._cache[episode_id][field]
            else:
                self._cache[episode_id] = {}

        # Load sample from files.
        path = os.path.join(self._path, field)
        file_path = os.path.join(path, fname)
        if fname.endswith('.npy'):
            data = np.load(file_path)
        else:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
        if cache:
            self._cache[episode_id][field] = data
        return data
    
    def load(self, episode_id, images=True, cache=False):
        # Use glob to directly find the file for the given episode_id.
        pattern = os.path.join(self._path, 'action', f'{episode_id:06d}-*.pkl')
        fnames = glob.glob(pattern)
        if not fnames:
            raise FileNotFoundError(f"No file matching pattern {pattern}")
        # Assume only one file per episode.
        fname = os.path.basename(fnames[0])
        # Extract seed; assuming fname format: "000123-456.pkl"
        seed = int(fname.split('-')[1].split('.')[0])
        
        # Define all fields to load.
        base_fields = ['color', 'depth', 'action', 'reward', 'info']
        # Use segm if it exists; otherwise, later assign segm = depth.
        segm_exists = os.path.exists(os.path.join(self._path, 'segm'))
        fields = base_fields + (['segm'] if segm_exists else [])
        
        # Load each field using the helper function.
        data = {field: self._load_field(episode_id, field, fname, cache) for field in fields}
        if 'segm' not in data:
            data['segm'] = data['depth']


        clip_topdown_crop_feature = [None] * len(data['action'])
        if self.clip_type in ['normal', 'c4max']:
            if self.topdown:
                clip_feature = self._load_field(episode_id, f'clip_topdown', fname, cache) / 255.
            else:
                pp_feature_crop = self._load_field(episode_id, f'clip', fname, cache)
                pick_feature_crop = self._load_field(episode_id, f'clip_pick', fname, cache)
                place_feature_crop = self._load_field(episode_id, f'clip_place', fname, cache)
                clip_feature = np.concatenate([pp_feature_crop[..., None], pick_feature_crop[..., None], place_feature_crop[..., None]], axis=-1) / 255.
                

            if self.use_image_goal:
                clip_topdown_crop_feature = self._load_field(episode_id, f'clip_topdown_crop', fname, cache) / 255.
            

        elif self.clip_type in ['dino']:
            pp_feature = self._load_field(episode_id, 'dino', fname, cache)
            pick_feature = self._load_field(episode_id, 'dino_pick', fname, cache)
            place_feature = self._load_field(episode_id, 'dino_place', fname, cache)
            clip_feature = np.concatenate([pp_feature[..., None],
                                        pick_feature[..., None],
                                        place_feature[..., None]], axis=-1)
            clip_feature = (clip_feature / 255.)
        elif self.clip_type in ['vima']:
            pick_feature = self._load_field(episode_id, 'clip_pick', fname, cache)[0, 0]
            place_feature = self._load_field(episode_id, 'clip_place', fname, cache)[0, 0]
            clip_feature = np.concatenate([pp_feature, pick_feature, place_feature], axis=-1)
        else:
            clip_feature = [None] * len(data['action'])
        

        if self.num_cameras == -1:
            data['color'], data['depth'], clip_feature = data['color'][:, -1:], data['depth'][:, -1:], clip_feature[:, -1:]
        elif self.num_cameras == 1:
            data['color'], data['depth'], clip_feature = data['color'][:, self.camera_id:self.camera_id+1], data['depth'][:, self.camera_id:self.camera_id+1], clip_feature[:, self.camera_id:self.camera_id+1]
        else:
            data['color'], data['depth'], clip_feature = data['color'][:, :self.num_cameras], data['depth'][:, :self.num_cameras], clip_feature[:, :self.num_cameras]

        # Reconstruct episode.
        episode = []
        for i in range(len(data['action'])):
            obs = {'color': data['color'][i],
                'depth': data['depth'][i],
                'segm': data['segm'][i]} if images else {}
            episode.append((obs, data['action'][i], data['reward'][i],
                            data['info'][i], clip_feature[i], clip_topdown_crop_feature[i]))
        return episode, seed

    def load_vimabench(self, episode_id, images=True, cache=False):
        

        # Get filename and random seed used to initialize episode.
        seed = None
        path = os.path.join(self._path, 'action')
        for fname in sorted(os.listdir(path)):
            if f'{episode_id:06d}' in fname:
                seed = int(fname[(fname.find('-') + 1):-4])

                # Load data.
                color = load_field(episode_id, 'color', fname)
                segm = load_field(episode_id, 'segm', fname)
                action = load_field(episode_id, 'action', fname)
                info = load_field(episode_id, 'info', fname)
                
                
                assert self.clip_type in ['vima']

                pick_feature = load_field(episode_id, 'clip_pick', fname)[0]
                place_feature = load_field(episode_id, 'clip_place', fname)[0]
                clip_feature = np.concatenate([(pick_feature+place_feature)/2, pick_feature, place_feature], axis=-1)

                clip_topdown_crop_feature = [None]*len(action)
                

                # Reconstruct episode.
                episode = []
                for i in range(len(action)):
                    obs = {'color': color[i], 'segm': segm[i]} if images else {}
                    episode.append((obs, action[i], None, info[i], clip_feature[i], clip_topdown_crop_feature[i]))
                return episode, seed
            
    def valload(self, episode_id, images=True, cache=False):
        def load_field(episode_id, field, fname):

            # Check if sample is in cache.
            if cache:
                if episode_id in self._cache:
                    if field in self._cache[episode_id]:
                        return self._cache[episode_id][field]
                else:
                    self._cache[episode_id] = {}

            # Load sample from files.
            path = os.path.join(self._path, field)
            data = pickle.load(open(os.path.join(path, fname), 'rb'))
            if cache:
                self._cache[episode_id][field] = data
            return data

        # Get filename and random seed used to initialize episode.
        seed = None
        path = os.path.join(self._path, 'action')
        for fname in sorted(os.listdir(path)):
            if f'{episode_id:06d}' in fname:
                seed = int(fname[(fname.find('-') + 1):-4])

                # Load data.
                color = load_field(episode_id, 'color', fname)
                depth = load_field(episode_id, 'depth', fname)
                action = load_field(episode_id, 'action', fname)
                reward = load_field(episode_id, 'reward', fname)
                info = load_field(episode_id, 'info', fname)
                

                # Reconstruct episode.
                episode = []
                for i in range(len(action)):
                    obs = {'color': color[i], 'depth': depth[i]} if images else {}
                    episode.append((obs, action[i], reward[i], info[i]))
                return episode, seed
            
    def get_image(self, obs, cam_config=None, camera_id=None):
        """Stack color and height images image."""

        # if self.use_goal_image:
        #   colormap_g, heightmap_g = utils.get_fused_heightmap(goal, configs)
        #   goal_image = self.concatenate_c_h(colormap_g, heightmap_g)
        #   input_image = np.concatenate((input_image, goal_image), axis=2)
        #   assert input_image.shape[2] == 12, input_image.shape

        if cam_config is None:
            cam_config = self.cam_config
        if camera_id is not None:
            cam_config = cam_config[camera_id:camera_id+1]
        # Get color and height maps from RGB-D images.
        cmap, hmap = utils.get_fused_heightmap(
            obs, cam_config, self.bounds, self.pix_size)
        img = np.concatenate((cmap,
                              hmap[Ellipsis, None],
                              hmap[Ellipsis, None],
                              hmap[Ellipsis, None]), axis=2)
        assert img.shape == self.in_shape, img.shape
        return img
    
    def get_clip_feature_image(self, obs, clip_feature, cam_config=None):
        """Stack color and height images image."""

        # if self.use_goal_image:
        #   colormap_g, heightmap_g = utils.get_fused_heightmap(goal, configs)
        #   goal_image = self.concatenate_c_h(colormap_g, heightmap_g)
        #   input_image = np.concatenate((input_image, goal_image), axis=2)
        #   assert input_image.shape[2] == 12, input_image.shape

        if cam_config is None:
            cam_config = self.cam_config

        # Get color and height maps from RGB-D images.
        obs = copy.copy(obs)
        obs['color'] = (clip_feature*255).astype(np.uint8) # convert 0-1 score to 0-255 just for reconstruction
        cmap, hmap = utils.get_fused_heightmap(
            obs, cam_config, self.bounds, self.pix_size)
        img = cmap
        assert img.shape == (self.in_shape[0], self.in_shape[1], clip_feature.shape[3])
        return img/255.

    def process_sample(self, datum, augment=True):
        # Get training labels from data sample.
        (obs, act, _, info, clip_feature, clip_topdown_crop_feature) = datum
        
        img = self.get_image(obs, camera_id=self.camera_id)
        topdown_view = {}
        for key in ['color', 'depth', 'segm']:
            interpolation_method = cv2.INTER_NEAREST if key == 'segm' else cv2.INTER_AREA
            tmp = cv2.resize(obs[key][-1][80:400,:], (320, 160), interpolation=interpolation_method)
            topdown_view[key] = np.rot90(np.fliplr(tmp), 1)

        if self.clip_type in ['normal', 'c4max', 'dino', 'vima']:
            if self.topdown:
                clip_feature_img = clip_topdown_crop_feature
                img = preprocess_topdown_rgbd(obs['color'][-1], obs['depth'][-1])
            else:
                clip_feature_img = self.get_clip_feature_image(obs, clip_feature) # channel0 is pp feature, channel1 is pick, channel2 is place. 
        
        elif self.clip_type == 'vima':
            act['pose0'] = [np.array([act['pose0_position'][0][0], act['pose0_position'][0][1], 0]),
                            act['pose0_rotation'][0]]
            act['pose1'] = [np.array([act['pose1_position'][0][0], act['pose1_position'][0][1], 0]),
                            act['pose1_rotation'][0]]
            obs['segm'][obs['segm']==1] = 0
            obs['segm'][obs['segm']==5] = 1
            obs['segm'][obs['segm']==6] = 1
            obs['segm'][obs['segm']==7] = 1
            img = np.concatenate([obs['color'][0],
                                 obs['segm'][0][..., None].astype(float),
                                 obs['segm'][0][..., None].astype(float),
                                 obs['segm'][0][..., None].astype(float)],
                                 axis=2
                                 )
            img = np.transpose(img, (1,0,2))
            clip_feature = np.transpose(clip_feature, (1,0,2))
            topdown_view = None
            info['lang_goal'] = info['prompt'].replace("{dragged_obj_1}", info['pick_name']).replace("{base_obj}", info['place_name'])
        else:
            clip_feature_img = np.ones([img.shape[0], img.shape[1]])
        
        p0, p1 = None, None
        p0_theta, p1_theta = None, None
        perturb_params =  None

        if act:
            p0_xyz, p0_xyzw = act['pose0']
            p1_xyz, p1_xyzw = act['pose1']
            p0 = utils.xyz_to_pix(p0_xyz, self.bounds, self.pix_size)
            p0_theta = -np.float32(utils.quatXYZW_to_eulerXYZ(p0_xyzw)[2])
            p1 = utils.xyz_to_pix(p1_xyz, self.bounds, self.pix_size)
            p1_theta = -np.float32(utils.quatXYZW_to_eulerXYZ(p1_xyzw)[2])
            p1_theta = p1_theta - p0_theta
            p0_theta = 0

        # Data augmentation.
        if augment:
            img, _, (p0, p1), perturb_params = utils.perturb(img, [p0, p1], theta_sigma=self.aug_theta_sigma, background_color=(0,0,0))
            clip_feature_img = utils.apply_perturbation(clip_feature_img, perturb_params)
            for key in ['color', 'depth', 'segm']:
                topdown_view[key] = utils.apply_perturbation(topdown_view[key], perturb_params)
            

        sample = {
            'img': img,
            'p0': p0, 'p0_theta': p0_theta,
            'p1': p1, 'p1_theta': p1_theta,
            'perturb_params': perturb_params,
            'clip_features': clip_feature_img,
        }

        sample['topdown_view'] = topdown_view

        # Add language goal if available.

        if 'lang_goal' not in info:
            warnings.warn("No language goal. Defaulting to 'task completed.'")

        if info and 'lang_goal' in info:
            sample['lang_goal'] = info['lang_goal']

            # ---- 使用当前数据集/子任务名，而不是全局 self.task ----
            # 单任务: get_curr_task() 返回 self.task
            # 多任务: RavensMultiTaskDataset.get_curr_task() 返回 self._task（具体子任务名）
            try:
                curr_task = self.get_curr_task()
            except AttributeError:
                curr_task = getattr(self, 'task', None)

            sample['p0_lang_goal'], sample['p1_lang_goal'] = \
                parse_instruction(curr_task, info['lang_goal'])
        else:
            sample['lang_goal'] = "task completed."
            sample['p0_lang_goal'], sample['p1_lang_goal'] = "task completed.", "task completed."

        return sample

    def process_goal(self, goal, perturb_params):
        

        return None

    def __len__(self):
        return len(self.sample_set)

    def __getitem__(self, idx):
        # Choose random episode.
        if len(self.sample_set) > 0:
            episode_id = np.random.choice(self.sample_set)
        else:
            episode_id = np.random.choice(range(self.n_episodes))
        episode, _ = self.load(episode_id, self.images, self.cache)

        # Is the task sequential like stack-block-pyramid-seq?
        is_sequential_task = '-seq' in self._path.split("/")[-1]

        # Return random observation action pair (and goal) from episode.
        i = np.random.choice(range(len(episode)-1))
        g = i+1 if is_sequential_task else -1
        sample, goal = episode[i], episode[g]

        # Process sample.
        sample = self.process_sample(sample, augment=self.augment)
        goal = self.process_goal(goal, perturb_params=sample['perturb_params'])

        return sample, goal
    
    def get_sample(self):
        # Choose random episode.
        if len(self.sample_set) > 0:
            episode_id = np.random.choice(self.sample_set)
        else:
            episode_id = np.random.choice(range(self.n_episodes))
        if self.clip_type == 'vima':
            episode, _ = self.load_vimabench(episode_id, self.images, self.cache)
        else:
            episode, _ = self.load(episode_id, self.images, self.cache)
            

        # Is the task sequential like stack-block-pyramid-seq?
        is_sequential_task = '-seq' in self._path.split("/")[-1]

        # Return random observation action pair (and goal) from episode.
        if len(episode)-1 == 0:
            i = 0
        else:
            i = np.random.choice(range(len(episode)-1))
        g = i+1 if is_sequential_task else -1
        sample, goal = episode[i], episode[g]

        # Process sample.
        sample = self.process_sample(sample, augment=self.augment)
        # goal = self.process_goal(goal, perturb_params=sample['perturb_params'])
        

        return sample
    
    def get_vima_image(self, obs):
        obs = copy.deepcopy(obs)
        front_view = {}
        for key in ['color', 'depth']:
            img = cv2.resize(
                                obs[key][0][480-320:],
                                (320, 160),
                                interpolation=cv2.INTER_AREA,
                            )
            front_view[key] = img
    
    def get_sample_vima(self, batch_size):
        # Choose random episode.
        episode_id = np.random.choice(range(self.n_episodes), batch_size, replace=True)
        top_views = []
        processed_samples = []
        for i in episode_id:
            episode, _ = self.load(i, self.images, self.cache)

            # Is the task sequential like stack-block-pyramid-seq?
            is_sequential_task = '-seq' in self._path.split("/")[-1]

            # Return random observation action pair (and goal) from episode.
            i = np.random.choice(range(len(episode)-1))
            # i=0
            g = i+1 if is_sequential_task else -1
            sample, goal = episode[i], episode[g]

            # Process sample.
            raw_sample = copy.deepcopy(sample)

            # front_view = {'color': raw_sample[0]['color'][0], 'depth': raw_sample[0]['depth'][0]}
            processed_sample = self.process_sample(sample, augment=self.augment)
            # processed_sample['p0'] = processed_sample['p0'][::-1] # vima uses horizontal obs
            # processed_sample['p1'] = processed_sample['p1'][::-1]
            # goal = self.process_goal(goal, perturb_params=sample['perturb_params'])
            #np.fliplr(np.rot90(img[...,:3]))
            
            top_view = processed_sample['topdown_view']

            top_views.append(top_view)
            processed_samples.append(processed_sample)
        return top_views, top_views, processed_samples
    
    def get_curr_task(self):
        if self.subtask is not None:
            return self.subtask
        else:
            return self.task

MULTI_TASKS={# goal-conditioned tasks
        'multi-language-conditioned': {
            'train': [
                'align-rope',
                'assembling-kits-seq-unseen-colors', # unseen here refers to training only seen splits to be consitent with single-task setting
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-unseen-google-objects-seq',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'val': [
                # 'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'test': [
                'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
        },}

class RavensMultiTaskDataset(RavensDataset):

    MULTI_TASKS = {
        # all tasks
        'multi-all': {
            'train': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
                'align-rope',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-unseen-google-objects-seq',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'val': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
                'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'test': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
                'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
        },

        # demo-conditioned tasks
        'multi-demo-conditioned': {
            'train': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
            ],
            'val': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
            ],
            'test': [
                'align-box-corner',
                'assembling-kits',
                'block-insertion',
                'manipulating-rope',
                'packing-boxes',
                'palletizing-boxes',
                'place-red-in-green',
                'stack-block-pyramid',
                'sweeping-piles',
                'towers-of-hanoi',
            ],
        },

        # goal-conditioned tasks
        'multi-language-conditioned': {
            'train': [
                'align-rope',
                'assembling-kits-seq-unseen-colors', # unseen here refers to training only seen splits to be consitent with single-task setting
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-unseen-google-objects-seq',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'val': [
                # 'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'test': [
                'align-rope',
                'assembling-kits-seq-seen-colors',
                'assembling-kits-seq-unseen-colors',
                'packing-boxes-pairs-seen-colors',
                'packing-boxes-pairs-unseen-colors',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-unseen-google-objects-seq',
                'packing-seen-google-objects-group',
                'packing-unseen-google-objects-group',
                'put-block-in-bowl-seen-colors',
                'put-block-in-bowl-unseen-colors',
                'stack-block-pyramid-seq-seen-colors',
                'stack-block-pyramid-seq-unseen-colors',
                'separating-piles-seen-colors',
                'separating-piles-unseen-colors',
                'towers-of-hanoi-seq-seen-colors',
                'towers-of-hanoi-seq-unseen-colors',
            ],
        },


        ##### multi-attr tasks
        'multi-attr-align-rope': {
            'train': [
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'align-rope',
            ],
            'test': [
                'align-rope',
            ],
            'attr_train_task': None,
        },

        'multi-attr-packing-shapes': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'packing-shapes',
            ],
            'test': [
                'packing-shapes',
            ],
            'attr_train_task': None,
        },

        'multi-attr-assembling-kits-seq-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-seen-colors', # seen only
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'assembling-kits-seq-unseen-colors',
            ],
            'test': [
                'assembling-kits-seq-unseen-colors',
            ],
            'attr_train_task': 'assembling-kits-seq-seen-colors',
        },

        'multi-attr-packing-boxes-pairs-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-seen-colors', # seen only
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'packing-boxes-pairs-unseen-colors',
            ],
            'test': [
                'packing-boxes-pairs-unseen-colors',
            ],
            'attr_train_task': 'packing-boxes-pairs-seen-colors',
        },

        'multi-attr-packing-unseen-google-objects-seq': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'packing-unseen-google-objects-seq',
            ],
            'test': [
                'packing-unseen-google-objects-seq',
            ],
            'attr_train_task': 'packing-seen-google-objects-group',
        },

        'multi-attr-packing-unseen-google-objects-group': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'packing-unseen-google-objects-group',
            ],
            'test': [
                'packing-unseen-google-objects-group',
            ],
            'attr_train_task': 'packing-seen-google-objects-seq',
        },

        'multi-attr-put-block-in-bowl-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-seen-colors', # seen only
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'put-block-in-bowl-unseen-colors',
            ],
            'test': [
                'put-block-in-bowl-unseen-colors',
            ],
            'attr_train_task': 'put-block-in-bowl-seen-colors',
        },

        'multi-attr-stack-block-pyramid-seq-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-seen-colors', # seen only
                'separating-piles-full',
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'stack-block-pyramid-seq-unseen-colors',
            ],
            'test': [
                'stack-block-pyramid-seq-unseen-colors',
            ],
            'attr_train_task': 'stack-block-pyramid-seq-seen-colors',
        },

        'multi-attr-separating-piles-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-seen-colors', # seen only
                'towers-of-hanoi-seq-full',
            ],
            'val': [
                'separating-piles-unseen-colors',
            ],
            'test': [
                'separating-piles-unseen-colors',
            ],
            'attr_train_task': 'separating-piles-seen-colors',
        },

        'multi-attr-towers-of-hanoi-seq-unseen-colors': {
            'train': [
                'align-rope',
                'assembling-kits-seq-full',
                'packing-boxes-pairs-full',
                'packing-shapes',
                'packing-seen-google-objects-seq',
                'packing-seen-google-objects-group',
                'put-block-in-bowl-full',
                'stack-block-pyramid-seq-full',
                'separating-piles-full',
                'towers-of-hanoi-seq-seen-colors', # seen only
            ],
            'val': [
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'test': [
                'towers-of-hanoi-seq-unseen-colors',
            ],
            'attr_train_task': 'towers-of-hanoi-seq-seen-colors',
        },

    }
    def __init__(self, path, cfg, group='multi-all',
                 mode='train', n_demos=100, augment=False):
        """A multi-task dataset."""
        self.root_path = path
        self.mode = mode
        self.tasks = self.MULTI_TASKS[group][mode]
        self.attr_train_task = self.MULTI_TASKS[group]['attr_train_task'] if 'attr_train_task' in self.MULTI_TASKS[group] else None

        self.cfg = cfg
        self.sample_set = {}
        self.max_seed = -1
        self.n_episodes = 0
        self.images = self.cfg['dataset']['images']
        self.cache = self.cfg['dataset']['cache']
        self.n_demos = n_demos
        self.augment = augment

        self.clip_type = self.cfg['dataset']['clip_type']
        self.use_image_goal = self.cfg['dataset']['use_image_goal']
        self.topdown = self.cfg['dataset']['topdown']
        self.image_text_ratio = cfg['dataset']['image_text_ratio']

        self.num_cameras = self.cfg['dataset']['num_cameras']
        self.camera_id = self.cfg['dataset']['camera_id']

        # high-level task name (e.g., "multi-language-conditioned")
        self.task = self.cfg['task']

        # dataset type ("multi", "simulation", etc.)
        self.type = self.cfg['dataset']['type']

        # subtask is only used in single-task dataset; keep for API compatibility
        self.subtask = None

        # cache dict used in RavensDataset.load()
        self._cache = {}

        self.aug_theta_sigma = self.cfg['dataset']['augment']['theta_sigma'] if 'augment' in self.cfg['dataset'] else 60  # legacy code issue: theta_sigma was newly added
        self.pix_size = 0.003125
        self.in_shape = (320, 160, 6)
        self.cam_config = cameras.RealSenseD415.CONFIG
        self.bounds = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])

        self.n_episodes = {}
        episodes = {}

        for task in self.tasks:
            task_path = os.path.join(self.root_path, f'{task}-{mode}')
            action_path = os.path.join(task_path, 'action')
            n_episodes = 0
            if os.path.exists(action_path):
                for fname in sorted(os.listdir(action_path)):
                    if '.pkl' in fname:
                        n_episodes += 1
            self.n_episodes[task] = n_episodes

            if n_episodes == 0:
                raise Exception(f"{task}-{mode} has 0 episodes. Remove it from the list in dataset.py")

            # Select random episode depending on the size of the dataset.
            episodes[task] = np.random.choice(range(n_episodes), min(self.n_demos, n_episodes), False)

        if self.n_demos > 0:
            self.images = self.cfg['dataset']['images']
            self.cache = False # TODO(mohit): fix caching for multi-task dataset
            self.set(episodes)

        self._path = None
        self._task = None

    def __len__(self):
        # Average number of episodes across all tasks
        total_episodes = 0
        for _, episode_ids in self.sample_set.items():
            total_episodes += len(episode_ids)
        avg_episodes = total_episodes // len(self.sample_set)
        return avg_episodes

    def __getitem__(self, idx):
        # Choose random task.
        self._task = np.random.choice(self.tasks)
        self._path = os.path.join(self.root_path, f'{self._task}')

        # Choose random episode.
        if len(self.sample_set[self._task]) > 0:
            episode_id = np.random.choice(self.sample_set[self._task])
        else:
            episode_id = np.random.choice(range(self.n_episodes[self._task]))
        episode, _ = self.load(episode_id, self.images, self.cache)

        # Is the task sequential like stack-block-pyramid-seq?
        is_sequential_task = '-seq' in self._path.split("/")[-1]

        # Return observation action pair (and goal) from episode.
        if len(episode) > 1:
            i = np.random.choice(range(len(episode)-1))
            g = i+1 if is_sequential_task else -1
            sample, goal = episode[i], episode[g]
        else:
            sample, goal = episode[0], episode[0]

        # Process sample
        sample = self.process_sample(sample, augment=self.augment)
        goal = self.process_goal(goal, perturb_params=sample['perturb_params'])

        return sample, goal

    def add(self, seed, episode):
        raise Exception("Adding tasks not supported with multi-task dataset")

    def load(self, episode_id, images=True, cache=False):
        if self.attr_train_task is None or self.mode in ['val', 'test']:
            self._task = np.random.choice(self.tasks)
        else:
            all_other_tasks = list(self.tasks)
            all_other_tasks.remove(self.attr_train_task)
            all_tasks = [self.attr_train_task] + all_other_tasks # add seen task in the front

            # 50% chance of sampling the main seen task and 50% chance of sampling any other seen-unseen task
            mult_attr_seen_sample_prob = 0.5
            sampling_probs = [(1-mult_attr_seen_sample_prob) / (len(all_tasks)-1)] * len(all_tasks)
            sampling_probs[0] = mult_attr_seen_sample_prob

            self._task = np.random.choice(all_tasks, p=sampling_probs)

        self._path = os.path.join(self.root_path, f'{self._task}-{self.mode}')
        return super().load(episode_id, images, cache)
    
    def valload(self, episode_id, images=True, cache=False):
        if self.attr_train_task is None or self.mode in ['val', 'test']:
            self._task = np.random.choice(self.tasks)
        else:
            all_other_tasks = list(self.tasks)
            all_other_tasks.remove(self.attr_train_task)
            all_tasks = [self.attr_train_task] + all_other_tasks # add seen task in the front

            # 50% chance of sampling the main seen task and 50% chance of sampling any other seen-unseen task
            mult_attr_seen_sample_prob = 0.5
            sampling_probs = [(1-mult_attr_seen_sample_prob) / (len(all_tasks)-1)] * len(all_tasks)
            sampling_probs[0] = mult_attr_seen_sample_prob

            self._task = np.random.choice(all_tasks, p=sampling_probs)

        self._path = os.path.join(self.root_path, f'{self._task}-{self.mode}')
        return super().valload(episode_id, images, cache)

    def get_curr_task(self):
        return self._task
    
    def get_sample(self):
        # Choose random task.
        self._task = np.random.choice(self.tasks)
        self._path = os.path.join(self.root_path, f'{self._task}')

        # Choose random episode.
        if len(self.sample_set[self._task]) > 0:
            episode_id = np.random.choice(self.sample_set[self._task])
        else:
            episode_id = np.random.choice(range(self.n_episodes[self._task]))
        episode, _ = self.load(episode_id, self.images, self.cache)

        # Is the task sequential like stack-block-pyramid-seq?
        is_sequential_task = '-seq' in self._path.split("/")[-1]

        # Return observation action pair (and goal) from episode.
        if len(episode) > 1:
            i = np.random.choice(range(len(episode)-1))
            g = i+1 if is_sequential_task else -1
            sample, goal = episode[i], episode[g]
        else:
            sample, goal = episode[0], episode[0]

        # Process sample
        sample = self.process_sample(sample, augment=self.augment)
        goal = self.process_goal(goal, perturb_params=sample['perturb_params'])

        return sample, goal
    
    def get_sample_vima(self):
        self._task = np.random.choice(self.tasks)
        self._path = os.path.join(self.root_path, f'{self._task}')
        # Choose random episode.
        if len(self.sample_set[self._task]) > 0:
            episode_id = np.random.choice(self.sample_set[self._task])
        else:
            episode_id = np.random.choice(range(self.n_episodes[self._task]))
        episode, _ = self.load(episode_id, self.images, self.cache)

        # Is the task sequential like stack-block-pyramid-seq?
        is_sequential_task = '-seq' in self._path.split("/")[-1]

        if len(episode) > 1:
            i = np.random.choice(range(len(episode)-1))
            g = i+1 if is_sequential_task else -1
            sample, goal = episode[i], episode[g]
        else:
            sample, goal = episode[0], episode[0]
        # Process sample.
        raw_sample = copy.deepcopy(sample)
        # front_view = {}
        # for key in ['color', 'depth']:
        #     img = cv2.resize(
        #                         raw_sample[0][key][0][480-320:],
        #                         (320, 160),
        #                         interpolation=cv2.INTER_AREA,
        #                     )
        #     front_view[key] = img
        # front_view = {'color': raw_sample[0]['color'][0], 'depth': raw_sample[0]['depth'][0]}
        processed_sample = self.process_sample(sample, augment=self.augment)
        # processed_sample['p0'] = processed_sample['p0'][::-1] # vima uses horizontal obs
        # processed_sample['p1'] = processed_sample['p1'][::-1]
        # goal = self.process_goal(goal, perturb_params=sample['perturb_params'])
        #np.fliplr(np.rot90(img[...,:3]))
        
        top_view = {'color': processed_sample['img'][...,:3], 'depth': processed_sample['img'][...,3]}
        return front_view, top_view, processed_sample

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
from sklearn.metrics.pairwise import cosine_similarity

import torch

from cliport.utils import utils
from cliport.agents.transporter_lang_goal import TwoStreamClipLingUNetLatTransporterAgent

from gem.clip_preprocess import CLIP_processor
from gem.vision_utils import getTopDownProjectImg, get_crop, convert_robot_action_to_pixel_action, transform, convert_pixel_action_to_robot_action
from gem.real_dataset_processor import (fuse_text_and_visual_maps, preprocess_obs, de_preprocess_action, load_yaml, fuse_text_and_visual_maps, 
                                         preprocess_topdown_rgbd, image_rot270)
from gem.clip_utils import get_clip_obs
from gem.gem_lang_goal import GEMAgent
from gem.pick_net import Attention
from gem.place_net import Transport
from gem_agent import load_test_images, load_image_database, check_action_valid

from gem.configs import (REAL_WORKSPACE_SIZE, REAL_TOPDOWN_RGBD_SIZE, REAL_CAMERA_RGBD_SIZE, REAL_TOPDOWN_ORIGIN, TOPDOWN_CAMERA_HEIGHT,
                          VISUAL_KERNEL_SIZE, IMAGE_TEXT_RATIO, TOPDOWN_CAMERA_NAME, GEM_CAMERA_LIST, VISUAL_CROP_SIZE)

def preprocess_cliport_obs(multiview_rgbs: dict, multiview_depths: dict, intrinsics: dict, extrinsics: dict):
    multiview_tfeatures_picking = dict()
    for k, v in multiview_depths.items():
        multiview_tfeatures_picking[k] = np.ones_like(v)
    topdown_rgb, topdown_depth, _ = get_clip_obs(multiview_rgbs, multiview_depths, multiview_tfeatures_picking, intrinsics, extrinsics)
    # organize topdown image and actions to robot view point
    topdown_rgb = image_rot270(topdown_rgb)
    topdown_depth = image_rot270(TOPDOWN_CAMERA_HEIGHT-topdown_depth)
    return topdown_rgb, topdown_depth

class CLIPortAgent():
    def __init__(self, experiment_folder: str, intrinsics: np.array, extrinsics: np.array):
        super().__init__()

        self.cfg = OmegaConf.load(os.path.join(experiment_folder, 'config.yaml'))

        agent_type = self.cfg['train']['agent']
        name = '{}-{}-{}'.format(self.cfg['train']['task'], agent_type, self.cfg['train']['n_demos'])
        self.agent = TwoStreamClipLingUNetLatTransporterAgent(name, self.cfg, None, None)
        
        self.device_type = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
        self.model_name = self.cfg['gem']['model_name']
        self.pick_kernel_name = self.cfg['gem']['pick_kernel_name']
        self.place_kernel_name = self.cfg['gem']['place_kernel_name']
        self.vlm_name = self.cfg['gem']['vlm_name'] # 'clip'
        self.dist = self.cfg['dataset']['type']
        self.init = False
        self.lan_emb_dim = 512
        self.crop_size = 64

        self.load(os.path.join(experiment_folder, "checkpoints"))
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics

    def load(self, checkpoint_path):
        model_path = os.path.join(checkpoint_path, 'latest.pt')
        self.agent.load_state_dict(torch.load(model_path))
        self.agent.to(device=self.device_type)
        self.agent.eval()

    def pickplace(self, observation_dict: dict):
        print("AGENT: cliport is processing.")

        multiview_rgbs, multiview_depths, instruction = observation_dict['rgbs'], observation_dict['depths'], observation_dict['instruction']
        topdown_rgb, topdown_height = preprocess_cliport_obs(multiview_rgbs, multiview_depths, self.intrinsics, self.extrinsics)
        pick_goal = instruction['pick_obj']
        place_goal = instruction['place_obj']

        img = np.concatenate([topdown_rgb / 255., 
                                topdown_height[..., None],
                                topdown_height[..., None],
                                topdown_height[..., None]], axis=2)

        pick_conf = self.agent.attention.forward(img, pick_goal, softmax=True).cpu().detach().numpy()
        # pick_conf = pick_conf.detach().cpu().numpy()
        argmax = np.argmax(pick_conf)
        argmax = np.unravel_index(argmax, shape=pick_conf.shape)
        p0_pix = argmax[:2]
        p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

        # Transport model forward pass.
        place_conf = self.agent.transport.forward(img, p0_pix, place_goal, softmax=True).cpu().detach().numpy()

        argmax = np.argmax(place_conf)
        argmax = np.unravel_index(argmax, shape=place_conf.shape)
        p1_pix = argmax[:2]
        p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])

        p0_pixel_action = np.array([p0_pix[0], p0_pix[1], p0_theta])
        p1_pixel_action = np.array([p1_pix[0], p1_pix[1], p0_theta + p1_theta])

        p0_pixel_action, p1_pixel_action = de_preprocess_action(p0_pixel_action, p1_pixel_action)

        pick_robot_action = convert_pixel_action_to_robot_action(p0_pixel_action)
        place_robot_action = convert_pixel_action_to_robot_action(p1_pixel_action)

        pickplace_action = {
                    'pick': pick_robot_action,
                    'place': place_robot_action,
                }
        
        if 'open' in place_goal or 'push' in place_goal or 'close' in place_goal:
            primitive = 'push'
        else:
            primitive = 'pickplace'
        return pickplace_action, primitive
    
if __name__ == "__main__":
    experiment_folder = "/home/mingxi/mingxi_ws/gem/LEPP/exps/pick-part-in-box-real-n-train3/cliport-unetl-score-vit-postLinearMul-3-unetl-eunet-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue"
    agent = CLIPortAgent(experiment_folder)

    multiview_rgbs, multiview_depths = load_test_images('/home/mingxi/mingxi_ws/gem/raw_data/pick-part-in-box-real/demo_2')
    instruction = {'instruction': 'pick red mug and place into brown box', 'pick_obj': 'red mug', 'place_obj': 'brown box'}
    action = agent.act(multiview_rgbs, multiview_depths, instruction)
    print(action)
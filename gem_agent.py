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
from gem.clip_utils import thresholding_clip_feature
from gem.real_dataset_processor import fuse_text_and_visual_maps, preprocess_obs, de_preprocess_action, load_yaml, fuse_text_and_visual_maps
from gem.gem_lang_goal import GEMAgent
from gem.pick_net import Attention
from gem.place_net import Transport

from gem.configs import (REAL_WORKSPACE_SIZE, REAL_TOPDOWN_RGBD_SIZE, REAL_CAMERA_RGBD_SIZE, REAL_TOPDOWN_ORIGIN, TOPDOWN_CAMERA_HEIGHT,
                          VISUAL_KERNEL_SIZE, IMAGE_TEXT_RATIO, TOPDOWN_CAMERA_NAME, GEM_CAMERA_LIST, VISUAL_CROP_SIZE)

def load_test_images(folder_path):
    raw_multiview_rgbs = dict()
    raw_multiview_depths = dict()
    for cam in GEM_CAMERA_LIST:
        rgb_path = os.path.join(folder_path, f"rgb_{cam}.png")
        rgb = np.array(Image.open(rgb_path))
        raw_multiview_rgbs[cam] = rgb
        
        depth_path = os.path.join(folder_path, f"depth_{cam}_raw.npy")
        depth = np.load(depth_path)
        raw_multiview_depths[cam] = depth

    return raw_multiview_rgbs, raw_multiview_depths

def load_image_database(folder_path):
    image_database = dict()
    image_list: list[str] = os.listdir(folder_path)
    for image in image_list:
        object_name = image.split('.')[0]
        img_array = Image.open(os.path.join(folder_path, image))
        image_database[object_name] = np.asarray(img_array)
    return image_database

def check_action_valid(pickplace_action: dict):
    x_min, x_max = REAL_WORKSPACE_SIZE[0]
    y_min, y_max = REAL_WORKSPACE_SIZE[1]
    is_pick_valid = (x_min<pickplace_action['pick'][0]<x_max) and (y_min<pickplace_action['pick'][1]<y_max)
    is_place_valid = (x_min<pickplace_action['place'][0]<x_max) and (y_min<pickplace_action['place'][1]<y_max)
    return is_pick_valid and is_place_valid

class VisualDatabase:
    def __init__(self, experiment_folder: str, clip_processor: CLIP_processor):
        
        self.text_database = np.load(os.path.join(experiment_folder, "text_database.npy"), allow_pickle=True)[()]
        self.text_database = dict(sorted(self.text_database.items(), key=lambda item: item[0], reverse=True))

        self.visual_database = np.load(os.path.join(experiment_folder, "visual_database.npy"), allow_pickle=True)[()]
        self.visual_database = dict(sorted(self.visual_database.items(), key=lambda item: item[0], reverse=True))

        self.image_database: dict = load_image_database(os.path.join(experiment_folder, "visual_database"))
        self.image_database = dict(sorted(self.image_database.items(), key=lambda item: item[0], reverse=True))

        self.obj_list = list(self.text_database.keys())
        num_obj = len(self.obj_list)
        self.text_emb_list = np.asarray(list(self.text_database.values())).reshape(num_obj, -1)
        self.visual_emb_list = np.asarray(list(self.visual_database.values())).reshape(num_obj, -1)
        
        self.clip_processor = clip_processor

    def query_crop_image(self, text_instruction):
        if text_instruction in self.obj_list: # directly query on text
            crop_emb = self.lazy_query_crop(text_instruction)
            return crop_emb
        else: # query on text similarity
            text_emb = self.clip_processor.get_clip_text_feature(text_instruction)
            text_emb = np.asarray(text_emb.cpu().numpy()).reshape(1, -1)

            scores = cosine_similarity(self.text_emb_list, text_emb)
            scores = scores[:,0]
            all_max_choices = np.argwhere(scores == np.amax(scores))
            selection_idx = np.random.choice(all_max_choices.reshape(-1))
            selection_obj = self.obj_list[selection_idx]

            score = scores[selection_idx]
            crop = self.image_database[selection_obj]
            crop = crop if score > 0.965 else None
            
            return crop  
        
    def lazy_query_crop(self, text_instruction):
        return self.image_database[text_instruction]

    def query_crop_emb(self, text_instruction):
        if text_instruction in self.obj_list: # directly query on text
            crop_emb = self.lazy_query_crop_emb(text_instruction)
            return crop_emb
        else: # query on text similarity
            text_emb = self.clip_processor.get_clip_text_feature(text_instruction)
            text_emb = np.asarray(text_emb).reshape(1, -1)

            scores = cosine_similarity(self.text_emb_list, text_emb)
            scores = scores[:,0]
            all_max_choices = np.argwhere(scores == np.amax(scores))
            selection_idx = np.random.choice(all_max_choices.reshape(-1))
            selection_obj = self.obj_list[selection_idx]

            score = scores[selection_idx]
            crop_emb = self.visual_emb_list[selection_obj]
            crop_emb = crop_emb if score > 0.965 else None
            
            return crop_emb  
    
    def lazy_query_crop_emb(self, text_instruction):
        return self.visual_database[text_instruction]


class GEMAgent:
    def __init__(self, experiment_folder: str, use_image_goal=True, intrinsics=None, extrinsics=None):
        self.cfg = OmegaConf.load(os.path.join(experiment_folder, 'config.yaml'))

        self.clip_processor = CLIP_processor()
        self.query_tool = VisualDatabase(experiment_folder, self.clip_processor)
        
        self.device_type = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
        self.use_image_goal = use_image_goal
        self.model_name = self.cfg['gem']['model_name']
        self.pick_kernel_name = self.cfg['gem']['pick_kernel_name']
        self.place_kernel_name = self.cfg['gem']['place_kernel_name']
        self.vlm_name = self.cfg['gem']['vlm_name'] # 'clip'
        self.dist = self.cfg['dataset']['type']
        self.init = False
        self.lan_emb_dim = 512
        self.crop_size = 64

        if intrinsics is None:
            print("AGENT: loading existing intrinsics")
            self.intrinsics = load_yaml(os.path.join(experiment_folder, 'intrinsics.yaml'))  
        else:
            print("AGENT: loading extrinsics ros topics")
            self.intrinsics = intrinsics
        if extrinsics is None:
            print("AGENT: loading existing extrinsics")
            self.extrinsics = load_yaml(os.path.join(experiment_folder, 'extrinsics.yaml'))
        else:
            print("AGENT: loading extrinsics from tf tree")
            self.extrinsics = extrinsics

        self._build_gem_model()
        self.load(os.path.join(experiment_folder, "checkpoints"))

    def _build_gem_model(self):
        self.attention = Attention(cfg=self.cfg,
                                   device=self.device_type,
                                   preprocess=utils.preprocess,
                                   init=self.init, 
                                   model_name=self.model_name,
                                   kernel_name=self.pick_kernel_name,
                                   vlm_name=self.vlm_name,
                                   lan_kernel=True,
                                   dist=self.dist,
                                   vlm_model=self.clip_processor,
                                   lan_emb_dim=self.lan_emb_dim,)
        self.transport = Transport(cfg=self.cfg,
                                   device=self.device_type,
                                   preprocess=utils.preprocess,
                                   init=self.init, 
                                   model_name=self.model_name,
                                   kernel_name=self.place_kernel_name,
                                   vlm_name=self.vlm_name,
                                   crop_size=self.crop_size,
                                   lan_kernel=True,
                                   dist=self.dist,
                                   vlm_model=self.clip_processor,
                                   lan_emb_dim=self.lan_emb_dim,)

    def load(self, checkpoint_path):
        attention_path = os.path.join(checkpoint_path, f'attention_latest.pt')
        transporter_path = os.path.join(checkpoint_path, f'transporter_latest.pt')
        self.attention.load_state_dict(torch.load(attention_path))
        self.attention.to(device=self.device_type)
        self.transport.load_state_dict(torch.load(transporter_path))
        self.transport.to(device=self.device_type)

    def pickplace(self, observation_dict: dict):
        multiview_rgbs, multiview_depths, instruction = observation_dict['rgbs'], observation_dict['depths'], observation_dict['instruction']
        
        pick_goal = instruction['pick_obj']
        place_goal = instruction['place_obj']

        print("processing text map")
        normalize_depth = True
        topdown_rgb, topdown_height, pick_text_topdown, place_text_topdown, instruction_text_topdown, pick_text_emb, place_text_emb = preprocess_obs(multiview_rgbs, multiview_depths, instruction, self.intrinsics, self.extrinsics, self.clip_processor, normalize_depth=normalize_depth)
        img = np.concatenate([topdown_rgb / 255., 
                                topdown_height[..., None],
                                topdown_height[..., None],
                                topdown_height[..., None]], axis=2)

        pick_crop_image = self.query_tool.query_crop_image(pick_goal)
        place_crop_image = self.query_tool.query_crop_image(place_goal)

        pick_visual_feature_image, place_visual_feature_image = None, None
        if pick_crop_image is not None:
            print("GEM: Pick crop found. Processing visual map")
            pick_visual_feature_image, pick_crop_emb = self.clip_processor.get_clip_feature_from_image(topdown_rgb, pick_crop_image, kernel_size=VISUAL_KERNEL_SIZE, normalization=False)
            pick_visual_feature_image = thresholding_clip_feature(pick_visual_feature_image)
        else:
            print("GEM: No pick crop found. Processing visual map")
        if place_crop_image is not None:
            print("GEM: Place crop found. Processing visual map")
            place_visual_feature_image, place_crop_emb = self.clip_processor.get_clip_feature_from_image(topdown_rgb, place_crop_image, kernel_size=VISUAL_KERNEL_SIZE, normalization=False)
            place_visual_feature_image = thresholding_clip_feature(place_visual_feature_image)
        else:
            print("GEM: No place crop found. Processing visual map")
            

        textvisual_feature_pick = fuse_text_and_visual_maps(pick_text_topdown, pick_visual_feature_image)
        textvisual_feature_place = fuse_text_and_visual_maps(place_text_topdown, place_visual_feature_image)

        clip_feature_pick = np.repeat(textvisual_feature_pick[...,None], 3, axis=-1)
        pick_conf = self.attention.forward(img, clip_feature_pick, pick_goal, softmax=True)
        # pick_conf = pick_conf.detach().cpu().numpy()
        argmax = np.argmax(pick_conf)
        argmax = np.unravel_index(argmax, shape=pick_conf.shape)
        p0_pix = argmax[:2]
        p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

        # Transport model forward pass.
        clip_feature_place = np.repeat(textvisual_feature_place[...,None], 3, axis=-1)
        place_conf = self.transport.forward(img, clip_feature_place, place_goal, p0_pix, softmax=True)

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
        # if check_action_valid(pickplace_action):
        #     return pickplace_action
        # else:
        #     return None
    
if __name__ == "__main__":
    experiment_folder = "/home/mingxi/mingxi_ws/gem/LEPP/exps/pick-part-in-box-real-n-train1/LEPP-unetl-score-vit-postLinearMul-3-unetl-eunet-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue"
    agent = GEMAgent(experiment_folder)

    multiview_rgbs, multiview_depths = load_test_images('/home/mingxi/mingxi_ws/gem/raw_data/pick-part-in-box-real/demo_2')
    instruction = {'instruction': 'pick red mug and place into brown box', 'pick_obj': 'red mug', 'place_obj': 'brown box'}
    action = agent.act(multiview_rgbs, multiview_depths, instruction)
    print(action)
import numpy as np
import os
import matplotlib.pyplot as plt
import cv2
import scipy
import yaml
from tqdm import tqdm

import torch
import torch.nn.functional as F
import open3d
import skimage.transform
from PIL import Image

from gem.dataset_tool import dataTool
import gem.transformations as transformation
from gem.clip_preprocess import CLIP_processor
from gem.vision_utils import getTopDownProjectImg, get_crop, convert_robot_action_to_pixel_action, transform
from gem.clip_utils import get_clip_obs, convert_multiview_rgbd_to_multiview_rgbdc, thresholding_clip_feature

from gem.configs import (REAL_WORKSPACE_SIZE, REAL_TOPDOWN_RGBD_SIZE, REAL_CAMERA_RGBD_SIZE, REAL_TOPDOWN_ORIGIN, TOPDOWN_CAMERA_HEIGHT,
                          VISUAL_KERNEL_SIZE, IMAGE_TEXT_RATIO, TOPDOWN_CAMERA_NAME, GEM_CAMERA_LIST, VISUAL_CROP_SIZE, TOPDOWN_CAMERA_HEIGHT_NORM_RANGE)


def parse_instruction(instruction, task_name):
    if "pyramid" in task_name:
    # pick: pick {something} and place into {something}
        pick, place = instruction.split(' on ')
        pick_goal = " ".join(pick.split(' ')[1:-2])
        place_goal = " ".join(place.split(' ')[:])
    else:
        pick, place = instruction.split(' and ')
        pick_goal = " ".join(pick.split(' ')[1:])
        place_goal = " ".join(place.split(' ')[2:])
    return pick_goal, place_goal

def load_yaml(yaml_path: str):
    with open(yaml_path) as file:
        data = yaml.safe_load(file)
    return data

def minmax_norm(img: np.array):
    min_val = img.min()
    max_val = img.max()
    if max_val - min_val == 0:
        # If all values are the same, return an array of zeros (or a constant value like 1)
        return np.ones_like(img) * 0.1
    return (img - min_val) / (max_val - min_val)

def fuse_text_and_visual_maps(text_map, visual_map):
    if visual_map is not None:
        text_map_, visual_map_ = minmax_norm(text_map), minmax_norm(visual_map)
        return visual_map_*IMAGE_TEXT_RATIO + text_map_*(1-IMAGE_TEXT_RATIO)
    else:
        return minmax_norm(text_map)


def preprocess_topdown_rgbd(rgb, depth, normalize_depth=False):
    assert rgb.shape[:2] == REAL_CAMERA_RGBD_SIZE[:2]
    x_origin, y_origin = REAL_TOPDOWN_ORIGIN[0], REAL_TOPDOWN_ORIGIN[1]
    x_size, y_size = REAL_TOPDOWN_RGBD_SIZE[0], REAL_TOPDOWN_RGBD_SIZE[1]
    workspace_zmin, workspace_zmax = REAL_WORKSPACE_SIZE[2, 0], REAL_WORKSPACE_SIZE[2, 1]

    rgb = rgb[x_origin:x_origin+x_size, y_origin:y_origin+y_size]
    depth = depth[x_origin:x_origin+x_size, y_origin:y_origin+y_size]
    height = TOPDOWN_CAMERA_HEIGHT-depth

    # normalize depth to 0-1
    if normalize_depth:
        height_min, height_max = TOPDOWN_CAMERA_HEIGHT_NORM_RANGE
        height = (height - height_min) / (height_max - height_min)

    return rgb, height

def normalize_heightmap(height):
    height_min, height_max = TOPDOWN_CAMERA_HEIGHT_NORM_RANGE
    height = (height - height_min) / (height_max - height_min)
    return height

def preprocess_action(pick_pixel_action, place_pixel_action):
    pick_pixel_xyr = np.array([pick_pixel_action[0]-REAL_TOPDOWN_ORIGIN[0], pick_pixel_action[1]-REAL_TOPDOWN_ORIGIN[1], pick_pixel_action[2]])
    place_pixel_xyr = np.array([place_pixel_action[0]-REAL_TOPDOWN_ORIGIN[0], place_pixel_action[1]-REAL_TOPDOWN_ORIGIN[1], place_pixel_action[2]])
    
    # this minus operation only holds for topdown pick place
    pick_topdown_action = action_rot270(pick_pixel_xyr)
    place_topdown_action = action_rot270(place_pixel_xyr)
    
    return pick_topdown_action, place_topdown_action 

def de_preprocess_action(pick_pixel_action, place_pixel_action):
    
    # this minus operation only holds for topdown pick place
    pick_topdown_action = action_de_rot270(pick_pixel_action)
    place_topdown_action = action_de_rot270(place_pixel_action)
    
    # pick_topdown_action = np.array([pick_topdown_action[0]+REAL_TOPDOWN_ORIGIN[0], pick_topdown_action[1]+REAL_TOPDOWN_ORIGIN[1], pick_topdown_action[2]])
    # place_topdown_action = np.array([place_topdown_action[0]+REAL_TOPDOWN_ORIGIN[0], place_topdown_action[1]+REAL_TOPDOWN_ORIGIN[1], place_topdown_action[2]])
    
    return pick_topdown_action, place_topdown_action 

def image_rot270(img):
    return np.rot90(img, 3)

def action_rot270(action_xyr):
    img_shape = np.array(REAL_TOPDOWN_RGBD_SIZE[:2])
    xy, r = action_xyr[:2], action_xyr[2]
    # calculate xy
    angle = 270 * np.pi / 180
    rot_mat = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
    xy = rot_mat @ (xy - img_shape // 2) + img_shape // 2
    # r is already in the right frame
    r = r
    return np.array([xy[0], xy[1], r])

def action_de_rot270(action_xyr):
    img_shape = np.array(REAL_TOPDOWN_RGBD_SIZE[:2])
    xy, r = action_xyr[:2], action_xyr[2]
    # calculate xy
    angle = -270 * np.pi / 180
    rot_mat = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
    xy = rot_mat @ (xy - img_shape // 2) + img_shape // 2
    r = r
    return np.array([xy[0], xy[1], r])


def visualize_demo(demo: dict, save_path:str, idx:str):
    height_map = demo['height']
    rgb_map = demo['rgb']
    p0 = demo['p0']
    p0_theta = demo['p0_theta']
    p1 = demo['p1']
    p1_theta = demo['p1_theta']
    instruction_text = demo['instruction']
    text_features = demo['text_features']
    visualtext_features = demo['textvisual_features']

    # Create plots
    fig, axes = plt.subplots(3, 2)

    # Plot RGB map with vectors
    axes[0, 0].imshow(rgb_map)
    axes[0, 0].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[0, 0].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[0, 0].set_title("RGB Map")
    # axes[0, 0].legend()

    # Plot height map with vectors
    axes[0, 1].imshow(height_map, cmap='gray')
    axes[0, 1].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[0, 1].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[0, 1].set_title("Height Map")
    # axes[0, 1].legend()

    axes[1, 0].imshow(text_features[..., 1], cmap='gray')
    axes[1, 0].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[1, 0].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[1, 0].set_title("text map (pick)")
    # axes[1, 0].legend()

    axes[1, 1].imshow(text_features[..., 2], cmap='gray')
    axes[1, 1].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[1, 1].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[1, 1].set_title("text map (place)")
    # axes[1, 1].legend()

    axes[2, 0].imshow(visualtext_features[..., 1], cmap='gray')
    axes[2, 0].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[2, 0].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[2, 0].set_title("visualtext map (pick)")
    # axes[2, 0].legend()

    axes[2, 1].imshow(visualtext_features[..., 2], cmap='gray')
    axes[2, 1].quiver(p0[1], p0[0], np.cos(p0_theta), np.sin(p0_theta), color='red', scale=5, label='p0')
    axes[2, 1].quiver(p1[1], p1[0], np.cos(p1_theta), np.sin(p1_theta), color='blue', scale=5, label='p1')
    axes[2, 1].set_title("visualtext map (place)")
    # axes[2, 1].legend()

    # Add instruction text to the figure
    fig.suptitle(f"Instruction: {instruction_text}", fontsize=14)

    # Show the plots
    plt.tight_layout()

    visual_path = os.path.join(save_path, "debug_vis")
    if not os.path.exists(visual_path):
        os.makedirs(visual_path)
    plt.savefig(os.path.join(visual_path, f"demo_{str(idx).zfill(3)}.png"))
    plt.close()

def preprocess_obs(multiview_rgbs: dict, multiview_depths: dict, instruction: dict, intrinsics: dict, extrinsics: dict, clip_processor: CLIP_processor, parse=True, normalize_depth: bool=False):
    # topdown_rgb, topdown_height, = preprocess_topdown_rgbd(multiview_rgbs['kevin'], multiview_depths['kevin'])

    multiview_tfeatures_picking, pick_text_emb = convert_multiview_rgbd_to_multiview_rgbdc(clip_processor, multiview_rgbs, instruction['pick_obj'])
    multiview_tfeatures_placing, place_text_emb = convert_multiview_rgbd_to_multiview_rgbdc(clip_processor, multiview_rgbs, instruction['place_obj'])
    # prepare text clip obs
    
    topdown_rgb, topdown_depth, pick_text_topdown = get_clip_obs(multiview_rgbs, multiview_depths, multiview_tfeatures_picking, intrinsics, extrinsics)
    _, _, place_text_topdown = get_clip_obs(multiview_rgbs, multiview_depths, multiview_tfeatures_placing, intrinsics, extrinsics)
    # organize topdown image and actions to robot view point
    topdown_rgb = image_rot270(topdown_rgb)
    topdown_height = image_rot270(TOPDOWN_CAMERA_HEIGHT-topdown_depth)
    if normalize_depth:
        topdown_height = normalize_heightmap(topdown_height)

    if parse:
        instruction_text_topdown = np.zeros_like(topdown_height)
    else:
        multiview_tfeatures, _ = convert_multiview_rgbd_to_multiview_rgbdc(clip_processor, multiview_rgbs, instruction['instruction'])
        _, _, instruction_text_topdown = get_clip_obs(multiview_rgbs, multiview_depths, multiview_tfeatures, intrinsics, extrinsics)
        
        
    # organize topdown image and actions to robot view point
    pick_text_topdown = image_rot270(pick_text_topdown)
    place_text_topdown = image_rot270(place_text_topdown)

    if instruction['place_obj'] == 'None':
        place_text_topdown = np.ones_like(pick_text_topdown) * 0.01

    return topdown_rgb, topdown_height, pick_text_topdown, place_text_topdown, instruction_text_topdown, pick_text_emb, place_text_emb
    
class RealDataProcessor():
    def __init__(self, dataset_folder_path) -> None:
        
        file_list = os.listdir(dataset_folder_path)
        demo_folder_list = [s for s in file_list if s.startswith('demo_')]
        demo_folder_list = sorted(demo_folder_list, key=lambda x: int(x.split('_')[-1]))

        num_demos = len(demo_folder_list)
        visual_database_path = os.path.join(dataset_folder_path, "visual_database")
        os.makedirs(visual_database_path, exist_ok=True)
        visualization_path = os.path.join(dataset_folder_path, "visual_database")
        os.makedirs(visualization_path, exist_ok=True)

        self.clip_processor = CLIP_processor()
        
        self.camera_names = GEM_CAMERA_LIST
        intrinsics = load_yaml(os.path.join(dataset_folder_path, 'intrinsics.yaml'))
        extrinsics = load_yaml(os.path.join(dataset_folder_path, 'extrinsics.yaml'))

        self.visual_database = dict()
        self.text_database = dict()
        self.seen_object_names = list()
        self.seen_object_crop = dict()
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics
        self.num_demos = num_demos
        self.demo_folder_list = demo_folder_list
        self.visual_database_path = visual_database_path
        self.visualization_path = visualization_path
        self.dataset_folder_path = dataset_folder_path
        
    def save_visual_database(self):
        np.save(os.path.join(self.dataset_folder_path, "visual_database.npy"), self.visual_database)
        np.save(os.path.join(self.dataset_folder_path, "text_database.npy"), self.text_database)
    
    def update_visual_database(self, obj_name, obj_crop, obj_text_emb, obj_crop_emb):
        
        if (obj_name not in self.seen_object_names) and (obj_name != 'None'):
            self.seen_object_names.append(obj_name)
            self.seen_object_crop[obj_name] = obj_crop
            obj_image = Image.fromarray(obj_crop, "RGB")
            obj_image.save(os.path.join(self.visual_database_path, f"{obj_name}.png")) 

            self.visual_database[obj_name] = obj_crop_emb
            self.text_database[obj_name] = obj_text_emb

    def save_dataset_statistics(self, heights, reds, greens, blues):
        statistics = {
                        "heights_mean": np.mean(heights),
                        "heights_std": np.std(heights),
                        "reds_mean": np.mean(reds),
                        "reds_std": np.std(reds),
                        "greens_mean": np.mean(greens),
                        "greens_std": np.std(greens),
                        "blues_mean": np.mean(blues),
                        "blues_std": np.std(blues),
                        }
        np.save(os.path.join(self.dataset_folder_path, "dataset_statistics.npy"), statistics)
        print(statistics)

    def load_demo(self, demo_folder, camera_list=None):
        raw_multiview_rgbs = dict()
        raw_multiview_depths = dict()

        camera_list = self.camera_names if camera_list is None else camera_list
        for cam in camera_list:
            rgb_path = os.path.join(self.dataset_folder_path, demo_folder, f"rgb_{cam}.png")
            rgb = np.array(Image.open(rgb_path))
            raw_multiview_rgbs[cam] = rgb
            
            depth_path = os.path.join(self.dataset_folder_path, demo_folder, f"depth_{cam}_raw.npy")
            depth = np.load(depth_path)
            raw_multiview_depths[cam] = depth


        instruction = load_yaml(os.path.join(self.dataset_folder_path, demo_folder, "instruction.yaml"))

        pick_action_RT_robot = load_yaml(os.path.join(self.dataset_folder_path, demo_folder, "pick_pose.yaml"))
        place_action_RT_robot = load_yaml(os.path.join(self.dataset_folder_path, demo_folder, "place_pose.yaml"))
        pick_pixel_action = convert_robot_action_to_pixel_action(pick_action_RT_robot)
        place_pixel_action = convert_robot_action_to_pixel_action(place_action_RT_robot)

        pick_pixel_action = action_rot270(pick_pixel_action)
        place_pixel_action = action_rot270(place_pixel_action)
        return raw_multiview_rgbs, raw_multiview_depths, instruction, pick_pixel_action, place_pixel_action

    def save_dataset(self, demos):
        np.save(os.path.join(self.dataset_folder_path, "processed_demos.npy"), demos)

    def process_and_save(self):
        demos, heights, reds, greens, blues = [], [], [], [], []
        for demo in tqdm(self.demo_folder_list, desc="Processing demos", unit="demo"):
            idx = demo.split('_')[1]
            # prepare obs
            multiview_rgbs, multiview_depths, instruction, pick_topdown_action, place_topdown_action = self.load_demo(demo)
            normalize_depth = True
            topdown_rgb, topdown_height, pick_text_topdown, place_text_topdown, instruction_text_topdown, pick_text_emb, place_text_emb = preprocess_obs(multiview_rgbs, multiview_depths, instruction, self.intrinsics, self.extrinsics, self.clip_processor, normalize_depth=normalize_depth)
            # pick_topdown_action, place_topdown_action = preprocess_action(pick_action, place_action)
            pick_obj, place_obj = instruction['pick_obj'], instruction['place_obj']
            print(f"processing instruction: {instruction}")

            # prepare image clip obs for topdown only
            pick_crop, place_crop, pick_crop_emb, place_crop_emb = None, None, None, None
            pick_visual_feature_image, place_visual_feature_image, pickplace_visual_feature = None, None, None
            if pick_obj != "None": 
                pick_crop = get_crop(topdown_rgb, pick_topdown_action[:2], VISUAL_CROP_SIZE) if pick_obj not in self.seen_object_names else self.seen_object_crop[pick_obj]
                pick_visual_feature_image, pick_crop_emb = self.clip_processor.get_clip_feature_from_image(topdown_rgb, pick_crop, kernel_size=VISUAL_KERNEL_SIZE, normalization=False)
                pick_visual_feature_image = thresholding_clip_feature(pick_visual_feature_image)
            if place_obj != "None": 
                place_crop = get_crop(topdown_rgb, place_topdown_action[:2], VISUAL_CROP_SIZE) if place_obj not in self.seen_object_names else self.seen_object_crop[place_obj]
                place_visual_feature_image, place_crop_emb = self.clip_processor.get_clip_feature_from_image(topdown_rgb, place_crop, kernel_size=VISUAL_KERNEL_SIZE, normalization=False)
                place_visual_feature_image = thresholding_clip_feature(place_visual_feature_image)
            if pick_obj != "None" and place_obj != "None": 
                pickplace_visual_feature = np.stack([pick_visual_feature_image, place_visual_feature_image]).max(0)

            # fuse text and visual clip
            textvisual_feature_pick = fuse_text_and_visual_maps(pick_text_topdown, pick_visual_feature_image)
            textvisual_feature_place = fuse_text_and_visual_maps(place_text_topdown, place_visual_feature_image)
            textvisual_features = fuse_text_and_visual_maps(instruction_text_topdown, pickplace_visual_feature)
            
            final_text_features = np.stack([instruction_text_topdown, pick_text_topdown, place_text_topdown], axis=2)
            final_textvisual_features = np.stack([textvisual_features, textvisual_feature_pick, textvisual_feature_place], axis=2)    
            
            demo_processed = {
                                'height': topdown_height,
                                'rgb': topdown_rgb,
                                'text_features': final_text_features,
                                'textvisual_features': final_textvisual_features,
                                'p0': pick_topdown_action[:2],
                                'p0_theta': pick_topdown_action[-1],
                                'p1': place_topdown_action[:2],
                                'p1_theta': place_topdown_action[-1],
                                'instruction': instruction
                                }
            processed_rgb = Image.fromarray(topdown_rgb)
            processed_rgb.save(os.path.join(self.dataset_folder_path, demo, "topdown_rgb.png"))
            
            
            self.update_visual_database(instruction['pick_obj'], pick_crop, pick_text_emb, pick_crop_emb)
            self.update_visual_database(instruction['place_obj'], place_crop, place_text_emb, place_crop_emb)
            
            visualize_demo(demo_processed, self.dataset_folder_path, idx)

            demos.append(demo_processed)
            heights.append(topdown_height)
            reds.append(topdown_rgb[...,0])
            greens.append(topdown_rgb[...,1])
            blues.append(topdown_rgb[...,2])

        
        self.save_dataset_statistics(heights, reds, greens, blues)

        
        self.save_dataset(demos)
        self.save_visual_database()
        
        return demos

    

if __name__ == '__main__':
    file_path = '/home/mingxi/mingxi_ws/gem/datasets/franka_pickplace_diverse_object/pick-part-in-box-real-2sets-12obj/pick-part-in-box-real'

    processor = RealDataProcessor(file_path)
    demos = processor.process_and_save()

            
            

            
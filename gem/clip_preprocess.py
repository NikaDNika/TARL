import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel, AutoTokenizer, CLIPTextModelWithProjection, CLIPVisionModelWithProjection
import torchvision.transforms.functional as VF

import os 
import cv2
import pickle
import numpy as np
from tqdm import tqdm
import argparse
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity

from gem.clip_utils import image_clip_preprocess as clip_preprocess
from gem.parser import parse_instruction
from cliport.utils import utils
from cliport.tasks import cameras

from PIL import Image, ImageDraw, ImageFont
# import groundingdino.datasets.transforms as T

from gem.configs import (SIM_PIX_SIZE, SIM_BOUNDS,
                          VISUAL_KERNEL_SIZE, IMAGE_TEXT_RATIO, preprocess_topdown_rgbd)

class CLIP_processor():
    def __init__(self, clip_type='normal'):
        # set clip
        model_id = "openai/clip-vit-base-patch32"
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 只用本地缓存，不再访问 huggingface.co
        self.processor = CLIPProcessor.from_pretrained(
            model_id,
            local_files_only=True
        )
        self.model = CLIPModel.from_pretrained(
            model_id,
            local_files_only=True
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tmodel = CLIPTextModelWithProjection.from_pretrained(model_id).to(self.device)
        self.vmodel = CLIPVisionModelWithProjection.from_pretrained(model_id).to(self.device)

        self.image_preprocessor = clip_preprocess(224)

        self.vlm_type = clip_type
        if 'dino' in self.vlm_type:
            from vima.ground_dino import GroundingDINODetector
            self.detector = GroundingDINODetector()
            self.detector.load_model()

        self.model.eval()
        self.tmodel.eval()

    def get_clip_text_feature(self, lan_goal):
        # color_list = ['blue', 'red', 'green', 'yellow', 'brown', 'gray', 'cyan', 'orange', 'purple', 'pink', 'white']
        # for color in color_list:
        #     if color in lan_goal:
        #         lan_goal = lan_goal.replace(color, '')
        with torch.no_grad():
            text = self.tokenizer([lan_goal], padding=True, return_tensors="pt").to(self.device)
            text_features = self.tmodel(**text).text_embeds
        return text_features

    def get_clip_feature(self, img, lan_goal, kernel_size=40, stride=20, normalization=True, group='normal'):
        assert img.max() > 1., "the input img should be 0-255"
        if lan_goal == 'None':
            feature_shape = img.shape[:2]
            return np.ones(feature_shape)*0.01, None
        img = img.copy()
        with torch.no_grad():
            rgb_raw = torch.tensor(img).permute((2,0,1)).unsqueeze(0).to(self.device)
            pad_size = kernel_size // 2
            rgb = F.pad(input=rgb_raw, pad=(pad_size, pad_size, pad_size, pad_size), mode='constant')
            
            patches = rgb.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
            patches = patches.contiguous().view(patches.shape[0]*patches.shape[1], -1, kernel_size, kernel_size)
            patches = patches.permute((1,0,2,3))

            if group == 'cyclic':
                patches_rot_list = []
                for angle in range(3):
                    patches_rot_list.append(torch.rot90(patches, angle+1, [2, 3]))
                
                patches_rot = torch.cat([patches, *patches_rot_list], axis=0)

                patches_rot = self.image_preprocessor(patches_rot/255.)

                text = self.tokenizer([lan_goal], padding=True, return_tensors="pt").to(self.device)
                text_features = self.tmodel(**text).text_embeds

                score = self.model(input_ids=text.input_ids, pixel_values=patches_rot)
                scores = score.logits_per_image
                scores = scores.reshape([4,-1,1]).max(axis=0).values

            elif group == 'normal': 
                patches = self.image_preprocessor(patches/255.)

                text = self.tokenizer([lan_goal], padding=True, return_tensors="pt").to(self.device)
                text_features = self.tmodel(**text).text_embeds

                patches = patches.to(self.device)
                text = text.to(self.device)
                score = self.model(input_ids=text.input_ids, pixel_values=patches)
                scores = score.logits_per_image
                
            # clip the scores
            scores = scores.reshape(rgb.shape[0], patches.shape[0])
            scores = torch.clip(scores-scores.mean(dim=-1), 0, torch.inf)

            clip_feature = scores.reshape(rgb.shape[0], 1, int((rgb_raw.shape[2])/stride+1), int((rgb_raw.shape[3])/stride+1))
            clip_feature = nn.functional.interpolate(clip_feature, size=[rgb_raw.shape[2], rgb_raw.shape[3]], mode='bilinear', align_corners=True)
            clip_feature = clip_feature.squeeze()

            # # thresholding
            # clip_feature[clip_feature < threshold] = 0.
            del patches, rgb_raw
            # normalize scores
            if normalization:
                clip_feature = (clip_feature - clip_feature.min()) / (clip_feature.max() - clip_feature.min())

        return clip_feature.cpu().numpy(), text_features.cpu().numpy()
    
    def dino_load_image(self, image):
        # load image
        image_pil = Image.fromarray(image)  # load image

        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        image, _ = transform(image_pil, None)  # 3, h, w
        return image_pil, image
    
    def get_dino_feature(self, img, lan_goal, normalization=True):
        with torch.no_grad():
            H, W, C = img.shape
            dino_image_pil, dino_image = self.dino_load_image(img.astype(np.uint8))
            dino_semantic_map = np.zeros([H, W])

            boxes_filt, pred_phrases, scores = self.detector.get_grounding_output(dino_image, lan_goal, text_threshold=0.01)
            if len(boxes_filt) > 0:
                scores_mean = np.mean(scores)
                scores_max = np.max(scores)
                scores_min = np.min(scores)
                
                box = boxes_filt * torch.Tensor([W, H, W, H])
                # from xywh to xyxy
                box[:,:2] -= box[:,2:] / 2
                box[:,2:] += box[:,:2]
                for obj_i, obj in enumerate(box):
                    score = scores[obj_i]
                    if score-scores_mean > 0:
                        if normalization:
                            score = (score-scores_min) / (scores_max - scores_min)
                        xmin, ymin, xmax, ymax = int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3])
                        dino_semantic_map[ymin:ymax, xmin:xmax] = score
            
            else:
                dino_semantic_map = np.ones([H, W])*0.1
                pred_phrases = []

            # print(1)
        return dino_semantic_map, pred_phrases
    
    def get_clip_feature_from_image(self, img, img_goal, kernel_size=40, stride=20, normalization=True, group="normal"):
        img = img.copy()
        with torch.no_grad():
            rgb_raw = torch.tensor(img).permute((2,0,1)).unsqueeze(0).to(self.device)
            pad_size = kernel_size // 2
            rgb = F.pad(input=rgb_raw, pad=(pad_size, pad_size, pad_size, pad_size), mode='constant', value=47)

            patches = rgb.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
            patches = patches.contiguous().view(patches.shape[0]*patches.shape[1], -1, kernel_size, kernel_size)
            patches = patches.permute((1,0,2,3))

            goal = torch.from_numpy(img_goal).permute((2,0,1)).unsqueeze(0).to(self.device)
            patches = self.image_preprocessor(patches/255.)
            outputs = self.vmodel(pixel_values=patches)
            image_embeds = outputs['image_embeds']

            goal = self.image_preprocessor(goal/255.)

            if 'cyclic' in group:
                feature_list = []
                for angle in range(3):
                    rot_goal = torch.rot90(goal, angle+1, dims=(2, 3))

                    goal_outputs = self.vmodel(pixel_values=rot_goal)
                    goal_image_embeds = goal_outputs['image_embeds']
                    scores = torch.from_numpy(cosine_similarity(image_embeds.cpu().numpy(), goal_image_embeds.cpu().numpy()))
                    feature_list.append(scores)
                scores = torch.maximum(torch.stack(feature_list), axis=0)

            elif 'dihedral' in group:
                feature_list = []
                for angle in range(3):
                    rot_goal = torch.rot90(goal, angle+1, dims=(2, 3))

                    goal_image_embeds = self.vmodel(pixel_values=rot_goal)['image_embeds']
                    scores = torch.from_numpy(cosine_similarity(image_embeds.cpu().numpy(), goal_image_embeds.cpu().numpy()))
                    feature_list.append(scores)

                    goal_image_embeds = self.vmodel(pixel_values=VF.vflip(rot_goal))['image_embeds']
                    scores = torch.from_numpy(cosine_similarity(image_embeds.cpu().numpy(), goal_image_embeds.cpu().numpy()))
                    feature_list.append(scores)

                    goal_image_embeds = self.vmodel(pixel_values=VF.hflip(rot_goal))['image_embeds']
                    scores = torch.from_numpy(cosine_similarity(image_embeds.cpu().numpy(), goal_image_embeds.cpu().numpy()))
                    feature_list.append(scores)
                
                
                scores = torch.maximum(torch.stack(feature_list), axis=0)

            elif group == 'normal': 

                goal_outputs = self.vmodel(pixel_values=goal)
                goal_image_embeds = goal_outputs['image_embeds']

                scores = torch.from_numpy(cosine_similarity(image_embeds.cpu().numpy(), goal_image_embeds.cpu().numpy()))
            
            scores = scores.reshape(rgb.shape[0], patches.shape[0])
            # clip the scores
            scores = torch.clip(scores-scores.mean(dim=-1), 0, torch.inf)


            clip_feature = scores.reshape(rgb.shape[0], 1, int((rgb_raw.shape[2])/stride+1), int((rgb_raw.shape[3])/stride+1))
            clip_feature = nn.functional.interpolate(clip_feature, size=[rgb_raw.shape[2], rgb_raw.shape[3]], mode='bilinear', align_corners=True)

            clip_feature = clip_feature.squeeze().numpy()
            del patches, rgb_raw
            
            # normalize scores
            if normalization:
                clip_feature = (clip_feature - clip_feature.min()) / (clip_feature.max() - clip_feature.min())

        return clip_feature, goal_image_embeds.cpu().numpy()
    
    def get_clip_feature_from_text_and_image(self, img, lang_goal, img_goal, kernel_size=40, stride=20, normalization=True):
        clip_feature_text, text_emb = self.get_clip_feature(img, lang_goal, kernel_size=kernel_size, stride=stride, normalization=normalization)
        clip_feature_image, _ = self.get_clip_feature_from_image(img, img_goal, kernel_size=kernel_size, stride=stride, normalization=normalization)
        combined_feature = clip_feature_text*(1-IMAGE_TEXT_RATIO)+clip_feature_image*IMAGE_TEXT_RATIO
        if normalization:
            combined_feature = np.clip(combined_feature, 0, 1)
        # combined_feature = (combined_feature - combined_feature.min()) / (combined_feature.max() - combined_feature.min())
        return clip_feature_text, clip_feature_image, combined_feature, text_emb
    
    
    def encode_text_with_embeddings(self, instruction):
        return self.get_clip_text_feature(instruction)
    
def get_crop(rgb, pixel_xy, clip_kernel_size):
    pad_size = clip_kernel_size // 2
    pad_rgb = F.pad(input=torch.from_numpy(rgb).permute(2,0,1), pad=(pad_size, pad_size, pad_size, pad_size), mode='constant').permute(1,2,0).numpy()

    x, y = np.array(pixel_xy) + pad_size
    return pad_rgb[x-pad_size:x+pad_size, y-pad_size:y+pad_size, :]


def get_and_save_clip_features(data_folder_path, task_name, clip_feature_type='normal'):
    '''
    This function is only for simulation
    '''
    # data_folder_path = "/home/mingxi/mingxi_ws/LEPP/cliport/data/"
    # task_name = "put-block-in-bowl-seen-colors-train"
    processor = CLIP_processor(clip_feature_type)
    
    folder_path = os.path.join(data_folder_path, task_name)

    if clip_feature_type == 'normal':
        clip_feature_type = ''
    clip_path = os.path.join(folder_path, 'clip' + clip_feature_type)
    clip_pick_path = os.path.join(folder_path, 'clip_pick' + clip_feature_type)
    clip_place_path = os.path.join(folder_path, 'clip_place' + clip_feature_type)

    clip_crop_path = os.path.join(folder_path, 'clip_crop' + clip_feature_type)
    crop_database_path = os.path.join(folder_path, 'crop_database')
    clip_pick_crop_path = os.path.join(folder_path, 'clip_pick_crop' + clip_feature_type)
    clip_place_crop_path = os.path.join(folder_path, 'clip_place_crop' + clip_feature_type)

    clip_topdown_path = os.path.join(folder_path, 'clip_topdown' + clip_feature_type)
    clip_topdown_crop_path = os.path.join(folder_path, 'clip_topdown_crop' + clip_feature_type)
    
    color_path = os.path.join(folder_path, 'color')
    lan_path = os.path.join(folder_path, 'info')
    action_path = os.path.join(folder_path, 'action')
    depth_path = os.path.join(folder_path, 'depth')
    if not os.path.exists(clip_path):
        os.mkdir(clip_path)
    if not os.path.exists(clip_pick_path):
        os.mkdir(clip_pick_path)
    if not os.path.exists(clip_place_path):
        os.mkdir(clip_place_path)
    if not os.path.exists(clip_crop_path):
        os.mkdir(clip_crop_path)
    if not os.path.exists(clip_pick_crop_path):
        os.mkdir(clip_pick_crop_path)
    if not os.path.exists(clip_place_crop_path):
        os.mkdir(clip_place_crop_path)
    if not os.path.exists(clip_topdown_path):
        os.mkdir(clip_topdown_path)
    if not os.path.exists(clip_topdown_crop_path):
        os.mkdir(clip_topdown_crop_path)
    if not os.path.exists(crop_database_path):
        os.mkdir(crop_database_path)

    color_list = os.listdir(color_path)
    pbar = tqdm(total=len(color_list))
    crop_database_list = []
    pick_goal_list = []
    place_goal_list = []
    for color_name in color_list:
        episode_crop_database_list=[]
        colors = pickle.load(open(os.path.join(color_path, color_name), 'rb'))
        info = pickle.load(open(os.path.join(lan_path, color_name), 'rb'))
        action = pickle.load(open(os.path.join(action_path, color_name), 'rb'))
        depths = pickle.load(open(os.path.join(depth_path, color_name), 'rb'))
        features = []
        features_pick = []
        features_place = []
        features_crop = []
        features_pick_crop = []
        features_place_crop = []
        features_topdown_pp = []
        features_topdown_pick = []
        features_topdown_place = []
        features_topdown_pp_crop = []
        features_topdown_pick_crop = []
        features_topdown_place_crop = []
        for step in range(len(info)):
            lang_goal = info[step]['lang_goal']
            pick_goal, place_goal = parse_instruction(task_name, lang_goal)
            print(lang_goal)
            print(f"pick_goal:{pick_goal}, place_goal:{place_goal}")
            
            image = colors[step]
            depth = depths[step]
            rgb_views = []
            rgb_views_pick = []
            rgb_views_place = []
            rgb_views_crop = []
            rgb_views_pick_crop = []
            rgb_views_place_crop = []
            clip_kernel_size = VISUAL_KERNEL_SIZE
            
            bounds = SIM_BOUNDS
            pix_size = SIM_PIX_SIZE
            cam_config = cameras.RealSenseD415.CONFIG

            obs = {'color': image, 'depth':depth}
            cmap, _ = utils.get_fused_heightmap(obs, cam_config, bounds, pix_size)

            # assert len(obs['color'])==4, "No topdown view. Please check cameras.RealSenseD415.CONFIG"
            topdown_rgb = preprocess_topdown_rgbd(obs['color'][-1], obs['depth'][-1])[...,:3] * 255
            
            feat_combined_topdown_pick, _ = processor.get_clip_feature(topdown_rgb, pick_goal, clip_kernel_size)
            feat_combined_topdown_place, _ = processor.get_clip_feature(topdown_rgb, place_goal, clip_kernel_size)
            feat_combined_topdown_pp = (feat_combined_topdown_pick + feat_combined_topdown_place)/2
            # feat_combined_topdown_pp = (feat_combined_topdown_pp - feat_combined_topdown_pp.min()) / (feat_combined_topdown_pp.max()-feat_combined_topdown_pp.min())

            if action[step] is not None:
                p0_xyz = action[step]['pose0'][0]
                p1_xyz = action[step]['pose1'][0]
                p0 = utils.xyz_to_pix(p0_xyz, bounds, pix_size)
                p1 = utils.xyz_to_pix(p1_xyz, bounds, pix_size)
                
                crop0 = get_crop(cmap, p0, clip_kernel_size)
                crop1 = get_crop(cmap, p1, clip_kernel_size)
                _, _, feat_combined_topdown_pick_crop, _ = processor.get_clip_feature_from_text_and_image(topdown_rgb, pick_goal, crop0, clip_kernel_size)
                _, _, feat_combined_topdown_place_crop, _ = processor.get_clip_feature_from_text_and_image(topdown_rgb, place_goal, crop1, clip_kernel_size)
                # feat_combined_topdown_pp_crop = (feat_combined_topdown_pick_crop + feat_combined_topdown_place_crop)/2
                feat_combined_topdown_pp_crop = np.max(np.concatenate([feat_combined_topdown_pick_crop[...,None],feat_combined_topdown_place_crop[...,None]], axis=2), axis=2)
                # feat_combined_topdown_pp_crop = (feat_combined_topdown_pp_crop - feat_combined_topdown_pp_crop.min()) / (feat_combined_topdown_pp_crop.max()-feat_combined_topdown_pp_crop.min())
            else:
                feat_combined_topdown_pp_crop = feat_combined_topdown_pp
                feat_combined_topdown_pick_crop = feat_combined_topdown_pick
                feat_combined_topdown_place_crop = feat_combined_topdown_place

            for view_i in range(len(image)):
                # get feature for whole sentence goal
                # get feature for pick goal
                # get feature for place goal
                feat, _ = processor.get_clip_feature(image[view_i], lang_goal, clip_kernel_size)
                rgb_views.append(feat)
                feat_pick, pick_text_emb = processor.get_clip_feature(image[view_i], pick_goal, clip_kernel_size)
                rgb_views_pick.append(feat_pick)
                feat_place, place_text_emb = processor.get_clip_feature(image[view_i], place_goal, clip_kernel_size)
                rgb_views_place.append(feat_place)

                pick_text_emb = processor.get_clip_text_feature(pick_goal)
                place_text_emb = processor.get_clip_text_feature(place_goal)

                if action[step] is not None:
                    
                    _, _, feat_combined_pick, _ = processor.get_clip_feature_from_text_and_image(image[view_i], pick_goal, crop0, clip_kernel_size)
                    _, _, feat_combined_place, _ = processor.get_clip_feature_from_text_and_image(image[view_i], place_goal, crop1, clip_kernel_size)
                    feat_combined_pp = np.max(np.concatenate([feat_combined_pick[...,None],feat_combined_place[...,None]], axis=2), axis=2)
                    # feat_combined_pp = (feat_combined_pp - feat_combined_pp.min()) / (feat_combined_pp.max()-feat_combined_pp.min())
                    rgb_views_crop.append(feat_combined_pp)
                    rgb_views_pick_crop.append(feat_combined_pick)
                    rgb_views_place_crop.append(feat_combined_place)

                
                    episode_crop_database_list.append({'pick_text_emb':pick_text_emb.cpu().numpy(), 'pick_crop':crop0.astype(int),
                                            'place_text_emb':place_text_emb.cpu().numpy(), 'place_crop':crop1.astype(int),
                                            'pick_obj_name':pick_goal, 'place_obj_name':place_goal})
                else:
                    # feat_combined_pp = np.zeros_like(image[view_i])[...,0:1]
                    rgb_views_crop.append(feat)
                    rgb_views_pick_crop.append(feat_pick)
                    rgb_views_place_crop.append(feat_place)
            
            pick_goal_list.append(pick_goal)
            place_goal_list.append(place_goal)
                
            features.append(np.stack(rgb_views))
            features_pick.append(np.stack(rgb_views_pick))
            features_place.append(np.stack(rgb_views_place))

            
            features_crop.append(np.stack(rgb_views_crop))
            features_pick_crop.append(np.stack(rgb_views_pick_crop))
            features_place_crop.append(np.stack(rgb_views_place_crop))

            features_topdown_pp.append(feat_combined_topdown_pp)
            features_topdown_pick.append(feat_combined_topdown_pick)
            features_topdown_place.append(feat_combined_topdown_place)

            features_topdown_pp_crop.append(feat_combined_topdown_pp_crop)
            features_topdown_pick_crop.append(feat_combined_topdown_pick_crop)
            features_topdown_place_crop.append(feat_combined_topdown_place_crop)
            

        features = (np.stack(features)*255).astype(np.uint8) #convert for storage efficiency
        features_pick = (np.stack(features_pick)*255).astype(np.uint8)
        features_place = (np.stack(features_place)*255).astype(np.uint8)
        features_crop = (np.stack(features_crop)*255).astype(np.uint8)
        features_pick_crop = (np.stack(features_pick_crop)*255).astype(np.uint8)
        features_place_crop = (np.stack(features_place_crop)*255).astype(np.uint8)
        features_topdown = (np.concatenate([np.stack(features_topdown_pp)[..., None], 
                                            np.stack(features_topdown_pick)[..., None], 
                                            np.stack(features_topdown_place)[..., None]], axis=-1)*255).astype(np.uint8)
        features_crop_topdown = (np.concatenate([np.stack(features_topdown_pp_crop)[..., None], 
                                                 np.stack(features_topdown_pick_crop)[..., None], 
                                                 np.stack(features_topdown_place_crop)[..., None]], axis=-1)*255).astype(np.uint8)
        fname = color_name  # -{len(episode):06d}
        crop_database_list.append(episode_crop_database_list)
        with open(os.path.join(clip_path, fname), 'wb') as f:
            pickle.dump(features, f)
        with open(os.path.join(clip_pick_path, fname), 'wb') as f:
            pickle.dump(features_pick, f)
        with open(os.path.join(clip_place_path, fname), 'wb') as f:
            pickle.dump(features_place, f)

        with open(os.path.join(clip_pick_crop_path, fname), 'wb') as f:
            pickle.dump(features_pick_crop, f)
        with open(os.path.join(clip_place_crop_path, fname), 'wb') as f:
            pickle.dump(features_place_crop, f)
        with open(os.path.join(clip_crop_path, fname), 'wb') as f:
            pickle.dump(features_crop, f)

        with open(os.path.join(clip_topdown_path, fname), 'wb') as f:
            pickle.dump(features_topdown, f)
        with open(os.path.join(clip_topdown_crop_path, fname), 'wb') as f:
            pickle.dump(features_crop_topdown, f)
        
        pbar.update(1)
    
    with open(os.path.join(crop_database_path, 'crop_database.npy'), 'wb') as f:
            pickle.dump(crop_database_list, f)
    

    

def get_and_save_dino_features(data_folder_path, task_name, feature_type='dino'):
    '''
    This function is only for simulation
    '''
    # data_folder_path = "/home/mingxi/mingxi_ws/LEPP/cliport/data/"
    # task_name = "put-block-in-bowl-seen-colors-train"
    processor = CLIP_processor(feature_type)
    
    folder_path = os.path.join(data_folder_path, task_name)

    clip_path = os.path.join(folder_path, 'dino')
    clip_pick_path = os.path.join(folder_path, 'dino_pick')
    clip_place_path = os.path.join(folder_path, 'dino_place')
    
    color_path = os.path.join(folder_path, 'color')
    lan_path = os.path.join(folder_path, 'info')
    action_path = os.path.join(folder_path, 'action')
    depth_path = os.path.join(folder_path, 'depth')
    if not os.path.exists(clip_path):
        os.mkdir(clip_path)
    if not os.path.exists(clip_pick_path):
        os.mkdir(clip_pick_path)
    if not os.path.exists(clip_place_path):
        os.mkdir(clip_place_path)

    color_list = os.listdir(color_path)
    pbar = tqdm(total=len(color_list))
    crop_database_list = []
    pick_goal_list = []
    place_goal_list = []
    for color_name in color_list:
        episode_crop_database_list=[]
        color = pickle.load(open(os.path.join(color_path, color_name), 'rb'))
        info = pickle.load(open(os.path.join(lan_path, color_name), 'rb'))
        action = pickle.load(open(os.path.join(action_path, color_name), 'rb'))
        depth = pickle.load(open(os.path.join(depth_path, color_name), 'rb'))
        features = []
        features_pick = []
        features_place = []
        for step in range(len(info)):
            lang_goal = info[step]['lang_goal']
            pick_goal, place_goal = parse_instruction(task_name, lang_goal)
            print(lang_goal)
            print(f"pick_goal:{pick_goal}, place_goal:{place_goal}")
            
            image = color[step]
            dep = depth[step]
            rgb_views = []
            rgb_views_pick = []
            rgb_views_place = []
            
            

            for view_i in range(len(image)):
                # get feature for whole sentence goal
                # get feature for pick goal
                # get feature for place goal
                feat, _ = processor.get_dino_feature(image[view_i], lang_goal)
                rgb_views.append(feat)
                feat_pick, pick_text_emb = processor.get_dino_feature(image[view_i], pick_goal)
                rgb_views_pick.append(feat_pick)
                feat_place, place_text_emb = processor.get_dino_feature(image[view_i], place_goal)
                rgb_views_place.append(feat_place)

                
            
            pick_goal_list.append(pick_goal)
            place_goal_list.append(place_goal)
                
            features.append(np.stack(rgb_views))
            features_pick.append(np.stack(rgb_views_pick))
            features_place.append(np.stack(rgb_views_place))

            

        features = (np.stack(features)*255).astype(np.uint8) #convert for storage efficiency
        features_pick = (np.stack(features_pick)*255).astype(np.uint8)
        features_place = (np.stack(features_place)*255).astype(np.uint8)

        fname = color_name  # -{len(episode):06d}
        crop_database_list.append(episode_crop_database_list)
        with open(os.path.join(clip_path, fname), 'wb') as f:
            pickle.dump(features, f)
        with open(os.path.join(clip_pick_path, fname), 'wb') as f:
            pickle.dump(features_pick, f)
        with open(os.path.join(clip_place_path, fname), 'wb') as f:
            pickle.dump(features_place, f)
        
        pbar.update(1)

if __name__ == "__main__":
    # Create the parser
    parser = argparse.ArgumentParser(description="Example script to demonstrate argparse usage.")

    # Add arguments
    parser.add_argument("data_path", type=str, default="/home/mingxi/mingxi_ws/LEPP/cliport/data/", help="An example of an optional argument")
    parser.add_argument('task', action='append', type=str,
                        help='Add a value to the list')
    parser.add_argument("mode", type=str, default="train", help="mode")
    parser.add_argument("cliptype", type=str, default="normal", help="cliptype")
    parser.add_argument("use_image_goal", type=bool, default=False, help="cliptype")

    # Parse the arguments
    args = parser.parse_args()

    # Use the arguments
    print("data_path:", args.data_path)
    print("task:", args.task)
    # data_folder_path = "/home/mingxi/mingxi_ws/LEPP/cliport/data/"
    # process_task_list = ["put-block-in-bowl-unseen-colors-val"]
    data_folder_path = args.data_path
    task_list = args.task
    mode = args.mode
    cliptype = args.cliptype
    use_image_goal = args.use_image_goal

    process_task_list = []
    for name in task_list:
        process_task_list.append(f"{name}-{mode}")

    for task in process_task_list:
        print(f"processing {task}")
        if 'dino' in cliptype:
            get_and_save_dino_features(data_folder_path, task, cliptype)
        else:
            get_and_save_clip_features(data_folder_path, task, cliptype)
import os
import json
import random
import numpy as np
import torch
import wandb
import time
import yaml
import cv2
import copy
from pathlib import Path
from omegaconf import OmegaConf
import torch.nn.functional as F

from cliport.utils import utils
from cliport.tasks import cameras

from gem.pick_net import Attention
from gem.place_net import Transport

from gem.clip_preprocess import CLIP_processor
from gem.parser import parse_instruction
from gem.dataset_tool import dataTool
import gem.clip_revised as clip_revised
from gem.clip_revised.clip import build_model, tokenize
from transformers import CLIPTextModel, CLIPTokenizer

from gem.configs import preprocess_topdown_rgbd, organize_topdown_img


class GEMAgent(torch.nn.Module):
    def __init__(self, name, cfg, train_ds, test_ds):
        super().__init__()
        self.device_type = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.name = name
        self.cfg = cfg
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.total_steps = 0
        self.crop_size = 64

        self.pix_size = 0.003125
        self.in_shape = (320, 160, 6)
        self.cam_config = cameras.RealSenseD415.CONFIG
        self.bounds = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])

        self.val_repeats = cfg['train']['val_repeats']
        self.save_steps = cfg['train']['save_steps']

        self.use_image_goal = cfg['dataset']['use_image_goal']
        self.topdown = cfg['dataset']['topdown']
        self.image_text_ratio = cfg['dataset']['image_text_ratio']
        if cfg['dataset']['num_cameras'] == 1:
            self.camera_id = cfg['dataset']['camera_id']
        else:
            self.camera_id = None

        self.task = cfg['train']['task']

        if 'multi' in self.task and ('multi-processed' not in self.task):
            if self.train_ds is not None:
                MULTI_TASKS_list = self.train_ds.MULTI_TASKS
            elif self.test_ds is not None:
                from cliport.dataset import MULTI_TASKS
                MULTI_TASKS_list = MULTI_TASKS
            else:
                print('no MULTI_TASKS list found')
        else:
            MULTI_TASKS_list = None

        if self.use_image_goal and cfg['dataset']['type'] == 'simulation':
            if self.train_ds is not None:
                mode = 'train'
                self.query_tool = dataTool(self.train_ds, self.task, mode, MULTI_TASKS_list)
            elif self.test_ds is not None:
                mode = 'val'
                self.query_tool = dataTool(self.test_ds, self.task, mode, MULTI_TASKS_list)
            else:
                print('no crop base found')
        self.parse = cfg['gem']['enable_parse']

        self.model_name = cfg['gem']['model_name']
        self.pick_kernel_name = cfg['gem']['pick_kernel_name']
        self.place_kernel_name = cfg['gem']['place_kernel_name']
        self.vlm_name = cfg['gem']['vlm_name']
        self.init = True

        self.clip_type = self.cfg['dataset']['clip_type']
        self.vlm_model = CLIP_processor(self.clip_type)
        self.lan_emb_dim = 512

        if "-sd" in self.model_name:
            pretrained_model = "openai/clip-vit-base-patch32"
            self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model)
            self.text_encoder = CLIPTextModel.from_pretrained(pretrained_model)
            self.text_encoder.requires_grad_(False)
            self.text_encoder.eval()
            self.text_encoder.to(self.device_type)
        else:
            self.text_encoder, self.tokenizer = None, None

        if cfg['dataset']['type'] == 'real':
            self.dist = 'real'
        elif cfg['dataset']['type'] == 'realtable':
            self.dist = 'realtable'
        elif cfg['dataset']['type'] == 'realspot':
            self.dist = 'realspot'
        else:
            self.dist = 'transporter'

        # ================= Consistency config =================
        self.enable_consistency = bool(cfg['gem'].get('enable_consistency', False))
        self.lang_consistency_weight = float(cfg['gem'].get('lang_consistency_weight', 0.0))
        self.lang_consistency_prob = float(cfg['gem'].get('lang_consistency_prob', 1.0))

        paraphrase_path_cfg = cfg['gem'].get('paraphrase_path', 'gem/paraphrases.json')
        paraphrase_path = Path(paraphrase_path_cfg)
        if not paraphrase_path.is_absolute():
            repo_root = Path(__file__).resolve().parents[1]
            paraphrase_path = repo_root / paraphrase_path

        if paraphrase_path.exists():
            with open(paraphrase_path, 'r', encoding='utf-8') as f:
                self.paraphrases = json.load(f)
            print(f'[Consistency] Loaded paraphrases from: {paraphrase_path}')
            print(f'[Consistency] Number of source instructions with paraphrases: {len(self.paraphrases)}')
        else:
            self.paraphrases = {}
            print(f'[Consistency] paraphrase file not found: {paraphrase_path}')
            print('[Consistency] Will train without paraphrase consistency.')

        # =====================================================

        self._build_model()

        self.wb = cfg['wandb']['enable']
        if self.wb and (train_ds is not None):
            wandb.init(
                project="LEPP",
                name=cfg['wandb']['name'],
                config={
                    'agent_type': cfg['train']['agent'],
                    "task_name": cfg['train']['task'],
                    "n_demos": cfg['train']['n_demos'],
                    "obs_net": self.model_name,
                    "enable_consistency": self.enable_consistency,
                    "lang_consistency_weight": self.lang_consistency_weight,
                }
            )

    def _build_model(self):
        self.attention = Attention(
            cfg=self.cfg,
            device=self.device_type,
            preprocess=utils.preprocess,
            init=self.init,
            model_name=self.model_name,
            kernel_name=self.pick_kernel_name,
            vlm_name=self.vlm_name,
            lan_kernel=True,
            dist=self.dist,
            vlm_model=self.vlm_model,
            lan_emb_dim=self.lan_emb_dim,
        )
        self.transport = Transport(
            cfg=self.cfg,
            device=self.device_type,
            preprocess=utils.preprocess,
            init=self.init,
            model_name=self.model_name,
            kernel_name=self.place_kernel_name,
            vlm_name=self.vlm_name,
            crop_size=self.crop_size,
            lan_kernel=True,
            dist=self.dist,
            vlm_model=self.vlm_model,
            lan_emb_dim=self.lan_emb_dim,
        )

    # ================= Consistency helper =================
    def _sample_paraphrase(self, text):
        """随机返回 text 的一条 paraphrase；若不存在则返回 None。"""
        if (not self.enable_consistency) or (not text):
            return None
        if random.random() > self.lang_consistency_prob:
            return None

        cands = self.paraphrases.get(text, [])
        if not cands:
            return None

        # 过滤掉与原句相同的候选
        filtered = []
        text_norm = text.strip().lower()
        for x in cands:
            if isinstance(x, str) and x.strip() and x.strip().lower() != text_norm:
                filtered.append(x)

        if len(filtered) == 0:
            return None
        return random.choice(filtered)
    # =====================================================

    def train_new(self):
        start_time = time.time()

        out = self.train_ds.get_sample()
        if isinstance(out, (tuple, list)):
            frame = out[0]
        else:
            frame = out

        inp_img = frame['img']
        inp_clip_features = frame['clip_features']
        lan = frame['lang_goal']
        p0_lan = frame['p0_lang_goal']
        p1_lan = frame['p1_lang_goal']
        p0 = frame['p0']
        p0_theta = frame['p0_theta']
        p1, p1_theta = frame['p1'], frame['p1_theta']

        segm = None
        if frame.get('topdown_view', None) is not None:
            segm = frame['topdown_view']['segm']

        subtask = self.train_ds.get_curr_task()
        step = self.total_steps + 1

        # ============== Consistency: sample paraphrases ==============
        p0_lan_para = self._sample_paraphrase(p0_lan)
        p1_lan_para = self._sample_paraphrase(p1_lan)
        # =============================================================

        # pick 端：返回 (total, policy, relev, cons)
        loss0, pick_policy_loss, pick_relev_loss, pick_cons_loss = self.attention.train_step(
            inp_img,
            inp_clip_features,
            p0_lan,
            p0,
            p0_theta,
            subtask,
            segm=segm,
            lan_consistency=p0_lan_para,
            backprop=True
        )

        # place 端：返回 (total, policy, relev, cons)
        loss1, place_policy_loss, place_relev_loss, place_cons_loss = self.transport.train_step(
            inp_img,
            inp_clip_features,
            p1_lan,
            p0,
            p1,
            p1_theta,
            subtask,
            segm=segm,
            lan_consistency=p1_lan_para,
            backprop=True
        )

        total_loss = loss0 + loss1
        self.total_steps = step
        losses = [loss0, loss1]

        if self.wb:
            wandb.log({
                "pick_loss": loss0,
                "pick_policy_loss": pick_policy_loss,
                "pick_relev_loss": pick_relev_loss,
                "pick_cons_loss": pick_cons_loss,

                "place_loss": loss1,
                "place_policy_loss": place_policy_loss,
                "place_relev_loss": place_relev_loss,
                "place_cons_loss": place_cons_loss,

                "loss": total_loss,
                "time_per_step": time.time() - start_time
            })
        else:
            if step % 100 == 0:
                print(
                    f"[step {step}] "
                    f"pick_loss={loss0:.4f} (policy={pick_policy_loss:.4f}, relev={pick_relev_loss:.4f}, cons={pick_cons_loss:.4f}), "
                    f"place_loss={loss1:.4f} (policy={place_policy_loss:.4f}, relev={place_relev_loss:.4f}, cons={place_cons_loss:.4f}), "
                    f"total={total_loss:.4f}"
                )

        return step, total_loss, losses

    def _retrieve_object_crops(self, pick_text, place_text):
        pick_emb = self.vlm_model.get_clip_text_feature(pick_text)
        place_emb = self.vlm_model.get_clip_text_feature(place_text)
        pick_crop = self.query_tool.query_crop(pick_emb.cpu().numpy())[0]
        place_crop = self.query_tool.query_crop(place_emb.cpu().numpy())[0]
        return pick_crop, place_crop

    def act(self, obs, info, goal=None, parse_func=parse_instruction):
        lang_goal = info['lang_goal']
        subtask = self.test_ds.get_curr_task()
        pick_goal, place_goal = parse_func(self.task, lang_goal, subtask)
        rgb_views = []
        rgb_views_pick = []
        rgb_views_place = []
        image = obs['color']
        img = self.test_ds.get_image(obs, camera_id=self.camera_id)

        if self.clip_type in ['normal', 'c4max']:
            if self.topdown:
                img = preprocess_topdown_rgbd(obs['color'][-1], obs['depth'][-1])
                topdown_rgb = img[..., :3]
                if self.parse:
                    clip_feature_pick = self.vlm_model.get_clip_feature(topdown_rgb, pick_goal)[0][..., None]
                    clip_feature_place = self.vlm_model.get_clip_feature(topdown_rgb, place_goal)[0][..., None]
                else:
                    clip_feature_pick = clip_feature_place = self.vlm_model.get_clip_feature(topdown_rgb, lang_goal)[0][..., None]

            else:
                for view_i in range(len(image)):
                    feat, _ = self.vlm_model.get_clip_feature(image[view_i], lang_goal)
                    rgb_views.append(feat[..., None])

                    feat, _ = self.vlm_model.get_clip_feature(image[view_i], pick_goal)
                    rgb_views_pick.append(feat[..., None])

                    feat, _ = self.vlm_model.get_clip_feature(image[view_i], place_goal)
                    rgb_views_place.append(feat[..., None])

                if self.parse:
                    clip_feature_pick = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views_pick))
                    clip_feature_place = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views_place))
                else:
                    clip_feature_pick = clip_feature_place = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views))

        elif self.clip_type in ['dino']:
            for view_i in range(len(image)):
                feat, _ = self.vlm_model.get_dino_feature(image[view_i], lang_goal)
                rgb_views.append(feat[..., None])

                feat, _ = self.vlm_model.get_dino_feature(image[view_i], pick_goal)
                rgb_views_pick.append(feat[..., None])

                feat, _ = self.vlm_model.get_dino_feature(image[view_i], place_goal)
                rgb_views_place.append(feat[..., None])

            rgb_views = np.stack(rgb_views)
            rgb_views_pick = np.stack(rgb_views_pick)
            rgb_views_place = np.stack(rgb_views_place)

            if self.parse:
                clip_feature_pick = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views_pick))
                clip_feature_place = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views_place))
            else:
                clip_feature_pick = clip_feature_place = self.test_ds.get_clip_feature_image(obs, np.stack(rgb_views))

        starting_time = time.time()
        self.attention.eval()
        self.transport.eval()
        with torch.no_grad():
            clip_feature_pick = np.repeat(clip_feature_pick, 3, axis=-1)
            self.subtask = self.test_ds.get_curr_task()
            pick_conf = self.attention.forward(img, clip_feature_pick, pick_goal, softmax=True)
            argmax = np.argmax(pick_conf)
            argmax = np.unravel_index(argmax, shape=pick_conf.shape)
            p0_pix = argmax[:2]
            p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

            clip_feature_place = np.repeat(clip_feature_place, 3, axis=-1)
            place_conf = self.transport.forward(img, clip_feature_place, place_goal, p0_pix, softmax=True)
            argmax = np.argmax(place_conf)
            argmax = np.unravel_index(argmax, shape=place_conf.shape)
            p1_pix = argmax[:2]
            p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])

            hmap = img[:, :, 3]

        p0_xyz = utils.pix_to_xyz(p0_pix, hmap, self.bounds, self.pix_size)
        p1_xyz = utils.pix_to_xyz(p1_pix, hmap, self.bounds, self.pix_size)
        p0_xyzw = utils.eulerXYZ_to_quatXYZW((0, 0, -p0_theta))
        p1_xyzw = utils.eulerXYZ_to_quatXYZW((0, 0, -p1_theta))
        print(time.time() - starting_time)
        return {
            'pose0': (np.asarray(p0_xyz), np.asarray(p0_xyzw)),
            'pose1': (np.asarray(p1_xyz), np.asarray(p1_xyzw)),
            'pick': [p0_pix[0], p0_pix[1], p0_theta],
            'place': [p1_pix[0], p1_pix[1], p1_theta],
        }

    def act_vimabench(self, obs, info, parse_func=parse_instruction):
        def segmToObj(rgb_this_view, segm_this_view, obj_id):
            rgb_this_view[:, segm_this_view != obj_id] = np.array([47, 47, 47]).reshape(3, 1)
            ys, xs = np.nonzero(segm_this_view == obj_id)
            if len(xs) < 2 or len(ys) < 2:
                return None
            xmin, xmax = np.min(xs), np.max(xs)
            ymin, ymax = np.min(ys), np.max(ys)
            cropped_img = rgb_this_view[:, ymin:ymax + 1, xmin:xmax + 1]
            if cropped_img.shape[1] != cropped_img.shape[2]:
                diff = abs(cropped_img.shape[1] - cropped_img.shape[2])
                pad_before, pad_after = int(diff / 2), diff - int(diff / 2)
                if cropped_img.shape[1] > cropped_img.shape[2]:
                    pad_width = ((0, 0), (0, 0), (pad_before, pad_after))
                else:
                    pad_width = ((0, 0), (pad_before, pad_after), (0, 0))
                cropped_img = np.pad(
                    cropped_img,
                    pad_width,
                    mode="constant",
                    constant_values=47,
                )
            return cropped_img

        image = np.transpose(obs['rgb']['top'], (1, 2, 0))
        image[:, :4, :] = np.array([47])
        image[:, -4:, :] = np.array([47])
        image[:4, :, :] = np.array([47])
        image[-4:, :, :] = np.array([47])
        topdown_segm = obs['segm']['top']
        topdown_segm[topdown_segm == 1] = 0
        obj_ids = np.unique(obs['segm']['top'])
        obj_ids = obj_ids[obj_ids != 0]
        obj_ids = obj_ids[obj_ids != 1]
        for obj_id in obj_ids:
            topdown_segm[topdown_segm == obj_id] = 1
        img = np.concatenate([
            image,
            topdown_segm[..., None].astype(float),
            topdown_segm[..., None].astype(float),
            topdown_segm[..., None].astype(float)
        ], axis=2)
        img = np.transpose(img, (1, 0, 2))

        pick_info = info['prompt_assets']["dragged_obj_1"]['segm']['obj_info']
        pick_name = pick_info['obj_color'] + " " + pick_info['obj_name']
        place_info = info['prompt_assets']["base_obj"]['segm']['obj_info']
        place_name = place_info['obj_color'] + " " + place_info['obj_name']
        info['lang_goal'] = lang_goal = info['prompt'].replace("{dragged_obj_1}", pick_name).replace("{base_obj}", place_name)

        objects = {}
        for obj in ["base_obj", "dragged_obj_1"]:
            topdown_rgb = info['prompt_assets'][obj]['rgb']['top']
            topdown_segm = info['prompt_assets'][obj]['segm']['top']
            obj_id = info['prompt_assets'][obj]['segm']['obj_info']['obj_id']
            obj_image = segmToObj(topdown_rgb, topdown_segm, obj_id)
            objects[obj] = np.transpose(obj_image, (1, 2, 0))

        c4_rots = [0, 1, 2, 3]
        rgb = image
        pick_semantics, place_semantics = [], []
        for rot in c4_rots:
            pick_semantic, _ = self.vlm_model.get_clip_feature_from_image(
                rgb, np.rot90(objects["dragged_obj_1"], rot).copy(),
                kernel_size=40, stride=20, normalization=True)
            pick_semantics.append(pick_semantic)

            place_semantic, _ = self.vlm_model.get_clip_feature_from_image(
                rgb, np.rot90(objects["base_obj"], rot).copy(),
                kernel_size=40, stride=20, normalization=True)
            place_semantics.append(place_semantic)

        clip_feature_pick = np.max(np.stack(pick_semantics), axis=0)
        clip_feature_place = np.max(np.stack(place_semantics), axis=0)

        clip_feature_pick = np.transpose(clip_feature_pick, (1, 0, 2))
        clip_feature_place = np.transpose(clip_feature_place, (1, 0, 2))

        starting_time = time.time()
        self.attention.eval()
        self.transport.eval()
        with torch.no_grad():
            clip_feature_pick = np.repeat(clip_feature_pick, 3, axis=-1)
            pick_conf = self.attention.forward(img, clip_feature_pick, lang_goal, softmax=True)
            argmax = np.argmax(pick_conf)
            argmax = np.unravel_index(argmax, shape=pick_conf.shape)
            p0_pix = argmax[:2]
            p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

            clip_feature_place = np.repeat(clip_feature_place, 3, axis=-1)
            place_conf = self.transport.forward(img, clip_feature_place, lang_goal, p0_pix, softmax=True)
            argmax = np.argmax(place_conf)
            argmax = np.unravel_index(argmax, shape=place_conf.shape)
            p1_pix = argmax[:2]
            p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])

            hmap = img[:, :, 3]

        pix_size = 0.00390625
        p0_xyz = utils.pix_to_xyz(p0_pix, hmap, self.bounds, pix_size, skip_height=True)
        p1_xyz = utils.pix_to_xyz(p1_pix, hmap, self.bounds, pix_size, skip_height=True)
        p0_xyzw = utils.eulerXYZ_to_quatXYZW((0, 0, -p0_theta))
        p1_xyzw = utils.eulerXYZ_to_quatXYZW((0, 0, -p1_theta))
        print(time.time() - starting_time)
        return {
            'pose0': (np.asarray(p0_xyz), np.asarray(p0_xyzw)),
            'pose1': (np.asarray(p1_xyz), np.asarray(p1_xyzw)),
            'pick': [p0_pix[0], p0_pix[1], p0_theta],
            'place': [p1_pix[0], p1_pix[1], p1_theta],
        }

    def actReal(self, obs, info, goal=None, parse_func=parse_instruction):
        clip_feature_pick = obs['clip_pick']
        clip_feature_place = obs['clip_place']
        img = obs['img']
        lang_goal = info['lang_goal']

        self.attention.eval()
        self.transport.eval()
        with torch.no_grad():
            clip_feature_pick = np.repeat(clip_feature_pick, 3, axis=-1)
            pick_conf = self.attention.forward(img, clip_feature_pick, lang_goal, softmax=True)
            argmax = np.argmax(pick_conf)
            argmax = np.unravel_index(argmax, shape=pick_conf.shape)
            p0_pix = argmax[:2]
            p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

            clip_feature_place = np.repeat(clip_feature_place, 3, axis=-1)
            place_conf = self.transport.forward(img, clip_feature_place, lang_goal, p0_pix, softmax=True)
            argmax = np.argmax(place_conf)
            argmax = np.unravel_index(argmax, shape=place_conf.shape)
            p1_pix = argmax[:2]
            p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])

        return {
            'pick': [p0_pix[0], p0_pix[1], p0_theta],
            'place': [p1_pix[0], p1_pix[1], p1_theta],
        }

    def actDualTable(self, obs1, obs2, info):
        clip_feature_pick1 = obs1['clip_pick']
        clip_feature_place1 = obs1['clip_place']
        img1 = obs1['img']
        clip_feature_pick2 = obs2['clip_pick']
        clip_feature_place2 = obs2['clip_place']
        img2 = obs2['img']
        lang_goal = info['lang_goal']

        self.attention.eval()
        self.transport.eval()
        with torch.no_grad():
            clip_feature_pick1 = np.repeat(clip_feature_pick1, 3, axis=-1)
            clip_feature_pick2 = np.repeat(clip_feature_pick2, 3, axis=-1)
            pick_conf1 = self.attention.forward(img1, clip_feature_pick1, lang_goal, softmax=False)
            pick_conf2 = self.attention.forward(img2, clip_feature_pick2, lang_goal, softmax=False)
            pick_conf = torch.concat([pick_conf1, pick_conf2], axis=-1)
            pick_conf_shape = pick_conf.shape
            pick_conf = pick_conf.reshape(-1)
            pick_conf = F.softmax(pick_conf, dim=-1)
            pick_conf = pick_conf.reshape(pick_conf_shape[1:]).detach().cpu().numpy()
            pick_conf = pick_conf.transpose(1, 2, 0)
            argmax = np.argmax(pick_conf)
            argmax = np.unravel_index(argmax, shape=pick_conf.shape)
            p0_pix = argmax[:2]
            p0_theta = argmax[2] * (2 * np.pi / pick_conf.shape[2])

            if p0_pix[1] < pick_conf1.shape[-1]:
                pick_table = 1
                image_selected = img1
                p0_selected = p0_pix
            else:
                pick_table = 2
                image_selected = img2
                p0_selected = p0_pix - np.array([0, pick_conf1.shape[-1]])

            clip_feature_place1 = np.repeat(clip_feature_place1, 3, axis=-1)
            clip_feature_place2 = np.repeat(clip_feature_place2, 3, axis=-1)
            place_conf1 = self.transport.forward(
                img1, clip_feature_place1, lang_goal, p0_selected,
                softmax=False, crop_source=image_selected)
            place_conf2 = self.transport.forward(
                img2, clip_feature_place2, lang_goal, p0_selected,
                softmax=False, crop_source=image_selected)
            place_conf = torch.concat([place_conf1, place_conf2], axis=-1)
            place_conf_shape = place_conf.shape
            place_conf = place_conf.reshape(-1)
            place_conf = F.softmax(place_conf, dim=-1)
            place_conf = place_conf.reshape(place_conf_shape[1:]).detach().cpu().numpy()
            place_conf = place_conf.transpose(1, 2, 0)

            argmax = np.argmax(place_conf)
            argmax = np.unravel_index(argmax, shape=place_conf.shape)
            p1_pix = argmax[:2]
            p1_theta = argmax[2] * (2 * np.pi / place_conf.shape[2])

            if p1_pix[1] < place_conf1.shape[-1]:
                place_table = 1
                p1_selected = p1_pix
            else:
                place_table = 2
                p1_selected = p1_pix - np.array([0, place_conf1.shape[-1]])

        return {
            'pick_table': pick_table,
            'pick': [p0_selected[0], p0_selected[1], p0_theta],
            'place_table': place_table,
            'place': [p1_selected[0], p1_selected[1], p1_theta],
        }

    def save(self, models_dir):
        print(models_dir)
        checkpoint_path = f"{models_dir}/checkpoints/"

        os.makedirs(checkpoint_path, exist_ok=True)
        os.makedirs(os.path.join(checkpoint_path, "others"), exist_ok=True)

        self.eval()
        torch.save(self.state_dict(), os.path.join(checkpoint_path, f'steps={self.total_steps}.pt'))
        torch.save(self.attention.state_dict(), os.path.join(checkpoint_path, "others", f'attention_steps={self.total_steps}.pt'))
        torch.save(self.transport.state_dict(), os.path.join(checkpoint_path, "others", f'transporter_steps={self.total_steps}.pt'))
        torch.save(self.attention.state_dict(), os.path.join(checkpoint_path, "others", f'attention_latest.pt'))
        torch.save(self.transport.state_dict(), os.path.join(checkpoint_path, "others", f'transporter_latest.pt'))
        self.train()

        OmegaConf.save(self.cfg, os.path.join(models_dir, 'config.yaml'))
        print(f'Save {models_dir} model at {self.total_steps} iterations.')

    def load(self, model_path):
        state_dict = torch.load(model_path, map_location=self.device_type)

        has_relevancy_weights = any(
            k.startswith('attention.relev_head.') for k in state_dict.keys()
        )

        if not has_relevancy_weights:
            print('[GEMAgent.load] Checkpoint WITHOUT relevancy head detected.')
            if hasattr(self, 'attention') and hasattr(self.attention, 'learn_relevancy'):
                self.attention.learn_relevancy = False
                print('[GEMAgent.load] Forcing attention.learn_relevancy = False.')

            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print('[GEMAgent.load] Missing keys:', missing)
            print('[GEMAgent.load] Unexpected keys:', unexpected)

        else:
            print('[GEMAgent.load] Checkpoint WITH relevancy head detected.')
            if hasattr(self, 'attention') and hasattr(self.attention, 'learn_relevancy'):
                self.attention.learn_relevancy = True
                print('[GEMAgent.load] Forcing attention.learn_relevancy = True.')

            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print('[GEMAgent.load] Missing keys:', missing)
            print('[GEMAgent.load] Unexpected keys:', unexpected)

        self.to(device=self.device_type)
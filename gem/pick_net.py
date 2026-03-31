import os
import sys
file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)

import numpy as np
import torch
import torch.nn.functional as F

from gem.unet import ResUnet
from gem.unet_lan import ResUnet as ResUnetLan
from gem.unet_lan import (
    ResUnetCLIPHead, ResUnetCLIPHeadHuggingFace, ResUnetCLIPPostADD,
    ResUnetCLIPPostMul, ResUnetCLIPPostCat, ResUnetCLIPPostLinearADD,
    ResUnetCLIPPostLinearMul, ResUnetCLIPPostLinearMulSoft,
    ResUnetCLIPPostLinearMulSigmoid, ResUnetSigCLIPPostLinearADDSig,
    ResUnetCLIPPriorLinearMul, ResUnetWoLanCLIPPostLinearMul,
    ResUnetCLIPPostLinearMulNoDepth, ResUnetCLIPPostLinearMulSD
)

from gem.kernel_backbone_mlp_conv import BackBone, BackBoneDiffusion, BackBoneM, BackBoneSD
from gem.equ_unet import EquiUnet, EquiUnetCLIPPostLinearADD
from cliport.models.streams.two_stream_attention_lang_fusion import (
    TwoStreamAttentionLangFusionLatLEPP,
    TwoStreamAttentionLangFusionLatLEPPPostLinearMul
)

import gem.clip_revised as clip_revised
from gem.clip_revised.clip import build_model, tokenize
from gem.pretrain_kernel_backbone_mlp_conv import PreBackBone
from lifter import Transitor

from cliport.utils import utils
from gem.parser import parse_instruction
from gem.relevancy_head import RelevancyHead


class Attention(torch.nn.Module):
    def __init__(self, cfg, device, preprocess=None, init=False,
                 model_name='unetl', kernel_name='unetl', vlm_name='clip',
                 lan_kernel=True, dist='transporter', vlm_model=None,
                 lan_emb_dim=512):
        super().__init__()

        self.dist = dist
        self.device = device
        self.padding = np.zeros((3, 2), dtype=int)
        self.padding[:2, :] = 64 // 2
        self.preprocess = preprocess
        self.n_rotations = cfg['train']['n_rotations']
        self.quotient = False
        out_channel = cfg['gem']['logit_out_channel']
        self.out_channel = out_channel
        self.parse = cfg['gem']['enable_parse']
        self.enable_steer = cfg['gem']['enable_steer']
        self.task = cfg['train']['task']
        self.lan_emb_dim = lan_emb_dim
        self.vlm_model = vlm_model

        self.dist = cfg['dataset']['dataset_dist']
        self.model_name = model_name
        in_shape = (320, 160, 6)

        # ================= obs_net =================
        if model_name == 'unetl' or model_name == 'pre_unetl':
            print('scratch unetl')
            self.obs_net = ResUnetLan(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        if model_name == 'unetl-m' or model_name == 'pre_unetl-m':
            print('scratch unetl')
            self.obs_net = ResUnetLan(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(32, 64, 128, 128),
                kernel_size=3).to(device)

        elif model_name == 'unet' or model_name == 'pre_unet':
            print('scratch unet')
            self.obs_net = ResUnet(
                preprocess=utils.preprocess,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetln':
            print('scratch unetln')
            self.obs_net = ResUnetLan(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-clip-add':
            print('obsnet: scratch unetl-clip-add')
            raise NotImplementedError

        elif model_name == 'cliport-lat-score-vit-postLinearMul':
            print('obsnet: scratch cliport-lateral')
            stream_one_fcn = 'plain_resnet_lat'
            stream_two_fcn = 'clip_lingunet_lat'
            self.obs_net = TwoStreamAttentionLangFusionLatLEPPPostLinearMul(
                stream_fcn=(stream_one_fcn, stream_two_fcn),
                in_shape=in_shape,
                n_rotations=1,
                preprocess=utils.preprocess,
                cfg=cfg,
                device=self.device,
                out_channel=out_channel)

        elif model_name == 'cliport-lat':
            print('obsnet: scratch cliport-lateral')
            stream_one_fcn = 'plain_resnet_lat'
            stream_two_fcn = 'clip_lingunet_lat'
            self.obs_net = TwoStreamAttentionLangFusionLatLEPP(
                stream_fcn=(stream_one_fcn, stream_two_fcn),
                in_shape=in_shape,
                n_rotations=1,
                preprocess=utils.preprocess,
                cfg=cfg,
                device=self.device,
                out_channel=out_channel)

        elif model_name == 'cliport-similarity-head':
            print('obsnet: scratch cliport-similarity')
            lan_dim = 1024
            self.obs_net = ResUnetCLIPHead(
                preprocess=utils.preprocess,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3,
                lan_dim=lan_dim).to(device)

        elif model_name == 'cliport-similarity-head-hugging':
            print('obsnet: scratch cliport-similarity')
            model_id = "openai/clip-vit-base-patch16"
            lan_dim = 512
            self.obs_net = ResUnetCLIPHeadHuggingFace(
                device=device,
                preprocess=utils.preprocess,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3,
                model_id=model_id,
                lan_dim=lan_dim).to(device)

        elif model_name == 'unetl-score-vit-postAdd':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostADD(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postMul':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostMul(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearAdd':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostLinearADD(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetlSig-score-vit-postLinearAddSig':
            print('scratch unetl')
            self.obs_net = ResUnetSigCLIPPostLinearADDSig(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMul':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostLinearMul(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMul-sd-s':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostLinearMulSD(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMul-noDepth':
            print('scratch unetl no depth')
            self.obs_net = ResUnetCLIPPostLinearMulNoDepth(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unet-score-vit-postLinearMul':
            print('scratch unetl')
            self.obs_net = ResUnetWoLanCLIPPostLinearMul(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-priorLinearMul':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPriorLinearMul(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMulSigmoid':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostLinearMulSigmoid(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMul-m':
            print('unetl-score-vit-postLinearMul middle size')
            self.obs_net = ResUnetCLIPPostLinearMul(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(32, 64, 128, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postLinearMulSoft':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostLinearMulSoft(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)

        elif model_name == 'unetl-score-vit-postCat':
            print('scratch unetl')
            self.obs_net = ResUnetCLIPPostCat(
                preprocess=utils.preprocess,
                lan_emb_dim=lan_emb_dim,
                in_channel=6,
                out_channel=out_channel,
                n_middle_channels=(16, 32, 64, 128),
                kernel_size=3).to(device)
            out_channel += 1

        elif model_name == 'eunet-score-vit-postLinearAdd':
            print('scratch Eunet')
            self.obs_net = EquiUnetCLIPPostLinearADD(
                preprocess=utils.preprocess,
                in_dim=6,
                out_dim=out_channel,
                N=4,
                middle_dim=(16, 32, 64, 128),
                init=init).to(device)

        # ================= kernel_backbone =================
        self.kernal_name = kernel_name
        if 'pre' in kernel_name:
            print('pre-train lan-img')
            self.kernel_backbone = PreBackBone(device, out_channel=3).to(self.device)
        else:
            if kernel_name == 'unetln':
                lan_emd = False
                print('unconditioned kernel')
                self.kernel_backbone = BackBone(
                    mlp_dim=(lan_emb_dim, 256, 128),
                    in_channel=1,
                    out_channel=out_channel,
                    n_middle_channels=(16, 32, 64, 128),
                    kernel_size=3,
                    lan_emd=lan_emd).to(device)
            elif kernel_name == 'unetl':
                lan_emd = True
                print('language conditioned kernel')
                self.kernel_backbone = BackBone(
                    mlp_dim=(lan_emb_dim, 256, 128),
                    in_channel=1,
                    out_channel=out_channel,
                    n_middle_channels=(16, 32, 64, 128),
                    kernel_size=3,
                    lan_emd=lan_emd).to(device)
            elif kernel_name == 'unetl-sd-s':
                lan_emd = True
                print('language conditioned kernel SD small')
                self.kernel_backbone = BackBoneSD(
                    mlp_dim=(lan_emb_dim, 256, 128),
                    in_channel=1,
                    out_channel=out_channel,
                    n_middle_channels=(16, 32, 64, 128),
                    kernel_size=3,
                    lan_emd=lan_emd).to(device)
            elif kernel_name == 'unetl-m':
                lan_emd = True
                print('language conditioned kernel, middle size')
                self.kernel_backbone = BackBoneM(
                    mlp_dim=(lan_emb_dim, 256, 128, 128),
                    in_channel=1,
                    out_channel=out_channel,
                    n_middle_channels=(16, 32, 64, 128, 256, 512),
                    kernel_size=3,
                    lan_emd=lan_emd).to(device)
            elif kernel_name == 'unetl-loop':
                lan_emd = True
                print('language conditioned kernel + loop')
                n_diff = 5
                self.kernel_backbone = BackBoneDiffusion(
                    mlp_dim=(lan_emb_dim, 256, 128),
                    in_channel=1,
                    out_channel=out_channel,
                    n_middle_channels=(16, 32, 64, 128),
                    kernel_size=3,
                    lan_emd=lan_emd,
                    n_diff=n_diff).to(device)
            elif kernel_name == 'unetl-diff':
                raise NotImplementedError

        self.transitor = Transitor(
            device, n_rotations=180, lmax=36,
            quotient=self.quotient, conditioned=True, c=72)

        # ========= learnable relevancy =========
        raw_flag = cfg['gem'].get('learn_relevancy', False)
        if isinstance(raw_flag, str):
            self.learn_relevancy = raw_flag.lower() == 'true'
        else:
            self.learn_relevancy = bool(raw_flag)

        raw_weight = cfg['gem'].get('relevancy_loss_weight', 1.0)
        self.relevancy_loss_weight = float(raw_weight)

        if self.learn_relevancy:
            print('Using learnable relevancy head.')
            self.relev_head = RelevancyHead(
                in_channels_clip=1,
                in_channels_img=6).to(device)
        else:
            print('Learnable relevancy head is DISABLED.')

        # ========= Consistency =========
        raw_cons = cfg['gem'].get('enable_consistency', False)
        if isinstance(raw_cons, str):
            self.enable_consistency = raw_cons.lower() == 'true'
        else:
            self.enable_consistency = bool(raw_cons)

        self.lang_consistency_weight = float(cfg['gem'].get('lang_consistency_weight', 0.0))
        # ================================

        self.parameter = list(self.obs_net.parameters()) + list(self.kernel_backbone.parameters())
        if self.learn_relevancy:
            self.parameter += list(self.relev_head.parameters())

        self.optim = torch.optim.Adam(self.parameter, lr=1e-4)
        print('phi', sum(p.numel() for p in self.obs_net.parameters() if p.requires_grad))
        print('psi', sum(p.numel() for p in self.kernel_backbone.parameters() if p.requires_grad))

    def encode_text(self, instruction):
        with torch.no_grad():
            text_feat = self.vlm_model.encode_text_with_embeddings(instruction)
        text_mask = None
        text_emb = None
        return text_feat, text_emb, text_mask

    def encode_batch_text(self, batch_text):
        batch_text_ids = self.vlm_model.tokenizer(
            batch_text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        for k in batch_text_ids.keys():
            batch_text_ids[k] = batch_text_ids[k].to(self.device)
        assert '-sd' in self.model_name
        batch_text_embed = self.vlm_model.tmodel(**batch_text_ids).last_hidden_state
        return batch_text_embed

    def forward(self, in_img, inp_clip_features, lan, softmax=True, train=True):
        input_data = np.pad(in_img, self.padding, mode='constant')
        in_shape = (1,) + input_data.shape
        input_data = input_data.reshape(in_shape).transpose(0, 3, 1, 2)
        input_tensor = torch.from_numpy(input_data).to(torch.float).to(self.device)

        if self.parse:
            clip_np = inp_clip_features[..., 1:2]
        else:
            clip_np = inp_clip_features[..., 0:1]
        clip_np = np.pad(clip_np, self.padding, mode='constant').transpose(2, 0, 1)
        input_clip_tensor = torch.from_numpy(clip_np).to(torch.float).unsqueeze(0).to(self.device)

        lan_emd, _, _ = self.encode_text(lan)
        lan_emd = lan_emd.to(torch.float).to(self.device)

        if getattr(self, 'learn_relevancy', False) and hasattr(self, 'relev_head'):
            refined_logits = self.relev_head(input_clip_tensor, input_tensor)
            gate = torch.sigmoid(refined_logits)
            clip_for_obs = input_clip_tensor * (0.5 + gate)
        else:
            clip_for_obs = input_clip_tensor

        if not train:
            self.obs_net.eval()
            self.kernel_backbone.eval()
            with torch.no_grad():
                if self.model_name in ['unetl', 'unetln', 'pre_unetl']:
                    logits = self.obs_net(input_tensor, lan_emd)
                elif self.model_name in ['unetl-clip-add', 'cliport-similarity-head']:
                    logits = self.obs_net(input_tensor, lan, self.vlm_model)
                elif self.model_name in ['cliport-lat', 'cliport-similarity-head-hugging']:
                    logits = self.obs_net(input_tensor, lan)
                elif self.model_name in ['cliport-lat-score-vit-postLinearMul']:
                    logits = self.obs_net(input_tensor, clip_for_obs, lan, dist=self.dist)
                elif self.model_name in [
                    'unetl-score-vit-postAdd', 'unetl-score-vit-postMul',
                    'unetl-score-vit-postLinearAdd', 'unetl-score-vit-postCat',
                    'eunet-score-vit-postLinearAdd', 'unetl-score-vit-postLinearMul',
                    'unetl-score-vit-postLinearMulSoft', 'unetl-score-vit-postLinearMul-m',
                    'unetl-score-vit-postLinearMulSigmoid',
                    'unetlSig-score-vit-postLinearAddSig',
                    'unetl-score-vit-priorLinearMul',
                    'unetl-score-vit-postLinearMul-noDepth'
                ]:
                    logits = self.obs_net(input_tensor, clip_for_obs, lan_emd, dist=self.dist)
                elif self.model_name in ['unetl-score-vit-postLinearMul-sd', 'unetl-score-vit-postLinearMul-sd-s']:
                    emb = self.encode_batch_text([lan]).to(self.device)
                    logits = self.obs_net(input_tensor, clip_for_obs, emb, dist=self.dist)
                else:
                    logits = self.obs_net(input_tensor)

                if self.kernal_name in ['unetl-sd-s']:
                    kernel = self.kernel_backbone(lan_emd, emb)
                else:
                    kernel = self.kernel_backbone(lan_emd)
        else:
            if self.model_name in ['unetl', 'unetln', 'pre_unetl']:
                logits = self.obs_net(input_tensor, lan_emd)
            elif self.model_name in ['unetl-clip-add', 'cliport-similarity-head']:
                logits = self.obs_net(input_tensor, lan, self.vlm_model)
            elif self.model_name in ['cliport-lat', 'cliport-similarity-head-hugging']:
                logits = self.obs_net(input_tensor, lan)
            elif self.model_name in ['cliport-lat-score-vit-postLinearMul']:
                logits = self.obs_net(input_tensor, clip_for_obs, lan, dist=self.dist)
            elif self.model_name in [
                'unetl-score-vit-postAdd', 'unetl-score-vit-postMul',
                'unetl-score-vit-postLinearAdd', 'unetl-score-vit-postCat',
                'eunet-score-vit-postLinearAdd', 'unetl-score-vit-postLinearMul',
                'unetl-score-vit-postLinearMulSoft', 'unetl-score-vit-postLinearMul-m',
                'unetl-score-vit-postLinearMulSigmoid',
                'unetlSig-score-vit-postLinearAddSig',
                'unetl-score-vit-priorLinearMul',
                'unetl-score-vit-postLinearMul-noDepth'
            ]:
                logits = self.obs_net(input_tensor, clip_for_obs, lan_emd, dist=self.dist)
            elif self.model_name in ['unetl-score-vit-postLinearMul-sd', 'unetl-score-vit-postLinearMul-sd-s']:
                emb = self.encode_batch_text([lan]).to(self.device)
                logits = self.obs_net(input_tensor, clip_for_obs, emb, dist=self.dist)
            else:
                logits = self.obs_net(input_tensor)

            if self.kernal_name in ['unetl-sd-s']:
                kernel = self.kernel_backbone(lan_emd, emb)
            else:
                kernel = self.kernel_backbone(lan_emd)

        if self.enable_steer:
            kernel = self.transitor.to_fourier_kernel(kernel, plot=False)
            output = self.transitor.ast(kernel, logits)
            output = self.transitor.to_spatial(output)
        else:
            output = F.conv2d(input=logits, weight=kernel)
            output = output[..., :inp_clip_features.shape[0], :inp_clip_features.shape[1]]

        if softmax:
            output_shape = output.shape
            output = output.reshape(-1)
            output = F.softmax(output, dim=-1)
            output = output.reshape(output_shape[1:]).detach().cpu().numpy()
            output = output.transpose(1, 2, 0)

        return output

    def _symmetric_kl_from_logits(self, logits_a, logits_b):
        """
        logits_a/logits_b: [1, C, H, W] or any shape compatible with flatten.
        Return scalar tensor.
        """
        log_pa = F.log_softmax(logits_a.reshape(1, -1), dim=-1)
        log_pb = F.log_softmax(logits_b.reshape(1, -1), dim=-1)
        pa = log_pa.exp()
        pb = log_pb.exp()

        kl_ab = F.kl_div(log_pa, pb, reduction='batchmean')
        kl_ba = F.kl_div(log_pb, pa, reduction='batchmean')
        return kl_ab + kl_ba

    def train_step(self, in_img, inp_clip_features, lan, p, theta, subtask,
                   segm=None, lan_consistency=None, backprop=True):
        """
        单步训练：返回 (total_loss, policy_loss, relevancy_loss, consistency_loss)
        """
        self.obs_net.train()
        self.kernel_backbone.train()
        if getattr(self, 'learn_relevancy', False) and hasattr(self, 'relev_head'):
            self.relev_head.train()

        in_img = in_img.copy()

        # ---------- 1) 原始语言 forward ----------
        output = self.forward(in_img, inp_clip_features, lan, softmax=False, train=True)

        # ---------- 2) policy cross-entropy ----------
        if self.quotient:
            theta = (theta + 2 * np.pi) % (np.pi)
        else:
            theta = (theta + 2 * np.pi) % (2 * np.pi)

        theta_i = theta // (2 * np.pi / self.n_rotations)
        theta_i = np.int32(np.round(theta_i))

        shape = output.shape
        label = theta_i * (shape[-1] * shape[-2]) + p[0] * shape[-1] + p[1]
        label = torch.as_tensor(label).unsqueeze(dim=0).to(self.device)

        output_flat = output.reshape(1, -1)
        policy_loss = F.cross_entropy(input=output_flat, target=label)

        # ---------- 3) relevancy BCE ----------
        relev_loss = torch.tensor(0.0, device=self.device)

        if getattr(self, 'learn_relevancy', False) and segm is not None and hasattr(self, 'relev_head'):
            input_data = np.pad(in_img, self.padding, mode='constant')
            in_shape = (1,) + input_data.shape
            input_data = input_data.reshape(in_shape).transpose(0, 3, 1, 2)
            input_tensor = torch.from_numpy(input_data).to(torch.float).to(self.device)

            if self.parse:
                clip_np = inp_clip_features[..., 1:2]
            else:
                clip_np = inp_clip_features[..., 0:1]
            clip_np = np.pad(clip_np, self.padding, mode='constant').transpose(2, 0, 1)
            input_clip_tensor = torch.from_numpy(clip_np).to(torch.float).unsqueeze(0).to(self.device)

            refined_logits = self.relev_head(input_clip_tensor, input_tensor)

            H, W = inp_clip_features.shape[0], inp_clip_features.shape[1]
            c0 = self.padding[:2, 0]
            c1 = c0 + np.array([H, W])
            refined_logits = refined_logits[:, :, c0[0]:c1[0], c0[1]:c1[1]]

            obj_id = int(segm[p[0], p[1]])
            if obj_id != 0:
                full_mask = (segm == obj_id).astype(np.float32)

                patch_size = 64
                half = patch_size // 2
                y, x = int(p[0]), int(p[1])
                y0 = max(y - half, 0)
                y1 = min(y + half, H)
                x0 = max(x - half, 0)
                x1 = min(x + half, W)

                target_patch = full_mask[y0:y1, x0:x1]
                logits_patch = refined_logits[:, :, y0:y1, x0:x1]

                if target_patch.sum() > 0:
                    target_t = torch.from_numpy(target_patch).to(self.device)
                    target_t = target_t.unsqueeze(0).unsqueeze(0)
                    relev_loss = F.binary_cross_entropy_with_logits(logits_patch, target_t)

        # ---------- 4) consistency ----------
        cons_loss = torch.tensor(0.0, device=self.device)
        if self.enable_consistency and (lan_consistency is not None) and (self.lang_consistency_weight > 0):
            output_para = self.forward(in_img, inp_clip_features, lan_consistency, softmax=False, train=True)
            cons_loss = self._symmetric_kl_from_logits(output, output_para)

        # ---------- 5) total loss ----------
        total_loss = (
            policy_loss
            + self.relevancy_loss_weight * relev_loss
            + self.lang_consistency_weight * cons_loss
        )

        if backprop:
            self.optim.zero_grad()
            total_loss.backward()
            self.optim.step()

        return (
            float(total_loss.item()),
            float(policy_loss.item()),
            float(relev_loss.item()),
            float(cons_loss.item())
        )

    def load(self, path1, path2):
        self.obs_net.eval()
        self.obs_net.load_state_dict(torch.load(path1, map_location=self.device))

        self.kernel_backbone.eval()
        self.kernel_backbone.load_state_dict(torch.load(path2, map_location=self.device))

    def save(self, path1, path2):
        self.obs_net.eval()
        torch.save(self.obs_net.state_dict(), path1)
        self.kernel_backbone.eval()
        torch.save(self.kernel_backbone.state_dict(), path2)
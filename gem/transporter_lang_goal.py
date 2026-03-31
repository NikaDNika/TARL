import os
import numpy as np
import torch
import wandb
import time

from cliport.utils import utils
from cliport.tasks import cameras

from gem.pick_net import Attention
from gem.place_net_noFourier import TransportWoFourier 
from gem.pick_transporter_net import Attention as AttentionTrans

from gem.clip_preprocess import CLIP_processor
from gem.parser import parse_instruction
from gem.gem_lang_goal import GEMAgent

class TransporterAgent(GEMAgent):
    def __init__(self, name, cfg, train_ds, test_ds):
        super().__init__(name, cfg, train_ds, test_ds)
        # super().__init__(name, cfg, train_ds, test_ds)
        

        self._build_model()

        

    def _build_model(self):
        self.attention = AttentionTrans(cfg=self.cfg,
                                   device=self.device_type,
                                   preprocess=utils.preprocess,
                                   init=self.init, 
                                   model_name=self.model_name,
                                   kernel_name=self.pick_kernel_name,
                                   vlm_name=self.vlm_name,
                                   lan_kernel=True,
                                   dist=self.dist,
                                    vlm_model=self.vlm_model,
                                   lan_emb_dim=512)
        self.transport = TransportWoFourier(cfg=self.cfg,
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
                                   lan_emb_dim=512)

    
    
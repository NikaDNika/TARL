import numpy as np
data = np.load('/home/wuyou/GEM_code/exps/put-block-in-bowl-unseen-colors-n-train100/GEM-unetl-3-none-none-ParTrue-TopdownFalse-CropTrue-Ratio0.2-Vlmnormal-augTrue/diffusion_dataset.npz')
print(data['embs'].shape, data['acts'].shape)
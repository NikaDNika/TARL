import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from gem.clip_preprocess import CLIP_processor
# make sure to export vima-bench to your PYTHONPATH

def segmToObj(rgb_this_view, segm_this_view, obj_id):
    rgb_this_view[:, segm_this_view != obj_id] = np.array([47,47,47]).reshape(3, 1)
    ys, xs = np.nonzero(segm_this_view == obj_id)
    if len(xs) < 2 or len(ys) < 2:
        return None
    xmin, xmax = np.min(xs), np.max(xs)
    ymin, ymax = np.min(ys), np.max(ys)
    x_center, y_center = (xmin + xmax) / 2, (ymin + ymax) / 2
    h, w = ymax - ymin, xmax - xmin
    cropped_img = rgb_this_view[:, ymin : ymax + 1, xmin : xmax + 1]
    # padding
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

def vima2cliport(path, new_path):
    processor = CLIP_processor('normal')

    create_folders = ["action", "color", "object", "info", "segm", "clip_pick_crop", "clip_place_crop"]
    if not os.path.exists(new_path):
        os.mkdir(new_path)
    for new_folder in create_folders:
        tmp = os.path.join(new_path, new_folder)
        if not os.path.exists(tmp):
            os.mkdir(tmp)

    exist_folder_list = os.listdir(path)
    exist_folder_list.remove("metadata.pkl")
    progress_bar = tqdm(total=len(exist_folder_list), desc='Processing')
    for demo_idx in exist_folder_list:
        demo_folder = os.path.join(path, demo_idx)
        # info (instruction and object images)
        trajectory = np.load(os.path.join(demo_folder, "trajectory.pkl"), allow_pickle=True)
        pick_info = trajectory['prompt_assets']["dragged_obj_1"]['segm']['obj_info']
        trajectory['pick_name'] = pick_info['obj_color'] + " " + pick_info['obj_name']
        place_info = trajectory['prompt_assets']["base_obj"]['segm']['obj_info']
        trajectory['place_name'] = place_info['obj_color'] + " " + place_info['obj_name']
        np.save(os.path.join(new_path, "info", f"{demo_idx}.npy"), [trajectory])

        # action
        action = np.load(os.path.join(demo_folder, "action.pkl"), allow_pickle=True)
        np.save(os.path.join(new_path, "action", f"{demo_idx}.npy"), [action])

        # color
        images = []
        rgb_folder = os.path.join(demo_folder, "rgb_top")
        for i in range(len(os.listdir(rgb_folder))-1): # exclude final obs
            color = np.asarray(Image.open(os.path.join(new_path, demo_folder, "rgb_top", f"{i}.jpg"))).copy()
            color[:,:4,:] = np.array([47])
            color[:,-4:,:] = np.array([47])
            color[:4,:,:] = np.array([47])
            color[-4:,:,:] = np.array([47])
            images.append(color[None, ...])
        images = np.stack(images)
        np.save(os.path.join(new_path, "color", f"{demo_idx}.npy"), images)

        # segm
        segms=np.load(os.path.join(demo_folder, "obs.pkl"), allow_pickle=True)['segm']['top'][:, None, ...]
        np.save(os.path.join(new_path, "segm", f"{demo_idx}.npy"), segms)

        # obj images
        objects = {}
        for obj in ["base_obj", "dragged_obj_1"]:
            topdown_rgb = trajectory['prompt_assets'][obj]['rgb']['top']
            topdown_segm = trajectory['prompt_assets'][obj]['segm']['top']
            obj_id = trajectory['prompt_assets'][obj]['segm']['obj_info']['obj_id']
            obj_image = segmToObj(topdown_rgb, topdown_segm, obj_id)
            objects[obj] = np.transpose(obj_image, (1,2,0))
        np.save(os.path.join(new_path, "object", f"{demo_idx}.npy"), segms)

        # image-conditioned semantic map
        pick_maps = []
        place_maps = []
        c4_rots = [0,1,2,3]
        for rgb in images:
            pick_semantics, place_semantics = [], []
            for rot in c4_rots:
                pick_semantic, _ = processor.get_clip_feature_from_image(rgb[0], np.rot90(objects["dragged_obj_1"], rot).copy(), kernel_size=40, stride=20, normalization=True)
                pick_semantics.append(pick_semantic)
                place_semantic, _ = processor.get_clip_feature_from_image(rgb[0], np.rot90(objects["base_obj"], rot).copy(), kernel_size=40, stride=20, normalization=True)
                place_semantics.append(place_semantic)
            pick_semantic = np.max(np.stack(pick_semantics), axis=0)
            place_semantic = np.max(np.stack(place_semantics), axis=0)
            pick_maps.append(pick_semantic[None, ...])
            place_maps.append(place_semantic[None, ...])
        pick_maps, place_maps = np.stack(pick_maps), np.stack(place_maps)
        np.save(os.path.join(new_path, "clip_pick_crop", f"{demo_idx}.npy"), pick_maps)
        np.save(os.path.join(new_path, "clip_place_crop", f"{demo_idx}.npy"), place_maps)

        if True:
            plt.figure(1)
            plt.imshow(objects["base_obj"])
            plt.figure(2)
            plt.imshow(objects["dragged_obj_1"])
            plt.figure(3)
            plt.imshow(images[0,0])
            plt.figure(4)
            plt.imshow(pick_maps[0,0,:,:,0])
            plt.figure(5)
            plt.imshow(place_maps[0,0,:,:,0])

        progress_bar.update(1)
    
    progress_bar.close()



if __name__ == "__main__":
    path = "/home/mingxi/mingxi_ws/LEPP/train_vima/tasks/visual_manipulation"
    new_path = "/home/mingxi/mingxi_ws/LEPP/train_vima/tasks/visual-manipulation-cliport-train"
    vima2cliport(path, new_path)
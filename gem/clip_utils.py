import numpy as np
import scipy
import cv2
from PIL import Image

from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

from gem.configs import REAL_WORKSPACE_SIZE, RGB_FILLING_VALUE, REAL_TOPDOWN_RGBD_SIZE, TOPDOWN_CAMERA_OPTICAL_CENTER, CAMERA_MASKS
from gem.vision_utils import cloud_preprocess, pad_bottom_cloud, getTopDownProjectImg, transform, visualize_pointcloud

def image_clip_preprocess(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC, antialias=True),
        CenterCrop(n_px),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

def get_feature_cloud_from_depth(rgb, depth, clip_feature, intrinsics, extrinsics):
    height, width = depth.shape
    xlin = np.linspace(0, width - 1, width)
    ylin = np.linspace(0, height - 1, height)
    px, py = np.meshgrid(xlin, ylin)
    px = (px - intrinsics[0, 2]) * (depth / intrinsics[0, 0])
    py = (py - intrinsics[1, 2]) * (depth / intrinsics[1, 1])

    points = np.float32([px, py, depth, rgb[..., 0], rgb[..., 1], rgb[..., 2], clip_feature]).transpose(1, 2, 0)
    cloud_RT_camera = points.reshape(-1,7)

    xyz_RT_robot = transform(cloud_RT_camera[:,:3], extrinsics)
    cloud_RT_robot = np.concatenate([xyz_RT_robot, cloud_RT_camera[:,3:]], axis=-1)
    return cloud_RT_robot

def preProcessRGBC(obs, kernel_size=3):
    # obs = obs[..., :3]
    if len(obs.shape) == 2:
        obs = obs.reshape(obs.shape[0], obs.shape[1], 1)
    obss = []
    for channel in range(obs.shape[-1]):
        a = scipy.ndimage.median_filter(obs[..., channel], kernel_size)
        obss.append(a)
    obs = np.stack(obss).transpose(1,2,0)
    return obs

def get_fused_feature_cloud(rgbs: dict, depths: dict, features: dict, intrinsics: dict, extrinsics: dict):
    camera_list = list(rgbs.keys())
    
    clouds = dict()
    for k in camera_list:
        intrinsic = np.array(intrinsics[k]).reshape(3,3)
        extrinsic = np.array(extrinsics[k]).reshape(4,4)
        rgb, depth, feature_map = rgbs[k], depths[k], features[k]
        single_feature_cloud = get_feature_cloud_from_depth(rgb, depth, feature_map, intrinsic, extrinsic)
        single_feature_cloud = cloud_preprocess(single_feature_cloud, REAL_WORKSPACE_SIZE)
        # single_feature_cloud = pad_bottom_cloud(single_feature_cloud, REAL_WORKSPACE_SIZE, RGB_FILLING_VALUE)
        clouds[k] = single_feature_cloud

    return clouds

def get_clip_obs(rgbs, depths, features, intrinsics, extrinsics):

    separate_feature_clouds = get_fused_feature_cloud(rgbs, depths, features, intrinsics, extrinsics)
    reprojected_depth, reprojected_rgb, reprojected_clip = getHeightmapReconstruct(separate_feature_clouds)
    # rgbc = preProcessRGBC(reprojected_rgbc)
    return reprojected_rgb, reprojected_depth, reprojected_clip

def getHeightmapReconstruct(cloud_rgbc_dict, fuse_strategy='mean_via_height'):
    workspace_size = REAL_WORKSPACE_SIZE
    center = workspace_size.mean(1)
    x_half = (workspace_size[0, 1] - workspace_size[0, 0]) / 2
    y_half = (workspace_size[1, 1] - workspace_size[1, 0]) / 2
    z_min = workspace_size[2, 0]
    img_size = [REAL_TOPDOWN_RGBD_SIZE[0], REAL_TOPDOWN_RGBD_SIZE[1]]
    workspace_size = [x_half*2, y_half*2]

    # projection_location = [center[0], center[1], TOPDOWN_CAMERA_OPTICAL_CENTER[2]]
    projection_location = [0.57, 0.01, TOPDOWN_CAMERA_OPTICAL_CENTER[2]]
    workspace_range = 0.5

    padded_kevin_cloud = pad_bottom_cloud(cloud_rgbc_dict['kevin'], REAL_WORKSPACE_SIZE, rgb_value=RGB_FILLING_VALUE)
    depth, rgb, clip = getTopDownProjectImg(padded_kevin_cloud, projection_location, workspace_size, img_size, RGB_FILLING_VALUE)
    rgb = np.asarray(rgb, dtype=np.uint8)

    if fuse_strategy == 'mean_via_height':
        clip_feature = []
        for k, cloud in cloud_rgbc_dict.items():
            _, rgb_tmp, c_tmp = getTopDownProjectImg(cloud, projection_location, workspace_range, img_size, RGB_FILLING_VALUE)
            clip_feature.append(c_tmp)
        clip = np.stack(clip_feature).mean(0)

    elif fuse_strategy == 'projection_on_fused_cloud':
        cloud_rgbc = np.concatenate(list(cloud_rgbc_dict.values()), axis=0)
        depth, rgb, clip = getTopDownProjectImg(cloud_rgbc, projection_location, workspace_range, img_size, RGB_FILLING_VALUE)

        depth = scipy.ndimage.median_filter(depth, size=5)
        rgb = cv2.bilateralFilter((rgb).astype(np.uint8), 15, 40, 40)

    clip = thresholding_clip_feature(clip)
    return depth, rgb, clip
    
def thresholding_clip_feature(text_feature_map: np.array, threshold: float=0.4):
    """
    thresholding clip feature based on norm probability
    """
    text_feature_map = text_feature_map.copy()
    min_val = text_feature_map.min()
    max_val = text_feature_map.max()
    if max_val - min_val == 0:
        # If all values are the same, return the original map
        return text_feature_map
    norm_map = (text_feature_map - min_val) / (max_val - min_val)
    text_feature_map[norm_map < threshold] = 0.
    return text_feature_map

def masking_clip_feature(feature_map: np.array, camera_name: str):
    '''
    mask out out-of-workspace areas
    '''
    feature_map = feature_map.copy()
    mask_range = CAMERA_MASKS[camera_name]
    height_min, height_max, width_min, width_max = mask_range[0,0], mask_range[0,1], mask_range[1,0], mask_range[1,1]
    mask = np.ones_like(feature_map)
    mask[height_min:height_max, width_min:width_max] = 0
    feature_map[mask==1] = 0.
    return feature_map

def convert_multiview_rgbd_to_multiview_rgbdc2(clip_processor, raw_multiview_rgbs: dict, instruction: str):
    def get_masked_feature(rgb, cam):
        H, W, C = rgb.shape
        text_feature_map = np.zeros([H, W])
        mask_range = CAMERA_MASKS[cam]
        height_min, height_max, width_min, width_max = mask_range[0,0], mask_range[0,1], mask_range[1,0], mask_range[1,1]
        rgb_ = rgb[height_min:height_max, width_min:width_max].copy()
        text_feature_local, text_emb = clip_processor.get_clip_feature(rgb_, instruction, normalization=False)
        text_feature_map[height_min:height_max, width_min:width_max] = text_feature_local
        text_feature_map = thresholding_clip_feature(text_feature_map)
        return text_feature_map, text_emb
    
    cam_list = raw_multiview_rgbs.keys()
    multiview_rgbcs = dict()
    for cam, rgb in raw_multiview_rgbs.items():
        text_feature_map, text_emb = get_masked_feature(rgb, cam)
        multiview_rgbcs[cam] = text_feature_map
    return multiview_rgbcs, text_emb

def convert_multiview_rgbd_to_multiview_rgbdc(clip_processor, raw_multiview_rgbs: dict, instruction: str):
    cam_list = raw_multiview_rgbs.keys()
    
    multiview_rgbcs = dict()
    for cam, rgb in raw_multiview_rgbs.items():
        H, W, C = rgb.shape
        rgb_ = cv2.resize(rgb, (W//2, H//2), interpolation = cv2.INTER_LINEAR)
        text_feature_map, text_emb = clip_processor.get_clip_feature(rgb_, instruction, normalization=False)
        text_feature_map = cv2.resize(text_feature_map, (W, H), interpolation = cv2.INTER_LINEAR)
        text_feature_map = masking_clip_feature(text_feature_map, cam)
        text_feature_map = thresholding_clip_feature(text_feature_map)
        multiview_rgbcs[cam] = text_feature_map
    return multiview_rgbcs, text_emb
import numpy as np
import cv2 

VISUAL_CROP_SIZE = 40 # respect to the REAL_TOPDOWN_RGBD_SIZE size
VISUAL_KERNEL_SIZE = 40 
IMAGE_TEXT_RATIO = 0.2

REAL_ACTION_WORKSPACE_SIZE = np.array([[0.4, 0.7], #x_robot
                                [-0.2, 0.2], #y_robot
                                [-0.02, 0.2]]) #z_robot
REAL_ACTION_TOPDOWN_RGBD_SIZE = (190, 190, 4)
REAL_ACTION_TOPDOWN_ORIGIN = np.array([190, 320])
REAL_ACTION_TOPDOWN_RGBD_WORKSPACE = np.array([[REAL_ACTION_TOPDOWN_ORIGIN[0], REAL_ACTION_TOPDOWN_ORIGIN[0] + REAL_ACTION_TOPDOWN_RGBD_SIZE[0]], #x_kevin
                                        [REAL_ACTION_TOPDOWN_ORIGIN[1], REAL_ACTION_TOPDOWN_ORIGIN[1] + REAL_ACTION_TOPDOWN_RGBD_SIZE[1]]]) #y_kevin
# the real workspace is a bit bigger than the true action space due to camera perspective projection
REAL_WORKSPACE_SIZE = np.array([[0.35, 0.75], #x_robot
                                [-0.2, 0.2], #y_robot
                                [-0.02, 0.2]]) #z_robot
FEATURE_Z_MIN = 0.0
REAL_TOPDOWN_RGBD_SIZE = (224, 224, 4)
# REAL_TOPDOWN_ORIGIN = np.array([172, 305])
REAL_TOPDOWN_ORIGIN = None
REAL_TOPDOWN_RGBD_WORKSPACE = np.array([[0, REAL_TOPDOWN_RGBD_SIZE[0]], #x_kevin
                                        [0, REAL_TOPDOWN_RGBD_SIZE[1]]]) #y_kevin
# REAL_TOPDOWN_RGBD_WORKSPACE = np.array([[REAL_TOPDOWN_ORIGIN[0], REAL_TOPDOWN_ORIGIN[0] + REAL_TOPDOWN_RGBD_SIZE[0]], #x_kevin
#                                         [REAL_TOPDOWN_ORIGIN[1], REAL_TOPDOWN_ORIGIN[1] + REAL_TOPDOWN_RGBD_SIZE[1]]]) #y_kevin

REAL_CAMERA_RGBD_SIZE = (480, 640, 4)
TOPDOWN_CAMERA_HEIGHT = 1.025
TOPDOWN_CAMERA_NAME = 'kevin'
TOPDOWN_CAMERA_OPTICAL_CENTER = [0.649525, 0.005, 1.025]
TOPDOWN_CAMERA_HEIGHT_NORM_RANGE = [-0.004, 0.2]

GEM_CAMERA_LIST = ['kevin', 'mel', 'bob']

RGB_FILLING_VALUE = (0.76*255, 0.84*255, 0.79*255)

CAMERA_MASKS = {
    # [[height_min, height_max],[width_min, width_max]]
    'kevin': np.array([[174,402],[285,542]]), 
    'mel': np.array([[209,430],[210,440]]), 
    'bob': np.array([[138,350],[202,435]]), 
}

#-----------------------simulation-------------------

SIM_BOUNDS = np.array([[0.25, 0.75], [-0.5, 0.5], [0, 0.28]])
SIM_PIX_SIZE = 0.003125


TOPDOWN_CAMERA_HEIGHT = 1.7
WORKSPACE_MAX_HEIGHT = 0.2


def organize_topdown_img(img, interpolation=cv2.INTER_AREA):
    img = cv2.resize(img[175:305,190:450], (320, 160), interpolation=interpolation)
    img = np.rot90(np.fliplr(img), 1)
    return img

def preprocess_topdown_rgbd(rgb, depth):
    # rgb is (H, W, 3), depth is  (H, W)
    topdown_rgb = organize_topdown_img(rgb).astype(np.float32)
    topdown_depth = (TOPDOWN_CAMERA_HEIGHT - depth) / WORKSPACE_MAX_HEIGHT
    topdown_depth = organize_topdown_img(topdown_depth)[..., None]

    return np.concatenate([topdown_rgb, topdown_depth, topdown_depth, topdown_depth], axis=-1)
import numpy as np
import copy

import open3d
import scipy
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

import gem.transformations as transformation
from gem.configs import REAL_WORKSPACE_SIZE, REAL_TOPDOWN_RGBD_WORKSPACE, FEATURE_Z_MIN

# ------------------------POINTCLOUD------------------------
def pad_bottom_cloud(cloud, workspace_size, rgb_value=[255,255,255]):
    # generate 'fake' point cloud for area outside the bins
    assert workspace_size.shape == (3,2)
    center = workspace_size.mean(1)
    x_half = (workspace_size[0, 1] - workspace_size[0, 0]) * 2
    y_half = (workspace_size[1, 1] - workspace_size[1, 0]) * 2
    z_min = -0.003
    r, g, b = np.array(rgb_value)
    x = np.arange((center[0]-x_half)*1000, (center[0]+x_half)*1000, 2)
    y = np.arange((center[1]-y_half)*1000, (center[1]+y_half)*1000, 2)
    xx, yy = np.meshgrid(x, y)
    xx = xx/1000
    yy = yy/1000
    xx = xx.reshape(-1, 1)
    yy = yy.reshape(-1, 1)
    pts = np.concatenate([xx, yy, np.ones_like(yy)*z_min, np.ones_like(yy)*r, np.ones_like(yy)*g, np.ones_like(yy)*b, np.zeros_like(yy)], 1)
    pts_cond = (pts[:, 0] > workspace_size[0, 0]) * (pts[:, 0] < workspace_size[0, 1]) * (pts[:, 1] > workspace_size[1, 0]) * (pts[:, 1] < workspace_size[1, 1])
    pts = pts[~pts_cond]
    cloud = np.concatenate([cloud, pts], axis=0)
    return cloud

def cloud_preprocess(cloud, workspace_size, remove_outlier=False):
    assert workspace_size.shape == (3,2)
    cloud = getFilteredPointCloud(cloud, workspace_size)
    cloud, rgbc = cloud[:, :3], cloud[:, 3:]
    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(cloud)
    if remove_outlier:
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)
        cloud = np.asarray(cl.points)
        rgbc = rgbc[ind]
    cloud = np.concatenate([cloud, rgbc], axis=1)
    return cloud

def visualize_pointcloud(cloud, vis_mode='xyz'):
    pcd = open3d.geometry.PointCloud()
    pcd.points = open3d.utility.Vector3dVector(cloud[:,:3])
    if vis_mode == 'xyz':
        pass
    elif vis_mode == 'feature':
        feature_cloud = copy.copy(cloud[:, 6:7])
        norm_feature_cloud = (feature_cloud - feature_cloud.min()) / (feature_cloud.max() - feature_cloud.min())
        pcd.colors = open3d.utility.Vector3dVector(0.6*cloud[:, 3:6]/255. + 0.4*norm_feature_cloud)
    elif vis_mode == 'color':
        pcd.colors = open3d.utility.Vector3dVector(cloud[:, 3:6]/255)
    open3d.visualization.draw_geometries([pcd])

def get_point_cloud_from_depth(rgb, depth, intrinsics):
    height, width = depth.shape
    xlin = np.linspace(0, width - 1, width)
    ylin = np.linspace(0, height - 1, height)
    px, py = np.meshgrid(xlin, ylin)
    px = (px - intrinsics[0, 2]) * (depth / intrinsics[0, 0])
    py = (py - intrinsics[1, 2]) * (depth / intrinsics[1, 1])

    points = np.float32([px, py, depth, rgb[..., 0], rgb[..., 1], rgb[..., 2]]).transpose(1, 2, 0)
    cloud=points.reshape(-1,6)
    return cloud

def getFilteredPointCloud(xyzrgbc, workspace_size):
    assert workspace_size.shape == (3,2)
    center = workspace_size.mean(1)
    x_half = (workspace_size[0, 1] - workspace_size[0, 0]) / 2
    y_half = (workspace_size[1, 1] - workspace_size[1, 0]) / 2
    z_min = workspace_size[2, 0]

    cloud = xyzrgbc
    # filter ws x
    x_cond = (cloud[:, 0] < center[0] + x_half) * (cloud[:, 0] > center[0] - x_half)
    cloud = cloud[x_cond]
    # filter ws y
    y_cond = (cloud[:, 1] < center[1] + y_half) * (cloud[:, 1] > center[1] - y_half)
    cloud = cloud[y_cond]
    # filter ws z
    z_cond = (cloud[:, 2] < workspace_size[2].max()) * (cloud[:, 2] > z_min)
    cloud = cloud[z_cond]
    # filter ws z feature
    z_feature_cond = (cloud[:, 2] <= FEATURE_Z_MIN)
    cloud[z_feature_cond, -1] = 0.0

    return cloud

def transform_clip_cloud_to_base(self, cloud: np.array, world_T_cam: np.array):
    assert world_T_cam.shape == (4, 4)
    cloud_RT_base = transform(cloud[:, :3], world_T_cam)
    return np.concatenate([cloud_RT_base, cloud[:, 3:]], axis=1)

def transform(cloud: np.array, world_T_cam: np.array, isPosition=True):
    '''Apply the homogeneous transform T to the point cloud. Use isPosition=False if transforming unit vectors.'''
    n = cloud.shape[0]
    cloud = cloud.T
    augment = np.ones((1, n)) if isPosition else np.zeros((1, n))
    cloud = np.concatenate((cloud, augment), axis=0)
    cloud = np.dot(world_T_cam, cloud)
    cloud = cloud[0:3, :].T
    return cloud


# ------------------------IMAGES------------------------
def fill_depth_map(depth):
    """
    Fill nans in depth image
    """
    # a boolean array of (width, height) which False where there are missing values and True where there are valid (non-missing) values
    mask = np.logical_not(np.isnan(depth))
    # array of (number of points, 2) containing the x,y coordinates of the valid values only
    xx, yy = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
    xym = np.vstack((np.ravel(xx[mask]), np.ravel(yy[mask]))).T

    # the valid values in the first, second, third color channel,  as 1D arrays (in the same order as their coordinates in xym)
    data0 = np.ravel(depth[:, :][mask])

    # three separate interpolators for the separate color channels
    interp0 = scipy.interpolate.NearestNDInterpolator(xym, data0)

    # interpolate the whole image, one color channel at a time
    result0 = interp0(np.ravel(xx), np.ravel(yy)).reshape(xx.shape)

    return result0

def fill_rgb_image(rgb_image):
    """
    Fill NaNs in an RGB image for each color channel separately.
    """
    filled_image = np.zeros_like(rgb_image)  # Initialize an array to store the filled values

    for channel in range(rgb_image.shape[2]):  # Loop over each color channel
        channel_data = rgb_image[:, :, channel]  # Extract the current channel
        mask = np.logical_not(np.isnan(channel_data))  # Boolean mask of valid values
        xx, yy = np.meshgrid(np.arange(channel_data.shape[1]), np.arange(channel_data.shape[0]))
        xym = np.vstack((np.ravel(xx[mask]), np.ravel(yy[mask]))).T  # Coordinates of valid values
        data = np.ravel(channel_data[mask])  # Valid values

        # Interpolator for the current channel
        interp = scipy.interpolate.NearestNDInterpolator(xym, data)
        # Fill the current channel
        filled_channel = interp(np.ravel(xx), np.ravel(yy)).reshape(xx.shape)
        filled_image[:, :, channel] = filled_channel  # Store the filled channel in the result

    return filled_image

def getTopDownProjectImg(cloud_rgbc, proj_pos, target_shape_in_m, img_shape, rgb_filling_value=[255,255,255]):
    """
    return orthographic projection depth img from self.cloud
    target_size: img coverage size in meters
    img_size: img pixel size
    gripper_pos: the pos of the camera
    return depth image
    """
    img_size = np.max(img_shape)
    target_size = np.max(target_shape_in_m)
    img_width, img_height = img_shape[:2]
    
    cloud = np.copy(cloud_rgbc[:, :3])
    rgb = np.copy(cloud_rgbc[:, 3:6])
    clip = np.copy(cloud_rgbc[:, 6:7])

    view_matrix = transformation.euler_matrix(0, np.pi, 0).dot(np.eye(4))
    # view_matrix = np.eye(4)
    view_matrix[:3, 3] = [proj_pos[0], proj_pos[1], proj_pos[2]]
    view_matrix = transformation.euler_matrix(0, 0, 0).dot(view_matrix)
    # view_matrix[:3, 3] = [self.center[0], -self.center[1], projection_height]
    # view_matrix = transformation.euler_matrix(0, 0, 0).dot(view_matrix)
    augment = np.ones((1, cloud.shape[0]))
    pts = np.concatenate((cloud.T, augment), axis=0)
    scale = 1.15
    projection_matrix = np.array([
        [scale / (target_size / 2), 0, 0, 0],
        [0, scale / (target_size / 2), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    tran_world_pix = np.dot(projection_matrix, view_matrix)
    pts = np.dot(tran_world_pix, pts)
    # pts[1] = -pts[1]
    pts[0] = (pts[0] + 1) * img_size / 2
    pts[1] = (pts[1] + 1) * img_size / 2

    pts[0] = np.round_(pts[0])
    pts[1] = np.round_(pts[1])
    mask = (pts[0] >= 0) * (pts[0] < img_size) * (pts[1] > 0) * (pts[1] < img_size)
    pts = pts[:, mask]
    # dense pixel index
    mix_xy = (pts[1].astype(int) * img_size + pts[0].astype(int))
    # lexsort point cloud first on dense pixel index, then on z value
    ind = np.lexsort(np.stack((pts[2], mix_xy)))
    # bin count the points that belongs to each pixel
    bincount = np.bincount(mix_xy)
    # cumulative sum of the bin count. the result indicates the cumulative sum of number of points for all previous pixels
    cumsum = np.cumsum(bincount)
    # rolling the cumsum gives the ind of the first point that belongs to each pixel.
    # because of the lexsort, the first point has the smallest z value
    cumsum = np.roll(cumsum, 1)
    cumsum[0] = bincount[0]
    cumsum[cumsum == np.roll(cumsum, -1)] = 0
    # pad for unobserved pixels
    cumsum = np.concatenate((cumsum, -1 * np.ones(img_size * img_size - cumsum.shape[0]))).astype(int)

    # process depth map
    depth = pts[2][ind][cumsum]
    depth[cumsum == 0] = np.nan
    depth = depth.reshape(img_size, img_size)
    depth = fill_depth_map(depth)

    # process rgb map
    rgb = rgb.T
    rgb = rgb[:, mask].T
    rgb = rgb[ind][cumsum]
    # rgb[cumsum == 0] = np.array(rgb_filling_value)
    rgb[cumsum == 0] = np.nan
    rgb = rgb.reshape(img_size, img_size, 3)
    rgb = fill_rgb_image(rgb)

    # process clip map
    clip = clip.T
    clip = clip[:, mask].T
    clip = clip[ind][cumsum]
    clip[cumsum == 0] = np.nan
    clip = clip.reshape(img_size, img_size)
    clip = fill_depth_map(clip)

    img_left, img_right =  np.array([-img_width//2, img_width//2]) + img_size//2
    img_top, img_down =  np.array([-img_height//2, img_height//2]) + img_size//2
    depth = depth[img_top:img_down, img_left:img_right]
    rgb = rgb[img_top:img_down, img_left:img_right]
    clip = clip[img_top:img_down, img_left:img_right]
    return depth, rgb, clip

def rotatePixelCoordinate(image_shape: tuple, pixel_xy: np.array, rotate_angle: float):
    '''
    We define x, y to be row and column respectively
    rotate_angle is in rad
    '''
    image_shape = np.array(image_shape)
    image_center = image_shape[:2]//2
    rotation_mat = np.array([[np.cos(rotate_angle), -np.sin(rotate_angle)],
                             [np.sin(rotate_angle), np.cos(rotate_angle)]])
    pixel_xy = (pixel_xy-image_center).reshape(2, 1)
    length = np.sqrt(pixel_xy[0]**2+pixel_xy[1]**2)
    result = rotation_mat.dot(pixel_xy).reshape(2,)+np.array([image_center[1],image_center[0]])
    result_x = np.clip(result[0], 0, image_shape[1])
    result_y = np.clip(result[1], 0, image_shape[0])
    return np.array([result_x, result_y]).astype(int)


def rotateImage90(image: np.array):
    return np.rot90(image)

def visualize(rgb, depth, p0, p1, p0_theta, p1_theta, clip_features_text, clip_features_image, clip_features):
    fig, ax = plt.subplots(2, 5)
    ax[0][0].imshow(rgb.astype(int))
    ax[0][0].set_title('RGB')
    ax[0][1].imshow(depth)
    ax[0][1].set_title('depth')
    ax[0][2].imshow(clip_features[..., 1:2,])
    ax[0][2].set_title('combined clip_features')
    ax[0][3].imshow(clip_features_text)
    ax[0][3].set_title('text clip_features')
    ax[0][4].imshow(clip_features_image)
    ax[0][4].set_title('image clip_features')

    ax[1][2].imshow((clip_features[..., 1:2,]*rgb).astype(int))
    ax[1][2].set_title('combined clip_features')
    ax[1][3].imshow((clip_features_text*rgb).astype(int))
    ax[1][3].set_title('text clip_features')
    ax[1][4].imshow((clip_features_image*rgb).astype(int))
    ax[1][4].set_title('image clip_features')
    # ax[2].imshow(clip_feature_pick[..., 0])
    # ax[3].imshow(clip_feature_place[..., 0])
    p0_theta = (p0_theta + 2*np.pi) % (2*np.pi)
    p1_theta = p0_theta + p1_theta
    # print('row, column, rotz:', p0[0], p0[1])
    ax[0][0].plot(p0[1], p0[0], marker='o', color="green")
    ax[0][0].plot(p1[1], p1[0], marker='x', color="red")
    arrow_length = 30
    ax[0][0].arrow(p0[1], p0[0], 
                arrow_length*np.cos(p0_theta), 
                -arrow_length*np.sin(p0_theta),
                width=0.005,
                color='green')
    ax[0][0].arrow(p1[1], p1[0], 
                arrow_length*np.cos(p1_theta), 
                -arrow_length*np.sin(p1_theta),
                width=0.005,
                color='red')
    fig.canvas.draw()
    plt.show(block=False)
    plt.pause(1)

def get_crop(rgb, pixel_xy, clip_kernel_size):
    pixel_xy = np.asarray(pixel_xy, dtype=int)
    pad_size = clip_kernel_size // 2
    padded_rgb = np.pad(rgb, ((pad_size, pad_size), (pad_size, pad_size), (0, 0)), mode='constant')

    x, y = np.array(pixel_xy) + pad_size
    crop = padded_rgb[x-pad_size:x+pad_size, y-pad_size:y+pad_size, :]
    
    return crop

def convert_robot_action_to_pixel_action_by_projection(robot_action, world_T_cam, camera_intrinsics):
    xyz_RT_robot, qxqyqzqw_RT_robot = robot_action['xyz_RT_base'], robot_action['qxqyqzqw_RT_base']
    euler_RT_robot = R.from_quat(qxqyqzqw_RT_robot).as_euler('XYZ')
    robot_xyz = np.array([*xyz_RT_robot[0:3], 1])  # Homogeneous coordinates
    rotation_r = euler_RT_robot[2]
    # calculate r
    rotation_r = -rotation_r # this is because the base-z and gripper-z is opposite for topdown rotations

    # Transform robot coordinates to camera coordinates
    cam_T_world = np.linalg.inv(world_T_cam)
    camera_coords = cam_T_world @ robot_xyz  # Apply transformation matrix
    camera_coords = camera_coords[:3]  # Drop the homogeneous coordinate

    # Project to pixel coordinates
    pixel_coords_homogeneous = np.array(camera_intrinsics) @ camera_coords
    pixel_x = int(pixel_coords_homogeneous[0] / pixel_coords_homogeneous[2])
    pixel_y = int(pixel_coords_homogeneous[1] / pixel_coords_homogeneous[2])

    return np.array([pixel_y, pixel_x, rotation_r], dtype=float) 

def convert_pixel_action_to_robot_action_by_projection(pixel_action, depthmap, world_T_cam, camera_intrinsics):
    camera_intrinsics = np.array(camera_intrinsics)
    world_T_cam = np.array(world_T_cam)
    u, v, r = pixel_action
    z_max = world_T_cam[2, -1]

    mean_range = 10
    z_cam = np.min(depthmap[int(u)-mean_range:int(u)+mean_range, int(v)-mean_range:int(v)+mean_range])
    z_cam = np.clip(z_cam, 0., z_max)
    # Extract intrinsics
    fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]

    # Compute camera coordinates
    x_cam = (u - cx) * z_cam / fx
    y_cam = (v - cy) * z_cam / fy

    p_cam = np.array([x_cam, y_cam, z_cam, 1.0])
    p_world_homogeneous = world_T_cam @ p_cam
    p_world = p_world_homogeneous[:3]

    r = -r # this is because the base-z and gripper-z is opposite for topdown rotations

    return [*p_world[:2], -r]

def convert_robot_action_to_pixel_action(robot_action):
    xyz_RT_robot, qxqyqzqw_RT_robot = robot_action['xyz_RT_base'], robot_action['qxqyqzqw_RT_base']
    euler_RT_robot = R.from_quat(qxqyqzqw_RT_robot).as_euler('XYZ')
    x, y = xyz_RT_robot[:2]
    r = euler_RT_robot[2]
    
    robot_x_percentage = (x - REAL_WORKSPACE_SIZE[0,0]) / (REAL_WORKSPACE_SIZE[0,1] - REAL_WORKSPACE_SIZE[0,0]) 
    robot_y_percentage = (y - REAL_WORKSPACE_SIZE[1,0]) / (REAL_WORKSPACE_SIZE[1,1] - REAL_WORKSPACE_SIZE[1,0]) 
    pixel_x = robot_y_percentage * (REAL_TOPDOWN_RGBD_WORKSPACE[0,1] - REAL_TOPDOWN_RGBD_WORKSPACE[0,0]) + REAL_TOPDOWN_RGBD_WORKSPACE[0,0]
    pixel_y = (1 - robot_x_percentage) * (REAL_TOPDOWN_RGBD_WORKSPACE[1,1] - REAL_TOPDOWN_RGBD_WORKSPACE[1,0]) + REAL_TOPDOWN_RGBD_WORKSPACE[1,0]

    r = -r # this is because the base-z and gripper-z is opposite for topdown rotations
    return np.array([pixel_x, pixel_y, r], dtype=float) 

def convert_pixel_action_to_robot_action(pixel_action):
    x, y, r = pixel_action
    robot_x_percentage = (x - REAL_TOPDOWN_RGBD_WORKSPACE[0,0]) / (REAL_TOPDOWN_RGBD_WORKSPACE[0,1] - REAL_TOPDOWN_RGBD_WORKSPACE[0,0])  
    robot_y_percentage = (y - REAL_TOPDOWN_RGBD_WORKSPACE[1,0]) / (REAL_TOPDOWN_RGBD_WORKSPACE[1,1] - REAL_TOPDOWN_RGBD_WORKSPACE[1,0]) 
    robot_x = (1 - robot_y_percentage) * (REAL_WORKSPACE_SIZE[0,1] - REAL_WORKSPACE_SIZE[0,0]) + REAL_WORKSPACE_SIZE[0,0]
    robot_y = robot_x_percentage * (REAL_WORKSPACE_SIZE[1,1] - REAL_WORKSPACE_SIZE[1,0]) + REAL_WORKSPACE_SIZE[1,0]

    r = -r # this is because the base-z and gripper-z is opposite for topdown rotations
    return [robot_x, robot_y, r]
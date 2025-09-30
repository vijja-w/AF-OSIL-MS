import os
import time
import json
import requests

import cv2
import numpy as np

import open3d as o3d
import pyrealsense2 as rs
from sklearn.neighbors import NearestNeighbors

from utils.plotting import plot_rgbd
from utils.pose import get_homogeneous_transformation
from utils.plotting import plot_pointcloud, get_correspondence_img, plot_side_by_side, plot_pointcloud_delta_pose, get_annotated_img
 

def mask_keypoints(keypoints_source, keypoints_target, source_mask):
    filtered_keypoints_source, filtered_keypoints_target = [], []
    for kp_s, kp_t in zip(keypoints_source, keypoints_target):
        x, y = kp_s.astype(int)
        if source_mask[y, x] == 1.0:  # Check the mask at the (x, y) coordinate
            filtered_keypoints_source.append(kp_s)
            filtered_keypoints_target.append(kp_t)
    return np.array(filtered_keypoints_source), np.array(filtered_keypoints_target)


def ransac_keypoints(keypoints_source, keypoints_target, print_time=False):
    t_start = time.time()
    
    F_hat, mask_F = cv2.findFundamentalMat(keypoints_source, keypoints_target, method=cv2.FM_RANSAC, ransacReprojThreshold=1, confidence=0.999)
    if mask_F is not None:
        mask_F=mask_F[:,0].astype(bool) 
    else:
        mask_F=np.zeros_like(keypoints_source[:, 0]).astype(bool)
    keypoints_source = keypoints_source[mask_F]
    keypoints_target = keypoints_target[mask_F]

    if print_time:
        print(f'RANSAC took {time.time() - t_start}s')
    return keypoints_source, keypoints_target, F_hat


def mask_to_grid_keypoints(mask, grid_shape=(10, 10), min_required_keypoints=5, print_keypoints=False):
    # Find the coordinates where mask == 1.0
    mask_indices = np.argwhere(mask == 1.0)
    if len(mask_indices) == 0:
        raise ValueError("No points found in mask == 1.0")

    # Get the bounding box of the mask (min/max row/column indices)
    min_row, min_col = mask_indices.min(axis=0)
    max_row, max_col = mask_indices.max(axis=0)

    # Generate a uniform grid of rows and columns within the bounding box
    rows = np.linspace(min_row, max_row, grid_shape[0], dtype=int)
    cols = np.linspace(min_col, max_col, grid_shape[1], dtype=int)

    # Create a grid of all (row, col) pairs
    grid_rows, grid_cols = np.meshgrid(rows, cols, indexing='ij')
    grid_points = np.vstack([grid_rows.ravel(), grid_cols.ravel()]).T

    # Efficiently check which grid points are inside the mask
    if print_keypoints:
        print('Keypoints:')
        print('[')
    keypoints = []
    for point in grid_points:
        row, col = point
        if mask[row, col] == 1.0:
            keypoints.append([col, row])
            if print_keypoints:
                print(f'[{col}, {row}],')
    if print_keypoints:
        print(']')
    keypoints = np.array(keypoints)

    # Check if we have enough keypoints
    if len(keypoints) < min_required_keypoints:
        raise ValueError(f"Not enough points found in mask == 1.0. Only found {len(keypoints)} points.")
    return keypoints

def depth_to_pointcloud(depth, mask, img, intrinsics, max_depth=6000):
    # Flatten indices
    height, width = depth.shape
    y_coords, x_coords = np.indices((height, width))

    # Flatten arrays
    depth_flat = depth.flatten()
    mask_flat = mask.flatten()
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    img_flat = img.reshape(-1, 3)

    # Create valid mask
    valid_mask = (mask_flat > 0.5) & (depth_flat > 0) & (depth_flat < max_depth)

    # Filter valid points
    valid_x = x_flat[valid_mask]
    valid_y = y_flat[valid_mask]
    valid_depth = depth_flat[valid_mask]
    valid_pixels = np.stack([valid_x, valid_y], axis=1)

    # Deproject all valid pixels at once
    valid_points = np.array([
        rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], z)
        for [x, y], z in zip(valid_pixels, valid_depth)
    ])

    # Normalize color values
    valid_colors = img_flat[valid_mask] / 255.0
    return valid_points, valid_colors

def dilate_mask(mask, dilation_ratio=0.03):
    # Find bounding box
    y_indices, x_indices = np.where(mask > 0)
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    
    # Compute diagonal length
    diagonal = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
    
    # Compute erosion kernel size
    dilation_size = int(dilation_ratio * diagonal)
    dilation_size = max(1, dilation_size)  # Ensure at least 1 pixel
    
    # Create kernel and erode mask
    kernel = np.ones((dilation_size, dilation_size), np.uint8)
    dilated_mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return dilated_mask

def erode_mask(mask, erosion_ratio=0.03):
    # Find bounding box
    y_indices, x_indices = np.where(mask > 0)
    x_min, x_max = x_indices.min(), x_indices.max()
    y_min, y_max = y_indices.min(), y_indices.max()
    
    # Compute diagonal length
    diagonal = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
    
    # Compute erosion kernel size
    erosion_size = int(erosion_ratio * diagonal)
    erosion_size = max(1, erosion_size)  # Ensure at least 1 pixel
    
    # Create kernel and erode mask
    kernel = np.ones((erosion_size, erosion_size), np.uint8)
    eroded_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)    
    return eroded_mask

def register_point_cloud(points_source, points_target, threshold=5, print_time=False):
    t_start = time.time()

    # compute centroids
    centroid_source = np.mean(points_source, axis=0)
    centroid_target = np.mean(points_target, axis=0)

    # format source point cloud
    pc_source = o3d.geometry.PointCloud()
    pc_source.points = o3d.utility.Vector3dVector(points_source - centroid_source)

    # format target point cloud
    pc_target = o3d.geometry.PointCloud()
    pc_target.points = o3d.utility.Vector3dVector(points_target - centroid_target)

    # estimate normals (required for GICP)
    pc_source.estimate_normals()
    pc_target.estimate_normals()

    # register using generalized icp
    trans_init = np.identity(4)  # Initial transformation matrix (identity for no prior transformation)
    reg_icp = o3d.pipelines.registration.registration_generalized_icp(
        pc_source, pc_target, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP())
    transformation_matrix = reg_icp.transformation

    # Extract rotation and translation from the transformation matrix
    rotation = transformation_matrix[:3, :3]
    translation = transformation_matrix[:3, 3]

    # correct for centroids
    translation = translation + centroid_target - np.dot(rotation, centroid_source)

    # print time
    if print_time:
        print(f'point clouds registered in {time.time() - t_start}s')
    return rotation, translation[:, None]

def correspond(
        model, 
        keypoints_source_grid, img_source, img_source_pil, img_target, img_target_pil, depth_target, 
        path_folder, path_subtask,      # for cloud_cleandift
        verbose=False
    ):

    # PE
    if model.name == 'pe':
        keypoints_source = keypoints_source_grid
        # get features
        source_features, target_features = model.get_features_from_img_pil_list([img_source_pil, img_target_pil], print_time=verbose)
        source_features, target_features = source_features.unsqueeze(0), target_features.unsqueeze(0)

        # find correspondences
        keypoints_target = model.find_correspondences(source_features, target_features, keypoints_source_grid, print_time=verbose)

    # Dino
    elif model.name == 'dino':
        keypoints_source = keypoints_source_grid
        
        # get features
        source_features, target_features = model.get_features_list([img_source_pil, img_target_pil], print_time=verbose)
        source_features, target_features = source_features.unsqueeze(0), target_features.unsqueeze(0)

        # convenient variables
        n_features, dim_features, h, w = source_features.shape

        # find correspondences    
        keypoints_target = model.find_correspondences(source_features, target_features, keypoints_source, h, w)

    # CleanDIFT
    elif model.name == 'cleandift':
        keypoints_source = keypoints_source_grid

        # get features
        source_features = model.get_features(img_source, print_time=True)
        target_features = model.get_features(img_target, print_time=True)

        # convenient variables
        n_features, dim_features, h, w = source_features.shape

        # find correspondences
        keypoints_target = model.find_correspondences(source_features, target_features, keypoints_source, h, w, print_time=True)
        
    # Not implemented
    else:
        raise NotImplementedError
    return keypoints_target

def top_dense_keypoints(keypoints, k=6, top_n=5):
    nbrs = NearestNeighbors(n_neighbors=k).fit(keypoints)
    distances, _ = nbrs.kneighbors(keypoints)
    
    # Skip distance to self
    mean_dists = distances[:, 1:].mean(axis=1)

    # Pick indices of the top N most densely packed points
    top_indices = np.argsort(mean_dists)[:top_n]
    return keypoints[top_indices]

def get_target_mask(sam2, keypoints_target, img_target, top_n=5, print_time=False):
    t_start = time.time()
    target_sam_keypoints = np.mean(keypoints_target, axis=0)
    target_sam_keypoints = target_sam_keypoints[None, :]  # Convert to shape (1, 2)
    mask_target = sam2.mask(img_target, target_sam_keypoints)
    if print_time:
        print(f'got target mask in {time.time() - t_start}s')
    return mask_target


def mask_to_pointcloud(        
        mask_target, mask_source,
        depth_source, depth_target, 
        img_source, img_target,        
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,
        intrinsics_depth,
        use_background_icp,
        print_time=False,
    ):
    t_start = time.time()
    
    # erode to remove edge which has outliers due to depth and rgb misalignment
    mask_source_eroded = erode_mask(mask_source, erosion_ratio)
    mask_target_eroded = erode_mask(mask_target, erosion_ratio)


    # get point cloud of the following shape [[x1, y1, z1], [x2, y2, z2], ...]
    points_source, colours_source = depth_to_pointcloud(depth_source, mask_source_eroded, img_source, intrinsics_depth)
    points_target, colours_target = depth_to_pointcloud(depth_target, mask_target_eroded, img_target, intrinsics_depth)

    if use_background_icp:
        # get dilated mask
        mask_source_dilated = dilate_mask(mask_source, dilation_ratio)
        mask_target_dilated = dilate_mask(mask_target, dilation_ratio)
    
        # get background mask
        mask_source_background = mask_source_dilated - mask_source
        mask_target_background = mask_target_dilated - mask_target
    
        # get point cloud of the following shape [[x1, y1, z1], [x2, y2, z2], ...]
        points_source_background, colours_source_background = depth_to_pointcloud(depth_source, mask_source_background, img_source, intrinsics_depth)
        points_target_background, colours_target_background = depth_to_pointcloud(depth_target, mask_target_background, img_target, intrinsics_depth)
    
        # get list of background
        depth_source_background = depth_source[mask_source_background == 1.0]
        depth_target_background = depth_target[mask_target_background == 1.0]

        depth_source_background = depth_source_background[(depth_source_background > 0) & (depth_source_background <= max_depth)]
        depth_target_background = depth_target_background[(depth_target_background > 0) & (depth_target_background <= max_depth)]
    
        depth_source_foreground = depth_source[mask_source_eroded == 1.0]
        depth_target_foreground = depth_target[mask_target_eroded == 1.0]
    
        # heuristic: background is max depth of foreground + 15cm
        rigid_background_source = depth_source_background.mean() < depth_source_foreground.max() + background_depth  # in mm
        rigid_background_target = depth_target_background.mean() < depth_target_foreground.max() + background_depth  # in mm
    
        # if both is true then use background
        use_background = bool(rigid_background_source and rigid_background_target)
        if use_background:
            print('detected background for both source and target, merging background with object point clouds.')
            points_source = np.vstack([points_source, points_source_background])
            colours_source = np.vstack([colours_source, colours_source_background])
    
            points_target = np.vstack([points_target, points_target_background])
            colours_target = np.vstack([colours_target, colours_target_background])
    if print_time:
        print(f'converted mask and depth to pointcloud in {time.time() - t_start}s')
    return points_source, points_target, colours_source, colours_target


def compute_T_sourcecam2targetcam(
        model, sam2,
        keypoints_source,
        mask_source, depth_source,
        img_source, img_source_pil,
        img_target, img_target_pil,
        depth_target,
        path_folder, path_subtask,
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,
        intrinsics_depth,
        top_n_target_keypoints,
        use_background_icp,
        icp_threshold,
        verbose, save_plots,
    ):    
    
    # get keypoints for correspondence
    keypoints_target = correspond(
        model, keypoints_source, img_source, img_source_pil, img_target, img_target_pil, depth_target, path_folder, path_subtask, verbose
    )

    # obtain fundamental matrix using ransac
    keypoints_source_ransaced, keypoints_target_ransaced, F_hat = ransac_keypoints(keypoints_source, keypoints_target, print_time=verbose)

    # get target_mask
    mask_target = get_target_mask(sam2, keypoints_target_ransaced, img_target, top_n_target_keypoints, print_time=verbose)
    
    # get pointclouds
    points_source, points_target, colours_source, colours_target = mask_to_pointcloud(        
        mask_target, mask_source,
        depth_source, depth_target, 
        img_source, img_target,        
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,
        intrinsics_depth,
        use_background_icp,
        print_time=verbose
    )

    # register point clouds
    R, t = register_point_cloud(points_source, points_target, icp_threshold, print_time=verbose)
    t = t / 1000        # realsense depths are in mm, convert to m to save delta pose
    T_sourcecam2targetcam = get_homogeneous_transformation(R, t)

    # plots 
    if save_plots:
        path_figures = os.path.join(path_folder, 'figures')
        
        img_target_masked = get_annotated_img(img_target, keypoints=None, mask=mask_target, bbox=None)
        i = 0
        while os.path.exists(os.path.join(path_figures, f'img_target_masked_{i}.jpg')):
            i += 1
        cv2.imwrite(os.path.join(path_figures, f'img_target_masked_{i}.jpg'), cv2.cvtColor(img_target_masked, cv2.COLOR_RGB2BGR))

        img_rgbd = plot_rgbd(img_target, depth_target)
        i = 0
        while os.path.exists(os.path.join(path_figures, f'target_rgbd_{i}.jpg')):
            i += 1
        cv2.imwrite(os.path.join(path_figures, f'target_rgbd_{i}.jpg'), cv2.cvtColor(img_rgbd, cv2.COLOR_RGB2BGR))

        # source and target plots for correspondence method
        img_correspondence = get_correspondence_img(img_source, img_target, keypoints_source, keypoints_target)
        img_correspondence_ransaced = get_correspondence_img(img_source, img_target, keypoints_source_ransaced, keypoints_target_ransaced)
        img_ransac_comparison = plot_side_by_side([img_correspondence, img_correspondence_ransaced], ['Original', 'RANSAC'], horizontal=False)    

        # source and target plots for registration method
        img_pc_source = plot_pointcloud(points_source, colours_source, interactive=False, camera_zoom=0.25)
        img_pc_target = plot_pointcloud(points_target, colours_target, interactive=False, camera_zoom=0.25)
        img_pc_combined = plot_side_by_side([img_pc_source, img_pc_target], ['Source', 'Target'])

        # plot delta_pose
        img_delta_pose = plot_pointcloud_delta_pose(
            points_source, colours_source, points_target, colours_target, R, t, interactive=False, camera_zoom=0.5
        )

        # combine these plots
        img_registration_combined = plot_side_by_side([img_pc_combined, img_delta_pose], ['Point Clouds', 'Delta Pose'], horizontal=False)

        # increment and save RANSAC comparison
        i = 0
        while os.path.exists(os.path.join(path_figures, f'ransac_comparison_{i}.jpg')):
            i += 1
        cv2.imwrite(os.path.join(path_figures, f'ransac_comparison_{i}.jpg'), cv2.cvtColor(img_ransac_comparison, cv2.COLOR_RGB2BGR))

        # increment and save delta pose for registration method
        i = 0
        while os.path.exists(os.path.join(path_figures, f'delta_pose_registration_{i}.jpg')):
            i += 1
        cv2.imwrite(os.path.join(path_figures, f'delta_pose_registration_{i}.jpg'), cv2.cvtColor(img_registration_combined, cv2.COLOR_RGB2BGR))

    return T_sourcecam2targetcam


def aspanformer_compute_T_sourcecam2targetcam(
        model, sam2,
        img_source, img_target, 
        mask_source, 
        depth_source, depth_target, 
        path_folder, 
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,        
        intrinsics_depth,
        top_n_target_keypoints,
        use_background_icp,
        icp_threshold,                
        verbose, save_plots
    ):
    
    if model.name != 'aspanformer':
        raise ValueError('only Aspanformer is supported.')

    points_source, points_target = model.find_correspondences(img_source, img_target)

        
    # unidirectional filtering
    # mask_source: numpy array of shape (H, W) with 0/1 (or False/True)
    H, W = mask_source.shape[:2]
    K = points_source.shape[0]

    # Round (x,y) -> integer pixel indices
    # points_source is float32, shape (K,2) in (x, y) order
    xs = points_source[:, 0]
    ys = points_source[:, 1]

    # Keep only in-bounds points, then check mask
    in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    keep = np.zeros(K, dtype=np.bool)
    if in_bounds.any():
        # Gather mask values (CPU) for in-bounds indices, then move to same device as points_source
        keep[in_bounds] = mask_source[ys[in_bounds], xs[in_bounds]] > 0

    # Filter everything consistently
    points_source_filtered = points_source[keep]
    points_target_filtered = points_target[keep]

    # obtain fundamental matrix using ransac
    keypoints_source_ransaced, keypoints_target_ransaced, F_hat = ransac_keypoints(points_source_filtered, points_target_filtered, print_time=verbose)

    # get target_mask
    mask_target = get_target_mask(sam2, keypoints_target_ransaced, img_target, top_n_target_keypoints, print_time=verbose)

    # get pointclouds
    points_source_3d, points_target_3d, colours_source, colours_target = mask_to_pointcloud(        
        mask_target, mask_source,
        depth_source, depth_target, 
        img_source, img_target,        
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,
        intrinsics_depth,
        use_background_icp,
        print_time=verbose
    )

    # register point clouds
    R, t = register_point_cloud(points_source_3d, points_target_3d, icp_threshold, print_time=verbose)
    t = t / 1000        # realsense depths are in mm, convert to m to save delta pose
    T_sourcecam2targetcam = get_homogeneous_transformation(R, t)
    return T_sourcecam2targetcam
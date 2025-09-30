import os
import gc
import time
import json
import pickle
from functools import reduce
from collections import defaultdict

import torch
import numpy as np

from utils.general import load_rgb, load_depth
from utils.easy_models import EasySAM2, EasyASpanFormer, EasyCleanDIFTFast, EasyDino, EasyPE
from utils.correspondence import compute_T_sourcecam2targetcam, aspanformer_compute_T_sourcecam2targetcam
from utils.robots import load_depth_intrinsics

from odil.utils import odil_compute_T_sourcecam2targetcam_new, SIFT, LightGlue
from dinobot.utils import dinobot_compute_T_sourcecam2targetcam_new, extract_desc_maps, extract_descriptor_nn
from kat.utils import keypoints_to_3d, ViTExtractor, extract_descriptors


def pose_errors(T_est, T_gt):
    # relative transform
    T_err = np.linalg.inv(T_est) @ T_gt

    # translation error (meters)
    t_error = np.linalg.norm(T_err[:3, 3])

    # rotation error (degrees)
    R_err = T_err[:3, :3]
    cos_angle = (np.trace(R_err) - 1.0) / 2.0
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # numeric safety
    R_error = np.degrees(np.arccos(cos_angle))  # degrees
    return t_error, R_error




expt_name = 'expt_name'
subtask_index = 1
n_repeats = 1


# paths
path_folder = os.path.join('expt', expt_name)
path_servo = os.path.join(path_folder, f'servo_{subtask_index}.pkl')
path_subtask = os.path.join(path_folder, f'subtask_{subtask_index}')

path_servo_source = os.path.join(path_subtask, 'source.jpg')
path_servo_target = os.path.join(path_folder, f'servo_{subtask_index}_target.jpg')

path_servo_depth_source = os.path.join(path_subtask, 'source_depth.npy')
path_servo_depth_target = os.path.join(path_folder, f'servo_{subtask_index}_target_depth.npy')

path_servo_source_mask = os.path.join(path_subtask, 'mask_source.npy')
path_servo_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')



# load img and depth
img_source, img_source_pil, _, _ = load_rgb(path_servo_source)
img_target, img_target_pil, _, _ = load_rgb(path_servo_target)

depth_source = load_depth(path_servo_depth_source)
depth_target = load_depth(path_servo_depth_target)

# load delta T
with open(path_servo, "rb") as f:
    delta_T_list = pickle.load(f)

# compute actual delta T
T_ground_truth = reduce(lambda a, b: a @ b, delta_T_list)

# load source mask
mask_source = np.load(path_servo_source_mask)

# load source keypoint grid
with open(path_servo_keypoints_source_grid, "r") as f:
    keypoints_source = np.array(json.load(f)['keypoints'])

# load saved intrinsics
intrinsics_depth = load_depth_intrinsics(os.path.join(path_folder, 'intrinsics.json'))



# parameters
top_n_target_keypoints = 5
use_background_icp = False
erosion_ratio = 0.03
dilation_ratio = 0.2
background_depth = 150
max_depth = 6000
icp_threshold = 5
verbose = False 
save_plots = False



# init 
t_list_dict = defaultdict(list)
error_t_list_dict = defaultdict(list)
error_R_list_dict = defaultdict(list)

# cleandift
model = EasyCleanDIFTFast()
sam2 = EasySAM2()       # need to init sam after cleandift... otherwise can throw error

for _ in range(n_repeats):
    t_start = time.time()
    delta_T_cam = compute_T_sourcecam2targetcam(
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
    )
    t_list_dict['cleandift'].append(time.time() - t_start)      # seconds
    t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
    error_t_list_dict['cleandift'].append(t_error)              # meters
    error_R_list_dict['cleandift'].append(R_error)              # degrees

# delete
del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# PE
model = EasyPE()
for _ in range(n_repeats):
    t_start = time.time()
    delta_T_cam = compute_T_sourcecam2targetcam(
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
    )
    t_list_dict['pe'].append(time.time() - t_start)      # seconds
    t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
    error_t_list_dict['pe'].append(t_error)              # meters
    error_R_list_dict['pe'].append(R_error)              # degrees

# delete
del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# dino
model = EasyDino()
for _ in range(n_repeats):
    t_start = time.time()
    delta_T_cam = compute_T_sourcecam2targetcam(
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
    )
    t_list_dict['dino'].append(time.time() - t_start)      # seconds
    t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
    error_t_list_dict['dino'].append(t_error)              # meters
    error_R_list_dict['dino'].append(R_error)              # degrees

# delete
del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# aspanformer
model = EasyASpanFormer()
try:
    for _ in range(n_repeats):
        t_start = time.time()
        delta_T_cam = aspanformer_compute_T_sourcecam2targetcam(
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
        )
        t_list_dict['aspanformer'].append(time.time() - t_start)      # seconds
        t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
        error_t_list_dict['aspanformer'].append(t_error)              # meters
        error_R_list_dict['aspanformer'].append(R_error)              # degrees
except Exception as e:
    pass
# delete
del model
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# DinoBot
K = 20
patches_xy, desc1, descriptor_vectors, num_patches = extract_descriptors(
    path_servo_source,
    path_servo_target,
    num_pairs=K, load_size=480
)

# get keypoints from source:
depth_src = load_depth(path_servo_depth_source)
map3 = extract_desc_maps(path_servo_source)
cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

# 2D pixel coords (x, y)
pts2d_src = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                      np.asarray(cs_ys_list, dtype=np.float64)], axis=1)

# Deproject to 3D (meters), with validity mask
src3d_full, valid_src = keypoints_to_3d(pts2d_src, depth_src, intrinsics_depth)
model_type='dino_vits8'
stride = 8 
device = "cuda"
extractor = ViTExtractor(model_type, stride, device=device)

try:
    for _ in range(n_repeats):
        t_start = time.time()
        delta_T_cam = dinobot_compute_T_sourcecam2targetcam_new(
            path_folder, path_servo_source, path_servo_target, path_servo_depth_target,
            extractor,
            pts2d_src, valid_src, src3d_full, num_patches,
            descriptor_vectors, intrinsics_depth, 
            save_plots=False,
        )
        
        t_list_dict['dinobot'].append(time.time() - t_start)      # seconds
        t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
        error_t_list_dict['dinobot'].append(t_error)              # meters
        error_R_list_dict['dinobot'].append(R_error)              # degrees
except Exception as e:
    pass
# delete
del extractor
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# ODIL
extractor = SIFT(max_num_keypoints=2048).eval().cuda()
matcher = LightGlue(features='sift').eval().cuda()

try:
    for _ in range(n_repeats):
        t_start = time.time()
        delta_T_cam = odil_compute_T_sourcecam2targetcam_new(
                path_folder,
                extractor, matcher,
                img_source, img_target, 
                mask_source, depth_source, depth_target, intrinsics_depth, 
                save_plots=False,
                ransac_thresh_m=0.01, ransac_iters=2000, ransac_min_inlier=6, ransac_sample=3
            )
        
        t_list_dict['odil'].append(time.time() - t_start)      # seconds
        t_error, R_error = pose_errors(delta_T_cam, T_ground_truth)
        error_t_list_dict['odil'].append(t_error)              # meters
        error_R_list_dict['odil'].append(R_error)              # degrees
except Exception as e:
    pass
# delete
del extractor, matcher
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

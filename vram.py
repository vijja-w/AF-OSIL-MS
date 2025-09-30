import gc
import os
import time
import json
import contextlib

import torch
import numpy as np

from utils.general import load_rgb, load_depth
from utils.easy_models import EasySAM2, EasyASpanFormer, EasyCleanDIFTFast, EasyDino, EasyPE
from utils.correspondence import compute_T_sourcecam2targetcam, aspanformer_compute_T_sourcecam2targetcam
from utils.robots import load_depth_intrinsics

from odil.utils import odil_compute_T_sourcecam2targetcam_new, SIFT, LightGlue
from dinobot.utils import dinobot_compute_T_sourcecam2targetcam_new, extract_desc_maps, extract_descriptor_nn
from kat.utils import keypoints_to_3d, ViTExtractor, extract_descriptors



def _fmt_mb(b): 
    return f"{b/1024/1024:.1f} MiB"

@contextlib.contextmanager
def gpu_mem_tracker(label):
    if not torch.cuda.is_available():
        print(f"[{label}] CUDA not available.")
        yield
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.reset_accumulated_memory_stats()

    start_alloc = torch.cuda.memory_allocated()
    start_resvd = torch.cuda.memory_reserved()
    t0 = time.time()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        dur = time.time() - t0
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_resvd = torch.cuda.max_memory_reserved()
        end_alloc = torch.cuda.memory_allocated()
        end_resvd = torch.cuda.memory_reserved()
        print(
            f"[{label}] duration {dur:.2f}s | "
            f"start alloc/resvd {_fmt_mb(start_alloc)}/{_fmt_mb(start_resvd)} | "
            f"peak alloc/resvd {_fmt_mb(peak_alloc)}/{_fmt_mb(peak_resvd)} | "
            f"end alloc/resvd {_fmt_mb(end_alloc)}/{_fmt_mb(end_resvd)}"
        )



expt_name = 'expt_name'
subtask_index = 0

# servo_index paths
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

# load source mask
mask_source = np.load(path_servo_source_mask)

# load source keypoint grid
with open(path_servo_keypoints_source_grid, "r") as f:
    keypoints_source = np.array(json.load(f)['keypoints'])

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



gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

model = EasyCleanDIFTFast()
sam2 = EasySAM2()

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

torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del model, sam2
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# PE
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

model = EasyPE()
sam2 = EasySAM2()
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

torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del model, sam2
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()




# dino
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

model = EasyDino()
sam2 = EasySAM2()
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

torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del model, sam2
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# aspanformer
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

model = EasyASpanFormer()
sam2 = EasySAM2()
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

torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del model, sam2
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# DinoBot
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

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

delta_T_cam = dinobot_compute_T_sourcecam2targetcam_new(
    path_folder, path_servo_source, path_servo_target, path_servo_depth_target,
    extractor,
    pts2d_src, valid_src, src3d_full, num_patches,
    descriptor_vectors, intrinsics_depth, 
    save_plots=False,
)

torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del extractor
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()



# ODIL
gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

extractor = SIFT(max_num_keypoints=2048).eval().cuda()
matcher = LightGlue(features='sift').eval().cuda()

delta_T_cam = odil_compute_T_sourcecam2targetcam_new(
        path_folder,
        extractor, matcher,
        img_source, img_target, 
        mask_source, depth_source, depth_target, intrinsics_depth, 
        save_plots=False,
        ransac_thresh_m=0.01, ransac_iters=2000, ransac_min_inlier=6, ransac_sample=3
    )
    
torch.cuda.synchronize()
peak_bytes = torch.cuda.max_memory_allocated()
peak_gb = peak_bytes / (1024 ** 3)
print(f"Peak GPU memory for full pipeline: {peak_gb:.2f} GB")

# delete
del extractor, matcher
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

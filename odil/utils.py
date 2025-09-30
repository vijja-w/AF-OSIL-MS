import numpy as np
from lightglue import LightGlue, SIFT, viz2d
from lightglue.utils import rbd

from utils.robots import *
from kat.utils import keypoints_to_3d

import torch
import matplotlib.pyplot as plt



def weighted_kabsch(X, Y, w=None):
    """
    Solve Y ≈ R X + t using (optionally) weighted Kabsch.
    X, Y: (N,3), w: (N,) non-negative weights.
    Returns R (3x3), t (3,), and RMS error on provided pairs.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = X.shape[0]
    assert X.shape == Y.shape and X.shape[1] == 3 and N >= 3, "Need >=3 3D-3D pairs"

    if w is None:
        w = np.ones(N, dtype=np.float64)
    else:
        w = np.asarray(w, dtype=np.float64)
        w = np.clip(w, 0.0, None)
        if not np.any(w > 0):
            w = np.ones(N, dtype=np.float64)

    w = w / (w.sum() + 1e-12)  # normalize for numerical stability

    muX = (w[:, None] * X).sum(axis=0)
    muY = (w[:, None] * Y).sum(axis=0)
    Xc = X - muX
    Yc = Y - muY

    # Weighted cross-covariance
    H = Xc.T @ (w[:, None] * Yc)

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = muY - R @ muX

    # RMS error
    err = np.linalg.norm((R @ X.T).T + t - Y, axis=1)
    rms = np.sqrt((w * (err**2)).sum())

    return R.astype(np.float64), t.astype(np.float64), rms

def _non_degenerate(pts):
    """Quick check: sample not collinear/coplanar-degenerate."""
    if pts.shape[0] < 3:
        return False
    pc = pts - pts.mean(axis=0, keepdims=True)
    s = np.linalg.svd(pc, compute_uv=False)
    return (s[1] > 1e-8)  # at least 2 non-zero singular values

def ransac_rigid_transform(X, Y, w=None, thresh=0.01, max_iters=2000, min_inliers=6, sample_size=3, rng_seed=42):
    """
    Robustly estimate Y ≈ R X + t with RANSAC.
      - thresh: inlier threshold in meters (e.g., 0.01 = 1cm)
      - weights 'w' are used in model fitting (Kabsch) and scoring (sum of inlier weights).
    Returns R, t, inliers_mask, stats dict.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = X.shape[0]
    assert N >= sample_size, "Not enough correspondences for RANSAC."

    rng = np.random.default_rng(rng_seed)
    if w is None:
        w_all = np.ones(N, dtype=np.float64)
    else:
        w_all = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)

    best_score = -np.inf
    best = dict(R=None, t=None, inliers=None)

    for _ in range(max_iters):
        idx = rng.choice(N, size=sample_size, replace=False)
        if not (_non_degenerate(X[idx]) and _non_degenerate(Y[idx])):
            continue

        R_h, t_h, _ = weighted_kabsch(X[idx], Y[idx], w_all[idx])

        Xh = (R_h @ X.T).T + t_h
        err = np.linalg.norm(Xh - Y, axis=1)
        inliers = err < thresh

        score = w_all[inliers].sum()  # weighted inlier count
        if score > best_score and inliers.sum() >= min_inliers:
            best_score = score
            best["R"], best["t"], best["inliers"] = R_h, t_h, inliers

    # Fallback if nothing decent found
    if best["inliers"] is None:
        R_h, t_h, _ = weighted_kabsch(X, Y, w_all)
        inliers = np.ones(N, dtype=bool)
    else:
        R_h, t_h, _ = weighted_kabsch(X[best["inliers"]], Y[best["inliers"]], w_all[best["inliers"]])
        inliers = best["inliers"]

    # Final stats
    Xf = (R_h @ X.T).T + t_h
    err_all = np.linalg.norm(Xf - Y, axis=1)
    rmse_inl = np.sqrt((w_all[inliers] * (err_all[inliers]**2)).sum() / (w_all[inliers].sum() + 1e-12))
    med_inl = np.median(err_all[inliers]) if inliers.any() else np.nan

    stats = {
        "num_pairs": int(N),
        "num_inliers": int(inliers.sum()),
        "rmse_inliers_m": float(rmse_inl),
        "median_inlier_error_m": float(med_inl),
    }
    return R_h, t_h, inliers, stats


def odil_compute_T_sourcecam2targetcam(
        path_folder,
        img_source, img_target, 
        mask_source, depth_source, depth_target, intrinsics_depth, 
        save_plots=False,
        ransac_thresh_m=0.01, ransac_iters=2000, ransac_min_inlier=6, ransac_sample=3
    ):
    
    extractor = SIFT(max_num_keypoints=2048).eval().cuda()  # load the extractor
    matcher = LightGlue(features='sift').eval().cuda()  # load the matcher

    img_source = torch.tensor(img_source.transpose((2, 0, 1)) / 255.0, dtype=torch.float).cuda()
    img_target = torch.tensor(img_target.transpose((2, 0, 1)) / 255.0, dtype=torch.float).cuda()

    # extract local features
    feats_source = extractor.extract(img_source)  # auto-resize the image, disable with resize=None
    feats_target = extractor.extract(img_target)

    # match the features
    matches01 = matcher({'image0': feats_source, 'image1': feats_target})
    feats_source, feats_target, matches01 = [rbd(x) for x in [feats_source, feats_target, matches01]]  # remove batch dimension
    matches = matches01['matches']   # indices with shape (K,2)
    scores = matches01['scores']     # shape (K)
    points_source = feats_source['keypoints'][matches[..., 0]]  # coordinates in image #0, shape (K,2)
    points_target = feats_target['keypoints'][matches[..., 1]]  # coordinates in image #1, shape (K,2)

    if save_plots:
        axes = viz2d.plot_images([img_source, img_target])
        viz2d.plot_matches(points_source, points_target, color="lime", lw=0.2)
        viz2d.add_text(0, f'Stop after {matches01["stop"]} layers', fs=20)
        fig = plt.gcf()
        fig.savefig(os.path.join(path_folder, 'sift_lg_match'), dpi=300, bbox_inches="tight")
        
    # unidirectional filtering
    # mask_source: numpy array of shape (H, W) with 0/1 (or False/True)
    H, W = mask_source.shape[:2]

    # Convert mask to torch (CPU), we'll sample by integer pixel indices
    mask_torch = torch.from_numpy((mask_source > 0).astype(np.uint8))  # (H, W), uint8/0-1
    K = points_source.shape[0]

    # Round (x,y) -> integer pixel indices
    # points_source is float32, shape (K,2) in (x, y) order
    xs = torch.round(points_source[:, 0]).long()
    ys = torch.round(points_source[:, 1]).long()

    # Keep only in-bounds points, then check mask
    in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    keep = torch.zeros(K, dtype=torch.bool, device=points_source.device)
    if in_bounds.any():
        # Gather mask values (CPU) for in-bounds indices, then move to same device as points_source
        mvals_cpu = mask_torch[ys[in_bounds].cpu(), xs[in_bounds].cpu()] > 0
        keep[in_bounds] = mvals_cpu.to(points_source.device)

    # Filter everything consistently
    points_source_filtered = points_source[keep]
    points_target_filtered = points_target[keep]
    scores_filtered = scores[keep]
    matches_filtered = matches[keep]

    print(f"Kept {keep.sum().item()} / {K} matches inside source mask.")

    # Visualize filtered matches (overlay the mask on the source image for reference)
    if save_plots:
        axes = viz2d.plot_images([img_source.detach().cpu(), img_target.detach().cpu()])
        viz2d.plot_matches(points_source_filtered, points_target_filtered, color="lime", lw=0.2)
        fig = plt.gcf()
        fig.savefig(os.path.join(path_folder, 'sift_lg_match_filtered'), dpi=300, bbox_inches="tight")

    # Convert filtered 2D (torch) to numpy
    pts2d_src_f = points_source_filtered.detach().cpu().numpy()
    pts2d_tgt_f = points_target_filtered.detach().cpu().numpy()

    # Lift to 3D
    src3d_full, valid_src = keypoints_to_3d(pts2d_src_f, depth_source, intrinsics_depth)
    tgt3d_full, valid_tgt = keypoints_to_3d(pts2d_tgt_f, depth_target, intrinsics_depth)

    # Keep only correspondences where BOTH sides have valid depth
    both_mask_np = valid_src & valid_tgt
    both_mask_t  = torch.from_numpy(both_mask_np).to(points_source_filtered.device)

    # Final aligned outputs
    points3d_source = src3d_full[both_mask_np]                        # (M,3) numpy
    points3d_target = tgt3d_full[both_mask_np]                        # (M,3) numpy
    points2d_source_final = points_source_filtered[both_mask_t]       # (M,2) torch
    points2d_target_final = points_target_filtered[both_mask_t]       # (M,2) torch
    scores_final = scores_filtered[both_mask_t]                       # (M,)   torch
    matches_final = matches_filtered[both_mask_t]                     # (M,2)  torch


    # use kabsch algo and ransac to get T_sourcecam2targetcam
    X = points3d_source.astype(np.float64)   # source camera coords
    Y = points3d_target.astype(np.float64)   # target camera coords
    w = scores_final.detach().cpu().numpy().astype(np.float64)  # LightGlue match scores (non-negative)

    R, t, inliers_mask, stats = ransac_rigid_transform(
        X, Y, w=w,
        thresh=ransac_thresh_m,
        max_iters=ransac_iters,
        min_inliers=ransac_min_inlier,
        sample_size=ransac_sample,
        rng_seed=42
    )

    T_sourcecam2targetcam = np.eye(4, dtype=np.float64)
    T_sourcecam2targetcam[:3, :3] = R
    T_sourcecam2targetcam[:3, 3]  = t
    return T_sourcecam2targetcam

def odil_compute_T_sourcecam2targetcam_new(
        path_folder,
        extractor, matcher,
        img_source, img_target, 
        mask_source, depth_source, depth_target, intrinsics_depth, 
        save_plots=False,
        ransac_thresh_m=0.01, ransac_iters=2000, ransac_min_inlier=6, ransac_sample=3
    ):

    img_source = torch.tensor(img_source.transpose((2, 0, 1)) / 255.0, dtype=torch.float).cuda()
    img_target = torch.tensor(img_target.transpose((2, 0, 1)) / 255.0, dtype=torch.float).cuda()

    # extract local features
    feats_source = extractor.extract(img_source)  # auto-resize the image, disable with resize=None
    feats_target = extractor.extract(img_target)

    # match the features
    matches01 = matcher({'image0': feats_source, 'image1': feats_target})
    feats_source, feats_target, matches01 = [rbd(x) for x in [feats_source, feats_target, matches01]]  # remove batch dimension
    matches = matches01['matches']   # indices with shape (K,2)
    scores = matches01['scores']     # shape (K)
    points_source = feats_source['keypoints'][matches[..., 0]]  # coordinates in image #0, shape (K,2)
    points_target = feats_target['keypoints'][matches[..., 1]]  # coordinates in image #1, shape (K,2)

    if save_plots:
        axes = viz2d.plot_images([img_source, img_target])
        viz2d.plot_matches(points_source, points_target, color="lime", lw=0.2)
        viz2d.add_text(0, f'Stop after {matches01["stop"]} layers', fs=20)
        fig = plt.gcf()
        fig.savefig(os.path.join(path_folder, 'sift_lg_match'), dpi=300, bbox_inches="tight")
        
    # unidirectional filtering
    # mask_source: numpy array of shape (H, W) with 0/1 (or False/True)
    H, W = mask_source.shape[:2]

    # Convert mask to torch (CPU), we'll sample by integer pixel indices
    mask_torch = torch.from_numpy((mask_source > 0).astype(np.uint8))  # (H, W), uint8/0-1
    K = points_source.shape[0]

    # Round (x,y) -> integer pixel indices
    # points_source is float32, shape (K,2) in (x, y) order
    xs = torch.round(points_source[:, 0]).long()
    ys = torch.round(points_source[:, 1]).long()

    # Keep only in-bounds points, then check mask
    in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    keep = torch.zeros(K, dtype=torch.bool, device=points_source.device)
    if in_bounds.any():
        # Gather mask values (CPU) for in-bounds indices, then move to same device as points_source
        mvals_cpu = mask_torch[ys[in_bounds].cpu(), xs[in_bounds].cpu()] > 0
        keep[in_bounds] = mvals_cpu.to(points_source.device)

    # Filter everything consistently
    points_source_filtered = points_source[keep]
    points_target_filtered = points_target[keep]
    scores_filtered = scores[keep]
    matches_filtered = matches[keep]

    print(f"Kept {keep.sum().item()} / {K} matches inside source mask.")

    # Visualize filtered matches (overlay the mask on the source image for reference)
    if save_plots:
        axes = viz2d.plot_images([img_source.detach().cpu(), img_target.detach().cpu()])
        viz2d.plot_matches(points_source_filtered, points_target_filtered, color="lime", lw=0.2)
        fig = plt.gcf()
        fig.savefig(os.path.join(path_folder, 'sift_lg_match_filtered'), dpi=300, bbox_inches="tight")

    # Convert filtered 2D (torch) to numpy
    pts2d_src_f = points_source_filtered.detach().cpu().numpy()
    pts2d_tgt_f = points_target_filtered.detach().cpu().numpy()

    # Lift to 3D
    src3d_full, valid_src = keypoints_to_3d(pts2d_src_f, depth_source, intrinsics_depth)
    tgt3d_full, valid_tgt = keypoints_to_3d(pts2d_tgt_f, depth_target, intrinsics_depth)

    # Keep only correspondences where BOTH sides have valid depth
    both_mask_np = valid_src & valid_tgt
    both_mask_t  = torch.from_numpy(both_mask_np).to(points_source_filtered.device)

    # Final aligned outputs
    points3d_source = src3d_full[both_mask_np]                        # (M,3) numpy
    points3d_target = tgt3d_full[both_mask_np]                        # (M,3) numpy
    points2d_source_final = points_source_filtered[both_mask_t]       # (M,2) torch
    points2d_target_final = points_target_filtered[both_mask_t]       # (M,2) torch
    scores_final = scores_filtered[both_mask_t]                       # (M,)   torch
    matches_final = matches_filtered[both_mask_t]                     # (M,2)  torch


    # use kabsch algo and ransac to get T_sourcecam2targetcam
    X = points3d_source.astype(np.float64)   # source camera coords
    Y = points3d_target.astype(np.float64)   # target camera coords
    w = scores_final.detach().cpu().numpy().astype(np.float64)  # LightGlue match scores (non-negative)

    R, t, inliers_mask, stats = ransac_rigid_transform(
        X, Y, w=w,
        thresh=ransac_thresh_m,
        max_iters=ransac_iters,
        min_inliers=ransac_min_inlier,
        sample_size=ransac_sample,
        rng_seed=42
    )

    T_sourcecam2targetcam = np.eye(4, dtype=np.float64)
    T_sourcecam2targetcam[:3, :3] = R
    T_sourcecam2targetcam[:3, 3]  = t
    return T_sourcecam2targetcam


def odil_servo(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,        
        delta_T_norm_threshold=0.02, move_to_tolerance=0.01,
        ransac_thresh_m=0.01, ransac_iters=2000, ransac_min_inlier=6, ransac_sample=3,
          save_plots=True, verbose=True,
        save_servo=False,
    ):
    
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_mask_source = os.path.join(path_subtask, 'mask_source.npy')
    path_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')
    path_figures = os.path.join(path_folder, 'figures')

    # path for servo iterations
    i = 0
    while True:
        path_servo = os.path.join(path_folder, f'servo_{i}.pkl')
        if not os.path.exists(path_servo):
            break
        i += 1
    servo_list = []

    # load source image and depth
    img_source, img_source_pil, _, _ = load_rgb(os.path.join(path_subtask, 'source.jpg'))
    depth_source = load_depth(os.path.join(path_subtask, 'source_depth.npy'))

    # load source mask
    mask_source = np.load(path_mask_source)

    # load source keypoint grid
    with open(path_keypoints_source_grid, "r") as f:
        keypoints_source = np.array(json.load(f)['keypoints'])

    # capture target
    img_target, depth_target = realsense_capture_rgbd(pipeline, align)
    img_target_pil = Image.fromarray(img_target)

    # save initial servo image
    if save_servo:
        cv2.imwrite(os.path.join(path_folder, f'servo_{i}_target.jpg'), cv2.cvtColor(img_target, cv2.COLOR_RGB2BGR))        
        np.save(os.path.join(path_folder, f'servo_{i}_target_depth.npy'), depth_target)
        with open(os.path.join(path_folder, 'intrinsics.json'), "w") as f:
            json.dump(intrinsics_to_dict(intrinsics_depth), f, indent=2)

    print('captured target image, beginning servoing...')
    # go to pose loop
    converged=False
    max_failures = 5
    failure_count = 0

    while not converged:        
        if verbose:
            t_start = time.time()
            print('servo loop started------------------------------------------------------------------------')
  
        try:
            delta_T_cam = odil_compute_T_sourcecam2targetcam(
            path_folder, 
            img_source, img_target,
            mask_source, depth_source, depth_target, intrinsics_depth, 
            save_plots,
            ransac_thresh_m, ransac_iters, ransac_min_inlier, ransac_sample
        )
            # If the above was successful, reset the failure counter
            failure_count = 0

        except RuntimeError as e:
            failure_count += 1
            print(f"WARNING: Could not compute pose. Likely cause: empty point cloud. Failure {failure_count}/{max_failures}.")
            print(f"Error: {e}")

            if failure_count >= max_failures:
                print("ERROR: Maximum number of servo failures reached. Aborting.")
                break # Exit the while loop

            # Recapture the image and try again in the next loop iteration
            img_target, depth_target = realsense_capture_rgbd(pipeline, align)
            img_target_pil = Image.fromarray(img_target)
            print("   Recaptured image, retrying on next loop.")
            continue # Skip the rest of this loop and try again
        servo_list.append(delta_T_cam)

        # get new pose
        T_gripper2base_new = robot.get_new_T_gripper2base(delta_T_cam)
        if verbose:
            print(f'Computed T_gripper2base_new in {time.time() - t_start}. --------------------------------\n')    

        # move
        robot.move_to(T_gripper2base_new)
        wait_until_reach_pose(robot, T_gripper2base_new, move_to_tolerance, verbose)

        # sleep a little to prevent potential smudge on image
        time.sleep(0.1)
        
        # capture resulting image
        img_target_new, depth_target = realsense_capture_rgbd(pipeline, align)

        # Compute metric(delta_T)
        delta_T_norm = frobenius_norm_delta_T(delta_T_cam)

        # plot
        if save_plots:
            img_comparison = plot_side_by_side([img_target, img_source, img_target_new], ['Target', 'Source', f'Result: fNorm(dT)={delta_T_norm}'])

            # increment and save delta pose for correspondence method
            i = 0
            while os.path.exists(os.path.join(path_figures, f'result_{i}.jpg')):
                i += 1
            cv2.imwrite(os.path.join(path_figures, f'result_{i}.jpg'), cv2.cvtColor(img_comparison, cv2.COLOR_RGB2BGR))

        # convergence check
        print(f"\ndelta T norm: {delta_T_norm}, threshold: {delta_T_norm_threshold}")
        if delta_T_norm < delta_T_norm_threshold:
            converged = True
        else:
            img_target = img_target_new
            img_target_pil = Image.fromarray(img_target)
    
    # save servo iterations
    if save_servo:
        with open(path_servo, "wb") as f:
            pickle.dump(servo_list, f)
import numpy as np

from utils.robots import *
from kat.utils import extract_desc_maps, extract_descriptor_nn, keypoints_to_3d, extract_desc_maps_new
import matplotlib.pyplot as plt


def kabsch_rigid(X, Y):
    """
    Solve Y ≈ R X + t (no scale).
    X, Y: (N,3), N>=3
    Returns R (3x3), t (3,), rmse
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    assert X.shape == Y.shape and X.shape[1] == 3, "X and Y must be (N,3)"
    N = X.shape[0]
    if N < 3:
        raise ValueError(f"Kabsch needs at least 3 pairs, got {N}")

    muX = X.mean(axis=0)
    muY = Y.mean(axis=0)
    Xc = X - muX
    Yc = Y - muY

    H = Xc.T @ Yc
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:  # enforce proper rotation
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = muY - R @ muX

    err = np.linalg.norm((R @ X.T).T + t - Y, axis=1)
    rmse = float(np.sqrt(np.mean(err**2)))
    return R, t, rmse


def dinobot_compute_T_sourcecam2targetcam(
        path_folder,
        pts2d_src, valid_src, src3d_full, num_patches,
        descriptor_vectors, intrinsics_depth, 
        save_plots=False,
    ):

    # get keypoints from target:
    depth_tgt = load_depth(os.path.join(path_folder, 'subtask_0/target_depth.npy'))
    map3 = extract_desc_maps(os.path.join(path_folder, 'subtask_0/target.jpg'))

    cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

    # 2D pixel coords (x, y)
    pts2d_tgt = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                        np.asarray(cs_ys_list, dtype=np.float64)], axis=1)

    # Deproject to 3D (meters), with validity mask
    tgt3d_full, valid_tgt = keypoints_to_3d(pts2d_tgt, depth_tgt, intrinsics_depth)

    # Keep only correspondences where BOTH sides have valid depth
    both_mask_np = valid_src & valid_tgt

    # Final aligned outputs
    points3d_source = src3d_full[both_mask_np]                        # (M,3) numpy
    points3d_target = tgt3d_full[both_mask_np]                        # (M,3) numpy

    # Compute transform
    R, t, rmse = kabsch_rigid(points3d_source, points3d_target)

    T_sourcecam2targetcam = np.eye(4, dtype=np.float64)
    T_sourcecam2targetcam[:3, :3] = R
    T_sourcecam2targetcam[:3, 3] = t

    if save_plots:

        # Load RGBs for plotting
        img_src_vis, _, _, _ = load_rgb(os.path.join(path_folder, 'subtask_0/source.jpg'))
        img_tgt_vis, _, _, _ = load_rgb(os.path.join(path_folder, 'subtask_0/target.jpg'))

        # Ensure same height for a clean side-by-side; if different, pad the shorter
        hL, wL = img_src_vis.shape[:2]
        hR, wR = img_tgt_vis.shape[:2]
        H = max(hL, hR)
        W = wL + wR
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:hL, :wL] = img_src_vis
        canvas[:hR, wL:wL + wR] = img_tgt_vis

        # 2D points for *kept* correspondences (those that had valid depth on both sides)
        pts2d_src_kept = pts2d_src[both_mask_np]  # (M,2) [x, y]
        pts2d_tgt_kept = pts2d_tgt[both_mask_np]  # (M,2) [x, y]

        # Plot
        fig = plt.figure(figsize=(12, 6))
        ax = plt.gca()
        ax.imshow(canvas)
        ax.axis('off')

        # Style
        kp_size = 18
        lw = 0.8
        line_color = 'lime'
        src_color = 'cyan'
        tgt_color = 'magenta'

        # Draw keypoints and match lines
        x_offset = wL  # shift target x by width of left image
        for (xs, ys), (xt, yt) in zip(pts2d_src_kept, pts2d_tgt_kept):
            # Match line
            ax.plot([xs, xt + x_offset], [ys, yt], color=line_color, linewidth=lw, alpha=0.9)
            # Source keypoint
            ax.scatter([xs], [ys], s=kp_size, edgecolors='k', linewidths=0.5, c=src_color)
            # Target keypoint
            ax.scatter([xt + x_offset], [yt], s=kp_size, edgecolors='k', linewidths=0.5, c=tgt_color)

        # Title with stats
        ax.set_title(f'Matches used in Kabsch: {pts2d_src_kept.shape[0]}  |  RMSE = {rmse:.4f} m', fontsize=12)

        # Save
        out_match_fig = os.path.join(path_folder, 'kabsch_matches_2d.png')
        plt.tight_layout()
        plt.savefig(out_match_fig, dpi=300, bbox_inches='tight')
        plt.close(fig)

    return T_sourcecam2targetcam

def dinobot_compute_T_sourcecam2targetcam_new(
        path_folder, path_source, path_target, path_target_depth,
        extractor,
        pts2d_src, valid_src, src3d_full, num_patches,
        descriptor_vectors, intrinsics_depth, 
        save_plots=False,
    ):

    # get keypoints from target:
    depth_tgt = load_depth(path_target_depth)
    map3 = extract_desc_maps_new(extractor, path_target)
    
    cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

    # 2D pixel coords (x, y)
    pts2d_tgt = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                        np.asarray(cs_ys_list, dtype=np.float64)], axis=1)

    # Deproject to 3D (meters), with validity mask
    tgt3d_full, valid_tgt = keypoints_to_3d(pts2d_tgt, depth_tgt, intrinsics_depth)

    # Keep only correspondences where BOTH sides have valid depth
    both_mask_np = valid_src & valid_tgt

    # Final aligned outputs
    points3d_source = src3d_full[both_mask_np]                        # (M,3) numpy
    points3d_target = tgt3d_full[both_mask_np]                        # (M,3) numpy

    # Compute transform
    R, t, rmse = kabsch_rigid(points3d_source, points3d_target)

    T_sourcecam2targetcam = np.eye(4, dtype=np.float64)
    T_sourcecam2targetcam[:3, :3] = R
    T_sourcecam2targetcam[:3, 3] = t

    if save_plots:

        # Load RGBs for plotting
        img_src_vis, _, _, _ = load_rgb(path_source)
        img_tgt_vis, _, _, _ = load_rgb(path_target)

        # Ensure same height for a clean side-by-side; if different, pad the shorter
        hL, wL = img_src_vis.shape[:2]
        hR, wR = img_tgt_vis.shape[:2]
        H = max(hL, hR)
        W = wL + wR
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:hL, :wL] = img_src_vis
        canvas[:hR, wL:wL + wR] = img_tgt_vis

        # 2D points for *kept* correspondences (those that had valid depth on both sides)
        pts2d_src_kept = pts2d_src[both_mask_np]  # (M,2) [x, y]
        pts2d_tgt_kept = pts2d_tgt[both_mask_np]  # (M,2) [x, y]

        # Plot
        fig = plt.figure(figsize=(12, 6))
        ax = plt.gca()
        ax.imshow(canvas)
        ax.axis('off')

        # Style
        kp_size = 18
        lw = 0.8
        line_color = 'lime'
        src_color = 'cyan'
        tgt_color = 'magenta'

        # Draw keypoints and match lines
        x_offset = wL  # shift target x by width of left image
        for (xs, ys), (xt, yt) in zip(pts2d_src_kept, pts2d_tgt_kept):
            # Match line
            ax.plot([xs, xt + x_offset], [ys, yt], color=line_color, linewidth=lw, alpha=0.9)
            # Source keypoint
            ax.scatter([xs], [ys], s=kp_size, edgecolors='k', linewidths=0.5, c=src_color)
            # Target keypoint
            ax.scatter([xt + x_offset], [yt], s=kp_size, edgecolors='k', linewidths=0.5, c=tgt_color)

        # Title with stats
        ax.set_title(f'Matches used in Kabsch: {pts2d_src_kept.shape[0]}  |  RMSE = {rmse:.4f} m', fontsize=12)

        # Save
        out_match_fig = os.path.join(path_folder, 'kabsch_matches_2d.png')
        plt.tight_layout()
        plt.savefig(out_match_fig, dpi=300, bbox_inches='tight')
        plt.close(fig)

    return T_sourcecam2targetcam


def dinobot_servo(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,
        pts2d_src, valid_src, src3d_full, num_patches, descriptor_vectors, 
        delta_T_norm_threshold=0.02, move_to_tolerance=0.01,        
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

    # capture target
    img_target, depth_target = realsense_capture_rgbd(pipeline, align)
    cv2.imwrite(os.path.join(path_folder, f'subtask_0/target.jpg'), cv2.cvtColor(img_target, cv2.COLOR_RGB2BGR))        
    np.save(os.path.join(path_folder, 'subtask_0/target_depth.npy'), depth_target)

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
            delta_T_cam = dinobot_compute_T_sourcecam2targetcam(
                path_folder,
                pts2d_src, valid_src, src3d_full, num_patches, descriptor_vectors, 
                intrinsics_depth, 
                save_plots=False,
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
            cv2.imwrite(os.path.join(path_folder, f'subtask_0/target.jpg'), cv2.cvtColor(img_target, cv2.COLOR_RGB2BGR))        
            np.save(os.path.join(path_folder, 'subtask_0/target_depth.npy'), depth_target)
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
        cv2.imwrite(os.path.join(path_folder, f'subtask_0/target.jpg'), cv2.cvtColor(img_target_new, cv2.COLOR_RGB2BGR))        
        np.save(os.path.join(path_folder, 'subtask_0/target_depth.npy'), depth_target)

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
    
    # save servo iterations
    if save_servo:
        with open(path_servo, "wb") as f:
            pickle.dump(servo_list, f)
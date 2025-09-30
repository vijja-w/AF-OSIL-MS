import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from io import BytesIO
import supervision as sv
import matplotlib.cm as cm
import matplotlib.pyplot as plt



def plot_rgbd(rgb, depth):
    # Convert depth to a colormap image
    depth_colored = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.5), cv2.COLORMAP_JET)

    # Resize depth to match RGB size (if needed)
    depth_colored = cv2.resize(depth_colored, (rgb.shape[1], rgb.shape[0]))
    depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)

    # Concatenate images side by side (axis=1)
    combined = np.hstack((rgb, depth_colored))
    return combined


def get_annotated_img(img, keypoints=None, mask=None, bbox=None):
    # bbox is (x_min, y_min, x_max, y_max)
    # keypoints is numpy array of shape (n, 2)
    # mask is shape (h, w) and is in {0.0, 1.0}

    # Create canvas, annotations are in bgr
    annotated_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Annotate mask
    if mask is not None:
        mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks=mask[None, :]),
            mask=mask[None, :].astype(bool)
        )
        annotated_img = mask_annotator.annotate(
            scene=annotated_img,
            detections=detections
        )

    # Annotate bbox
    if bbox is not None:
        box_annotator = sv.BoundingBoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
        detections = sv.Detections(
            xyxy=np.array(bbox)[None, :]
        )
        annotated_img = box_annotator.annotate(
            scene=annotated_img,
            detections=detections
        )

        # Annotate keypoints
    if keypoints is not None:

        # for manually dealing with opacity
        alpha = 0.5  
        original_img = annotated_img.copy()

        # compute marker size
        h, w, _ = img.shape
        marker_size = max(int(min(h, w)/100), 2)

        # custom colour
        red_only = sv.ColorPalette([sv.Color(255, 0, 0)])

        # annotate
        dot_annotator = sv.DotAnnotator(color_lookup=sv.ColorLookup.INDEX, radius=marker_size, color=red_only)
        detections = sv.Detections(
            xyxy=np.concatenate([keypoints, keypoints], axis=-1),
        )
        dot_img = dot_annotator.annotate(
            scene=annotated_img,
            detections=detections
        )
        
        # Manually deal with opacity        
        annotated_img = (alpha * dot_img + (1 - alpha) * original_img).astype(np.uint8)
    
    # convert back to rgb    
    return cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)


def get_correspondence_img(img_source, img_target, keypoints_source, keypoints_target, title=None, visualise_alpha=0.7, visualise_line=False):

    # Convert to cv2.KeyPoint format
    kp_source = [cv2.KeyPoint(x=float(pt[0]), y=float(pt[1]), size=1) for pt in keypoints_source]

    # Create DMatch objects for correspondences
    dmatch = [cv2.DMatch(idx, idx, 0) for idx in range(len(kp_source))]

    # For colour plot instead of lines
    # Normalize x, y coordinates to the range [0,1] for coloring
    x_norm = (keypoints_source[:, 0] - keypoints_source[:, 0].min()) / (keypoints_source[:, 0].max() - keypoints_source[:, 0].min())
    y_norm = (keypoints_source[:, 1] - keypoints_source[:, 1].min()) / (keypoints_source[:, 1].max() - keypoints_source[:, 1].min())
    colors = cm.plasma(0.5*(x_norm+y_norm))

    # Convert colors to OpenCV BGR format
    colors_bgr = [(int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)) for c in colors]

    # Convert keypoints to cv2.KeyPoint objects and generate matches for drawing 
    kp1_cv2 = [cv2.KeyPoint(x=int(k[0]), y=int(k[1]), size=1) for k in keypoints_source]
    kp2_cv2 = [cv2.KeyPoint(x=int(k[0]), y=int(k[1]), size=1) for k in keypoints_target]
    dmatch = [cv2.DMatch(idx, idx, 0) for idx in range(len(kp1_cv2))]

    # Draw initial image without any matches
    img_matches = cv2.drawMatches(
        img_source, [], img_target, [], [], None
    )

    # Create an overlay for transparency
    overlay = img_matches.copy()

    # Size of marker
    h, w, _ = img_source.shape
    marker_size = max(int(min(h, w)/100), 2)

    # Draw colored matches on overlay
    for i, match in enumerate(dmatch):
        pt1 = tuple(map(int, kp1_cv2[match.queryIdx].pt))  # Source keypoint
        pt2 = tuple(map(int, kp2_cv2[match.trainIdx].pt))  # Target keypoint
        pt2 = (pt2[0] + img_source.shape[1], pt2[1])  # Shift target x-coord for visualization

        color = colors_bgr[i]  # Get color for this match

        # Draw transparent lines and circles on the overlay    
        cv2.circle(overlay, pt1, marker_size, color, -1, cv2.LINE_AA)
        cv2.circle(overlay, pt2, marker_size, color, -1, cv2.LINE_AA)
        if visualise_line:
            cv2.line(overlay, pt1, pt2, color, 1, cv2.LINE_AA)

    # Blend overlay with the original image
    img_matches = cv2.addWeighted(overlay, visualise_alpha, img_matches, 1 - visualise_alpha, 0)
    return img_matches


def plot_pointcloud(points, colours, interactive=True, camera_zoom=0.7, axis_size=50):
    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colours)
    
    # Create coordinate frame (R,G,B = x,y,z respectively)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size, origin=[0, 0, 0])
    
    # Create visualization window with custom viewpoint
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=interactive)  # Set window visibility based on interactive flag
    
    # Add the point cloud and coordinate axes
    vis.add_geometry(pcd)
    vis.add_geometry(axes)
    
    # Get the view control object
    view_control = vis.get_view_control()
    
    # Set the camera parameters to focus on the origin
    view_control.set_front([0, 0, -1])  # Camera looking along negative z-axis
    view_control.set_lookat([0, 0, 0])  # Looking at origin
    view_control.set_up([0, -1, 0])     # Up direction (negative y is up in Open3D)
    view_control.set_zoom(camera_zoom)
    
    # Update the renderer once to ensure the view is set
    vis.poll_events()
    vis.update_renderer()
    
    # Capture and save the screenshot
    img = vis.capture_screen_float_buffer(do_render=True)
    img = (np.asarray(img) * 255).astype(np.uint8)
        
    # Show interactive visualization only if flag is set
    if interactive:
        print('press Esc to exit visualisation')
        vis.run()
    
    # Clean up
    vis.destroy_window()
    return img


def plot_pointcloud_delta_pose(points_source, colours_source, points_target, colours_target, rotation, translation, interactive=True, camera_zoom=0.7, axis_size=50):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=interactive)  # Set window visibility based on interactive flag

    # Create coordinate frame for visualization
    target_origin = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)  # Target origin coordinate frame
    target_origin.vertex_colors = o3d.utility.Vector3dVector([[0.0, 0.0, 0.0]] * len(target_origin.vertices))

    # construct transformation matrix
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation  # Set rotation
    transformation_matrix[:3, 3] = translation.reshape(-1)  # Set translation

    # Apply the transformation to the source origin
    source_origin_in_target_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_size)  # Source origin in target frame
    source_origin_in_target_frame.transform(transformation_matrix)

    # source point cloud
    pc_source = o3d.geometry.PointCloud()
    pc_source.points = o3d.utility.Vector3dVector(points_source)
    pc_source.colors = o3d.utility.Vector3dVector(colours_source)

    # target point cloud
    pc_target = o3d.geometry.PointCloud()
    pc_target.points = o3d.utility.Vector3dVector(points_target)
    pc_target.colors = o3d.utility.Vector3dVector(colours_target)

    # visualise
    # o3d.visualization.draw_geometries([pc_target, target_origin, source_origin_in_target_frame])
    # Add the point cloud and coordinate axes
    vis.add_geometry(pc_target)
    vis.add_geometry(target_origin)
    vis.add_geometry(source_origin_in_target_frame)

    # Get the view control object
    view_control = vis.get_view_control()
    
    # Set the camera parameters to focus on the origin
    view_control.set_front([0, 0, -1])  # Camera looking along negative z-axis
    view_control.set_lookat([0, 0, 0])  # Looking at origin
    view_control.set_up([0, -1, 0])     # Up direction (negative y is up in Open3D)
    view_control.set_zoom(camera_zoom)
    
    # Update the renderer once to ensure the view is set
    vis.poll_events()
    vis.update_renderer()

    # Capture and save the screenshot
    img = vis.capture_screen_float_buffer(do_render=True)
    img = (np.asarray(img) * 255).astype(np.uint8)
        
    # Show interactive visualization only if flag is set
    if interactive:
        print('press Esc to exit visualisation')
        vis.run()
    
    # Clean up
    vis.destroy_window()
    return img


# Create subplot
def plot_side_by_side(img_list, title_list=[], horizontal=True):
    
    # convenient variable
    n_plots = len(img_list)

    # checks
    assert len(title_list) == n_plots or not title_list, 'title_list has to be an empty list or the same length as the img_list.'
    
    # if title_list is empty fill it with None so looping through using zip later works.
    if not title_list:
        title_list = [None for _ in range(n_plots)]
    
    if horizontal:
        fig, axes = plt.subplots(1, n_plots, figsize=(10, 5))
    else:
        fig, axes = plt.subplots(n_plots, 1, figsize=(10, 5))

    # Show images
    for i, (img, title) in enumerate(zip(img_list, title_list)):
        axes[i].imshow(img)
        axes[i].set_title(title)  # Title for the left image
        axes[i].axis('off')  # Hide axes

    # Show plot
    plt.tight_layout()

    # convert to opencv img for consistency
    # save figure to a buffer instead of a file
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=300)
    plt.close(fig)  # Close the figure to free memory

    # convert buffer to numpy array
    buf.seek(0)
    img_pil = Image.open(buf)
    img_np = np.array(img_pil)
    return img_np

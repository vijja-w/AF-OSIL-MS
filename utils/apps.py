import os
import cv2
import json
import time
import pickle
import numpy as np
from tqdm import tqdm
import pyrealsense2 as rs

from utils.pose import interpolate_6d_poses, T_to_Tvec, T_to_R_t, get_homogeneous_transformation, inverse_T
from utils.plotting import get_annotated_img, plot_rgbd
from utils.easy_models import EasySAM2


def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipeline_profile = pipeline.start(config)
 
    # Align depth to color
    align_to = rs.stream.color
    align = rs.align(align_to)
 
    # get stream object
    rgb_stream = pipeline_profile.get_stream(rs.stream.color)  # Get depth stream profile
    depth_stream = pipeline_profile.get_stream(rs.stream.depth)  # Get depth stream profile

    # get intrinsics
    intrinsics_rgb = rgb_stream.as_video_stream_profile().get_intrinsics()
    intrinsics_depth = depth_stream.as_video_stream_profile().get_intrinsics()
 
    return pipeline, align, intrinsics_rgb, intrinsics_depth

def realsense_capture_rgbd(pipeline, align):
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    bgr = np.asanyarray(color_frame.get_data())
    depth = np.asanyarray(depth_frame.get_data())
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, depth

def capture_rgbd_app(folder_path, name='source'):
    instructions = 'Press Enter to save, Esc to exit.'
 
    # Initialise RealSense
    pipeline, align, _, _ = init_realsense()
 
    # Create a named window
    cv2.namedWindow(instructions, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(instructions, 1280, 480)  # Set window size
 
    while True:
        # Continuously capture frames
        rgb, depth = realsense_capture_rgbd(pipeline, align)
        if rgb is None or depth is None:
            continue
        
        # Show the updated frame
        cv2.imshow(instructions, cv2.cvtColor(plot_rgbd(rgb, depth), cv2.COLOR_RGB2BGR))
 
        # Check for key presses
        key = cv2.waitKey(1)  # 1ms delay, allowing continuous live feed
 
        # Enter key (13) - Save image
        if key == 13:
            saved = cv2.imwrite(os.path.join(folder_path, f'{name}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(os.path.join(folder_path, f'{name}_depth.npy'), depth)
            print(f'RGBD image saved = {saved}')
        
        # Escape key (27) - Exit loop
        elif key == 27:
            break
 
    # Cleanup
    cv2.destroyAllWindows()
    pipeline.stop()

def select_keypoint_app(img, keypoints):

    # instructions
    instructions = 'press r to reset, press Esc to save and exit'

    # initial and reseted plots use bgr
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # initialise sam and list of keypoints    
    sam2 = EasySAM2()    
    
    # on click add keypoint to list
    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            keypoints.append((x, y))
            print(keypoints)
            redraw()
    
    # draw mask and keypoint
    def redraw():
        annotated_img = img.copy()
        mask = sam2.mask(annotated_img, keypoints)
        annotated_img = get_annotated_img(annotated_img, keypoints, mask, None)        
        cv2.imshow(instructions, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
    
    # Create plot window and plot initial image
    cv2.namedWindow(instructions)
    cv2.setMouseCallback(instructions, on_mouse_click)
    if len(keypoints) == 0:
        cv2.imshow(instructions, img_bgr)   # opencv uses bgr
    else:
        redraw()
    
    while True:
        key = cv2.waitKey(1) & 0xFF        
        if key == 27:  # Esc to exit
            break
        elif key == ord('r'):  # 'r' to reset keypoints
            keypoints.clear()
            cv2.imshow(instructions, img_bgr)
    
    # cleanup and return
    cv2.destroyAllWindows()
    return keypoints


def create_aruco_board(
        marker_length=0.04,             # marker_length (in meters)
        grid_shape=(5, 7),              # grid_shape = (n_x, n_y)
        board_image_size=(800, 1100),   # board_image_size = (w, h) in pixels
        save_folder='calibration'):
    """Create the ArUco board configuration."""

    # Create the grid board
    marker_separation = marker_length / 4
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    board = cv2.aruco.GridBoard(grid_shape,
                                marker_length,
                                marker_separation,
                                aruco_dict)

    board_image = board.generateImage(board_image_size, marginSize=20, borderBits=1)
    cv2.imwrite(os.path.join(save_folder, 'aruco_board.jpg'), board_image)
    return board, aruco_dict


def detect_aruco_board(color_image, board, aruco_dict):
    """Detect ArUco markers in the image and estimate board pose."""
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

    # Detect markers
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is not None and len(ids) > 0:
        # Draw detected markers
        drawn_img = cv2.aruco.drawDetectedMarkers(color_image.copy(), corners, ids)

        # Get object points and image points for calibration
        obj_points = []
        img_points = []

        # Get object points from the board
        board_obj_points = board.getObjPoints()

        # For each detected marker
        for i, marker_id in enumerate(ids):
            marker_id_int = marker_id[0]
            marker_corners = corners[i][0]

            if 0 <= marker_id_int < len(board_obj_points):
                marker_obj_points = board_obj_points[marker_id_int]
                for j in range(4):  # 4 corners per marker
                    obj_points.append(marker_obj_points[j])
                    img_points.append(marker_corners[j])

        # Convert to numpy arrays
        if len(obj_points) > 0:
            obj_points = np.array(obj_points, dtype=np.float32)
            img_points = np.array(img_points, dtype=np.float32)
            return drawn_img, obj_points, img_points, corners, ids
    return color_image, None, None, None, None


def collect_calibration_data(
        robot,
        corner_poses,
        interp_grid=(5, 5),                   
        marker_length=0.04,             # marker_length (in meters)
        grid_shape=(5, 7),              # grid_shape = (n_x, n_y)
        board_image_size=(800, 1100),   # board_image_size = (w, h) in pixels
        save_folder='calibration'):
    """Collect calibration data from multiple robot poses."""

    # init
    pipeline, align, _, _ = init_realsense()
    board, aruco_dict = create_aruco_board(
        marker_length, grid_shape, board_image_size, save_folder
    )
    
    # Get interpolated pose grid
    pose_grid = interpolate_6d_poses(corner_poses, interp_grid)

    # data store
    obj_points_list = []            # 3D points in board coordinate system
    img_points_list = []            # 2D points in image plane
    T_gripper2base_list = []        # list of gripper poses in base frame
    calibration_data = {"poses": []}
    
    # loop
    pbar = tqdm(total=interp_grid[0]*interp_grid[1])
    capture_count = 0
    for i in range(interp_grid[0]):
        for j in range(interp_grid[1]):

            # move robot to pose
            T_gripper2base = pose_grid[i][j]            
            robot.move_to(T_gripper2base)
            time.sleep(7)

            # Get frames from realsense
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            color_image = np.asanyarray(color_frame.get_data())

            # Process frame with ArUco detection
            display_img, obj_points, img_points, corners, ids = detect_aruco_board(color_image, board, aruco_dict)

            if obj_points is not None and img_points is not None and len(obj_points) >= 12:
                # Save image points and object points
                obj_points_list.append(obj_points)
                img_points_list.append(img_points)

                # Get robot pose
                T_gripper2base = robot.get_T_gripper2base()         # gripper pose in base frame
                T_gripper2base_list.append(T_gripper2base)

                # Save detections image
                cv2.imwrite(os.path.join(save_folder, f"detection_img_{capture_count}.png"), display_img)

                # Save the calibration image
                cv2.imwrite(os.path.join(save_folder, f"calib_img_{capture_count}.png"), color_image)

                # Add to our data collection
                calibration_data["poses"].append({
                    "id": capture_count,
                    "T_gripper2base": T_gripper2base.tolist() if isinstance(T_gripper2base, np.ndarray) else T_gripper2base,
                    "num_markers_detected": len(ids) if ids is not None else 0
                })
                capture_count += 1
                pbar.update(1)                                
            else:
                print(f"Not enough ArUco markers detected at position ({i}, {j})")
    # Clean up
    pbar.close()
    pipeline.stop()

    # Save all data points
    with open(os.path.join(save_folder, "calibration_data.json"), "w") as f:
        json.dump(calibration_data, f, indent=4)

    return obj_points_list, img_points_list, T_gripper2base_list


def calibrate_camera_and_get_poses(obj_points_list, img_points_list):
    """Calibrate camera and get extrinsic poses."""
    if len(obj_points_list) < 3:
        print("Not enough calibration data. Need at least 3 different poses.")
        return None, None, None, None

    # Calibrate camera to get intrinsics and extrinsics
    img_size = (640, 480)
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points_list, img_points_list, img_size, None, None)

    # Create list of T_board2cam ie. pose of board in camera frame
    T_board2cam_list = []
    for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
        # Convert rotation vector to rotation matrix
        rot_mat, _ = cv2.Rodrigues(rvec)

        # Create transformation matrix
        transform = np.eye(4)
        transform[:3, :3] = rot_mat
        transform[:3, 3] = tvec.reshape(3)
        T_board2cam_list.append(transform)
    return camera_matrix, dist_coeffs, rvecs, tvecs, T_board2cam_list


def perform_hand_eye_calibration(T_gripper2base_list, T_target2cam_list):
    """
    Perform hand-eye calibration to find the transformation from camera to robot gripper.
    Uses the cv2.calibrateHandEye function for computation.

    Args:
        T_gripper2base_list: List of 4x4 homogeneous transformation matrices representing gripper pose in base frame
        camera_poses: List of 4x4 homogeneous transformation matrices representing camera poses

    Returns:
        cam2gripper: 4x4 homogeneous transformation matrix from camera to gripper
    """

    # Extract rotation and translation from homogeneous matrices
    robot_rvecs = []
    robot_tvecs = []
    camera_rvecs = []
    camera_tvecs = []

    # robot rvecs and tvecs
    for T_gripper2base in T_gripper2base_list:

        # convert to tvec and rvec
        Tvec = T_to_Tvec(T_gripper2base)
        tvec, rvec = Tvec[:3], Tvec[3:]                
        
        # append
        robot_rvecs.append(rvec)
        robot_tvecs.append(tvec)

    # camera rvecs and tvecs
    for T_target2cam in T_target2cam_list:

        # convert to tvec and rvec
        Tvec = T_to_Tvec(T_target2cam)
        tvec, rvec = Tvec[:3], Tvec[3:]    

        # append
        camera_rvecs.append(rvec)
        camera_tvecs.append(tvec)

    # Convert to the format expected by OpenCV
    robot_rvecs = np.array(robot_rvecs, dtype=np.float32)
    robot_tvecs = np.array(robot_tvecs, dtype=np.float32)
    camera_rvecs = np.array(camera_rvecs, dtype=np.float32)
    camera_tvecs = np.array(camera_tvecs, dtype=np.float32)

    # Perform hand-eye calibration
    # cv::calibrateHandEye(InputArrayOfArrays
    # R_gripper2base,       gripper pose in base frame
    # t_gripper2base,       gripper pose in base frame
    # R_target2cam,         target pose in camera frame
    # t_target2cam          target pose in camera frame
    # ) ->
    # R_cam2gripper,        camera pose in gripper frame
    # t_cam2gripper         camera pose in gripper frame

    # Method options: CALIB_HAND_EYE_TSAI, CALIB_HAND_EYE_PARK, CALIB_HAND_EYE_HORAUD, CALIB_HAND_EYE_ANDREFF, CALIB_HAND_EYE_DANIILIDIS
    rotation_cam2gripper, translation_cam2gripper = cv2.calibrateHandEye(
        robot_rvecs, robot_tvecs,
        camera_rvecs, camera_tvecs,
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    # Create homogeneous transformation matrix
    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = rotation_cam2gripper
    T_cam2gripper[:3, 3] = translation_cam2gripper.flatten()
    return T_cam2gripper


def process_raw_demo(path_demo):
    # load raw.pkl demo file
    with open(path_demo, "rb") as f:
        transitions = pickle.load(f)

    # begin interactive
    frame_index = 0
    n_transitions = len(transitions)
    labels = {}
    current_label = 0
    while True:
        transition = transitions[frame_index]
        
        # images frame
        frame = transition['observations']['images']
        
        # rgb and bgr
        img_rgb = frame['wrist2']
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # depth
        img_depth = cv2.normalize(frame['wrist2_depth'], None, 0, 255, cv2.NORM_MINMAX)
        img_depth = cv2.cvtColor(img_depth, cv2.COLOR_GRAY2BGR).astype(np.uint8)    
        
        # combine rgb and depth
        img = cv2.hconcat([img_bgr, img_depth])
        
        # frame index annotation
        cv2.putText(
            img,
            f"Index: {frame_index}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA
        )

        cv2.putText(
            img,
            f"depth stats: {np.median(frame['wrist2_depth']):.4f}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA
        )
        
        
        # Show labels if they exist
        if frame_index in labels:
            label_text = f"Label: {labels[frame_index]}"
            cv2.putText(img, label_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 2, cv2.LINE_AA)
        
        # show img
        cv2.imshow("Press Esc to exit, use arrows to navigate, space to label.", img)

        # Wait for key input
        key = cv2.waitKey(0)
        if key == 27:  # ESC key to exit
            print("User hit ESC. Exiting.")
            break
        elif key in [ord('d'), 39, 83]:  # Right Arrow or 'D' to go forward
            frame_index += 1
        elif key in [ord('a'), 37, 81]:  # Left Arrow or 'A' to go backward
            frame_index -= 1
        elif key == 32:  # Space bar to toggle label
            if frame_index in labels:
                removed_label = labels.pop(frame_index)
                # If the label was used on only one frame, decrement current_label
                if removed_label not in labels.values():
                    current_label = min(removed_label, max(labels.values(), default=0))
            else:
                labels[frame_index] = current_label
                # Check if another frame has the same label
                if list(labels.values()).count(current_label) == 2:
                    current_label += 1
        
        frame_index = max(0, min(frame_index, n_transitions - 1))
    cv2.destroyAllWindows()

    # Return labeled frame pairs
    labeled_pairs = {}
    for frame, label in labels.items():
        if label in labeled_pairs:
            labeled_pairs[label].append(frame)
        else:
            labeled_pairs[label] = [frame]
    return labeled_pairs, transitions


class TeleopPhone:
    allowed_modes = ['gripper', 'base']
    def __init__(self, robot='franka', mode='gripper'):

        # check
        assert mode in self.allowed_modes, f'mode has to be in {self.allowed_modes}.'

        # attributes
        self.robot = robot
        self.mode = mode                

        self.T_gripper2robot_base = robot.get_T_gripper2base()
        self.T_gripper2robot_base_old = self.T_gripper2robot_base.copy()
        self.T_hand2hand_base_old = np.eye(4)

    def update(self, msg):
        # extract data from msg
        t = msg['position']
        R = msg['rotation']

        axis_x, axis_y, axis_z = R.T

        teleop_on = msg['toggle']
        if teleop_on:
            # current hand pose
            T_hand2hand_base = get_homogeneous_transformation(np.vstack([axis_x, axis_y, axis_z]).T, t)

            # hand T_delta relative to current T_hand_base
            T_delta_hand = inverse_T(self.T_hand2hand_base_old) @ T_hand2hand_base

            if self.mode == 'gripper':
                self.T_gripper2robot_base = self.T_gripper2robot_base_old @ T_delta_hand

            elif self.mode == 'base':
                # prevent 'orbiting' rotations by applying rotations and translations separately.
                R_old, t_old = T_to_R_t(self.T_gripper2robot_base_old)
                R_delta, t_delta = T_to_R_t(T_delta_hand)
                R_new = R_delta @ R_old
                t_new = t_old + t_delta
                self.T_gripper2robot_base = get_homogeneous_transformation(R_new, t_new)
            else:
                raise NotImplementedError(f'{self.mode} not in {self.allowed_modes}.')

        else:
            self.T_gripper2robot_base_old = self.T_gripper2robot_base
            self.T_hand2hand_base_old = get_homogeneous_transformation(np.vstack([axis_x, axis_y, axis_z]).T, t)

        # send command to robot
        self.robot.move_to(self.T_gripper2robot_base, instant=True)

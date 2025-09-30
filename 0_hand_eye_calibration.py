import os
import json
import numpy as np

from utils.pose import format_corner_pose
from utils.robots import init_robot
from utils.apps import collect_calibration_data, calibrate_camera_and_get_poses, perform_hand_eye_calibration



# Parameters
marker_length = 0.0235              # marker_length (in meters)
interp_grid = (5, 5)                # interpolate corners to form pose grid of this shape
grid_shape = (5, 7)                 # grid_shape = (n_x, n_y)
board_image_size = (800, 1100)      # board_image_size = (w, h) in pixels
robot_name = 'franka'



# robot_name=franka expects (x, y, z, qx, qy, qz, qw)
corner_poses = [
    # top-left
    np.array([0.6,  0.2,  0.25,  0.9226898,  0.0, 0.0,  0.3855431]),

    # top-right
    np.array([ 0.6, -0.2,  0.25,  0.9226898,  0.0, 0.0,  -0.3855431]),

    # bottom-right
    np.array([ 0.4, -0.2,  0.25,  0.9226898,  0.0, 0.0,  -0.3855431]),

    # bottom-left
    np.array([0.4, 0.2, 0.25 , 0.9226898,  0.0,  0.0,  0.3855431]),
]



# paths
path_calibration = 'calibration'

# Create the directory if it doesn't exist
if not os.path.exists(path_calibration):
    os.makedirs(path_calibration)

# init robot
robot = init_robot(robot_name)



# Collect calibration data
corner_poses_formatted = format_corner_pose(corner_poses, robot_name)
obj_points_list, img_points_list, T_gripper2base_list = collect_calibration_data(
    robot, corner_poses_formatted, interp_grid, marker_length, grid_shape, board_image_size, path_calibration
)

# Calibrate camera and get poses
camera_matrix, dist_coeffs, r_board2cam_list, t_board2cam_list, T_board2cam_list = calibrate_camera_and_get_poses(
    obj_points_list, img_points_list
)
assert T_board2cam_list and T_gripper2base_list, 'poses from camera calibration is empty, failed to calibrate camera.'

# Save hand-eye calibration data
calibration_data = {
    "camera_matrix": camera_matrix.tolist(),
    "distortion_coeffs": dist_coeffs.tolist(),
    "T_board2cam_list": [pose.tolist() for pose in T_board2cam_list],
    "T_gripper2base_list": [pose.tolist() if isinstance(pose, np.ndarray) else pose for pose in T_gripper2base_list]
}
with open(os.path.join(path_calibration, "hand_eye_calibration_data.json"), "w") as f:
    json.dump(calibration_data, f, indent=4)

# Perform the hand-eye calibration
T_cam2gripper = perform_hand_eye_calibration(T_gripper2base_list, T_board2cam_list)   # ie. camera pose in gripper frame

# Save in JSON
hand_eye_result = {
    "R_cam2gripper": T_cam2gripper[:3, :3].tolist(),
    "t_cam2gripper": T_cam2gripper[:3, 3].tolist()
}
with open(os.path.join(path_calibration, "hand_eye_calibration_result.json"), "w") as f:
    json.dump(hand_eye_result, f, indent=4)

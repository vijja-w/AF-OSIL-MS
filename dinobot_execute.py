import os
import json
import pickle

import cv2
import numpy as np

from utils.general import load_depth
from utils.pose import get_homogeneous_transformation
from utils.robots import init_robot, execute_open_loop
from utils.apps import init_realsense, realsense_capture_rgbd

from dinobot.utils import dinobot_servo
from kat.utils import extract_desc_maps, extract_descriptor_nn, extract_descriptors, keypoints_to_3d


# %%
# parameters
# flags
verbose = False
save_plots = True
save_servo = True

# thresholds
delta_T_norm_threshold = 0.05
move_to_tolerance = 0.0001

# openloop rate
rate = 10
t_gripper_delay = 1     # delay to wait for gripper to finish opening/closing

# dinobot parameters
K = 10

# robot
robot_name = 'franka'

# set home position
T_gripper2base_home = np.array(
    [
        [1.0, 0.0,  0.0,  0.55],
        [0.0, -1.0, 0.0,  0.0],
        [0.0, 0.0, -1.0,  0.42],
        [0.0, 0.0,  0.0,  1.0],
    ]
)


# load expt config
with open("expt_config.json") as f:
    expt_config = json.load(f)
expt_name = expt_config['expt_name']

# expt path
path_folder = os.path.join('expt', expt_name)
path_calibration_result = os.path.join('calibration', 'hand_eye_calibration_result.json')
path_figures = os.path.join(path_folder, 'figures')

# load camera calibration matrix T_cam2gripper
with open(path_calibration_result, 'r') as file:
    data_calibration = json.load(file)
R_cam2gripper = np.array(data_calibration['R_cam2gripper'])
t_cam2gripper = np.array(data_calibration['t_cam2gripper'])
T_cam2gripper =  get_homogeneous_transformation(R_cam2gripper, t_cam2gripper)

# init realsense
pipeline, align, _, intrinsics_depth = init_realsense()
print('realsense initialised')

# init robot
robot = init_robot(robot_name)

# set T_cam2gripper
robot.set_T_cam2gripper(T_cam2gripper)
print('robot initalised')



# %%
# move to home
robot.move_to(T_gripper2base_home)
robot.open_gripper()

img_target, depth_target = realsense_capture_rgbd(pipeline, align)
cv2.imwrite(os.path.join(path_folder, f'subtask_0/target.jpg'), cv2.cvtColor(img_target, cv2.COLOR_RGB2BGR))        
np.save(os.path.join(path_folder, 'subtask_0/target_depth.npy'), depth_target)

patches_xy, desc1, descriptor_vectors, num_patches = extract_descriptors(
    os.path.join(path_folder, 'subtask_0/source.jpg'),
    os.path.join(path_folder, 'subtask_0/target.jpg'),
    num_pairs=K, load_size=480
)

# get keypoints from source:
depth_src = load_depth(os.path.join(path_folder, 'subtask_0/source_depth.npy'))
map3 = extract_desc_maps(os.path.join(path_folder, 'subtask_0/source.jpg'))
cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

# 2D pixel coords (x, y)
pts2d_src = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                      np.asarray(cs_ys_list, dtype=np.float64)], axis=1)

# Deproject to 3D (meters), with validity mask
src3d_full, valid_src = keypoints_to_3d(pts2d_src, depth_src, intrinsics_depth)



# %%
print('starting servo')

# only one subtask
index_subtask = 0

# load data     
path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
path_actions = os.path.join(path_subtask, 'actions.json')

# subtask openloop
with open(path_actions, 'r') as f:
    actions_dict = json.load(f)
T_list = np.array(actions_dict['pose'])
gripper_poses = np.array(actions_dict['gripper_pose'])

# servo
dinobot_servo(
    robot, pipeline, align, intrinsics_depth,
    path_folder, index_subtask,
    pts2d_src, valid_src, src3d_full, num_patches, descriptor_vectors, 
    delta_T_norm_threshold=delta_T_norm_threshold, move_to_tolerance=move_to_tolerance,        
    save_plots=save_plots, verbose=verbose,
    save_servo=save_servo,
)
# execute open_loop
execute_open_loop(robot, T_list, gripper_poses, rate, t_gripper_delay, verbose)


# Ensure the experiment directory exists to prevent errors
if not os.path.isdir(path_folder):
    print(f"Error: Directory '{path_folder}' not found.")
else:
    # Iterate over each entry in the specified directory
    for filename in os.listdir(path_folder):
        # Check if the file matches the criteria
        if filename.startswith("servo") and filename.endswith(".pkl"):
            file_path = os.path.join(path_folder, filename)
            try:
                # Open the pickle file in binary read mode ('rb')
                with open(file_path, 'rb') as pkl_file:
                    # Load the data from the file
                    data_array = pickle.load(pkl_file)
                    # Print the filename and the length of the loaded array
                    print(f"'{filename}': {len(data_array)}")
            except (pickle.UnpicklingError, EOFError, AttributeError, TypeError) as e:
                print(f"Could not read or process '{filename}': {e}")

# cleanup
robot.open_gripper()
robot.close()
pipeline.stop()

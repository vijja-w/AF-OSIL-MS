import os
import re
import json
import pickle

import numpy as np

from utils.robots import init_robot, execute_open_loop, servo, wait_until_reach_pose
from utils.easy_models import EasySAM2, EasyDino, EasyCleanDIFT, EasyPE
from utils.apps import init_realsense
from utils.pose import get_homogeneous_transformation



# %%
# parameters

# flags
verbose = False
save_plots = False      # will drastically slow down execution.
save_servo = False

top_n_target_keypoints = 5
use_background_icp = True

# thresholds
delta_T_norm_threshold = 0.05
move_to_tolerance = 0.0001

# openloop rate
rate = 10
t_gripper_delay = 1     # delay to wait for gripper to finish opening/closing

# correspondence
correspondence_method = 'pe'

# registration parameters
erosion_ratio = 0.03      # how much to erode source and target mask to remove bad points around edge due to misalignment between rgb and depth
dilation_ratio = 0.2
background_depth = 150
max_depth = 6000
icp_threshold = 5       # Distance threshold for ICP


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



# checks
allowed_correspondence_method = ['pe', 'dino', 'cleandift']
assert correspondence_method in allowed_correspondence_method, f'correspondence_method={correspondence_method} not in {allowed_correspondence_method}.'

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

# init models
sam2 = EasySAM2()
if correspondence_method == 'pe':
    model = EasyPE()
elif correspondence_method == 'dino':
    model = EasyDino()
elif correspondence_method == 'cleandift':
    model = EasyCleanDIFT()
else:
    raise NotImplementedError
print('model initialised')

# init robot
robot = init_robot(robot_name)

# set T_cam2gripper
robot.set_T_cam2gripper(T_cam2gripper)
print('robot initalised')



# %%
# move to home
robot.move_to(T_gripper2base_home)
robot.open_gripper()



# %%
# get n_subtasks
max_index = -1
pattern = re.compile(r'^subtask_(\d+)$')  # matches "subtask_<number>"
for name in os.listdir(path_folder):
    full_path = os.path.join(path_folder, name)
    if os.path.isdir(full_path):
        match = pattern.match(name)
        if match:
            index = int(match.group(1))
            if index > max_index:
                max_index = index
n_subtask = max_index + 1 # this is 



# load data for each subtask
T_list_subtasks = []
gripper_poses_subtasks = []
for index_subtask in range(n_subtask):
    print(f'loading data for subtask {index_subtask}')
    
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_actions = os.path.join(path_subtask, 'actions.json')

    # subtask openloop
    with open(path_actions, 'r') as f:
        actions_dict = json.load(f)
    T_list_subtasks.append(np.array(actions_dict['pose']))
    gripper_poses_subtasks.append(np.array(actions_dict['gripper_pose']))



# execute subtasks
for index_subtask in range(n_subtask):
    print(f'executing subtask {index_subtask}')

    robot.move_to(T_gripper2base_home)
    wait_until_reach_pose(robot, T_gripper2base_home, move_to_tolerance)
    print('moved to home pose')
    servo(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,
        sam2, model,
        delta_T_norm_threshold, move_to_tolerance,
        erosion_ratio, dilation_ratio, background_depth, max_depth, 
        icp_threshold,
        top_n_target_keypoints, use_background_icp, save_plots, verbose, save_servo
    )

    execute_open_loop(robot, T_list_subtasks[index_subtask], gripper_poses_subtasks[index_subtask], rate, t_gripper_delay, verbose)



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
pipeline.stop()

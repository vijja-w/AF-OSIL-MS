import os
import json
import pickle

import numpy as np

from utils.robots import init_robot, execute_open_loop
from odil.utils import odil_servo

from utils.apps import init_realsense
from utils.pose import get_homogeneous_transformation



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

# odil parameters
ransac_thresh_m=0.01
ransac_iters=2000
ransac_min_inlier=6
ransac_sample=3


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
# robot.open_gripper()
robot.close_gripper()


# %%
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
odil_servo(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,        
        delta_T_norm_threshold, move_to_tolerance,
        ransac_thresh_m, ransac_iters, ransac_min_inlier, ransac_sample,
        save_plots, verbose,
        save_servo,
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

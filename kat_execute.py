import os
import time
import pickle
from tqdm import tqdm
from utils.robots import init_robot, wait_until_reach_pose


# parameters
kat_expt_name = 'kat_expt_name'

robot_name = 'franka'
move_to_tolerance = 0.0001
gripper_threshold = 0.5     # threshold for switching between open/close gripper
t_gripper_delay = 3         # delay to wait for gripper to finish opening/closing



# paths
path_expt_kat = os.path.join('kat', 'expt', kat_expt_name)

# load action_list
with open(os.path.join(path_expt_kat, 'action_list.pkl'), 'rb') as f:
    action_list = pickle.load(f)

# init robot
robot = init_robot(robot_name)
robot.open_gripper()    # start gripper in open state
time.sleep(t_gripper_delay)



# loop through action_list and execute
print('executing actions')
start_time = time.time()
pbar = tqdm(total=len(action_list))
for action in action_list:
    # 'T': T, 'gripper_width': gripper_width
    T = action['T']
    gripper_pose = action['gripper_width']

    # deal with gripper pose    
    robot.move_to(T)
    wait_until_reach_pose(robot, T, move_to_tolerance)

    # deal with gripper 
    gripper_pose_current = robot.get_gripper_pose()
    if gripper_pose < gripper_threshold and gripper_pose_current >= gripper_threshold:
        print("closing gripper")
        robot.close_gripper()
        time.sleep(t_gripper_delay)
    elif gripper_pose >= gripper_threshold and gripper_pose_current <= gripper_threshold:
        print("open gripper")
        robot.open_gripper()
        time.sleep(t_gripper_delay)

    pbar.update(1)
print('done')
print(f'time taken: {time.time() - start_time:.2f} seconds')

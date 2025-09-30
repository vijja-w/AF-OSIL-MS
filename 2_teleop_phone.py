import os
import time
import json
import pickle

import queue
import threading

import numpy as np
import pandas as pd
from mujoco_ar import MujocoARConnector

from utils.general import get_local_ip
from utils.apps import init_realsense, realsense_capture_rgbd, TeleopPhone

from utils.robots import init_robot
import cv2



def logger_thread_fn():
    global metadata_buffer
    while logging_active or not log_queue.empty():
        try:
            log_item = log_queue.get(timeout=1)
            frame_id = log_item["frame_id"]
            rgb = log_item["rgb"]
            depth = log_item["depth"]
            tcp_pose = log_item["tcp_pose"]
            gripper_width = log_item["gripper_width"]
            timestamp = log_item["timestamp"]

            # Save RGB and depth
            rgb_path = os.path.join(log_root, "rgb", f"{frame_id:06d}.npy")
            depth_path = os.path.join(log_root, "depth", f"{frame_id:06d}.npy")
            np.save(rgb_path, rgb)
            np.save(depth_path, depth)

            # Save metadata row
            metadata_buffer.append({
                "frame_id": frame_id,
                "timestamp": timestamp,
                "gripper_width": gripper_width,
                "tcp_pose": tcp_pose.flatten().tolist(),  # flatten for Parquet
                "rgb_path": f"rgb/{frame_id:06d}.npy",
                "depth_path": f"depth/{frame_id:06d}.npy"
            })

            # Periodically write metadata to disk
            if len(metadata_buffer) >= parquet_save_every_n:
                df = pd.DataFrame(metadata_buffer)
                if os.path.exists(parquet_path):
                    df_existing = pd.read_parquet(parquet_path)
                    df = pd.concat([df_existing, df], ignore_index=True)
                df.to_parquet(parquet_path, index=False)
                metadata_buffer.clear()

        except queue.Empty:
            continue

    # Save remaining metadata
    if metadata_buffer:
        df = pd.DataFrame(metadata_buffer)
        if os.path.exists(parquet_path):
            df_existing = pd.read_parquet(parquet_path)
            df = pd.concat([df_existing, df], ignore_index=True)
        df.to_parquet(parquet_path, index=False)
        metadata_buffer.clear()



# parameters
robot_name = 'franka'
mode = 'base'       # gripper or base

record = True       # will record teleoperation if true, otherwise just teleoperate
flip_xy = True      # flip teleop xy axes - useful for teleoperating using base mode when facing robot.

rate = 10
max_record_time = 5 * 60  # in seconds
parquet_save_every_n = 50  # Save parquet every 50 entries

# period
period = 1 / rate

# low pass filter testing
alpha_t = 1.0  # for translation            # 1.0 is no low pass
alpha_R = 1.0  # for rotation matrix        # 1.0 is no low pass



# load expt config
with open("expt_config.json") as f:
    expt_config = json.load(f)
expt_name = expt_config["expt_name"]

# paths
log_root = os.path.join('expt', expt_name, 'demo')
rgb_dir = os.path.join(log_root, "rgb")
depth_dir = os.path.join(log_root, "depth")
parquet_path = os.path.join(log_root, "states.parquet")
vid_path = os.path.join(log_root, 'vid.mp4')
raw_path = os.path.join(log_root, 'raw.pkl')
os.makedirs(rgb_dir, exist_ok=True)
os.makedirs(depth_dir, exist_ok=True)


# make sure states.parquet doesn't exist
if os.path.exists(parquet_path):
    raise RuntimeError(f"Found existing file: {parquet_path}. Please remove or use a new log directory.")

# make sure rgb and depth dir are empty
for dir in [rgb_dir, depth_dir]:
    if os.listdir(rgb_dir):  # list is non-empty
        raise RuntimeError(f"Directory is not empty: {dir}")



# init thread-safe queue and metadata buffer
log_queue = queue.Queue(maxsize=100)
metadata_buffer = []
logging_active = True
logger_thread = threading.Thread(target=logger_thread_fn)
logger_thread.start()

# init robot
robot = init_robot(robot_name)
robot.open_gripper()  # initially open the gripper

# init gripper state
state_button_old = False
state_gripper_open = True

# init phone teleop
rt = TeleopPhone(robot, mode)

# init realsense
pipeline, align, _, _ = init_realsense()

# init mujoco AR
print(f'Begin teleoperation by using the MujocoAR App to connect to: {get_local_ip()}')
connector = MujocoARConnector()
connector.start()



# wait for teleoperation, sometimes the connector doesn't block when waiting for phone to connect.
while True:
    teleoperating = len(connector.connected_clients) > 0
    if teleoperating:
        break
    time.sleep(period)
time.sleep(3)  # there is some delay until first data point can arrive


# Initialize smoothed values
smoothed_t = None
smoothed_R = None


# start teleoperation
i = 0
print('Teleoperation started.')
if record:
    print('Recording started.')
t_start = t_last_log = time.time()
try:
    while True:
        # get gripper pose
        T_gripper2base = robot.get_T_gripper2base()

        # get rgbd
        rgb, depth = realsense_capture_rgbd(pipeline, align)
        cv2.imshow('wrist2', cv2.cvtColor(cv2.resize(rgb, (640, 480)), cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

        # get phone data
        data = connector.get_latest_data()
        teleoperating = len(connector.connected_clients) > 0 

        # terminate teleoperation
        t_now = time.time()
        if not teleoperating:
            print('teleoperation ended')
            break
        elif record and (t_now - t_start > max_record_time):
            print(f'recording timed out, max_record_time={max_record_time}s')
            break

        # flip teleop xy axes - usefule for teleoperating using base mode when facing robot.
        if flip_xy:
            R = data['rotation']
            axis_x, axis_y, axis_z = R.T
            axis_x *= -1
            axis_y *= -1
            data['rotation'] = np.vstack([axis_x, axis_y, axis_z]).T
        else:
            R = data['rotation']
            axis_x, axis_y, axis_z = R.T
            data['rotation'] = np.vstack([axis_x, axis_y, axis_z]).T

        # Apply low-pass filter
        t_raw = data['position']
        R_raw = data['rotation']

        if smoothed_t is None:
            smoothed_t = t_raw
            smoothed_R = R_raw
        else:
            smoothed_t = alpha_t * t_raw + (1 - alpha_t) * smoothed_t
            smoothed_R = alpha_R * R_raw + (1 - alpha_R) * smoothed_R

            # Re-orthonormalize R to ensure it's still a valid rotation matrix
            U, _, Vt = np.linalg.svd(smoothed_R)
            smoothed_R = U @ Vt
        data['position'] = smoothed_t
        data['rotation'] = smoothed_R

        # send pose command to robot
        rt.update(data)

        # send gripper command to robot
        if (not state_button_old) and data['button']:    # initial button press
            if state_gripper_open:
                robot.close_gripper()
                state_gripper_open = False
            else:
                robot.open_gripper()
                state_gripper_open = True
        state_button_old = data['button']
        normalised_gripper_width = robot.get_gripper_pose()

        # log
        if record:
            log_queue.put({
                "frame_id": i,
                "rgb": rgb.copy(),
                "depth": depth.copy(),
                "tcp_pose": T_gripper2base,
                "gripper_width": normalised_gripper_width,
                "timestamp": time.time()
            })

        i += 1
        time.sleep(period)

except KeyboardInterrupt:
    print("Keyboard interrupt received")

finally:
    print("Teleoperation ended.")

    if record:
        print('Processing recording')
        logging_active = False
        logger_thread.join()
        h, w, _ = rgb.shape

        # write to vid.mp4
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 'mp4v' for .mp4 format
        out = cv2.VideoWriter(vid_path, fourcc, rate, (w, h))

        # Write each frame
        df = pd.read_parquet(parquet_path)
        rgb_list =  []
        for _, row in df.iterrows():
            # Load RGB and depth .npy files
            rgb = np.load(os.path.join(log_root, row["rgb_path"]))
            bgr = rgb[..., ::-1]
            out.write(bgr)
        out.release()

        data_log = []
        for _, row in df.iterrows():
            # Load RGB and depth .npy files
            rgb = np.load(os.path.join(log_root, row["rgb_path"]))
            depth = np.load(os.path.join(log_root, row["depth_path"]))

            # Reconstruct TCP pose
            tcp_pose_flat = row["tcp_pose"]
            tcp_pose = np.array(tcp_pose_flat).reshape((4, 4))

            # Build your structure
            entry = {
                'observations': {
                    'images': {
                        'wrist2': rgb,
                        'wrist2_depth': depth
                    },
                    'state': {
                        'gripper_pos': np.array([row["gripper_width"]]),
                        'tcp_pose': tcp_pose
                    }
                }
            }
            data_log.append(entry)

        # dump as raw.pkl
        with open(raw_path, "wb") as f:
            pickle.dump(data_log, f)
        print("Recording finished cleanly.")

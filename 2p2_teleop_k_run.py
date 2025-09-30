import os
import time
import json
import pickle

import queue
import threading

import cv2
import numpy as np
import pandas as pd

from utils.general import get_local_ip
from utils.servers.teleop_button.server import GripperListener
from utils.apps import init_realsense, realsense_capture_rgbd, plot_rgbd

from utils.robots import init_robot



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

rate = 10
max_record_time = 5 * 60  # in seconds
parquet_save_every_n = 50  # Save parquet every 50 entries

phone_server_ip = get_local_ip()
phone_server_port = 8888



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

# checks
# make sure states.parquet doesn't exist
if os.path.exists(parquet_path):
    raise RuntimeError(f"Found existing file: {parquet_path}. Please remove or use a new log directory.")

# make sure rgb and depth dir are empty
for dir in [rgb_dir, depth_dir]:
    if os.listdir(rgb_dir):  # list is non-empty
        raise RuntimeError(f"Directory is not empty: {dir}")



# init robot
robot = init_robot(robot_name)
robot.free_move()       # put robot into free move mode
robot.open_gripper()    # initially open the gripper
state_gripper_open = True



# period
period = 1 / rate

# init thread-safe queue and metadata buffer
log_queue = queue.Queue(maxsize=100)
metadata_buffer = []
logging_active = True
logger_thread = threading.Thread(target=logger_thread_fn)
logger_thread.start()

# listen to phone control server
phone_server_listen = GripperListener(phone_server_ip, phone_server_port)

# init realsense
pipeline, align, _, _ = init_realsense()


# wait for recording
print('waiting for recording to start...')
while True:
    data = phone_server_listen.get_data()

    # get rgbd
    rgb, depth = realsense_capture_rgbd(pipeline, align)

    cv2.imshow('Kin Teleop Demo', cv2.cvtColor(plot_rgbd(rgb, depth), cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)

    # if gripper_closed data doesn't exist, do nothing
    close_gripper_command = data.get('gripper_closed')
    if close_gripper_command is None:
        pass

    # if command is to close gripper and gripper is currently open
    elif close_gripper_command and state_gripper_open:
        robot.close_gripper()
        state_gripper_open = False
        print('closing gripper')

    # if command is to open gripper and gripper is currently closed
    elif (not close_gripper_command) and (not state_gripper_open):
        robot.open_gripper()
        state_gripper_open = True
        print('opening gripper')

    # if recording exists and is 'True', start recording
    if data.get('recording'):
        print('recording started')
        break
    time.sleep(period)



# start recording
i = 0
t_start = time.time()
print('Recording started')
try:
    while True:
        # get gripper pose
        T_gripper2base = robot.get_T_gripper2base()

        # get rgbd
        rgb, depth = realsense_capture_rgbd(pipeline, align)

        cv2.imshow('Kin Teleop Demo', cv2.cvtColor(plot_rgbd(rgb, depth), cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

        # get phone data
        data = phone_server_listen.get_data()
        recording = data['recording']
        close_gripper_command = data.get('gripper_closed')

        # terminate recording
        t_now = time.time()
        if not recording:
            print('recording ended')
            break
        elif t_now - t_start > max_record_time:
            print(f'recording timed out, max_record_time={max_record_time}s')
            break

        # send gripper command to robot
        # if gripper_closed data doesn't exist, do nothing        
        if close_gripper_command is None:
            pass

        # if command is to close gripper and gripper is currently open
        elif close_gripper_command and state_gripper_open:
            robot.close_gripper()
            state_gripper_open = False
            print('closing gripper')

        # if command is to open gripper and gripper is currently closed
        elif (not close_gripper_command) and (not state_gripper_open):
            robot.open_gripper()
            state_gripper_open = True
            print('opening gripper')
        
        # get gripper width
        gripper_width = robot.get_gripper_pose()

        # log
        log_queue.put({
            "frame_id": i,
            "rgb": rgb.copy(),
            "depth": depth.copy(),
            "tcp_pose": T_gripper2base,
            "gripper_width": gripper_width,
            "timestamp": time.time()
        })

        i += 1
        time.sleep(period)

except KeyboardInterrupt:
    print("Keyboard interrupt received")

finally:
    print("Recording ended, cleaning up logger...")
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
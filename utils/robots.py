import os
import cv2
import json
import time
import pickle
import numpy as np
from tqdm import tqdm
from PIL import Image
import threading
import pyrealsense2 as rs

from utils.apps import realsense_capture_rgbd
from utils.pose import T_to_Tvec, Tvec_to_T, T_to_Tvecq, Tvecq_to_T, compute_T_openloop, get_homogeneous_transformation, frobenius_norm_delta_T
from utils.correspondence import compute_T_sourcecam2targetcam
from utils.general import load_rgb, load_depth
from utils.plotting import plot_side_by_side



def init_robot(robot_name):
    robot_dict = {
        'franka': EasyFranka,
    }
    assert robot_name in robot_dict, f'robot_name = {robot_name} not in {[key for key in robot_dict.keys()]}.'
    robot = robot_dict[robot_name]()
    return robot



class EasyFranka:
    def __init__(self, max_gripper_width=0.08):
        # Franka specific imports
        import rclpy
        from rclpy import qos
        from franka_msgs.msg import FrankaState
        from geometry_msgs.msg import Pose
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float32
        
        # store as attributes
        self.robot_name = 'franka'
        self.rclpy = rclpy        
        self.Pose = Pose         
        self.Float32 = Float32      
        self.max_gripper_width = max_gripper_width  


        # init
        self.rclpy.init()
        self.node = self.rclpy.create_node('easy_franka_node')

        # We store the current 4x4 transform from base -> gripper in self.current_T.
        self.current_T = np.eye(4)
        self.T_cam2gripper = None

        # Subscriber to FrankaState
        qos_profile = qos.QoSProfile(
            reliability=qos.ReliabilityPolicy.BEST_EFFORT,
            durability=qos.DurabilityPolicy.VOLATILE,
            history=qos.HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.callback_group = self.rclpy.callback_groups.ReentrantCallbackGroup()
        self.state_sub = self.node.create_subscription(
            FrankaState,
            '/franka_robot_state_broadcaster/robot_state',
            self._state_callback,
            qos_profile=qos_profile,
            callback_group=self.callback_group
        )

        self.gripper_sub = self.node.create_subscription(
            JointState,
            '/panda_gripper/joint_states',
            self.gripper_callback,
            qos_profile=qos_profile,
            callback_group=self.callback_group
        )
        self.goal_pose_pub = self.node.create_publisher(Pose, '/franka/goal_pose', 10)
        self.gripper_pub = self.node.create_publisher(Float32, '/franka/gripper', 10)

        # sleep a little bit to make sure everything launched correctly before ending init function
        t_wait = 5
        print(f'wait {t_wait}s for robot to initialise...')
        time.sleep(t_wait)

    def _state_callback(self, data):
        """
        data.o_t_ee is a 16-float array representing the end-effector pose in row-major order.
        We'll transpose it and store in self.current_T.
        """
        tmatrix = np.array(list(data.o_t_ee)).reshape(4, 4).T
        self.current_T = tmatrix

    def gripper_callback(self, data):
        self.gripper_width = np.float32(np.sum(data.position))

    def get_gripper_pose(self):
        for i in range(3):
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
        return self.gripper_width / self.max_gripper_width

    def free_move(self):
        raise NotImplementedError('franka freemove currently not implemented, implement this externally.')

    def open_gripper(self):
        gripper_width = self.Float32()
        gripper_width.data = self.max_gripper_width
        self.gripper_pub.publish(gripper_width)
        self.rclpy.spin_once(self.node, timeout_sec=0.01)

    def close_gripper(self):
        gripper_width = self.Float32()
        gripper_width.data = 0.0
        self.gripper_pub.publish(gripper_width)
        self.rclpy.spin_once(self.node, timeout_sec=0.01)
    
    def set_gripper(self, normalised_width):
        gripper_width = self.Float32()
        gripper_width.data = self.max_gripper_width * normalised_width
        self.gripper_pub.publish(gripper_width)
        self.rclpy.spin_once(self.node, timeout_sec=0.01)

    def close(self):
        self.rclpy.shutdown()

    def move_to(self, T_gripper2base, instant=False):
        # instant not used since franka does not block, required here however since ur5 requires it.

        Tvec = T_to_Tvecq(T_gripper2base)  # [x, y, z, qx, qy, qz, qw]
        pose = self.Pose()
        pose.position.x = float(Tvec[0])
        pose.position.y = float(Tvec[1])
        pose.position.z = float(Tvec[2])
        pose.orientation.x = float(Tvec[3])
        pose.orientation.y = float(Tvec[4])
        pose.orientation.z = float(Tvec[5])
        pose.orientation.w = float(Tvec[6])

        self.goal_pose_pub.publish(pose)
        self.rclpy.spin_once(self.node, timeout_sec=0.01)

    def set_T_cam2gripper(self, T_cam2gripper):
        self.T_cam2gripper = T_cam2gripper

    def get_T_gripper2base(self): # gripper pose in base frame
        for i in range(3):
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
        return self.current_T
    
    def get_new_T_gripper2base(self, delta_T_cam):          
        assert self.T_cam2gripper is not None, 'T_cam2gripper has not been set yet, call the set_T_cam2gripper method.'
 
        T_gripper2base = self.get_T_gripper2base()
 
        # Transform delta pose into the gripper frame
        delta_T_gripper = self.T_cam2gripper @ delta_T_cam @ np.linalg.inv(self.T_cam2gripper)
 
        new_T_gripper2base = T_gripper2base @ delta_T_gripper
        return new_T_gripper2base


def execute_open_loop(robot, T_list, gripper_poses, rate, t_gripper_delay=0, verbose=True):
    if verbose:
        print("executing open loop")
    
    # compute open loop T_gripper2base relative to starting pose
    T_openloop_list = compute_T_openloop(T_list, robot.get_T_gripper2base())
    
    # execute open loop
    if verbose:
        pbar = tqdm(total=len(T_openloop_list))
    for T_gripper2base_new, gripper_pose in zip(T_openloop_list, gripper_poses):
    
        # execute
        robot.move_to(T_gripper2base_new, instant=True)     # instant mode, so ur5 doesn't have blocking behaviour

        # deal with gripper pose
        gripper_pose_current = robot.get_gripper_pose()
        if gripper_pose < 0.85 and gripper_pose_current >= 0.85:    # hardcoded close threshold for now
            print("closing gripper")
            robot.close_gripper()
            time.sleep(t_gripper_delay)
        elif gripper_pose >= 0.85 and gripper_pose_current <= 0.85:
            print("open gripper")
            robot.open_gripper()
            time.sleep(t_gripper_delay)

        if verbose:
            pbar.update(1)
        time.sleep(1 / rate)

    if verbose:
        pbar.close()
        print("open loop completed")



def servo(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,
        sam2, model, 
        delta_T_norm_threshold=0.02, move_to_tolerance=0.01,
        erosion_ratio=0.03, dilation_ratio=0.2, background_depth=150, max_depth=6000, 
        icp_threshold=5,
        top_n_target_keypoints=5, use_background_icp=True, save_plots=True, verbose=True,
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
    depth_source = load_depth(os.path.join(path_subtask, 'source_depth.npy'))

    # load source mask
    mask_source = np.load(path_mask_source)

    # load source keypoint grid
    with open(path_keypoints_source_grid, "r") as f:
        keypoints_source = np.array(json.load(f)['keypoints'])

    # capture target
    img_target, depth_target = realsense_capture_rgbd(pipeline, align)
    img_target_pil = Image.fromarray(img_target)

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
            delta_T_cam = compute_T_sourcecam2targetcam(
                model, sam2,
                keypoints_source,
                mask_source, depth_source,
                img_source, img_source_pil,
                img_target, img_target_pil,
                depth_target,
                path_folder, path_subtask,
                erosion_ratio, dilation_ratio,
                max_depth, background_depth,
                intrinsics_depth,
                top_n_target_keypoints,
                use_background_icp,
                icp_threshold,
                verbose, save_plots,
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
            img_target_pil = Image.fromarray(img_target)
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
            img_target_pil = Image.fromarray(img_target)
    
    # save servo iterations
    if save_servo:
        with open(path_servo, "wb") as f:
            pickle.dump(servo_list, f)

def wait_until_reach_pose(robot, T_gripper2base_new, move_to_tolerance=0.0001, verbose=False):
    last_distance = 0
    while True:
        distance = np.linalg.norm(robot.get_T_gripper2base() - T_gripper2base_new)
        if verbose:
            print(f"distance: {distance}")
        
        # if distance converges, break
        if abs(last_distance - distance) < move_to_tolerance:
            break
        else:
            last_distance = distance
        time.sleep(0.1)

def get_subtask_starting_pose(
        robot, pipeline, align, intrinsics_depth,
        path_folder, index_subtask,
        sam2, model, 
        erosion_ratio=0.03, dilation_ratio=0.2, background_depth=150, max_depth=6000, 
        icp_threshold=5,
        top_n_target_keypoints=5,
        use_background_icp=True, 
        verbose=True, save_plots=True
    ):
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_mask_source = os.path.join(path_subtask, 'mask_source.npy')
    path_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')

    # load source image and depth
    img_source, img_source_pil, _, _ = load_rgb(os.path.join(path_subtask, 'source.jpg'))
    depth_source = load_depth(os.path.join(path_subtask, 'source_depth.npy'))

    # load source mask
    mask_source = np.load(path_mask_source)

    # load source keypoint grid
    with open(path_keypoints_source_grid, "r") as f:
        keypoints_source = np.array(json.load(f)['keypoints'])

    # capture target
    img_target, depth_target = realsense_capture_rgbd(pipeline, align)
    img_target = cv2.cvtColor(img_target, cv2.COLOR_BGR2RGB)
    img_target_pil = Image.fromarray(img_target)

    delta_T_cam = compute_T_sourcecam2targetcam(
        model, sam2,
        keypoints_source,
        mask_source, depth_source,
        img_source, img_source_pil,
        img_target, img_target_pil,
        depth_target,
        path_folder, path_subtask,
        erosion_ratio, dilation_ratio,
        max_depth, background_depth,
        intrinsics_depth,
        top_n_target_keypoints,
        use_background_icp,
        icp_threshold,
        verbose, save_plots,
    )

    # get new pose
    T_gripper2base_new = robot.get_new_T_gripper2base(delta_T_cam)
    return T_gripper2base_new

def intrinsics_to_dict(intrinsics: rs.intrinsics):
    return {
        "width": intrinsics.width,
        "height": intrinsics.height,
        "ppx": intrinsics.ppx,
        "ppy": intrinsics.ppy,
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "model": int(intrinsics.model),   # enum -> int for JSON
        "coeffs": list(intrinsics.coeffs) # 5 coeffs
    }

def dict_to_intrinsics(d: dict) -> rs.intrinsics:
    intr = rs.intrinsics()
    intr.width  = d["width"]
    intr.height = d["height"]
    intr.ppx    = d["ppx"]
    intr.ppy    = d["ppy"]
    intr.fx     = d["fx"]
    intr.fy     = d["fy"]
    intr.model  = rs.distortion(d["model"])
    intr.coeffs = d["coeffs"][:5] + [0]*(5 - len(d["coeffs"]))
    return intr

def load_depth_intrinsics(path="depth_intrinsics.json") -> rs.intrinsics:
    with open(path, "r") as f:
        d = json.load(f)
    return dict_to_intrinsics(d)
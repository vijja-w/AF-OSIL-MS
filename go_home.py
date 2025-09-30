from utils.robots import init_robot
import numpy as np

robot_name = 'franka'

T_gripper2base_home = np.array(
    [
        [1.0, 0.0,  0.0,  0.55],
        [0.0, -1.0, 0.0,  0.0],
        [0.0, 0.0, -1.0,  0.42],
        [0.0, 0.0,  0.0,  1.0],
    ]
)
robot = init_robot(robot_name)
robot.move_to(T_gripper2base_home)
robot.open_gripper()

import cv2
from utils.apps import init_realsense, plot_rgbd, realsense_capture_rgbd
 
# Initialise RealSense
pipeline, align, _, _ = init_realsense()
 
# Create a named window
instructions = 'press Esc to exit'
cv2.namedWindow(instructions, cv2.WINDOW_NORMAL)
cv2.resizeWindow(instructions, 1280, 480)  # Set window size
 
while True:
    # Continuously capture frames
    rgb, depth = realsense_capture_rgbd(pipeline, align)
    if rgb is None or depth is None:
        continue
 
    # Show the updated frame
    cv2.imshow('press Esc to exit', cv2.cvtColor(plot_rgbd(rgb, depth), cv2.COLOR_RGB2BGR))
 
    # Check for key presses
    key = cv2.waitKey(1)  # 1ms delay, allowing continuous live feed
 
    # Escape key (27) - Exit loop
    if key == 27:
        break
 
# Cleanup
cv2.destroyAllWindows()
pipeline.stop()
 
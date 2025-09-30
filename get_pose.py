from utils.robots import init_robot
from utils.pose import T_to_Tvecq

robot_name = 'franka'
robot = init_robot(robot_name)
# print(robot.get_T_gripper2base())
T = robot.get_T_gripper2base()
vecq = T_to_Tvecq(T)
print(f"Tveq: {vecq}")
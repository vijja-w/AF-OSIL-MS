from utils.robots import init_robot

robot_name = 'ur5'

robot = init_robot(robot_name)

print('starting free move')
robot.free_move()
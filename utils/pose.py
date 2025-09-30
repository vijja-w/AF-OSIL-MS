import numpy as np
from scipy.spatial.transform import Rotation, Slerp

def inverse_T(T):       # exact, no numerical errors, faster also
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv

def compute_delta_T_list(T_list):
    """
    Compute relative transformations: [inv(T1)@T2, inv(T2)@T3, ...]
    
    :param T_list: List of 4x4 homogeneous transformation matrices
    :return: List of relative transformation matrices
    """
    relative_transforms = []
    for i in range(len(T_list) - 1):
        T_inv = inverse_T(T_list[i])
        relative_transforms.append(T_inv @ T_list[i + 1])  # Multiply with next transform
    return relative_transforms


def compute_T_openloop(T_list, T_gripper2base_current):
    T_openloop_list = []
    T0_inv = inverse_T(T_list[0])
    for i in range(len(T_list) - 1):
          # Compute inverse of current transform
        T_openloop_list.append(T_gripper2base_current @ T0_inv @ T_list[i + 1])
    return T_openloop_list


def frobenius_norm_delta_T(delta_T):
    """
    Compute the Frobenius norm of (delta_T - I), where delta_T is a 4x4 homogeneous matrix.

    Parameters:
        delta_T (numpy.ndarray): A 4x4 homogeneous transformation matrix.

    Returns:
        float: The Frobenius norm of (delta_T - I).
    """
    I = np.eye(4)  # Identity matrix
    norm = np.linalg.norm(delta_T - I, 'fro')  # Frobenius norm
    return norm


def format_corner_pose(corner_poses, robot_name='ur5'):
    format_corner_pose_dict = {
        'ur5': Tvec_to_R_t,         # expect (x, y, z, rx, ry, rz)
        'franka': Tvecq_to_R_t,     # (x, y, z, qx, qy, qz, qw)
    }
    corner_poses_formatted = []
    for corner_pose in corner_poses:
        R, t = format_corner_pose_dict[robot_name](corner_pose)
        corner_poses_formatted.append((t, R))
    return corner_poses_formatted


def Tvec_to_T(Tvec):
    R, t = Tvec_to_R_t(Tvec)
    T = get_homogeneous_transformation(R, t)
    return T

def T_to_R_t(T):    
    R = T[:3, :3]    
    t = T[:3, 3]    
    return R, t

def Tvec_to_R_t(Tvec):
    """
    Convert 6D vector (x, y, z, rx, ry, rz) to rotation matrix R (3x3) and translation vector t (3x1).
    """
    t = np.array(Tvec[:3]).reshape(3, 1)
    r = Rotation.from_rotvec(Tvec[3:])  # Convert axis-angle to rotation matrix
    R = r.as_matrix()
    return R, t

def Tvecq_to_R_t(Tvecq):
    """
    Convert 7D vector (x, y, z, q1, q2, q3, q4) to rotation matrix R (3x3) and translation vector t (3x1).
    """
    t = np.array(Tvecq[:3]).reshape(3, 1)
    r = Rotation.from_quat(Tvecq[3:])  # Convert quaternion to rotation matrix
    R = r.as_matrix()
    return R, t

def Tvecq_to_T(Tvecq):
    """
    Convert 7D vector (x, y, z, q1, q2, q3, q4) to rotation matrix R (3x3) and translation vector t (3x1).
    """
    R, t = Tvecq_to_R_t(Tvecq)
    T = get_homogeneous_transformation(R, t)
    return T

def T_to_Tvec(T):
    # Extract translation
    x, y, z = T[:3, 3]
   
    # Extract rotation matrix
    R = T[:3, :3]
   
    # Convert to axis-angle representation
    r = Rotation.from_matrix(R).as_rotvec()
    return np.hstack((x, y, z, r))

def T_to_Tvecq(T):
    # Extract translation
    x, y, z = T[:3, 3]
   
    # Extract rotation matrix
    R = T[:3, :3]
   
    # Convert to axis-angle representation
    r = Rotation.from_matrix(R).as_quat()
    return np.hstack((x, y, z, r))

def get_homogeneous_transformation(R, t):
    # Aggregate into homogeneous transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.flatten()
    return T


def interpolate_6d_poses(corner_poses, interp_grid=(5, 5)):
    """
    Interpolate a grid of 6D poses between four corner poses. 
    Corner poses:
        Top-left corner (index 0)
        Top-right corner (index 1)
        Bottom-right corner (index 2)
        Bottom-left corner (index 3)
    
    Parameters:
    -----------
    corner_poses : list of tuples
        List of four corner poses, each as a tuple (position, orientation).
        Position is a 3D vector [x, y, z].
        Orientation is a quaternion [x, y, z, w] or a 3x3 rotation matrix.
    interp_grid : tuple
        Size of the grid (rows, columns).
    
    Returns:
    --------
    grid_poses : numpy.ndarray
        Array of shape (rows, columns, 2) where each element contains
        (position, orientation) for that grid point.
    """
    rows, cols = interp_grid
    
    # Extract corner positions and rotations
    positions = np.array([pose[0] for pose in corner_poses])
    
    # Convert rotations to a common format (quaternions for interpolation)
    rotations = []
    for pose in corner_poses:
        if len(pose[1].shape) == 2 and pose[1].shape == (3, 3):  # Rotation matrix
            rotations.append(Rotation.from_matrix(pose[1]).as_quat())
        elif len(pose[1]) == 4:  # Already a quaternion
            rotations.append(pose[1])
        else:
            raise ValueError("Orientation must be quaternion [x,y,z,w] or 3x3 rotation matrix")
    
    rotations = np.array(rotations)
    
    # Create grid of poses
    grid_poses = np.empty((rows, cols), dtype=object)
    
    for i in range(rows):
        for j in range(cols):
            # Normalized coordinates in the grid [0, 1]
            u = i / (rows - 1) if rows > 1 else 0.5
            v = j / (cols - 1) if cols > 1 else 0.5
            
            # Bilinear interpolation for position
            top = positions[0] * (1 - v) + positions[1] * v
            bottom = positions[3] * (1 - v) + positions[2] * v
            position = top * (1 - u) + bottom * u            
            
            # Interpolate between left and right corners on top and bottom
            times = np.array([0, 1])
            top_rots = Slerp(times, Rotation.from_quat([rotations[0], rotations[1]]))
            bottom_rots = Slerp(times, Rotation.from_quat([rotations[3], rotations[2]]))
            
            # Get interpolated rotations
            top_rot = top_rots([v])[0]
            bottom_rot = bottom_rots([v])[0]
            
            # Interpolate between top and bottom
            vertical_rots = Slerp(times, Rotation.from_quat([top_rot.as_quat(), bottom_rot.as_quat()]))
            orientation = vertical_rots([u])[0].as_matrix()  # Return as matrix
            
            grid_poses[i, j] = get_homogeneous_transformation(orientation, position)
    
    return grid_poses

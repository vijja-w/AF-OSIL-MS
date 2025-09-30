import os
import pickle

import cv2
import numpy as np
from google import genai

from utils.plotting import plot_rgbd, get_annotated_img
from utils.pose import T_to_R_t, Tvecq_to_T, get_homogeneous_transformation, T_to_Tvecq
from utils.apps import init_realsense, realsense_capture_rgbd
from utils.general import load_rgb, load_depth
from kat.utils import extract_descriptors, extract_descriptor_nn, extract_desc_maps, keypoints_to_3d



# This is the name of the full experiment, remember to use this in the kat_execute.py script also
kat_expt_name = 'kat_expt_name'

# list of expt_name that will be used as the demo
expt_name_list = [
    'demo_1',
    'demo_2',
    'demo_3',
    'demo_4',
    'demo_5',
    'demo_6',
    'demo_7',
    'demo_8',
    'demo_9',
    'demo_10',
]

# parameters
N = 20
K = 10
representation = 'gemini'       # kat, gemini

# task description for representation = 'gemini' only, otherwise unused
task_description = 'A description of the task'


# prompt exactly as used in kat work
prompt = """
You are a pattern generator machine. I will give you a
series of patterns with INPUTS and OUTPUTS as examples.
Then, you will receive a new INPUTS, and you have to generate
OUTPUTS following the pattern that appears in the data. The
points are (x,y,z) coordinates. Only reply with the OUTPUTS
numbers.

"""

model = "gemini-2.5-pro"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")   # set gemini api key as env variable

# paths
path_expt_kat = os.path.join('kat', 'expt', kat_expt_name)

# makedir stuff
if not os.path.exists(path_expt_kat):
    os.makedirs(path_expt_kat)
else:
    if os.listdir(path_expt_kat):
        raise FileExistsError(f"Directory '{path_expt_kat}' is not empty.")
    
def R_t_to_e123(R, t):
    # Local frame unit vectors
    x_axis = R[:, 0]
    y_axis = R[:, 1]

    # compute e1, e2, e3
    e1 = t + 0.05 * x_axis
    e2 = t - 0.05 * x_axis
    e3 = t + 0.1* y_axis

    return e1, e2, e3

def e123_to_R_t(e1, e2, e3):
    # Reconstruct x_axis and t
    x_axis = (e1 - e2)      # not normalised
    t = (e1 + e2) / 2

    # Reconstruct y_axis
    y_axis = (e3 - t)       # not normalised

    # Normalize
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    # Ensure orthonormality by computing z_axis
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / np.linalg.norm(z_axis)

    # Re-orthogonalize y_axis to ensure perfect orthonormal frame
    y_axis = np.cross(z_axis, x_axis)

    # Stack to form rotation matrix
    R = np.column_stack((x_axis, y_axis, z_axis))

    return R, t

def gripper_state_kat(R, t, gripper_width):
    e1, e2, e3 = R_t_to_e123(R, t)
    e1 = np.round(e1, 3).tolist()
    e2 = np.round(e2, 3).tolist()
    e3 = np.round(e3, 3).tolist()
    out = e1 + e2 + e3
    out.append(round(gripper_width.item(), 3))
    return out

def gripper_state_gemini(R, t, gripper_width):
    T = get_homogeneous_transformation(R, t)
    Tvecq = np.round(T_to_Tvecq(T), 3)
    xyz = Tvecq[0:3].tolist()
    quat = Tvecq[3::].tolist()
    out = {
        'xyz': xyz,
        'quat': quat,
        'grip': round(gripper_width.item(), 3)
    }
    return out

def format_action_kat(action):
    e1 = np.array([action['x1'], action['y1'], action['z1']])
    e2 = np.array([action['x2'], action['y2'], action['z2']])
    e3 = np.array([action['x3'], action['y3'], action['z3']])
    
    R, t = e123_to_R_t(e1, e2, e3)    
    T = get_homogeneous_transformation(R, t)

    gripper_width =  max(0.0, min(1.0, action['gripper_width']))
    return {'T': T, 'gripper_width': gripper_width}

def format_action_gemini(action):   
    quat = np.array([action['q1'], action['q2'], action['q3'], action['q4']])
    quat /= np.linalg.norm(quat)    # normalise
    
    Tvecq = np.array([action['x'], action['y'], action['z'], quat[0], quat[1], quat[2], quat[3]])
    T = Tvecq_to_T(Tvecq)
    gripper_width =  max(0.0, min(1.0, action['grip']))
    return {'T': T, 'gripper_width': gripper_width}
    
def process_demo(expt_name, gripper_state_fn, N=20, path_expt_kat=os.path.join('kat', 'expt', 'expt1')):
    # load raw.pkl demo file
    with open(os.path.join('expt', expt_name, 'demo', 'raw.pkl'), "rb") as f:
        transitions = pickle.load(f)

    # starting image
    img_start = transitions[0]['observations']['images']['wrist2'] 
    depth_start = transitions[0]['observations']['images']['wrist2_depth'] 

    # gripper states
    gripper_states = []
    for i in np.linspace(0, len(transitions) - 1, N, dtype=int):
        transition = transitions[i]
        gripper_width = transition['observations']['state']['gripper_pos'][0]

        R, t = T_to_R_t(transition['observations']['state']['tcp_pose'])

        # append to gripper_states
        gripper_states.append(gripper_state_fn(R, t, gripper_width))
    
    # resize to 480x480, hard-coded by the original KAT repo
    resized_img = cv2.resize(img_start, (480, 480))
    cv2.imwrite(os.path.join(path_expt_kat, f'rgb_{expt_name}.jpg'), cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR))
    resized_depth = cv2.resize(depth_start, (480, 480), interpolation=cv2.INTER_NEAREST)
    np.save(os.path.join(path_expt_kat, f'depth_{expt_name}.npy'), resized_depth)
    return img_start, depth_start, gripper_states



# representation specific stuff
# choose correct representation to use for gripper state
if representation == 'kat':
    gripper_state_fn = gripper_state_kat
    format_action_fn = format_action_kat

    generate_content_config = genai.types.GenerateContentConfig(
        temperature=0,
        thinking_config = genai.types.ThinkingConfig(
            thinking_budget=24576,
        ),
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type = genai.types.Type.OBJECT,
            required = ["OUTPUTS"],
            properties = {
                "OUTPUTS": genai.types.Schema(
                    type = genai.types.Type.ARRAY,
                    items = genai.types.Schema(
                        type = genai.types.Type.OBJECT,
                        required = ["x1", "y1", "z1", "x2", "y2", "z2", "x3", "y3", "z3", "gripper_width"],
                        properties = {
                            "x1": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "y1": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "z1": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "x2": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "y2": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "z2": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "x3": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "y3": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "z3": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "gripper_width": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                        },
                    ),
                ),
            },
        ),
    )

elif representation == 'gemini':
    gripper_state_fn = gripper_state_gemini
    format_action_fn = format_action_gemini

    prompt += task_description + '\n'  # gemini has additional context    

    generate_content_config = genai.types.GenerateContentConfig(
        temperature=0,
        thinking_config = genai.types.ThinkingConfig(
            thinking_budget=24576,
        ),
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type = genai.types.Type.OBJECT,
            required = ["OUTPUTS"],
            properties = {
                "OUTPUTS": genai.types.Schema(
                    type = genai.types.Type.ARRAY,
                    items = genai.types.Schema(
                        type = genai.types.Type.OBJECT,
                        required = ["x", "y", "z", "q1", "q2", "q3", "q4", "grip"],
                        properties = {
                            "x": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "y": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "z": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "q1": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "q2": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "q3": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "q4": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                            "grip": genai.types.Schema(
                                type = genai.types.Type.NUMBER,
                            ),
                        },
                    ),
                ),
            },
        ),
    )
else:
    raise NotImplementedError(f"representation={representation} not in ['kat', 'gemini'].")



# get each demo and process it 
img_start_list, depth_start_list, gripper_states_list = [], [], []
for expt_name in expt_name_list:
    # process each demo
    img_start, depth_start, gripper_states = process_demo(expt_name, gripper_state_fn, N, path_expt_kat)

    # resize to 480x480, hard-coded by the original KAT repo
    resized_img = cv2.resize(img_start, (480, 480))
    cv2.imwrite(os.path.join(path_expt_kat, f'rgb_{expt_name}.jpg'), cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR))
    resized_depth = cv2.resize(depth_start, (480, 480), interpolation=cv2.INTER_NEAREST)
    np.save(os.path.join(path_expt_kat, f'depth_{expt_name}.npy'), resized_depth)
    
    # append to list for each demo
    img_start_list.append(img_start_list)
    depth_start_list.append(depth_start)
    gripper_states_list.append(gripper_states)




# capture target 
pipeline, align, _, intrinsics_depth = init_realsense()
instructions = 'press Esc to exit and continue'
cv2.namedWindow(instructions, cv2.WINDOW_NORMAL)
cv2.resizeWindow(instructions, 1280, 480)  # Set window size

while True:    
    rgb, depth = realsense_capture_rgbd(pipeline, align)
    if rgb is None or depth is None:
        continue
    cv2.imshow(instructions, cv2.cvtColor(plot_rgbd(rgb, depth), cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(1)    
    if key == 27:   # Escape key (27) - Exit loop
        break
cv2.destroyAllWindows()
pipeline.stop()

# resize to 480x480, hard-coded by the original KAT repo
resized_img = cv2.resize(rgb, (480, 480))
cv2.imwrite(os.path.join(path_expt_kat, f'rgb_target.jpg'), cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR))
resized_depth = cv2.resize(depth, (480, 480), interpolation=cv2.INTER_NEAREST)
np.save(os.path.join(path_expt_kat, f'depth_target.npy'), resized_depth)



# Original work finds correspondences between a pair of starting images from the captured demos.
# This only works if you have at least two demo.
# We will find correspondence between the target image and the starting image from the first demo.
# This makes it work also for when there is only one demo and doesn't change very much of anything.
patches_xy, desc1, descriptor_vectors, num_patches = extract_descriptors(
    os.path.join(path_expt_kat, f'rgb_target.jpg'), 
    os.path.join(path_expt_kat, f'rgb_{expt_name_list[0]}.jpg'), 
    num_pairs=K, load_size = 480
)



# get keypoints for the demos
keypoints_list = []
for expt_name in expt_name_list:
    # path
    path_rgb = os.path.join(path_expt_kat, f'rgb_{expt_name}.jpg')
    path_depth = os.path.join(path_expt_kat, f'depth_{expt_name}.npy')

    # load
    img, _, _, _ = load_rgb(path_rgb)
    depth = load_depth(path_depth)

    # correspondence
    map3 = extract_desc_maps(path_rgb)
    cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

    # project
    pts2d = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                      np.asarray(cs_ys_list, dtype=np.float64)], axis=1)
    pts_3d, _ = keypoints_to_3d(pts2d, depth, intrinsics_depth)
    keypoints_list.append(pts_3d)
    keypoints = pts_3d
    non_nan_keypoints = keypoints[~np.isnan(keypoints).any(axis=1)]

    # plot
    img_match = get_annotated_img(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), non_nan_keypoints[:, 0:2])
    cv2.imwrite(os.path.join(path_expt_kat, f'match_{expt_name}.jpg'), img_match)



# do the same for target 
# path
path_rgb = os.path.join(path_expt_kat, 'rgb_target.jpg')
path_depth = os.path.join(path_expt_kat, 'depth_target.npy')

# load
img, _, _, _ = load_rgb(path_rgb)
depth = load_depth(path_depth)

# correspondence
map3 = extract_desc_maps(path_rgb)
cs_ys_list, cs_xs_list = extract_descriptor_nn(descriptor_vectors, map3[0], num_patches, False)

# project
pts2d = np.stack([np.asarray(cs_xs_list, dtype=np.float64),
                    np.asarray(cs_ys_list, dtype=np.float64)], axis=1)
keypoints_target, _ = keypoints_to_3d(pts2d, depth, intrinsics_depth)
non_nan_keypoints_target = keypoints_target[~np.isnan(keypoints_target).any(axis=1)]

# plot
img_match = get_annotated_img(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), non_nan_keypoints_target[:, 0:2])
cv2.imwrite(os.path.join(path_expt_kat, 'match_target.jpg'), img_match)



# format gemini inputs
for i in range(len(expt_name_list)):
    demo_str = f"INPUTS: \n{keypoints_list[i]} \nOUTPUTS: \n{gripper_states_list[i]}\n\n"
    prompt += demo_str

prompt += f"""
The new input is as follows.\nINPUTS:\n{keypoints_target}\nNow give me the OUTPUT corresponding to this new input.
"""

# save prompt
with open(os.path.join(path_expt_kat, "prompt.txt"), "w") as f:
    f.write(prompt)


# gemini content
contents = [    
    genai.types.Content(
        role="user",
        parts=[
            genai.types.Part.from_text(text=prompt),
        ],
    )
]



# send to gemini
client = genai.Client(api_key=GEMINI_API_KEY)

response_tasks = client.models.generate_content(model=model, contents=contents, config=generate_content_config)
output_actions = response_tasks.parsed

# format actions
action_list = []
for a in output_actions['OUTPUTS']:
    action = format_action_fn(a)
    action_list.append(action)

# save as pkl
with open(os.path.join(path_expt_kat, 'action_list.pkl'), 'wb') as f:
    pickle.dump(action_list, f)

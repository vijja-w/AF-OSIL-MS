import matplotlib
matplotlib.use('TkAgg')

import os
import io
import time
import math
import json
import pickle
import base64
import textwrap

import cv2
import numpy as np
from PIL import Image
import supervision as sv
from moviepy import VideoFileClip

from google.genai import types
from google import genai
from google.genai.types import FileState

from utils.general import load_rgb
from utils.plotting import get_annotated_img
from utils.pose import T_to_R_t
from utils.correspondence import mask_to_grid_keypoints


def time_to_seconds(time_str):
    minutes, seconds = map(int, time_str.split(':'))
    return (minutes * 60) + seconds

def t_range_str_to_s(t_range_str):
    start_time_str, end_time_str = t_range_str.split('-')
    t_start_s = time_to_seconds(start_time_str)
    t_end_s = time_to_seconds(end_time_str)
    return t_start_s, t_end_s

def get_gripper_states(path_demo, recording_rate):
    t_period = 1 / recording_rate

    # load raw.pkl demo file
    with open(path_demo, "rb") as f:
        transitions = pickle.load(f)

    prev_pos = None
    current_t = 0.0
    last_logged_second = -1

    gripper_states = []
    for transition in transitions:
        current_second = int(current_t)
        if current_second != last_logged_second:
            gripper_width = transition['observations']['state']['gripper_pos'][0]
            R, t = T_to_R_t(transition['observations']['state']['tcp_pose'])
            x, y, z = t

            if prev_pos is not None:
                dx = x - prev_pos[0]
                dy = y - prev_pos[1]
                dz = z - prev_pos[2]

            else:
                dx = dy = dz = 0.0
            gripper_speed = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2) / 1.0  # speed in units/sec
            gripper_states.append({
                'seconds': current_second,
                'gripper_width': gripper_width,
                'gripper_speed': round(gripper_speed, 3),
                'gripper_vel_x': round(dx, 3),
                'gripper_vel_y': round(dy, 3),
                'gripper_vel_z': round(dz, 3),
            })

            prev_pos = (x, y, z)
            last_logged_second = current_second
        current_t += t_period
    return gripper_states

def parse_json(json_output: str):
    # Parsing out the markdown fencing
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i + 1:])  # Remove everything before "```json"
            json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
            break  # Exit the loop once "```json" is found
    return json_output


def parse_segmentation_masks(
        response_str: str, *, img_height: int, img_width: int
):

    items = json.loads(parse_json(response_str))
    if len(items) > 1:
        labels = [i['label'] for i in items]
        print(f"Gemini returned more than one mask in the segmentation list: {labels}")
        print(f"using the last one: {labels[-1]}")
    item = items[-1]

    png_str = item["mask"]
    if not png_str.startswith("data:image/png;base64,"):
        raise ValueError(f"segmentation error - Invalid mask")

    png_str = png_str.removeprefix("data:image/png;base64,")
    png_str = base64.b64decode(png_str)
    bbox = item["box_2d"]

    abs_y0 = int(bbox[0] / 1000 * img_height)
    abs_x0 = int(bbox[1] / 1000 * img_width)
    abs_y1 = int(bbox[2] / 1000 * img_height)
    abs_x1 = int(bbox[3] / 1000 * img_width)
    if abs_y0 >= abs_y1 or abs_x0 >= abs_x1:
        raise ValueError(f"Gemini segmentation error - Invalid bounding box {item['box_2d']}")

    mask = Image.open(io.BytesIO(png_str))
    bbox_height = abs_y1 - abs_y0
    bbox_width = abs_x1 - abs_x0
    if bbox_height < 1 or bbox_width < 1:
        raise ValueError(f"Gemini segmentation error - Invalid bounding box: bbox height or width < 1")

    mask = mask.resize((bbox_width, bbox_height), resample=Image.Resampling.BILINEAR)
    np_mask = np.zeros((img_height, img_width), dtype=np.uint8)
    np_mask[abs_y0:abs_y1, abs_x0:abs_x1] = mask

    bbox_abs = [abs_y0, abs_x0, abs_y1, abs_x1]
    return bbox_abs, np_mask



GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")   # set gemini api key as env variable

# parameters
# load expt config
with open("expt_config.json") as f:
    expt_config = json.load(f)
expt_name = expt_config['expt_name']

recording_rate = 10
t_period = 1 / recording_rate

grid_shape = (20, 20)  # for generating source keypoint grid
min_required_keypoints = 10  # for generating source keypoint grid
max_seg_fails = 10      # for segmentation

# paths
path_folder = os.path.join('expt', expt_name)
path_demo = os.path.join(path_folder, 'demo', 'raw.pkl')
path_vid = os.path.join(path_folder, 'demo', 'vid.mp4')
path_task_decomposition = os.path.join(path_folder, 'task_decomposition.json')

# Check subtask folders don't exist:
for entry in os.listdir(path_folder):
    full_path = os.path.join(path_folder, entry)
    if os.path.isdir(full_path) and entry.startswith('subtask'):
        raise RuntimeError(
            f"There must be no directory beginning with 'subtask' in the experiment's folder. '{entry}' found."
        )

# get gemini client
model = "gemini-2.5-pro"
client = genai.Client(api_key=GEMINI_API_KEY)

# Task Decomposition ---------------------------------------------------------------------------------------------------
# get gripper states
gripper_states = get_gripper_states(path_demo, recording_rate)

# upload video
uploaded_video = client.files.upload(file=path_vid)

# check uploaded file is ready
state_file_active = FileState('ACTIVE')
while True:
    f = client.files.get(name=uploaded_video.name)
    if f.state == state_file_active:
        break
    else:
        print('uploaded video not yet ready, waiting...')
        time.sleep(1)
print('')

# Intention Timestamps + Gripper States → Tasks ------------------------------------------------------------------------
print('Decomposing demo into subtasks...')

prompt_tasks = f"""
Context:
- This is the point of view of a wrist camera of a robot gripper. The fingers are at the bottom of the frame.
- The robot's goal is to perform simple primitive tasks like picking, placing, or pressing.

sensor readings:
{gripper_states}

The robot's behavior is generated by calling the function `do_task(visual_target, waypoints)`. Your objective is to decompose the video into a sequence of these calls.

## Function Definitions
- `do_task(visual_target, waypoints)`: Can only do one primitive task (pick, place, press). It cannot do "pick and place" in a single call.
- `align_gripper_to(visual_target)`: The robot aligns its gripper (and any object it's holding) with the specified `visual_target`.
- `execute_stored_waypoints()`: The robot blindly executes movements relative to its current pose.
- `pullback()`: The robot blindly disengages after the task.

## How to Determine the 'visual_target' for each task
It is critical that you correctly identify the 'visual_target'. Use the gripper state and motion to determine the task type.

- **For a PICK task:**
    - **Behavior:** The robot starts with an open gripper, moves towards a stationary object, closes its gripper on it, and lifts it.
    - **Sensor Clue:** `gripper_width` will change from a large value to a small value.
    - **`visual_target`:** The visual target is the **object being picked up**.

- **For a PLACE task:**
    - **Behavior:** The robot starts while already holding an object (closed gripper), moves towards a destination, and opens its gripper to release the object.
    - **Sensor Clue:** `gripper_width` will change from a small value to a large value.
    - **`visual_target`:** The visual target is the **destination where the object is being placed** (e.g., "the blue block", "the wooden surface"), NOT the object being held.

## Important constraints:
- Each `do_task` call must be a single primitive action. "Pick and place" must be two separate calls.
- The timestamp ranges must not overlap.
- The `visual_target` must be chosen according to the Pick/Place logic defined above. This is the most important rule.

## Your objective:
Decompose the robot's behaviour into `do_task` calls. For each call, provide the `visual_target`, timestamp ranges for each phase, and your reasoning, paying close attention to the sensor readings to justify the task type and your choice of `visual_target`.
"""


contents = [
    uploaded_video,
    types.Content(
        role="user",
        parts=[
            types.Part.from_text(text=prompt_tasks),
        ],
    )
]

generate_content_config = types.GenerateContentConfig(
    temperature=0,
    top_p=1,
    thinking_config = types.ThinkingConfig(
                thinking_budget=24576,
            ),
    response_mime_type="application/json",
    response_schema=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        required=["do_task calls", "Reasoning"],
        properties={
            "do_task calls": genai.types.Schema(
                type=genai.types.Type.ARRAY,
                items=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    required=["visual_target", "align_gripper_to timestamp", "execute_stored_waypoints timestamp",
                              "pullback timestamp", "Reasoning"],
                    properties={
                        "visual_target": genai.types.Schema(
                            type=genai.types.Type.STRING,
                        ),
                        "align_gripper_to timestamp": genai.types.Schema(
                            type=genai.types.Type.STRING,
                        ),
                        "execute_stored_waypoints timestamp": genai.types.Schema(
                            type=genai.types.Type.STRING,
                        ),
                        "pullback timestamp": genai.types.Schema(
                            type=genai.types.Type.STRING,
                        ),
                        "Reasoning": genai.types.Schema(
                            type=genai.types.Type.STRING,
                        ),
                    },
                ),
            ),
            "Reasoning": genai.types.Schema(
                type=genai.types.Type.STRING,
            ),
        },
    ),
)

response_tasks = client.models.generate_content(model=model, contents=contents, config=generate_content_config)
task_decomposition = response_tasks.parsed

# print decomposition
print('Task decomposition')
for i, task in enumerate(task_decomposition['do_task calls']):
    print(f'task {i + 1} -----------------------------------------------------')
    for k, v in task.items():
        print(k)
        print(textwrap.fill(v, width=150))
        print('')
    print('')
print(task_decomposition['Reasoning'])

# delete uploaded video
client.files.delete(name=f.name)

# load raw.pkl demo file
with open(path_demo, "rb") as f:
    transitions = pickle.load(f)

t2index = {}
current_t, last_logged_second = 0.0, -1
for i, transition in enumerate(transitions):
    current_second = int(current_t)
    if current_second != last_logged_second:
        t2index[current_second] = i
        last_logged_second = current_second
    current_t += t_period

# saved task_decomposition
with open(path_task_decomposition, 'w') as f:
    json.dump(task_decomposition, f, indent=4)

# save indices
for index_subtask in range(len(task_decomposition['do_task calls'])):
    # paths
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_index_decomposition = os.path.join(path_subtask, 'indices_decomposition.json')
    path_vid_vs = os.path.join(path_subtask, 'video_vs.mp4')
    path_vid_ol = os.path.join(path_subtask, 'video_ol.mp4')

    # make subtask directory
    os.makedirs(path_subtask, exist_ok=True)

    # actions stuff
    subtask = task_decomposition['do_task calls'][index_subtask]
    t_range_vs = subtask['align_gripper_to timestamp']
    t_range_ol = subtask['execute_stored_waypoints timestamp']
    t_range_pb = subtask['pullback timestamp']
    source_object_description = subtask['visual_target']

    # visual servo times
    t_start_vs, t_end_vs = t_range_str_to_s(t_range_vs)

    # open loop times
    t_start_ol = t_end_vs
    try:
        # by default use ending time of pullback as end time for open loop
        _, t_end_pb = t_range_str_to_s(t_range_pb)
        t_end_ol = t_end_pb
    except ValueError:
        # if t_range_pb doesn't work, eg. it's empty, use t_range_ol instead
        _, t_end_ol = t_range_str_to_s(t_range_ol)

    # convert to index
    index_start_vs = t2index[t_start_vs]  # actually the start t
    index_end_vs = t2index[t_end_vs]  # actually the end t

    index_start_ol = t2index[t_end_vs]  # use the same end t as above
    index_end_ol = t2index[t_end_ol]

    # save decomposition indices
    indices_decomposition = {
        'index_start_vs': index_start_vs,
        'index_end_vs': index_end_vs,
        'index_start_ol': index_start_ol,
        'index_end_ol': index_end_ol,
    }
    with open(path_index_decomposition, 'w') as f:
        json.dump(indices_decomposition, f, indent=4)

    # save visual servo video
    clip = VideoFileClip(path_vid).subclipped(t_start_vs, t_end_vs)
    clip.write_videofile(path_vid_vs, codec="libx264", audio_codec="aac")

    # save open loop video
    clip = VideoFileClip(path_vid).subclipped(t_start_ol, t_end_ol)
    clip.write_videofile(path_vid_ol, codec="libx264", audio_codec="aac")



# keyframes ------------------------------------------------------------------------------------------------------------
rgb_list = [transitions[i]['observations']['images']['wrist2'] for i in range(len(transitions))]
d_list = [transitions[i]['observations']['images']['wrist2_depth'] for i in range(len(transitions))]

model = "gemini-2.5-pro"
# Loop through each subtask
for index_subtask in range(len(task_decomposition['do_task calls'])):

    # paths
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_keypoints_task = os.path.join(path_subtask, 'keypoints_task.json')
    path_mask_source = os.path.join(path_subtask, 'mask_source.npy')
    path_subtask_indices = os.path.join(path_subtask, 'subtask_indices.json')
    path_actions = os.path.join(path_subtask, 'actions.json')
    path_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')
    path_index_decomposition = os.path.join(path_subtask, 'indices_decomposition.json')
    path_vid_vs = os.path.join(path_subtask, 'video_vs.mp4')
    path_index_keyframe = os.path.join(path_subtask, 'index_keyframe.json')

    # load decomposition indices
    with open(path_index_decomposition, 'r') as f:
        indices_decomposition = json.load(f)
    index_start_vs = indices_decomposition['index_start_vs']
    index_end_vs = indices_decomposition['index_end_vs']
    index_start_ol = indices_decomposition['index_start_ol']
    index_end_ol = indices_decomposition['index_end_ol']

    # subtask decomposition information
    subtask = task_decomposition['do_task calls'][index_subtask]
    source_object_description = subtask['visual_target']

    # rgb and d for visual servo phase of this subtask
    rgb_list_vs = [rgb_list[i] for i in range(index_start_vs, index_end_vs)]
    d_list_vs = [d_list[i] for i in range(index_start_vs, index_end_vs)]

    # t2index for this subtask
    t2index_subtask = {}
    current_t, last_logged_second = 0.0, -1
    for i, _ in enumerate(rgb_list_vs):
        current_second = int(current_t)
        if current_second != last_logged_second:
            t2index_subtask[current_second] = i
            last_logged_second = current_second
        current_t += t_period

    # upload video
    uploaded_video = client.files.upload(file=path_vid_vs)

    # check uploaded file is ready
    state_file_active = FileState('ACTIVE')
    while True:
        f = client.files.get(name=uploaded_video.name)
        if f.state == state_file_active:
            break
        else:
            print('uploaded video not yet ready, waiting...')
            time.sleep(1)
    print('')

    prompt_keyframe = f"""
    Context:
    - This is the point of view of a wrist camera of a robot gripper.
    - The robot itself is not in view.
    - The fingers of the gripper are at the bottom of the frame, seen as two black pads.
    - The robot gripper may potentially be gripping and holding something.
    - Ignore all information about the object the gripper is gripping (if any) focus only on the visual target.

    Visual Target: {source_object_description}

    Select the timestamp where the entire silhouette (outer contour) of the visual target is fully visible within the frame,
    with no part cropped by the image boundaries. Among such timestamps, choose the one where the target is least occluded
    by other objects. Prefer the timestamp where the target
    is as centered as possible in the frame, with the largest overall margin of space between its silhouette and both
    the image edges and any occluding objects.

    Give timestamps in the format 'MM:SS'
    """

    contents = [
        uploaded_video,
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt_keyframe),
            ],
        )
    ]

    generate_content_config = types.GenerateContentConfig(
        temperature=0,
        top_p=1,
        thinking_config=types.ThinkingConfig(
            thinking_budget=24576,
        ),
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type=genai.types.Type.OBJECT,
            required=[
                "timestamp",
                "reasoning",
            ],
            properties={
                "timestamp": genai.types.Schema(
                    type=genai.types.Type.STRING,
                ),
                "reasoning": genai.types.Schema(
                    type=genai.types.Type.STRING,
                ),
            },
        ),
    )

    print('')
    print(f'obtaining keyframe for subtask {index_subtask + 1}')
    response_keyframes = client.models.generate_content(model=model, contents=contents, config=generate_content_config)
    parsed = response_keyframes.parsed
    client.files.delete(name=f.name)
    print(f'response: {parsed}')

    index_keyframe = index_start_vs + t2index_subtask[time_to_seconds(parsed[f'timestamp'])]

    # save keyframe index
    with open(path_index_keyframe, 'w') as f:
        json.dump({'index_keyframe': index_keyframe}, f, indent=4)

    # save source rgb
    img_source = rgb_list[index_keyframe]
    cv2.imwrite(os.path.join(path_subtask, "source.jpg"), cv2.cvtColor(img_source, cv2.COLOR_RGB2BGR))

    # save source depth
    img_depth = d_list[index_keyframe]
    np.save(os.path.join(path_subtask, "source_depth.npy"), img_depth)

    # decomposition indices
    index_end_ol = indices_decomposition['index_end_ol']

    # save openloop actions
    actions_dict = {
        'pose': [transitions[i]['observations']['state']['tcp_pose'].tolist() for i in
                 range(index_keyframe, index_end_ol)],
        'gripper_pose': [transitions[i]['observations']['state']['gripper_pos'].tolist() for i in
                         range(index_keyframe, index_end_ol)],
    }
    with open(path_actions, 'w') as f:
        json.dump(actions_dict, f, indent=4)



# Keypoints ------------------------------------------------------------------------------------------------------------
# loop through for each task
plots = []
model = "gemini-2.5-flash"
for index_subtask in range(len(task_decomposition['do_task calls'])):
    print(f'obtaining keypoints for subtask {index_subtask + 1}')

    # paths
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_keypoints_task = os.path.join(path_subtask, 'keypoints_task.json')
    path_mask_source = os.path.join(path_subtask, 'mask_source.npy')
    path_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')
    path_img_source = os.path.join(path_subtask, 'source.jpg')

    img_source, img_source_pil, w, h = load_rgb(path_img_source)

    # subtask decomposition information
    subtask = task_decomposition['do_task calls'][index_subtask]
    source_object_description = subtask['visual_target']

    with open(path_img_source, 'rb') as f:
        image_bytes = f.read()

    # prompt
    prompt_keypoint = f"Give the segmentation masks for the {source_object_description}"
    print(prompt_keypoint)

    # format gemini inputs
    contents = [
        types.Part.from_bytes(
            data=image_bytes,
            mime_type='image/jpeg',
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=prompt_keypoint),
            ],
        ),
    ]
    generate_content_config = types.GenerateContentConfig(
        temperature=0,
        top_p=1,
        thinking_config=types.ThinkingConfig(
            thinking_budget=0,
        ),
        response_mime_type="text/plain",
    )

    # Try again if fails
    fail_counter = 0
    while True:
        if fail_counter >= max_seg_fails:
            raise ValueError(f'Segmentation failed too many times on subtask {index_subtask+1}.')
        try:
            # get response
            response_keypoints = client.models.generate_content(model=model, contents=contents, config=generate_content_config)

            # process response
            bbox_abs, mask = parse_segmentation_masks(response_keypoints.text, img_height=h, img_width=w)
        except Exception as e:
            print(e)
            fail_counter += 1
            print(f'Segmentation failed {fail_counter} for subtask {index_subtask+1}. Retrying...')
            continue
        break

    # save source mask
    mask_source = np.where(mask == 255, 1.0, 0.0)
    np.save(path_mask_source, mask_source)

    # get grid of keypoints
    keypoints_source_grid = mask_to_grid_keypoints(mask_source, grid_shape, min_required_keypoints,
                                                   print_keypoints=False)

    # save source keypoint grid
    keypoints_source_grid_dict = {'keypoints': keypoints_source_grid.tolist()}
    with open(path_keypoints_source_grid, "w") as f:
        json.dump(keypoints_source_grid_dict, f, indent=4)

    # plot source mask and keypoint grid
    img_source_mask = get_annotated_img(img_source, None, mask_source)
    img_keypoint_grid = get_annotated_img(img_source, keypoints_source_grid)

    # save
    cv2.imwrite(os.path.join(path_subtask, 'source_mask.jpg'), cv2.cvtColor(img_source_mask, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(path_subtask, 'source_grid.jpg'), cv2.cvtColor(img_keypoint_grid, cv2.COLOR_RGB2BGR))

    # for visualisation
    plots.append(img_source_mask)
    plots.append(img_keypoint_grid)

# visualise
for plot in plots:
    sv.plot_image(image=cv2.cvtColor(plot, cv2.COLOR_RGB2BGR), size=(5, 5))

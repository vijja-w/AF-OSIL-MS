import os
import json

import cv2
import numpy as np
import supervision as sv

from utils.general import load_rgb
from utils.apps import select_keypoint_app, process_raw_demo
from utils.easy_models import EasySAM2
from utils.plotting import get_annotated_img
from utils.correspondence import mask_to_grid_keypoints


# parameters
grid_shape = (20, 20)               # for generating source keypoint grid
min_required_keypoints = 10         # for generating source keypoint grid

# plot
visualise_plots = True
save_plots = True



# load expt config
with open("expt_config.json") as f:
    expt_config = json.load(f)
expt_name = expt_config['expt_name']

# paths
path_folder = os.path.join('expt', expt_name)
path_demo = os.path.join(path_folder, 'demo', 'raw.pkl')

# load sam2
sam2 = EasySAM2()



# label raw.pkl demo
labeled_pairs, transitions = process_raw_demo(path_demo)
print("Labeled frame pairs:", labeled_pairs)


for index_subtask, (index_start, index_end) in labeled_pairs.items():        
    # make sure ordering is correct
    index_start, index_end = min(index_start, index_end), max(index_start, index_end)
    
    # paths
    path_subtask = os.path.join(path_folder, f'subtask_{index_subtask}')
    path_keypoints_task = os.path.join(path_subtask, 'keypoints_task.json')
    path_mask_source = os.path.join(path_subtask, 'mask_source.npy')
    path_subtask_indices = os.path.join(path_subtask, 'subtask_indices.json')
    path_actions = os.path.join(path_subtask, 'actions.json')
    path_keypoints_source_grid = os.path.join(path_subtask, 'keypoints_source_grid.json')

    # create subtask directory
    os.makedirs(path_subtask, exist_ok=True)

    # get labelled frames
    frame = transitions[index_start]['observations']['images']

    # save rgb       
    img_rgb = frame['wrist2']    
    cv2.imwrite(os.path.join(path_subtask, "source.jpg"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    # save depth
    img_depth = frame['wrist2_depth']
    np.save(os.path.join(path_subtask, "source_depth.npy"), img_depth)

    # save subtask index_start and index_end
    subtask_indices = {'start': index_start, 'end': index_end}
    with open(path_subtask_indices, "w") as f:
        json.dump(subtask_indices, f, indent=4)

    actions_dict = {
        'pose': [transitions[i]['observations']['state']['tcp_pose'].tolist() for i in range(index_start, index_end)],
        'gripper_pose': [transitions[i]['observations']['state']['gripper_pos'].tolist() for i in range(index_start, index_end)],
    }
    with open(path_actions, "w") as f:
        json.dump(actions_dict, f, indent=4)


    # load saved source image
    img_source, img_source_pil, w, h = load_rgb(os.path.join(path_subtask, 'source.jpg'))

    # load saved keypoints if they exist
    if os.path.exists(path_keypoints_task):
        with open(path_keypoints_task, "r") as f:
            keypoints_task_dict = json.load(f)
    else:
        keypoints_task_dict = {'keypoints': []}

    
    # keypoint selection app
    keypoints_task = keypoints_task_dict['keypoints']
    keypoints_task = select_keypoint_app(img_source, keypoints_task)

    # save selected keypoints
    keypoints_task_dict = {'keypoints': keypoints_task}
    with open(path_keypoints_task, "w") as f:
        json.dump(keypoints_task_dict, f, indent=4)

    # get source keypoint grid
    mask_source = sam2.mask(img_source, keypoints_task)

    # save source mask
    np.save(path_mask_source, mask_source)

    # get grid of keypoints
    keypoints_source_grid = mask_to_grid_keypoints(mask_source, grid_shape, min_required_keypoints, print_keypoints=False)

    # save source keypoint grid
    keypoints_source_grid_dict = {'keypoints': keypoints_source_grid.tolist()}
    with open(path_keypoints_source_grid, "w") as f:
        json.dump(keypoints_source_grid_dict, f, indent=4)

    # plot source mask and keypoint grid    
    img_annotated = get_annotated_img(img_source, keypoints_source_grid, mask_source)
    if visualise_plots:
        sv.plot_image(image=cv2.cvtColor(img_annotated, cv2.COLOR_RGB2BGR), size=(5, 5))
    if save_plots:
        cv2.imwrite(os.path.join(path_subtask, 'source_mask.jpg'), cv2.cvtColor(img_annotated, cv2.COLOR_RGB2BGR))

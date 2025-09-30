# Annotation-Free One-Shot Imitation Learning for Multi-Step Manipulation Tasks

[[Paper](https://arxiv.org/abs/2509.24972)] [[Video](https://drive.google.com/file/d/1xGBSycyl2N1IvkcQ3FGv0PtU8pFyr4oG/view)]



## Set Up
Use Python 3.10

Install requirements
```
pip install -r requirements.txt
```

### Optional
To use ASpanFormer download the checkpoints from [[here](https://drive.google.com/file/d/1eavM9dTkw9nbc-JqlVVfGPU5UvTTfc6k/view)]
and put `indoor.ckpt` and `outdoor.ckpt` into `/aspanformer/checkpoints`


## How to use

### Set up
Do initial hand-eye calibration to get camera pose relative to end effector pose.

`0_hand_eye_calibration.py` - Run to do hand-eye calibration.

### Create Experiment
Create the expt_config file and the experiment's folder in the `expt` directory.

`1_create_expt.py` - Set `<expt_name>` in the file and run to create expt folder.

### Capture Demo
To use MujocoAR on phone (download this from app store) run
`2_teleop_phone.py`

To use kinesthetically move robot around and capture demo run:

`2p1_teleop_k_server.py` to set up webserver which allows phone to start/end recording and open/close gripper.

`2p2_teleop_k_run.py` to start the process.

### Process Demo
To automatically process the demo captured run:
`3_process_demo_auto.py`

To manually process the demo captured run:
`3_process_demo_manual.py`

### Execute 
Execute the processed demo by running `4_execute.py`


### Useful Scripts
`get_pose.py` - get current end-effector pose (useful for defining corner pose for hand-eye calibration)

`go_home.py` - move robot to a pre-defined home pose.

`free_move.py` - put robot into 'free-move'/'gravity-compensation' mode. 

`vram.py` - get peak vram for running each method.

`comparisons.py` - get peak vram for running each method.



# Baselines
## KAT / GEMINI
### Capture Demos
Capture multiple demos as separate experiments and note down the experiment names by running
`1_create_expt.py`  to create experiment.

Then `2_teleop_phone.py` or `2p1_teleop_k_server.py` and `2p2_teleop_k_run.py` to capture demo.

### Process Demos
Go inside the `kat_process_demo.py` file.

Set the `expt_name_list`, which is a list of experiment names from the previous step. 

Set `kat_expt_name`, as the place to save the results of the processed demo.

Set the `representation` in this file to either `kat` or `gemini`. 

For gemini also set the `task_description`.

Run `kat_process_demo.py`

### Execute
Go inside the `kat_execute.py` file.

Set `kat_expt_name` to match the previous step.

Execute the processed demo by running `kat_execute.py`



## DINOBot / ODIL

### Capture Demos
As before capture a single demo by running `1_create_expt.py`  to create experiment.

Then run `2_teleop_phone.py` or `2p1_teleop_k_server.py` and `2p2_teleop_k_run.py` to capture demo.

### Process Demos
To manually process the demo captured run:
`3_process_demo_manual.py`

### Execute
Execute the processed demo by running `dinobot_execute.py` or `odil_execute.py`.



# Sources
- SAM2 - [[GitHub](https://github.com/facebookresearch/sam2)]
- Aspanformer - [[GitHub](https://github.com/apple/ml-aspanformer)]
- DINOv2 - [[GitHub](https://github.com/facebookresearch/dinov2)]
- CleanDIFT - [[GitHub](https://github.com/CompVis/cleandift)]
- PerceptionEncoder - [[GitHub](https://github.com/facebookresearch/perception_models)]
- KAT - [[Colab](https://colab.research.google.com/drive/1ZxZDahvLBE2EGo8_98Lk0Zr8IvUIDjMc?usp=sharing)]
- DINOBot - [[GitHub](https://gist.github.com/normandipalo/fbc21f23606fbe3d407e22c363cb134e)]
- a Best Buddies Nearest Neighbours - [[GitHub](https://github.com/normandipalo/dino-vit-features/blob/main/keypoint_utils.py)]
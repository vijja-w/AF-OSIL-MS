import os
import json


# parameters
expt_name = 'expt_name'

# create directories
path_folder = os.path.join('expt', expt_name)
if os.path.exists(path_folder):
    raise FileExistsError(f"expt with name '{expt_name}' already exists.")
os.makedirs(os.path.join(path_folder, 'demo'))
os.makedirs(os.path.join(path_folder, 'figures'))

# create expt config
expt_config = {
    'expt_name': expt_name,
}

# save expt config
with open("expt_config.json", "w") as f:
    json.dump(expt_config, f, indent=4)

# save current subtask dict
with open(os.path.join(path_folder, "current_subtask.json"), "w") as f:
    json.dump({'current_subtask_index': 0}, f, indent=4)

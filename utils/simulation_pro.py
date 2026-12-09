import os
import json
import random
import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import truncnorm
import model_pro as model
import task

# ============================================================
# 1. Model Configurations
# ============================================================

model_configs = {}
for variant, (map_free, inference, arbitration, exploration) in model.model_variants.items():
    model_type = model.validate_model_config(map_free, inference, arbitration, exploration)
    model_configs[model_type] = {
        "variant": variant,
        "map_free": map_free,
        "inference": inference,
        "arbitration": arbitration,
        "exploration": exploration,
        "parameters": model.get_free_parameters(variant)
    }

def get_model_config(model_type):
    if model_type not in model_configs:
        raise ValueError(f"Unknown model type '{model_type}'.")
    return model_configs[model_type].copy()

# parameter ranges 
# beta is sampled below
parameter_ranges = {
    "sigma": [4, 6, 8, 10, 12],
    "K": [0.05, 0.20, 0.35, 0.55, 0.80],
    "w_map": np.arange(0.1, 1, 0.2),
    "c": [0.2, 0.4, 0.6, 0.8, 1.0]
}

fixed_hazards = {
    "single": {
        "h_map": 0.0,
        "h_peak": 9 / 83
    },
    "double": {
        "h_map": 4.5 / 83,
        "h_peak": 4.5 / (83 - 4.5)
    }
}

def get_parameter_combinations(model_type):
    
    # beta is sampled not given
    parameter_names = [ name for name in model_configs[model_type]["parameters"] if name != "beta"]

    for name in parameter_names:
        if len(parameter_ranges[name]) == 0:
            raise ValueError(f"No parameter range has been defined for '{name}'.")

    combinations = [
        dict(zip(parameter_names, values))
        for values in product( *(parameter_ranges[name] for name in parameter_names))
    ]

    return combinations

# 100 samples per model
def sample_parameter_sets(model_type, seed = 1):
    parameter_combinations = get_parameter_combinations(model_type)
    names = [name for name in model_configs[model_type]["parameters"] if name != "beta"]
    rng = np.random.default_rng(seed)

    first, second = np.indices((5, 5)).reshape(2, 25)
    batches = []
    batch_offsets = [(0, 0), (1, 3), (2, 1), (3, 4), (4, 2), (0, 1)]

    for shift_third, shift_fourth in batch_offsets:
        third = (first + second + shift_third) % 5
        fourth = (first + 2 * second + shift_fourth) % 5
        levels = (first, second, third, fourth)[:len(names)]
        batch_ids = np.ravel_multi_index(levels, (5,) * len(names)) + 1
        batches.append(rng.permutation(batch_ids))

    grid_ids = np.concatenate(batches)

    repeat_counts = {}
    samples = []

    for parameter_set, grid_id in enumerate(grid_ids, start = 1):
        grid_id = int(grid_id)
        repeat_counts[grid_id] = repeat_counts.get(grid_id, 0) + 1

        samples.append({
            "grid_id": grid_id,
            "replicate": repeat_counts[grid_id],
            "parameters": parameter_combinations[grid_id - 1].copy()
        })

    return samples

# ============================================================
# 4. Generate Task
# ============================================================

def generate_tasks(seed):

    random.seed(seed)
    np.random.seed(seed)

    map_one, map_two, *_ = task.generate_unrelated_maps()

    map_info = {
        "map_one": map_one,
        "map_two": map_two
    }

    single_generator = task.make_choice_design_file(single = True)
    single_task_map_one = single_generator.make_choice_task(
        which_map = "map_one",
        map_info = map_info
    )

    single_task_map_two = single_generator.make_choice_task(
        which_map = "map_two",
        map_info = map_info
    )

    double_generator = task.make_choice_design_file(single = False)
    double_task = double_generator.make_choice_task(
        which_map = None,
        map_info = map_info
    )

    return map_info, single_task_map_one, single_task_map_two, double_task

# convert the map to angles for Bayesian inference
def convert_maps_to_angles(map_info, map_labels):
    n_monster = task.n_monster
    position_angles = (np.arange(n_monster) * 2.0 * np.pi / n_monster)
    monster_angles = np.empty((len(map_labels), n_monster), dtype=float)

    for map_idx, map_label in enumerate(map_labels):
        map_structure = map_info[map_label]
        for position, monster in enumerate(map_structure):
            monster_angles[map_idx, monster] = position_angles[position]

    return monster_angles


# ============================================================
# 5. Task Simulation
# ============================================================

def simulate_task(model_type, parameters, parameter_set, task_type, task_sequence, map_info, seed, single_map_label = None):
    config = get_model_config(model_type)

    h_map = fixed_hazards[task_type]["h_map"]
    h_peak = fixed_hazards[task_type]["h_peak"]

    # different choice seeds for the three tasks
    if task_type == "single":
        choice_seed = seed if single_map_label == "map_one" else seed + 1
        task_name = "choice task single ring_one" if single_map_label == "map_one" else "choice task single ring_two"
        map_labels = [single_map_label]
    else:
        choice_seed = seed + 2
        task_name = "choice task two context"
        map_labels = ["map_one", "map_two"]
    
    # set the random generator
    rng = np.random.default_rng(choice_seed)

    # get reward and map settings
    monster_angles = convert_maps_to_angles(map_info, map_labels)
    reward_matrix, _ = model.map_reward_matrix(monster_angles, n_peaks = model.n_peaks, kappa = 1.0)

    # simulation starts here
    rows = []

    use_decay_memory = config["map_free"] == "decay" or config["exploration"] == "reward_ucb"
    
    for blockID, block in enumerate(task_sequence, start = 1):
    
        # initialize decay
        if use_decay_memory:
            Q_values = model.initialize_decay(task.n_monster)

        if config["exploration"] == "reward_ucb":
            last_chosen = np.zeros(task.n_monster, dtype = int)

        if config["inference"] == "full_bayes":
            joint_prior = model.initialize_full_bayes(n_maps = len(map_labels), n_peaks = model.n_peaks)

        if config["arbitration"] == "pe_based":
            w_map = 0.5
        elif config["arbitration"] == "free_weights":
            w_map = parameters["w_map"]

        for trial in block:

            # compute values for the two options
            left_option = trial["left_choice"]
            right_option = trial["right_choice"]

            if config["map_free"] == "decay":
                mf_left_raw = Q_values[left_option]
                mf_right_raw = Q_values[right_option]
                V_mf_left = model.rescale_values(mf_left_raw)
                V_mf_right = model.rescale_values(mf_right_raw)
            else:
                mf_left_raw = np.nan
                mf_right_raw = np.nan
                V_mf_left = np.nan
                V_mf_right = np.nan

            if config["inference"] == "full_bayes":
                map_values = model.map_expected_values(joint_prior, reward_matrix)
                map_left_raw = map_values[left_option]
                map_right_raw = map_values[right_option]
                V_map_left = model.rescale_values(map_left_raw)
                V_map_right = model.rescale_values(map_right_raw)

                if config["map_free"] == "decay":
                    if config["arbitration"] == "entropy_based":
                        w_map = model.entropy_based_weight(joint_prior)
                    current_w_map = w_map
                    current_w_mf = 1.0 - current_w_map
                    V_left = model.combine_values(mf_left_raw, map_left_raw, w_map = current_w_map)
                    V_right = model.combine_values(mf_right_raw, map_right_raw, w_map = current_w_map)
                else:
                    current_w_mf = np.nan
                    current_w_map = np.nan
                    V_left = V_map_left
                    V_right = V_map_right

            else:
                V_map_left = np.nan
                V_map_right = np.nan
                current_w_mf = np.nan
                current_w_map = np.nan
                V_left = model.combine_values(mf_left_raw)
                V_right = model.combine_values(mf_right_raw)

            # generate choices
            bonus_left = 0.0
            bonus_right = 0.0
            if config["exploration"] == "map_ucb":
                bonus_left = model.map_information_gain(joint_prior, reward_matrix, left_option)
                bonus_right = model.map_information_gain(joint_prior, reward_matrix, right_option)
            elif config["exploration"] == "reward_ucb":
                bonus_left, bonus_right = model.reward_directed_scores(Q_values, left_option, right_option, last_chosen, trial["trialID"])

            p_left = model.softmax_choice(V_left, V_right, parameters["beta"], parameters.get("c", 0.0), bonus_left, bonus_right)
            choose_left = rng.random() < p_left

            # 0 = left, 1 = right
            model_choice = 0 if choose_left else 1

            if choose_left:
                chosen_option = left_option
                chosen_reward = trial["left_reward"]
            else:
                chosen_option = right_option
                chosen_reward = trial["right_reward"]

            row = {
                "model_type": model_type,
                "task_type": task_type, 
                "task": task_name, 
                "parameter_set": parameter_set,
                "seed": seed,
                "blockID": blockID,
                "trialID": trial["trialID"],

                "ring_label": trial["map"],
                "ring": map_info[trial["map"]], 
                "mu": trial["mu"],
                "peak_idx": trial["peak_idx"],
                "reward_dist": json.dumps(trial["reward_dist"]),

                "left_pos": trial["left_pos"],
                "right_pos": trial["right_pos"],
                "left_stim": trial["left_choice"],
                "right_stim": trial["right_choice"],
                "left_reward": trial["left_reward"],
                "right_reward": trial["right_reward"],

                "V_mf_left": V_mf_left,
                "V_mf_right": V_mf_right,
                "V_map_left": V_map_left,
                "V_map_right": V_map_right,

                "w_mf": current_w_mf,
                "w_map": current_w_map,

                "V_left": V_left,
                "V_right": V_right,

                "bonus_left": bonus_left,
                "bonus_right": bonus_right,

                "p_left": p_left,
                "choice": model_choice,
                "reward": chosen_reward
            }

            # add all parameter columns
            for name in list(parameter_ranges.keys()):
                if name not in row:
                    row[name] = np.nan

            for name, value in parameters.items():
                row[name] = value

            row["h_map"] = h_map if config["inference"] == "full_bayes" else np.nan
            row["h_peak"] = h_peak if config["inference"] == "full_bayes" else np.nan

            rows.append(row)

            # update decayed values after feedback
            if use_decay_memory:
                decay_result = model.decay_update(Q_values, chosen_option, chosen_reward, parameters["K"])
                Q_values = decay_result["Q_values"]
                rpe_mf = decay_result["rpe_mf"]

            # update reward-directed UCB info
            if config["exploration"] == "reward_ucb":
                last_chosen[chosen_option] = trial["trialID"]

            # update Bayesian beliefs after feedback
            if config["inference"] == "full_bayes":
                likelihood = model.full_Bayes_feedback_likelihood(chosen_reward, chosen_option, reward_matrix, sigma = parameters["sigma"])
                joint_posterior, _, _, _ = model.full_Bayes_compute_posterior(joint_prior, likelihood)

                row["joint_prior"] = json.dumps(joint_prior.tolist())
                row["joint_posterior"] = json.dumps(joint_posterior.tolist())
                joint_prior = model.full_Bayes_compute_prior(joint_posterior, h_map = h_map, h_peak = h_peak)

                if config["arbitration"] == "pe_based":
                    rpe_map = chosen_reward - map_values[chosen_option]
                    w_map = model.pe_based_weight(rpe_map, rpe_mf)

    return pd.DataFrame(rows)

# ============================================================
# 6. Run Simulation
# ============================================================

def run_model_simulation(model_type, seed, output_dir, parameter_set_ids = None):
    if model_type not in model_configs:
        raise ValueError(f"Unknown model type '{model_type}'.")

    # set up parameters
    selected = sample_parameter_sets(model_type, seed = seed)

    # stratified beta sampling within each batch of 25
    beta_rng = np.random.default_rng(seed + 100000)
    n_batches = len(selected) // 25
    beta_quantiles = np.concatenate([beta_rng.permutation((np.arange(25) + beta_rng.random(25)) / 25) for _ in range(n_batches)])
    beta_values = truncnorm.ppf(beta_quantiles, (1 - 4.4) / 1.7, (8 - 4.4) / 1.7, loc = 4.4, scale = 1.7)

    if parameter_set_ids is None:
        parameter_set_ids = range(1, len(selected) + 1)

    # set up output folders
    model_dir = os.path.join(output_dir, model_type)
    single_one_dir = os.path.join(model_dir, "single_map", "map_one")
    single_two_dir = os.path.join(model_dir, "single_map", "map_two")
    double_dir = os.path.join(model_dir, "double_map")

    os.makedirs(single_one_dir, exist_ok = True)
    os.makedirs(single_two_dir, exist_ok = True)
    os.makedirs(double_dir, exist_ok = True)

    # simulation loop
    for parameter_set in parameter_set_ids:
        selection = selected[parameter_set - 1]
        parameters = selection["parameters"].copy()
        parameters["beta"] = float(beta_values[parameter_set - 1])

        # one reproducible seed for each simulated dataset
        simulation_seed = seed + parameter_set - 1

        map_info, single_task_one, single_task_two, double_task = generate_tasks(simulation_seed)

        # single-map task: map one
        single_one_simulation = simulate_task(
            model_type = model_type,
            parameters = parameters,
            parameter_set = parameter_set,
            task_type = "single",
            task_sequence = single_task_one,
            map_info = map_info,
            seed = simulation_seed,
            single_map_label = "map_one"
        )

        # single-map task: map two
        single_two_simulation = simulate_task(
            model_type = model_type,
            parameters = parameters,
            parameter_set = parameter_set,
            task_type = "single",
            task_sequence = single_task_two,
            map_info = map_info,
            seed = simulation_seed,
            single_map_label = "map_two"
        )

        # double-map Task
        double_simulation = simulate_task(
            model_type = model_type,
            parameters = parameters,
            parameter_set = parameter_set,
            task_type = "double",
            task_sequence = double_task,
            map_info = map_info,
            seed = simulation_seed
        )

        # save results
        file_name_single_one = (
            f"{model_type}_"
            f"single_map_one_"
            f"parameter_set_{parameter_set:06d}"
        )

        file_name_single_two = (
            f"{model_type}_"
            f"single_map_two_"
            f"parameter_set_{parameter_set:06d}"
        )

        file_name_double = (
            f"{model_type}_"
            f"double_"
            f"parameter_set_{parameter_set:06d}"
        )

        single_one_simulation.to_csv(os.path.join(single_one_dir, file_name_single_one + ".csv"), index = False)
        single_two_simulation.to_csv(os.path.join(single_two_dir, file_name_single_two + ".csv"), index = False)
        double_simulation.to_csv(os.path.join(double_dir, file_name_double + ".csv"), index = False)

        # grid id = orignal parameter id, replicate = replication times 
        metadata = {
            "model_type": model_type,
            "parameter_set": parameter_set,
            "grid_id": selection["grid_id"],
            "replicate": selection["replicate"],
            "simulation_seed": simulation_seed,

            "parameters": {
                name: float(value)
                for name, value in parameters.items()
            },

            "map_info": {
                name: [
                    int(monster)
                    for monster in map_structure
                ]
                for name, map_structure in map_info.items()
            }
        }

        if model_configs[model_type]["inference"] == "full_bayes":
            metadata["fixed_hazards"] = fixed_hazards

        file_name_metadata = (
            f"{model_type}_"
            f"parameter_set_{parameter_set:06d}"
        )

        metadata_file = os.path.join(model_dir, file_name_metadata + "_metadata.json")

        with open(metadata_file, "w") as file:
            json.dump(metadata, file, indent = 2)
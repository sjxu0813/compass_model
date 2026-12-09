#%%
import os
import json
import pandas as pd
import arviz as az
import numpy as np
import pytensor.tensor as pt
from pytensor import scan
from pytensor.raise_op import Assert
import model_pro as model
import pymc as pm

# %%
# ============================================================
# 1. Model Configuration
# ============================================================

model_configs = {}

for variant, (map_free, inference, arbitration, exploration) in model.model_variants.items():
    model_type = model.validate_model_config(
        map_free, inference, arbitration, exploration
    )

    model_configs[model_type] = {
        "map_free": map_free,
        "inference": inference,
        "arbitration": arbitration,
        "exploration": exploration,
        "parameters": model.get_free_parameters(variant)
    }

exp_settings = {
    "n_maps": 2,
    "n_peaks": 12,
    "n_monsters": 7,
    "Q_init": 50
}

fixed_hazards = {
    "h_map": 4.5 / 83,
    "h_peak": 4.5 / (83 - 4.5)
}

# ============================================================
# 2. Rescorla-Wagner Module
# ============================================================

def initialize_rw(n_options, Q_init):
    Q_values = pt.full((n_options,), Q_init, dtype = "float64")
    return Q_values

def rw_update(Q_values, chosen_option, reward, alpha, memory_decay = False, K = None, decay_target = 50.0):

    predicted_reward = Q_values[chosen_option]
    rpe_mf = reward - predicted_reward

    Q_values = pt.set_subtensor(Q_values[chosen_option], predicted_reward + alpha * rpe_mf)

    if memory_decay:
        if K is None:
            raise ValueError("'K' must be provided when memory_decay = True.")

        unchosen = pt.neq(pt.arange(Q_values.shape[0]), chosen_option)
        Q_values = pt.where(unchosen, Q_values + K * (decay_target - Q_values), Q_values)
    
    return {
        "Q_values": Q_values,
        "predicted_reward": predicted_reward,
         "rpe_mf": rpe_mf
    }

# ============================================================
# 3. Inference Module
# ============================================================

# initialize uniform beliefs over map identity and peak position
def initialize_full_bayes(n_maps = exp_settings["n_maps"], n_peaks = exp_settings["n_peaks"]):
    joint_prior = pt.full((n_maps, n_peaks), 1.0 / (n_maps * n_peaks), dtype = "float64")
    return joint_prior

# compute the joint prior for the next trial
def full_Bayes_compute_prior(joint_posterior, h_map, h_peak):

    n_peaks = exp_settings["n_peaks"]
    n_monsters = exp_settings["n_monsters"]

    # peak transition matrix
    peak_change = pt.as_tensor_variable(model.peak_change_matrix(n_peaks = n_peaks))
    identity = pt.eye(exp_settings["n_peaks"], dtype = "float64")

    # potential peak change within the same map
    same_map_transition = ((1.0 - h_peak) * identity + h_peak * peak_change)

    # update two maps
    prior_map_1 = (1.0 - h_map) * pt.dot(joint_posterior[0], same_map_transition) + h_map * pt.dot(joint_posterior[1], peak_change)
    prior_map_2 = ((1.0 - h_map) * pt.dot(joint_posterior[1], same_map_transition) + h_map * pt.dot(joint_posterior[0], peak_change))

    joint_prior = pt.stack([prior_map_1, prior_map_2], axis = 0)

    return joint_prior

# expected rewards before observing current feedback
def map_expected_values(joint_prior, reward_matrix):
    reward_matrix = pt.as_tensor_variable(reward_matrix)
    expected_values = pt.sum(joint_prior[:, :, None] * reward_matrix, axis = (0, 1))

    return expected_values

# feedback likelihood under each map and peak combination
def full_Bayes_feedback_likelihood(reward, option_idx, reward_matrix, sigma):
    expected_reward = reward_matrix[:, :, option_idx]
    log_likelihood = -0.5 * pt.square((reward - expected_reward) / sigma)

    return pt.exp(log_likelihood - pt.max(log_likelihood))

# compute Bayesian posterior distributions
def full_Bayes_compute_posterior(joint_prior, likelihood):

    unnormalized_posterior = joint_prior * likelihood
    normalizer = pt.sum(unnormalized_posterior)

    normalizer = Assert(
        "Bayesian posterior normalizer must be positive and finite"
    )(
        normalizer,
        pt.gt(normalizer, 0),
        ~pt.isnan(normalizer),
        ~pt.isinf(normalizer)
    )

    # joint posterior
    joint_posterior = unnormalized_posterior / normalizer

    return joint_posterior

# ============================================================
# 4. Arbitration and Exploration
# ============================================================

def normalized_entropy(probabilities, n_states):
    entropy = -pt.sum(
        probabilities * pt.log(pt.maximum(probabilities, 1e-300))
    ) / np.log(n_states)

    return pt.clip(entropy, 0.0, 1.0)

# ============================================================
# 5. Trialwise Choice Likelihood
# ============================================================  

def choice_loglikelihood(model_type, parameters, left_choice, right_choice, model_choice,left_reward, right_reward, block_id, trial_id, reward_matrix = None):
    config = model_configs[model_type]
    use_bayes = config["inference"] == "full_bayes"
    use_memory = (
        config["map_free"] == "decay"
        or config["exploration"] == "reward_ucb"
    )

    n_monsters = exp_settings["n_monsters"]
    n_states = exp_settings["n_maps"] * exp_settings["n_peaks"]
    Q_init = exp_settings["Q_init"]

    left_choice = pt.as_tensor_variable(np.asarray(left_choice, dtype = "int64"))
    right_choice = pt.as_tensor_variable(np.asarray(right_choice, dtype = "int64"))
    model_choice = pt.as_tensor_variable(np.asarray(model_choice, dtype = "int64"))
    left_reward = pt.as_tensor_variable(np.asarray(left_reward, dtype = "float64"))
    right_reward = pt.as_tensor_variable(np.asarray(right_reward, dtype = "float64"))
    trial_id = pt.as_tensor_variable(np.asarray(trial_id, dtype = "int64"))

    block_id = np.asarray(block_id)
    block_start = pt.as_tensor_variable(np.r_[True, block_id[1:] != block_id[:-1]])
    chosen_reward = pt.where(pt.eq(model_choice, 0), left_reward, right_reward)

    beta = pt.as_tensor_variable(parameters["beta"])
    K = pt.as_tensor_variable(parameters.get("K", 0.0))
    sigma = pt.as_tensor_variable(parameters.get("sigma", 1.0))
    c = pt.as_tensor_variable(parameters.get("c", 0.0))
    fixed_weight = pt.as_tensor_variable(parameters.get("w_map", 0.5))
    h_map = pt.as_tensor_variable(parameters.get("h_map", 0.0))
    h_peak = pt.as_tensor_variable(parameters.get("h_peak", 0.0))

    if reward_matrix is None:
        reward_matrix = np.zeros((
            exp_settings["n_maps"],
            exp_settings["n_peaks"],
            n_monsters
        ))

    reward_matrix = np.asarray(reward_matrix, dtype = "float64")

    # Group states predicting the same rounded reward for each monster.
    reward_groups = np.zeros((n_monsters, n_states, n_states))

    if config["exploration"] == "map_ucb":
        for monster in range(n_monsters):
            _, groups = np.unique(reward_matrix[:, :, monster], return_inverse = True)
            reward_groups[monster] = (np.arange(n_states)[:, None] == groups.reshape(1, -1))

    def trial_step(left, right, choice, reward, reset, trial, q_prev, prior_prev, weight_prev, last_prev, beta, K, sigma, c, fixed_weight, h_map, h_peak, rewards, reward_groups):
        q = pt.where(reset, Q_init, q_prev)
        prior = pt.where(reset, 1.0 / n_states, prior_prev)
        weight = pt.where(reset, 0.5, weight_prev)
        last_chosen = pt.where(reset, 0, last_prev)
        chosen = pt.where(pt.eq(choice, 0), left, right)

        # Compute values and arbitration before current feedback.
        if use_bayes:
            map_values = map_expected_values(prior, rewards)

            if config["map_free"] == "decay":
                if config["arbitration"] == "entropy_based":
                    weight = 1.0 - normalized_entropy(prior, n_states)
                elif config["arbitration"] == "free_weights":
                    weight = fixed_weight

                values = ((1.0 - weight) * q + weight * map_values) / 100.0
            else:
                values = map_values / 100.0
        else:
            values = q / 100.0

        bonus_left = 0.0
        bonus_right = 0.0

        if config["exploration"] == "map_ucb":
            reward_prob_left = pt.dot(reward_groups[left], prior.flatten())
            reward_prob_right = pt.dot(reward_groups[right], prior.flatten())

            bonus_left = normalized_entropy(reward_prob_left, n_states)
            bonus_right = normalized_entropy(reward_prob_right, n_states)

        elif config["exploration"] == "reward_ucb":
            reward_gap = (100.0 - pt.max(q)) / 100.0

            age_left = trial - last_chosen[left]
            age_right = trial - last_chosen[right]

            bonus_left = reward_gap * age_left / (age_left + age_right)
            bonus_right = reward_gap * age_right / (age_left + age_right)

        logit = beta * (values[left] - values[right] + c * (bonus_left - bonus_right))

        p_left = pt.sigmoid(logit)
        logp = pt.where(pt.eq(choice, 0), -pt.softplus(-logit), -pt.softplus(logit))

        # Update states after current feedback.
        next_q = q

        if use_memory:
            next_q = rw_update( q, chosen, reward, alpha = 1.0, memory_decay = True, K = K)["Q_values"]

        if config["exploration"] == "reward_ucb":
            last_chosen = pt.set_subtensor(last_chosen[chosen], trial)

        next_prior = prior

        if use_bayes:
            likelihood = full_Bayes_feedback_likelihood(reward, chosen, rewards, sigma)
            posterior = full_Bayes_compute_posterior(prior, likelihood)
            next_prior = full_Bayes_compute_prior(posterior, h_map, h_peak)

        if config["arbitration"] == "pe_based":
            map_error = pt.abs(reward - map_values[chosen])
            memory_error = pt.abs(reward - q[chosen])
            total_error = map_error + memory_error

            denominator = pt.where(pt.eq(total_error, 0.0), 1.0, total_error)
            weight = pt.where(pt.eq(total_error, 0.0), 0.5, memory_error / denominator)

        return next_q, next_prior, weight, last_chosen, p_left, logp

    outputs = scan(
        fn = trial_step,
        sequences = [
            left_choice,
            right_choice,
            model_choice,
            chosen_reward,
            block_start,
            trial_id
        ],
        outputs_info = [
            initialize_rw(n_monsters, Q_init),
            initialize_full_bayes(),
            pt.constant(0.5, dtype = "float64"),
            pt.zeros((n_monsters,), dtype = "int64"),
            None,
            None
        ],
        non_sequences = [
            beta, K, sigma, c, fixed_weight, h_map, h_peak,
            pt.as_tensor_variable(reward_matrix),
            pt.as_tensor_variable(reward_groups)
        ],
        strict = True,
        return_updates = False
    )

    return outputs[-2], outputs[-1]

# ============================================================
# 5. Model Constrcution
# ============================================================  

def recover_beliefs(data, reward_matrix, h_map, h_peak, sigma):

    priors = []
    posteriors = []
    previous_block = None

    for t, row in enumerate(data.itertuples(index = False)):

        # reset beliefs at each block
        if t == 0 or row.blockID != previous_block:
            joint_prior = model.initialize_full_bayes(
                n_maps = exp_settings["n_maps"],
                n_peaks = exp_settings["n_peaks"]
            )

        priors.append(joint_prior.copy())

        # observed choice and reward
        chosen_option = int(row.left_stim if row.choice == 0 else row.right_stim)
        reward = row.left_reward if row.choice == 0 else row.right_reward

        # Bayesian update
        log_likelihood = -0.5 * np.square((reward - reward_matrix[:, :, chosen_option]) / sigma)
        likelihood = np.exp(log_likelihood - log_likelihood.max())
        joint_posterior, _, _, _ = model.full_Bayes_compute_posterior(joint_prior, likelihood)
        posteriors.append(joint_posterior.copy())

        # prior for the next trial
        joint_prior = model.full_Bayes_compute_prior(joint_posterior, h_map, h_peak)

        previous_block = row.blockID

    return np.stack(priors), np.stack(posteriors)

def build_model(model_type, data, reward_matrix = None):
    config = model_configs[model_type]

    with pm.Model() as model:
        parameters = {}

        for param in config["parameters"]:
            if param == "beta":
                # parameters[param] = pm.TruncatedNormal(param, mu = 4.4, sigma = 1.7, lower = 1.0, upper = 8.0)
                parameters[param] = pm.Uniform(param, lower = 0.0, upper = 10.0)
            elif param == "sigma":
                parameters[param] = pm.HalfNormal(param, sigma = 10.0)
            elif param == "c":
                parameters[param] = pm.HalfNormal(param, sigma = 1.0)
            else:
                parameters[param] = pm.Uniform( param, lower = 0.0, upper = 1.0)

        if config["inference"] == "full_bayes":
            parameters["h_map"] = pt.as_tensor_variable(fixed_hazards["h_map"])
            parameters["h_peak"] = pt.as_tensor_variable(fixed_hazards["h_peak"])

        p_left, logp = choice_loglikelihood(
            model_type = model_type,
            parameters = parameters,
            left_choice = data["left_stim"],
            right_choice = data["right_stim"],
            model_choice = data["choice"],
            left_reward = data["left_reward"],
            right_reward = data["right_reward"],
            block_id = data["blockID"],
            trial_id = data["trialID"],
            reward_matrix = reward_matrix
        )

        pm.Deterministic("trial_loglik", logp)
        pm.Potential("choice_loglikelihood", pt.sum(logp))

    return model

# ============================================================
# 6. Run Model Fitting
# ============================================================  

if __name__ == "__main__":
    # fit all models
    model_types = list(model_configs)

    # divide datasets across SLURM array tasks; run everything when started locally.
    task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    n_tasks = int(os.environ.get("RECOVERY_N_TASKS", os.environ.get("SLURM_ARRAY_TASK_COUNT", "1")))
    current_index = 0
    selected = 0

    data_root = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/simulation_results_pro_150"
    output_root = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/fitting_results/parameter_recovery_pro_150"

    for model_type in model_types:

        simulation_dir = os.path.join(data_root, model_type)
        data_dir = os.path.join(simulation_dir, "double_map")
        output_dir = os.path.join(output_root, model_type)
        config = model_configs[model_type]

        os.makedirs(output_dir, exist_ok = True)

        prefix = f"{model_type}_double_parameter_set_"
        csv_files = sorted(f for f in os.listdir(data_dir) if f.startswith(prefix) and f.endswith(".csv") and f[len(prefix):-4].isdigit())

        for csv_file in csv_files:

            # select this SLURM task's share, without changing the nested loops.
            if current_index % n_tasks != task_index:
                current_index += 1
                continue
            current_index += 1
            selected += 1

            file_name = os.path.splitext(csv_file)[0]
            parameter_set = int(file_name[len(prefix):])
            data = pd.read_csv(os.path.join(data_dir, csv_file))

            posterior_path = os.path.join(output_dir, f"{file_name}_posterior.nc")
            summary_path = os.path.join(output_dir, f"{file_name}_summary.csv")
            belief_dir = os.path.join(output_dir, "beliefs")
            belief_path = os.path.join(belief_dir, f"parameter_set_{parameter_set:06d}_beliefs.npz")

            expected_outputs = [posterior_path, summary_path]
            if config["inference"] == "full_bayes":
                expected_outputs.append(belief_path)

            # skip fully saved fits when restarting interrupted SLURM arrays.
            if all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in expected_outputs):
                print(f"Skipping completed: {model_type}, parameter set {parameter_set}", flush = True)
                continue

            # generate reward matrix for Bayesian inference models
            reward_matrix = None

            if config["inference"] == "full_bayes":
                metadata_file = os.path.join(simulation_dir, f"{model_type}_parameter_set_{parameter_set:06d}_metadata.json")

                with open(metadata_file) as f:
                    metadata = json.load(f)

                monster_angles = np.zeros((exp_settings["n_maps"], exp_settings["n_monsters"]))

                for i, name in enumerate(["map_one", "map_two"]):
                    monster_indices = np.asarray(metadata["map_info"][name], dtype = int)
                    monster_angles[i, monster_indices] = np.arange(exp_settings["n_monsters"]) * 2.0 * np.pi / exp_settings["n_monsters"]

                reward_matrix, _ = model.map_reward_matrix(monster_angles, n_peaks = exp_settings["n_peaks"], kappa = 1.0)

            if os.path.isfile(posterior_path):
                trace = az.from_netcdf(posterior_path)

            else:
                pymc_model = build_model(model_type = model_type, data = data, reward_matrix = reward_matrix)

                with pymc_model:
                    trace = pm.sample(
                        draws = 1000,
                        tune = 1000,
                        chains = 4,
                        cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4")),
                        target_accept = 0.9,
                        random_seed = 1
                    )

                    trace.add_groups(log_likelihood = trace.posterior[["trial_loglik"]].rename({"trial_loglik": "choice"}))

                trace.posterior.attrs["model_type"] = model_type
                trace.posterior.attrs["parameter_set"] = parameter_set

                if config["inference"] == "full_bayes":
                    trace.posterior.attrs["h_map"] = fixed_hazards["h_map"]
                    trace.posterior.attrs["h_peak"] = fixed_hazards["h_peak"]

                tmp_posterior = f"{posterior_path}.part.{os.getpid()}.nc"
                trace.to_netcdf(tmp_posterior)
                os.replace(tmp_posterior, posterior_path)

            diverging = trace.sample_stats["diverging"]
            n_divergences = int(diverging.sum().item())
            n_draws = diverging.size

            summary = az.summary(trace, var_names = config["parameters"], hdi_prob = 0.95, round_to = "none")
            summary.insert(0, "model_type", model_type)
            summary.insert(1, "parameter_set", parameter_set)
            summary["n_divergences"] = n_divergences
            summary["divergence_rate"] = n_divergences / n_draws
            # BFMI: one value per chain
            bfmi = np.asarray(az.bfmi(trace))
            summary["bfmi_min"] = float(np.min(bfmi))

            for chain_id, value in zip(trace.sample_stats.chain.values, bfmi):
                summary[f"bfmi_chain_{chain_id}"] = float(value)

            # number and proportion of draws reaching the tree-depth limit
            if "reached_max_treedepth" in trace.sample_stats:
                hits = trace.sample_stats["reached_max_treedepth"]
                summary["n_max_treedepth"] = int(hits.sum().item())
                summary["max_treedepth_rate"] = float(hits.mean().item())
            else:
                summary["n_max_treedepth"] = np.nan
                summary["max_treedepth_rate"] = np.nan
            if not os.path.isfile(summary_path):
                tmp_summary = f"{summary_path}.part.{os.getpid()}.csv"
                summary.to_csv(tmp_summary)
                os.replace(tmp_summary, summary_path)

            # save trial-wise Bayesian beliefs using posterior-mean hazard estimates
            if config["inference"] == "full_bayes" and not os.path.isfile(belief_path):
                sigma_mean = float(trace.posterior["sigma"].mean())
                joint_prior, joint_posterior = recover_beliefs(data, reward_matrix, h_map = fixed_hazards["h_map"], h_peak = fixed_hazards["h_peak"], sigma = sigma_mean)

                os.makedirs(belief_dir, exist_ok = True)
                tmp_beliefs = f"{belief_path}.part.{os.getpid()}.npz"

                np.savez_compressed(
                    tmp_beliefs,
                    model_type = model_type,
                    parameter_set = parameter_set,
                    joint_prior = joint_prior,
                    joint_posterior = joint_posterior,
                    blockID = data["blockID"].to_numpy(),
                    h_map = fixed_hazards["h_map"],
                    h_peak = fixed_hazards["h_peak"],
                    sigma = sigma_mean
                )
                os.replace(tmp_beliefs, belief_path)
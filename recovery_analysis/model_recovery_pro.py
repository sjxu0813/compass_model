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
from multiprocessing import get_context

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
# 4. Reliability Estimate
# ============================================================

def normalized_entropy(probabilities, n_states):
    entropy = -pt.sum(probabilities * pt.log(pt.maximum(probabilities, 1e-300))) / np.log(n_states)
    return pt.clip(entropy, 0.0, 1.0)

# ============================================================
# 5. Trialwise Choice Likelihood
# ============================================================  

def choice_loglikelihood(model_type, parameters, left_choice, right_choice, model_choice, left_reward, right_reward, block_id, trial_id, reward_matrix = None):
    config = model_configs[model_type]
    use_bayes = config["inference"] == "full_bayes"
    use_memory = config["map_free"] == "decay" or config["exploration"] == "reward_ucb"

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
    sigma = pt.as_tensor_variable(parameters["sigma"] if use_bayes else 1.0)
    c = pt.as_tensor_variable(parameters.get("c", 0.0))
    fixed_weight = pt.as_tensor_variable(parameters.get("w_map", 0.5))
    h_map = pt.as_tensor_variable(parameters.get("h_map", 0.0))
    h_peak = pt.as_tensor_variable(parameters.get("h_peak", 0.0))

    if reward_matrix is None:
        reward_matrix = np.zeros((exp_settings["n_maps"], exp_settings["n_peaks"], n_monsters))
    reward_matrix = np.asarray(reward_matrix, dtype = "float64")

    # Group map–peak states predicting the same reward for each monster.
    reward_groups = np.zeros((n_monsters, n_states, n_states))
    if config["exploration"] == "map_ucb":
        for monster in range(n_monsters):
            _, groups = np.unique(reward_matrix[:, :, monster], return_inverse = True)
            reward_groups[monster] = np.arange(n_states)[:, None] == groups.reshape(1, -1)

    def trial_step(left, right, choice, reward, reset, trial, q_prev, prior_prev, weight_prev, last_prev, beta, K, sigma, c, fixed_weight, h_map, h_peak, rewards, reward_groups):
        q = pt.where(reset, Q_init, q_prev)
        prior = pt.where(reset, 1.0 / n_states, prior_prev)
        weight = pt.where(reset, 0.5, weight_prev)
        last_chosen = pt.where(reset, 0, last_prev)
        chosen = pt.where(pt.eq(choice, 0), left, right)

        # Compute choice values before feedback.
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
            total_age = age_left + age_right
            bonus_left = reward_gap * age_left / total_age
            bonus_right = reward_gap * age_right / total_age

        logit = beta * (values[left] - values[right] + c * (bonus_left - bonus_right))
        p_left = pt.sigmoid(logit)
        logp = pt.where(pt.eq(choice, 0), -pt.softplus(-logit), -pt.softplus(logit))

        # Update states after feedback.
        next_q = q
        if use_memory:
            next_q = rw_update(q, chosen, reward, alpha = 1.0, memory_decay = True, K = K)["Q_values"]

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
            left_choice, right_choice, model_choice, chosen_reward, block_start, trial_id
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

def build_model(model_type, data, reward_matrix = None):
    config = model_configs[model_type]

    with pm.Model() as model:
        parameters = {}

        for param in config["parameters"]:
            if param == "beta":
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
# 6. Run Model Recovery
# ============================================================

# if __name__ == "__main__":
#     # fit every model to every dataset
#     model_types = [list(model_configs)[int(os.environ.get("MODEL_INDEX", "0"))]]
#     fit_model_types = [list(model_configs)[int(os.environ["FIT_MODEL_INDEX"])]]

#     # divide model fits across SLURM array tasks; run everything when started locally.
#     task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
#     n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
#     current_index = 0
#     selected = 0

#     # data_root = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/simulation_results_pro_150"
#     # output_root = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/fitting_results/model_recovery_pro_150"
#     data_root = "simulation_results_pro_150"
#     output_root = "model_recovery_pro_150"

#     for model_type in model_types:

#         simulation_dir = os.path.join(data_root, model_type)
#         data_dir = os.path.join(simulation_dir, "double_map")

#         prefix = f"{model_type}_double_parameter_set_"
#         csv_files = sorted(f for f in os.listdir(data_dir) if f.startswith(prefix) and f.endswith(".csv") and f[len(prefix):-4].isdigit())

#         for csv_file in csv_files:

#             data_file_name = os.path.splitext(csv_file)[0]
#             parameter_set = int(data_file_name[len(prefix):])

#             for fit_model_type in fit_model_types:

#                 # select this SLURM task's share
#                 if current_index % n_tasks != task_index:
#                     current_index += 1
#                     continue
#                 current_index += 1
#                 selected += 1

#                 config = model_configs[fit_model_type]
#                 output_dir = os.path.join(output_root, model_type, fit_model_type)
#                 os.makedirs(output_dir, exist_ok = True)

#                 file_name = f"{data_file_name}_fit_{fit_model_type}"
#                 summary_path = os.path.join(output_dir, f"{file_name}_summary.csv")

#                 # skip fully saved fits when restarting interrupted SLURM arrays
#                 if os.path.isfile(summary_path) and os.path.getsize(summary_path) > 0:
#                     print(f"Skipping completed: {model_type}, parameter set {parameter_set}, fit {fit_model_type}", flush = True)
#                     continue

#                 data = pd.read_csv(os.path.join(data_dir, csv_file))

#                 # generate reward matrix for Bayesian inference models
#                 reward_matrix = None

#                 if config["inference"] == "full_bayes":
#                     metadata_file = os.path.join(simulation_dir, f"{model_type}_parameter_set_{parameter_set:06d}_metadata.json")

#                     with open(metadata_file) as f:
#                         metadata = json.load(f)

#                     monster_angles = np.zeros((exp_settings["n_maps"], exp_settings["n_monsters"]))

#                     for i, name in enumerate(["map_one", "map_two"]):
#                         monster_indices = np.asarray(metadata["map_info"][name], dtype = int)
#                         monster_angles[i, monster_indices] = np.arange(exp_settings["n_monsters"]) * 2.0 * np.pi / exp_settings["n_monsters"]

#                     reward_matrix, _ = model.map_reward_matrix(monster_angles, n_peaks = exp_settings["n_peaks"], kappa = 1.0)

#                 pymc_model = build_model(model_type = fit_model_type, data = data, reward_matrix = reward_matrix)

#                 with pymc_model:
#                     trace = pm.sample(draws = 1000, tune = 1000, chains = 4, cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), target_accept = 0.9, random_seed = 1)
#                     trace.add_groups(log_likelihood = trace.posterior[["trial_loglik"]].rename({"trial_loglik": "choice"}))

#                 # fitting diagnostics, as in parameter recovery
#                 diverging = trace.sample_stats["diverging"]
#                 n_divergences = int(diverging.sum().item())
#                 n_draws = diverging.size

#                 fitted_parameters = config["parameters"]
#                 summary = az.summary(trace, var_names = fitted_parameters, hdi_prob = 0.95, round_to = "none")
#                 summary.insert(0, "model_type", model_type)
#                 summary.insert(1, "fit_model_type", fit_model_type)
#                 summary.insert(2, "parameter_set", parameter_set)
#                 summary["n_divergences"] = n_divergences
#                 summary["divergence_rate"] = n_divergences / n_draws

#                 # BFMI: one value per chain
#                 bfmi = np.asarray(az.bfmi(trace))
#                 summary["bfmi_min"] = float(np.min(bfmi))

#                 for chain_id, value in zip(trace.sample_stats.chain.values, bfmi):
#                     summary[f"bfmi_chain_{chain_id}"] = float(value)

#                 # number and proportion of draws reaching the tree-depth limit
#                 if "reached_max_treedepth" in trace.sample_stats:
#                     hits = trace.sample_stats["reached_max_treedepth"]
#                     summary["n_max_treedepth"] = int(hits.sum().item())
#                     summary["max_treedepth_rate"] = float(hits.mean().item())
#                 else:
#                     summary["n_max_treedepth"] = np.nan
#                     summary["max_treedepth_rate"] = np.nan

#                 # PSIS-LOO for model comparison
#                 log_lik = trace.log_likelihood["choice"]
#                 trial_dim = next(dim for dim in log_lik.dims if dim not in ("chain", "draw"))
#                 log_lik = log_lik.transpose("chain", "draw", trial_dim)
#                 constant = np.ptp(log_lik.values, axis = (0, 1)) == 0.0
#                 loo_i = log_lik.isel(chain = 0, draw = 0).values.copy()
#                 pareto_k = np.array([], dtype = float)
#                 pareto_threshold = min(1.0 - 1.0 / np.log10(n_draws), 0.7)
#                 p_loo = 0.0

#                 # Constant likelihood terms, such as initial p = 0.5, are added exactly.
#                 if (~constant).any():
#                     varying_log_lik = trace.log_likelihood[["choice"]].isel({trial_dim: np.flatnonzero(~constant)})
#                     loo_trace = az.InferenceData(posterior = trace.posterior[fitted_parameters], log_likelihood = varying_log_lik)
#                     loo = az.loo(loo_trace, var_name = "choice", pointwise = True, scale = "log")
#                     loo_i[~constant] = np.asarray(loo.loo_i)
#                     pareto_k = np.asarray(loo.pareto_k)
#                     pareto_threshold = float(loo.good_k)
#                     p_loo = float(loo.p_loo)
#                     del loo_trace, loo, varying_log_lik

#                 n_bad_pareto_k = int(np.sum((pareto_k > pareto_threshold) | ~np.isfinite(pareto_k)))
#                 summary["elpd_loo"] = float(np.sum(loo_i))
#                 summary["loo_se"] = float(np.sqrt(len(loo_i) * np.var(loo_i)))
#                 summary["p_loo"] = p_loo
#                 summary["pareto_k_max"] = float(np.max(pareto_k)) if pareto_k.size else np.nan
#                 summary["pareto_k_threshold"] = pareto_threshold
#                 summary["n_bad_pareto_k"] = n_bad_pareto_k
#                 summary["loo_warning"] = bool(n_bad_pareto_k > 0 or not np.isfinite(loo_i).all())

#                 # save summaries only; temporary files prevent partially saved results
#                 tmp_summary = f"{summary_path}.part.{os.getpid()}.csv"
#                 summary.to_csv(tmp_summary, index_label = "parameter")
#                 os.replace(tmp_summary, summary_path)
#                 del trace, pymc_model, log_lik

def fit_one(job):
    model_type, fit_model_type, parameter_set, csv_path, summary_path = job
    config = model_configs[fit_model_type]
    simulation_dir = os.path.dirname(os.path.dirname(csv_path))
    data = pd.read_csv(csv_path)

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

    pymc_model = build_model(model_type = fit_model_type, data = data, reward_matrix = reward_matrix)

    with pymc_model:
        trace = pm.sample(
            draws = 1000, tune = 1000, chains = 4,
            cores = 1, blas_cores = 1,
            target_accept = 0.9, random_seed = 1, progressbar = False
        )
        trace.add_groups(log_likelihood = trace.posterior[["trial_loglik"]].rename({"trial_loglik": "choice"}))

    # fitting diagnostics, as in parameter recovery
    diverging = trace.sample_stats["diverging"]
    n_divergences = int(diverging.sum().item())
    n_draws = diverging.size

    fitted_parameters = config["parameters"]
    summary = az.summary(trace, var_names = fitted_parameters, hdi_prob = 0.95, round_to = "none")
    summary.insert(0, "model_type", model_type)
    summary.insert(1, "fit_model_type", fit_model_type)
    summary.insert(2, "parameter_set", parameter_set)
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

    # PSIS-LOO for model comparison
    log_lik = trace.log_likelihood["choice"]
    trial_dim = next(dim for dim in log_lik.dims if dim not in ("chain", "draw"))
    log_lik = log_lik.transpose("chain", "draw", trial_dim)
    constant = np.ptp(log_lik.values, axis = (0, 1)) == 0.0
    loo_i = log_lik.isel(chain = 0, draw = 0).values.copy()
    pareto_k = np.array([], dtype = float)
    pareto_threshold = min(1.0 - 1.0 / np.log10(n_draws), 0.7)
    p_loo = 0.0

    # Constant likelihood terms, such as initial p = 0.5, are added exactly.
    if (~constant).any():
        varying_log_lik = trace.log_likelihood[["choice"]].isel({trial_dim: np.flatnonzero(~constant)})
        loo_trace = az.InferenceData(posterior = trace.posterior[fitted_parameters], log_likelihood = varying_log_lik)
        loo = az.loo(loo_trace, var_name = "choice", pointwise = True, scale = "log")
        loo_i[~constant] = np.asarray(loo.loo_i)
        pareto_k = np.asarray(loo.pareto_k)
        pareto_threshold = float(loo.good_k)
        p_loo = float(loo.p_loo)
        del loo_trace, loo, varying_log_lik

    n_bad_pareto_k = int(np.sum((pareto_k > pareto_threshold) | ~np.isfinite(pareto_k)))
    summary["elpd_loo"] = float(np.sum(loo_i))
    summary["loo_se"] = float(np.sqrt(len(loo_i) * np.var(loo_i)))
    summary["p_loo"] = p_loo
    summary["pareto_k_max"] = float(np.max(pareto_k)) if pareto_k.size else np.nan
    summary["pareto_k_threshold"] = pareto_threshold
    summary["n_bad_pareto_k"] = n_bad_pareto_k
    summary["loo_warning"] = bool(n_bad_pareto_k > 0 or not np.isfinite(loo_i).all())

    # save summaries only; temporary files prevent partially saved results
    tmp_summary = f"{summary_path}.part.{os.getpid()}.csv"
    summary.to_csv(tmp_summary, index_label = "parameter")
    os.replace(tmp_summary, summary_path)
    del trace, pymc_model, log_lik

if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(project_dir, "simulation_results_pro_150")
    output_root = os.path.join(project_dir, "fitting_results", "model_recovery_pro_150")
    n_workers = 4

    jobs = []
    for model_type in model_configs:
        data_dir = os.path.join(data_root, model_type, "double_map")
        prefix = f"{model_type}_double_parameter_set_"
        csv_files = sorted(
            f for f in os.listdir(data_dir)
            if f.startswith(prefix) and f.endswith(".csv") and f[len(prefix):-4].isdigit()
        )

        for fit_model_type in model_configs:
            output_dir = os.path.join(output_root, model_type, fit_model_type)
            os.makedirs(output_dir, exist_ok = True)

            for csv_file in csv_files:
                data_file_name = os.path.splitext(csv_file)[0]
                summary_path = os.path.join(
                    output_dir, f"{data_file_name}_fit_{fit_model_type}_summary.csv"
                )

                if os.path.isfile(summary_path) and os.path.getsize(summary_path) > 0:
                    continue

                parameter_set = int(data_file_name[len(prefix):])
                csv_path = os.path.join(data_dir, csv_file)
                jobs.append((model_type, fit_model_type, parameter_set, csv_path, summary_path))

    print(f"{len(jobs)} fits pending", flush = True)

    if jobs:
        with get_context("spawn").Pool(min(n_workers, len(jobs))) as pool:
            for _ in pool.imap_unordered(fit_one, jobs, chunksize = 1):
                pass



import numpy as np
from scipy.stats import vonmises, norm

# ============================================================
# 1. Model Initialization
# ============================================================

# parameter initialization
reward_min = 0.0
reward_max = 100.0
Q_init = 50.0
decay_target = 50.0
n_maps = 2
n_peaks = 12
n_monsters = 7

# model configurations: map_free, inference, arbitration, exploration
model_variants = {
    1:  ("decay", "full_bayes", "pe_based", "map_ucb"),
    2:  ("decay", "full_bayes", "pe_based", "reward_ucb"),
    3:  ("decay", "full_bayes", "pe_based", "random"),

    4:  ("decay", "full_bayes", "entropy_based", "map_ucb"),
    5:  ("decay", "full_bayes", "entropy_based", "reward_ucb"),
    6:  ("decay", "full_bayes", "entropy_based", "random"),

    7:  ("decay", "full_bayes", "free_weights", "map_ucb"),
    8:  ("decay", "full_bayes", "free_weights", "reward_ucb"),
    9:  ("decay", "full_bayes", "free_weights", "random"),

    10: (None, "full_bayes", None, "map_ucb"),
    11: (None, "full_bayes", None, "reward_ucb"),
    12: (None, "full_bayes", None, "random"),

    13: ("decay", None, None, "reward_ucb"),
    14: ("decay", None, None, "random"),
}

def validate_model_config(map_free = "decay", inference = None, arbitration = None, exploration = "random"):

    config = (map_free, inference, arbitration, exploration)
    if config not in model_variants.values():
        raise ValueError(f"Unknown model configuration: {config}")

    model_name = "_".join([
        map_free if map_free is not None else "none",
        inference if inference is not None else "no_inference",
        arbitration if arbitration is not None else "no_arbitration",
        exploration,
    ])

    return model_name

def get_free_parameters(variant):
    map_free, inference, arbitration, exploration = model_variants[variant]

    parameters = ["beta"]
    if inference == "full_bayes":
        parameters.append("sigma")
    if map_free == "decay" or exploration == "reward_ucb":
        parameters.append("K")
    if arbitration == "free_weights":
        parameters.append("w_map")
    if exploration in ("map_ucb", "reward_ucb"):
        parameters.append("c")

    return parameters

# ============================================================
# 2. Map-free Module
# ============================================================

# initialize decay values for all options
def initialize_decay(n_options, Q_init = 50.0):
    Q_values = np.full(n_options, Q_init, dtype = "float64")

    return Q_values

# update the chosen value and decay unchosen values
def decay_update(Q_values, chosen_option, reward, K, decay_target = 50.0):
    """
    Parameters
    ----------
    Q_values: np.ndarray
        Q values of all options

    chosen_option: int
        Index of the chosen option

    reward: float
        Received reward

    K: float
        Memory decay rate

    decay_target: float
        Value toward which unchosen options decay

    Returns
    -------
    dict
        Q_values, predicted_reward, rpe_mf
    """

    Q_values = Q_values.copy()

    predicted_reward = Q_values[chosen_option]
    rpe_mf = reward - predicted_reward

    Q_values[chosen_option] += rpe_mf

    unchosen = np.arange(len(Q_values)) != chosen_option
    Q_values[unchosen] += K * (decay_target - Q_values[unchosen])

    return {"Q_values": Q_values, "predicted_reward": predicted_reward, "rpe_mf": rpe_mf}

# ============================================================
# 3. Inference Module
# ============================================================

# initialize a uniform joint belief over map identity and peak position
def initialize_full_bayes(n_maps = n_maps, n_peaks = n_peaks):
    joint_posterior = np.full((n_maps, n_peaks), 1.0 / (n_maps * n_peaks), dtype = "float64")

    return joint_posterior

# peak change probabilities
def peak_change_matrix(n_peaks = n_peaks):
    transition = np.full((n_peaks, n_peaks), 1.0 / n_peaks, dtype = "float64")
    return transition

# compute the joint prior for the next trial
def full_Bayes_compute_prior(joint_posterior, h_map,h_peak):
    """
    Parameters
    ----------
    joint_posterior : np.ndarray
        Previous joint posterior p(map, peak)
        Shape: (n_maps, n_peaks)

    h_map : float
        Probability that the map/context changes

    h_peak : float
        Probability that the peak changes,
        conditional on the map remaining the same

    Returns
    -------
    joint_prior : np.ndarray
        Prior p(map, peak) for the next trial
    """

    if not 0.0 <= h_map <= 1.0:
        raise ValueError("'h_map' must be between 0 and 1.")

    if not 0.0 <= h_peak <= 1.0:
        raise ValueError("'h_peak' must be between 0 and 1.")

    joint_posterior = np.asarray(joint_posterior, dtype = "float64")

    n_maps, n_peaks = (joint_posterior.shape)
    peak_change = peak_change_matrix(n_peaks = n_peaks)
    identity = np.eye(n_peaks)

    same_map_transition = ((1.0 - h_peak) * identity + h_peak * peak_change)
    joint_prior = np.zeros_like(joint_posterior)

    for previous_map in range(n_maps):
        joint_prior[previous_map] += ((1.0 - h_map) * (joint_posterior[previous_map] @ same_map_transition))

        for new_map in range(n_maps):
            if new_map == previous_map:
                continue
            joint_prior[new_map] += (h_map * (joint_posterior[previous_map] @ peak_change))

    return joint_prior

# generate expected rewards for every combination of map, peak and monster
def map_reward_matrix(map_monsters, n_peaks, kappa = 1.0):
    """
    Parameters
    ----------
    map_monsters : np.ndarray
        Monster positions under each map, shape: (n_maps, n_monsters)
        Each entry should be an angle in radians between 0 and 2*pi

    n_peaks : int
        Number of candidate peak positions around the map

    kappa : float
        Von Mises concentration parameter, fixed at 1 in the current model.

    Returns
    -------
    reward_matrix : np.ndarray
        Shape:
            (n_maps, n_peaks, n_monsters)

    peaks : np.ndarray
        Possible peak positions in radians.
    """

    map_monsters = np.asarray(map_monsters, dtype = "float64")
    n_maps, n_monsters = (map_monsters.shape)

    peaks = np.linspace(0.0, 2.0 * np.pi, n_peaks, endpoint = False)

    reward_matrix = np.zeros((n_maps, n_peaks, n_monsters), dtype = "float64")

    for map_idx in range(n_maps):
        for peak_idx, mu in enumerate(peaks):

            pdf_vals = vonmises.pdf(map_monsters[map_idx], loc = mu, kappa = kappa)
            min_val = vonmises.pdf(mu + np.pi, loc = mu, kappa = kappa)
            max_val = vonmises.pdf(mu, loc = mu, kappa = kappa)

            rewards = np.round(100.0 * (pdf_vals - min_val) / (max_val - min_val))
            reward_matrix[map_idx, peak_idx] = rewards

    return reward_matrix, peaks

# map-based expected reward of every monster before observing the current feedback
def map_expected_values(joint_prior, reward_matrix):
    expected_values = np.sum(joint_prior[:, :, None] * reward_matrix, axis = (0, 1))

    return expected_values

# calculate the likelihood of the observed feedback under every map x peak pairs
def full_Bayes_feedback_likelihood(reward, option_idx, reward_matrix, sigma):
    expected_reward = (reward_matrix[:,:,option_idx,])
    likelihood = norm.pdf(reward, loc = expected_reward, scale = sigma)

    return likelihood

# compute the posteriors
def full_Bayes_compute_posterior(joint_prior, likelihood):
    """
    Parameters
    ----------
    joint_prior : np.ndarray
        Prior probability over map and peak
        Shape: (n_maps, n_peaks)

    likelihood : np.ndarray
        Feedback likelihood under each map and peak
        Shape: (n_maps, n_peaks)

    Returns
    -------
    joint_posterior : np.ndarray
        Posterior probability over map and peak

    map_posterior : np.ndarray
        Posterior probability of each map

    peak_posterior : np.ndarray
        Posterior probability of each peak, marginalized over maps

    peak_given_map_posterior : np.ndarray
        Posterior probability of each peak conditional on each map
    """

    unnormalized_posterior = joint_prior * likelihood
    normalizer = unnormalized_posterior.sum()

    if normalizer <= 0 or not np.isfinite(normalizer):
        raise ValueError(
            "Bayesian posterior could not be normalized because the normalizer is non-positive or non-finite."
        )

    # Compute the normalized joint posterior
    joint_posterior = unnormalized_posterior / normalizer

    # p(map | feedback)
    map_posterior = joint_posterior.sum(axis = 1)

    # p(peak | feedback)
    peak_posterior = joint_posterior.sum(axis = 0)

    # p(peak | map, feedback)
    peak_given_map_posterior = np.divide(
        joint_posterior,
        map_posterior[:, None],
        out = np.zeros_like(joint_posterior),
        where = map_posterior[:, None] > 0
    )

    return joint_posterior, map_posterior, peak_posterior, peak_given_map_posterior

# ============================================================
# 4. Arbitration and Exploration
# ============================================================

# map-based weight from the latest prediction errors
def pe_based_weight(rpe_map, rpe_mf):

    pe_map = abs(rpe_map) / reward_max
    pe_mf = abs(rpe_mf) / reward_max

    if pe_map == pe_mf:
        return 0.5

    return pe_mf / (pe_map + pe_mf)

# normalized Shannon entropy
def normalized_entropy(probabilities, n_states):
    p = probabilities[probabilities > 0]
    entropy = -np.sum(p * np.log(p)) / np.log(n_states)
    return np.clip(entropy, 0.0, 1.0)

# map-based weight from the pre-choice joint belief
def entropy_based_weight(joint_prior):
    return 1.0 - normalized_entropy(joint_prior, joint_prior.size)

# expected information gain from choosing one monster
def map_information_gain(joint_prior, reward_matrix, option_idx):
    rewards = reward_matrix[:, :, option_idx]
    reward_probs = np.array([joint_prior[rewards == r].sum() for r in np.unique(rewards)])
    return normalized_entropy(reward_probs, joint_prior.size)

# reward-directed exploration scores for the two presented monsters
def reward_directed_scores(Q_values, left_option, right_option, last_chosen, trialID):
    reward_gap = (reward_max - np.max(Q_values)) / reward_max

    age_left = trialID - last_chosen[left_option]
    age_right = trialID - last_chosen[right_option]
    total_age = age_left + age_right

    return reward_gap * age_left / total_age, reward_gap * age_right / total_age

# ============================================================
# 5. Generative Model
# ============================================================

# rescale values from the task reward range to [0, 1].
def rescale_values(value, value_min = reward_min, value_max = reward_max):
    scaled_values = (value - value_min) / (value_max - value_min)

    return scaled_values

# combine map-free and map-based Q values
def combine_values(mf_value = None, map_value = None, w_map = None):

    # map-free decay model
    if map_value is None:
        mf_value = rescale_values(mf_value)
        V_value = mf_value
        return V_value

    # full Bayesian model
    if mf_value is None:
        map_value = rescale_values(map_value)
        V_value = map_value
        return V_value

    # hybrid models
    if w_map is None:
        raise ValueError("'w_map' are required for hybrid models")

    mf_value = rescale_values(mf_value)
    map_value = rescale_values(map_value)
    V_value = (1 - w_map) * mf_value + w_map * map_value

    return V_value

# calculate the probability of choosing the left option.
def softmax_choice(V_left, V_right, beta, c = 0.0, bonus_left = 0.0, bonus_right = 0.0):
    V_diff = (V_left - V_right) + c * (bonus_left - bonus_right)
    choice_prob = 1.0 / (1.0 + np.exp(-beta * V_diff))

    return choice_prob




    
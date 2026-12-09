from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

# this code is to check choice sensitivity to account for poor parameter recovery performance on w_mf and eta.


def replay(data, parameters, decay, pearce_hall):
    # Saved map values are already scaled to 0–1; use that scale for Q too.
    alpha = 1.0 if decay else parameters["alpha"]
    k = parameters["K"] if decay else 0.0
    q = np.full(7, 0.5)
    monsters = np.arange(7)
    p = np.empty(len(data))
    last_block = None

    for i, trial in enumerate(data.itertuples(index = False)):
        if trial.blockID != last_block:
            q.fill(0.5)
            u_mf = u_map = 0.5
            last_block = trial.blockID

        w_mf = 1.0 - u_mf if pearce_hall else parameters["w_mf"]
        w_map = 1.0 - u_map if pearce_hall else parameters["w_map"]
        left, right = trial.left_stim, trial.right_stim
        map_diff = trial.V_map_left - trial.V_map_right
        p[i] = expit(trial.beta * (w_map * map_diff + w_mf * (q[left] - q[right])))

        chosen = left if trial.choice == 0 else right
        reward = trial.reward / 100.0
        error_mf = reward - q[chosen]
        q[chosen] += alpha * error_mf
        if decay:
            unchosen = monsters != chosen
            q[unchosen] += k * (0.5 - q[unchosen])

        if pearce_hall:
            eta = parameters["eta"]
            map_chosen = trial.V_map_left if trial.choice == 0 else trial.V_map_right
            u_mf = (1.0 - eta) * u_mf + eta * abs(error_mf)
            u_map = (1.0 - eta) * u_map + eta * abs(reward - map_chosen)

    return p


def main(root):
    sim_dir = root / "simulation_results_100_fixedbeta_fixedhazardrate"
    output_dir = sim_dir / "choice_checks"
    grids = {"alpha": [0.1, 0.5, 0.9], "K": [0.05, 0.35, 0.80],
             "eta": [0.05, 0.20, 0.60], "w_mf": [0.1, 0.5, 0.9],
             "w_map": [0.1, 0.5, 0.9]}
    columns = ["parameter_set", "blockID", "trialID", "ring_label", "peak_idx",
               "left_stim", "right_stim", "choice", "reward", "beta", "p_left",
               "V_map_left", "V_map_right", "V_mf_left", "V_mf_right",
               "w_map", "w_mf", "alpha", "K", "eta"]
    ablation_rows, sensitivity_rows = [], []

    for family in ["FreeWeights", "Pearce_Hall"]:
        for variant in ["NoDecay", "Decay"]:
            model_type = f"hybrid_{family}_{variant}"
            decay, pearce_hall = variant == "Decay", family == "Pearce_Hall"
            names = ["K" if decay else "alpha"] + (["eta"] if pearce_hall else ["w_mf", "w_map"])

            for file in sorted((sim_dir / model_type / "double_map").glob(f"{model_type}_double_parameter_set_*.csv")):
                data = pd.read_csv(file, usecols = columns).sort_values(["blockID", "trialID"]).reset_index(drop = True)
                parameters = {name: float(data[name].iloc[0]) for name in names}
                p = data["p_left"].to_numpy()
                # Confirm the replay matches this independent-weight simulation.
                np.testing.assert_allclose(replay(data, parameters, decay, pearce_hall), p, rtol = 0, atol = 1e-10)

                same_block = data["blockID"].eq(data["blockID"].shift())
                context = same_block & data["ring_label"].ne(data["ring_label"].shift())
                peak_only = same_block & ~context & data["peak_idx"].ne(data["peak_idx"].shift())
                block, index = data["blockID"].to_numpy(), np.arange(len(data))
                windows = {"all": np.ones(len(data), dtype = bool)}
                for label, events in [("context_change", context), ("peak_only_change", peak_only)]:
                    mask = np.zeros(len(data), dtype = bool)
                    for event in np.flatnonzero(events.to_numpy()):
                        mask |= (block == block[event]) & (np.abs(index - event) <= 5)
                    windows[label] = mask

                map_part = (data["w_map"] * (data["V_map_left"] - data["V_map_right"])).to_numpy()
                mf_part = (data["w_mf"] * (data["V_mf_left"] - data["V_mf_right"])).to_numpy()
                beta = data["beta"].to_numpy()
                remove_map = 100 * np.abs(p - expit(beta * mf_part))
                remove_mf = 100 * np.abs(p - expit(beta * map_part))
                dataset = {"model_type": model_type, "parameter_set": int(data["parameter_set"].iloc[0])}

                for window, mask in windows.items():
                    if mask.any():
                        ablation_rows.append({**dataset, "window": window, "n_trials": int(mask.sum()),
                                              "remove_map_pp": remove_map[mask].mean(),
                                              "remove_mf_pp": remove_mf[mask].mean()})

                for name in names:
                    for value in grids[name]:
                        changed = {**parameters, name: value}
                        difference = 100 * np.abs(replay(data, changed, decay, pearce_hall) - p)
                        for window, mask in windows.items():
                            if mask.any():
                                sensitivity_rows.append({**dataset, "window": window, "n_trials": int(mask.sum()),
                                                         "parameter": name, "true_value": parameters[name],
                                                         "test_value": value, "sensitivity_pp": difference[mask].mean()})

    if not ablation_rows:
        raise FileNotFoundError(f"No independent hybrid simulation CSVs found under {sim_dir}")
    output_dir.mkdir(parents = True, exist_ok = True)
    pd.DataFrame(ablation_rows).to_csv(output_dir / "ablation.csv", index = False)
    pd.DataFrame(sensitivity_rows).to_csv(output_dir / "sensitivity.csv", index = False)


if __name__ == "__main__":
    main(Path("/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model"))

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit


def compare_choices(data, fitted, decay):
    # The two fits share the map update, but FreeWeights has its own alpha or K.
    map_diff = (data["V_map_left"] - data["V_map_right"]).to_numpy()
    mf_diff = (data["V_mf_left"] - data["V_mf_right"]).to_numpy()
    alpha = 1.0 if decay else fitted["alpha"]
    k = fitted["K"] if decay else 0.0
    fitted_mf_diff = np.empty(len(data))
    q = np.full(7, 50.0)
    monsters = np.arange(len(q))
    last_block = None

    for i, trial in enumerate(data.itertuples(index = False)):
        if trial.blockID != last_block:
            q.fill(50.0)
            last_block = trial.blockID
        left, right = trial.left_stim, trial.right_stim
        fitted_mf_diff[i] = (q[left] - q[right]) / 100.0
        chosen = left if trial.choice == 0 else right
        q[chosen] += alpha * (trial.reward - q[chosen])
        if decay:
            unchosen = monsters != chosen
            q[unchosen] += k * (50.0 - q[unchosen])

    beta = data["beta"].to_numpy()  # Both hybrids use 4.4 in this run.
    p_ph = data["p_left"].to_numpy()
    p_fw = expit(beta * (fitted["w_map"] * map_diff + fitted["w_mf"] * fitted_mf_diff))

    # Isolate the map weight: freeze it at its mean and keep the original MF weight on each trial.
    mean_map, mean_mf = data[["w_map", "w_mf"]].mean()
    p_frozen = expit(beta * (mean_map * map_diff + data["w_mf"].to_numpy() * mf_diff))
    gap = 100 * np.abs(p_fw - p_ph)
    frozen_gap = 100 * np.abs(p_frozen - p_ph)
    # Opposite preferences in the generating systems; exclude numerical ties.
    disagree = (mf_diff * map_diff < 0) & (np.abs(mf_diff) > 1e-12) & (np.abs(map_diff) > 1e-12)

    return {
        "n_trials": len(data), "n_disagree": int(disagree.sum()),
        "ph_w_map_mean": mean_map, "ph_w_map_sd": data["w_map"].std(ddof = 0),
        "fw_w_map": fitted["w_map"], "ph_w_mf_mean": mean_mf, "fw_w_mf": fitted["w_mf"],
        "gap_pp": gap.mean(), "gap_disagree_pp": gap[disagree].mean() if disagree.any() else np.nan,
        "freeze_map_gap_pp": frozen_gap.mean(),
    }


def main(root):
    sim_dir = root / "simulation_results_100_fixedbeta_fixedhazardrate"
    fit_dir = root / "fitting_results" / "model_recovery_100_fixedbeta_fixedhazardrate"
    fits = pd.read_csv(fit_dir / "fit_performance.csv")
    columns = ["blockID", "left_stim", "right_stim", "choice", "reward", "beta", "p_left",
               "V_map_left", "V_map_right", "V_mf_left", "V_mf_right", "w_map", "w_mf"]

    rows = []
    for variant in ["NoDecay", "Decay"]:
        ph = f"hybrid_Pearce_Hall_{variant}"
        fw = f"hybrid_FreeWeights_{variant}"
        selected = fits.loc[(fits["model_type"] == ph) & (fits["fit_model_type"] == fw)
                            & (fits["comparison_status"] == "included") & fits["winning_model"].isin([ph, fw])]
        for (parameter_set, winner), group in selected.groupby(["parameter_set", "winning_model"]):
            file = sim_dir / ph / "double_map" / f"{ph}_double_parameter_set_{parameter_set:06d}.csv"
            data = pd.read_csv(file, usecols = columns)
            fitted = group.set_index("parameter")["mean"]
            rows.append({"variant": variant, "parameter_set": parameter_set, "winner": winner,
                         **compare_choices(data, fitted, decay = variant == "Decay")})

    if not rows:
        raise ValueError("No included Pearce-Hall datasets with a matching Pearce-Hall or FreeWeights winner.")
    results = pd.DataFrame(rows)
    results.to_csv(fit_dir / "pearce_hall_choice_gaps.csv", index = False)
    summary = results.groupby(["variant", "winner"]).agg(
        datasets = ("parameter_set", "size"), ph_w_map = ("ph_w_map_mean", "mean"),
        ph_w_map_sd = ("ph_w_map_sd", "mean"), fw_w_map = ("fw_w_map", "mean"),
        gap_pp = ("gap_pp", "mean"), gap_disagree_pp = ("gap_disagree_pp", "mean"),
        freeze_map_gap_pp = ("freeze_map_gap_pp", "mean"))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main(Path("/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model"))

import os
import numpy as np
import pandas as pd

if __name__ == "__main__":
    model_types = ["flat_NoDecay", "flat_Decay", "hybrid_FreeWeights_NoDecay", "hybrid_FreeWeights_Decay", "hybrid_Pearce_Hall_NoDecay", "hybrid_Pearce_Hall_Decay", "full_Bayesian"]
    output_root = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/fitting_results/model_recovery_100_fixedbeta_fixedhazardrate"

    # run once after all model-recovery SLURM tasks have finished
    summaries = []

    for model_type in model_types:
        for fit_model_type in model_types:
            output_dir = os.path.join(output_root, model_type, fit_model_type)
            if not os.path.isdir(output_dir):
                continue

            prefix = f"{model_type}_double_parameter_set_"
            suffix = f"_fit_{fit_model_type}_summary.csv"
            csv_files = sorted(f for f in os.listdir(output_dir) if f.startswith(prefix) and f.endswith(suffix) and f[len(prefix):-len(suffix)].isdigit())

            for csv_file in csv_files:
                summaries.append(pd.read_csv(os.path.join(output_dir, csv_file)))

    if not summaries:
        raise ValueError("No model-recovery summary CSV files found.")

    performance = pd.concat(summaries, ignore_index = True)
    keys = ["model_type", "parameter_set", "fit_model_type"]

    # Each score repeats on parameter rows; compare each fitted model once.
    fits = performance.drop_duplicates(keys).copy()
    fits["comparison_status"] = "incomplete"
    fits["winning_model"] = pd.Series(pd.NA, index = fits.index, dtype = "string")
    fits["delta_elpd_loo"] = np.nan
    confusion = pd.DataFrame(0, index = pd.Index(model_types, name = "model_type"), columns = pd.Index(model_types, name = "winning_model"))

    # Save diagnostic warnings for inspection; do not apply automatic cutoffs.
    for (model_type, parameter_set), group in fits.groupby(["model_type", "parameter_set"], sort = False):
        if set(group["fit_model_type"]) != set(model_types):
            continue
        if not np.isfinite(group["elpd_loo"]).all():
            fits.loc[group.index, "comparison_status"] = "nonfinite_score"
            continue

        best_score = group["elpd_loo"].max()
        fits.loc[group.index, "delta_elpd_loo"] = best_score - group["elpd_loo"]
        best = group.loc[np.isclose(group["elpd_loo"], best_score, rtol = 0.0, atol = 1e-9)]
        if len(best) != 1:
            fits.loc[group.index, "comparison_status"] = "tied"
            continue

        winner = best["fit_model_type"].iloc[0]
        fits.loc[group.index, "comparison_status"] = "included"
        fits.loc[group.index, "winning_model"] = winner
        confusion.loc[model_type, winner] += 1

    comparison = fits[keys + ["comparison_status", "winning_model", "delta_elpd_loo"]]
    performance = performance.merge(comparison, on = keys, how = "left", validate = "many_to_one")
    performance = performance.sort_values(keys + ["parameter"]).reset_index(drop = True)

    performance_path = os.path.join(output_root, "fit_performance.csv")
    tmp_performance = f"{performance_path}.part.{os.getpid()}.csv"
    performance.to_csv(tmp_performance, index = False)
    os.replace(tmp_performance, performance_path)

    # Rows = generating models; columns = selected models; cells = dataset counts.
    confusion_path = os.path.join(output_root, "confusion_matrix.csv")
    tmp_confusion = f"{confusion_path}.part.{os.getpid()}.csv"
    confusion.to_csv(tmp_confusion)
    os.replace(tmp_confusion, confusion_path)




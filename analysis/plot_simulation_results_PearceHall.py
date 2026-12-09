import os
from glob import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METRICS = ["w_mf", "w_map", "agreement", "V_mf_diff", "V_map_diff"]
POSITIONS = np.arange(-5, 6)


def extract_change_windows(input_dir):
    """Read one model's double_map folder; each CSV is one participant.

    Context change: ring_label differs from the preceding trial.
    Peak-only change: mu differs, but ring_label does not.
    Position 0 is the first trial with the changed context or peak.
    Saved weights and values are pre-feedback on the indicated trial.
    Windows include available trials from -5 to +5 within the same block.
    """
    windows = []
    files = sorted(glob(os.path.join(input_dir, "*_double_parameter_set_*.csv")))
    if not files:
        raise FileNotFoundError(f"No double-map simulation CSVs found in {input_dir}")

    for file in files:
        data = pd.read_csv(file)
        participant = os.path.splitext(os.path.basename(file))[0]
        data["V_mf_diff"] = data["V_mf_left"] - data["V_mf_right"]
        data["V_map_diff"] = data["V_map_left"] - data["V_map_right"]
        valid = data[["V_mf_diff", "V_map_diff"]].notna().all(axis=1)
        data["agreement"] = (data["V_mf_diff"].gt(0) == data["V_map_diff"].gt(0)).astype(float).where(valid)

        for block, g in data.groupby("blockID", sort=False):
            g = g.sort_values("trialID").reset_index(drop=True)
            context_change = g["ring_label"].ne(g["ring_label"].shift())
            peak_change = g["mu"].ne(g["mu"].shift()) & ~context_change
            context_change.iloc[0] = False
            peak_change.iloc[0] = False

            for change_type, changes in [("peak_change", peak_change), ("context_change", context_change)]:
                for event_trial in g.loc[changes, "trialID"]:
                    position = g["trialID"] - event_trial
                    mask = position.between(-5, 5)
                    window = g.loc[mask, METRICS].copy()
                    window["participant"] = participant
                    window["blockID"] = block
                    window["event_trial"] = event_trial
                    window["change_type"] = change_type
                    window["position"] = position.loc[mask].to_numpy()
                    windows.append(window)

    return pd.concat(windows, ignore_index=True)


def summarize_windows(windows, n_boot=2000, random_seed=42):
    """Equal participant weighting; pointwise 95% participant-bootstrap CIs.

    Events are first averaged within each participant and position.
    Whole participant trajectories are then resampled with replacement.
    With only one participant, the mean is shown without a CI.
    """
    participant_means = windows.groupby(["participant", "change_type", "position"], as_index=False)[METRICS].mean()
    rng = np.random.default_rng(random_seed)
    summaries = []

    for change_type, group in participant_means.groupby("change_type", sort=False):
        participants = group["participant"].unique()
        n = len(participants)
        draws = rng.integers(0, n, size=(n_boot, n)) if n > 1 else None

        for metric in METRICS:
            values = group.pivot(index="participant", columns="position", values=metric).reindex(index=participants, columns=POSITIONS).to_numpy()
            counts = np.isfinite(values).sum(axis=0)
            mean = np.divide(np.nansum(values, axis=0), counts, out=np.full(11, np.nan), where=counts > 0)
            low, high = np.full(11, np.nan), np.full(11, np.nan)

            if draws is not None:
                samples = values[draws]
                sample_counts = np.isfinite(samples).sum(axis=1)
                boot_means = np.divide(np.nansum(samples, axis=1), sample_counts, out=np.full((n_boot, 11), np.nan), where=sample_counts > 0)
                for j in np.flatnonzero(counts > 1):
                    low[j], high[j] = np.nanquantile(boot_means[:, j], [0.025, 0.975])

            summaries.append(pd.DataFrame({"change_type": change_type, "position": POSITIONS, "metric": metric, "mean": mean, "ci_low": low, "ci_high": high, "n_participants": counts}))

    return participant_means, pd.concat(summaries, ignore_index=True)


def plot_simulation_changes(input_dir, output_dir=None):
    """Create exactly four figures for one hybrid model; optionally save PNGs.

    Returns figures, event-window data, participant means, and plot summaries.
    Use separate calls for different models; do not pool model folders.
    """
    windows = extract_change_windows(input_dir)
    participant_means, summary = summarize_windows(windows)
    figures = {}
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    def draw_line(ax, change_type, metric, label, color):
        g = summary.loc[summary["change_type"].eq(change_type) & summary["metric"].eq(metric)].sort_values("position")
        x = g["position"].to_numpy()
        ax.plot(x, g["mean"].to_numpy(), color=color, marker="o", label=label)
        ax.fill_between(x, g["ci_low"].to_numpy(), g["ci_high"].to_numpy(), color=color, alpha=0.2)

    for figure_type in ["weights", "agreement"]:
        for change_type, event_label in [("peak_change", "Peak-only change"), ("context_change", "Context change")]:
            fig, axes = plt.subplots(1, 1, figsize=(8, 4), squeeze=False)
            axes = axes[:, 0]
            fig.subplots_adjust(left=0.13, right=0.97, bottom=0.11, top=0.92, hspace=0.16)
            axes[0].set_title(f"{figure_type.capitalize()} around {event_label.lower()}")

            if figure_type == "weights":
                draw_line(axes[0], change_type, "w_mf", "Map-free weight", "#F8766D")
                draw_line(axes[0], change_type, "w_map", "Map-based weight", "#619CFF")
                axes[0].set_ylabel("Weight")
            else:
                draw_line(axes[0], change_type, "agreement", "Agreement", "#00A078")
                axes[0].set_ylabel("Proportion agreeing")

            axes[0].set_ylim(-0.03, 1.03)
            if figure_type == "agreement":
                # Average across the 11 positions within each participant,
                # then across participants, separately for each change type.
                differences = participant_means.loc[participant_means["change_type"].eq(change_type)].groupby("participant")[["V_mf_diff", "V_map_diff"]].mean().mean()
                text = f"Mean V(left) − V(right), trials −5 to +5\nMap-free: {differences['V_mf_diff']:.3f}\nMap-based: {differences['V_map_diff']:.3f}"
                axes[0].text(0.03, 0.97, text, transform=axes[0].transAxes, ha="left", va="top")
            axes[-1].set_xlabel(f"Trial relative to {event_label.lower()}")
            axes[-1].set_xticks(POSITIONS)

            for ax in axes:
                ax.axvline(0, color="black", linewidth=1, linestyle="--")
                ax.legend(loc="upper right", frameon=False)

            name = f"{figure_type}_{change_type}"
            figures[name] = fig
            if output_dir is not None:
                fig.savefig(os.path.join(output_dir, name + ".png"), dpi=300)

    plt.show()
    return figures, windows, participant_means, summary


if __name__ == "__main__":
    base_dir = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/simulation_results_100_fixedbeta_fixedhazardrate"
    output_dir = "/data/42-julia-hpc-rz-neurowis/shx98ds/compass_model/fitting_results/parameter_recovery_100_fixedbeta_fixedhazardrate/analysis/plots"
    model_types = ["hybrid_Pearce_Hall_NoDecay", "hybrid_Pearce_Hall_Decay"]
    results = {}

    for model_type in model_types:
        input_dir = os.path.join(base_dir, model_type, "double_map")
        results[model_type] = plot_simulation_changes(input_dir, output_dir=os.path.join(output_dir, model_type))

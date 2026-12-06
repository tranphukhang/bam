
"""
Compare BAM actuator models M1-M6 for Feetech STS3215.

Metrics:
    - Position MAE  [mrad]
    - Velocity MAE  [rad/s]
    - Position RMSE [mrad]
    - Velocity RMSE [rad/s]

Backends:
    - BAM Reference Simulator (default)
    - MuJoCo CPU Simulator

Based on the evaluation procedure in BAM bam/mae.py
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from bam.logs import Logs
from bam.model import load_model
from bam import simulate


# ============================================================
# 1. Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_LOGDIR = (
    ROOT_DIR / "data" / "feetech_sts3215_processed"
)

DEFAULT_PARAMDIR = (
    ROOT_DIR / "bam" / "params" / "feetech_sts3215_7_4V"
)

MODEL_NAMES = [f"M{i}" for i in range(1, 7)]

METRICS = {
    "mae_q": ("Position MAE", "mrad"),
    "mae_dq": ("Velocity MAE", "rad/s"),
    "rmse_q": ("Position RMSE", "mrad"),
    "rmse_dq": ("Velocity RMSE", "rad/s"),
}


# ============================================================
# 2. Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Compare BAM models M1-M6"
    )

    parser.add_argument(
        "--logdir",
        type=Path,
        default=DEFAULT_LOGDIR,
        help="Directory containing processed experimental logs",
    )

    parser.add_argument(
        "--paramdir",
        type=Path,
        default=DEFAULT_PARAMDIR,
        help="Directory containing identified model parameters",
    )

    parser.add_argument(
        "--mujoco",
        action="store_true",
        help="Use MuJoCo CPU instead of BAM Reference Simulator",
    )

    return parser.parse_args()


# ============================================================
# 3. Calculate error metrics
# ============================================================

def calculate_metrics(q_real, dq_real, q_sim, dq_sim):

    q_real = np.asarray(q_real, dtype=float).reshape(-1)
    dq_real = np.asarray(dq_real, dtype=float).reshape(-1)

    q_sim = np.asarray(q_sim, dtype=float).reshape(-1)
    dq_sim = np.asarray(dq_sim, dtype=float).reshape(-1)

    if not (
        q_real.shape == dq_real.shape
        == q_sim.shape == dq_sim.shape
    ):
        raise ValueError(
            "Experimental and simulated trajectories "
            "have different lengths."
        )

    e_q = q_real - q_sim
    e_dq = dq_real - dq_sim

    if not (
        np.all(np.isfinite(e_q))
        and np.all(np.isfinite(e_dq))
    ):
        raise ValueError("Non-finite trajectory error detected.")

    # Position MAE [mrad]
    mae_q = np.mean(np.abs(e_q)) * 1000.0

    # Velocity MAE [rad/s]
    mae_dq = np.mean(np.abs(e_dq))

    # Position RMSE [mrad]
    rmse_q = np.sqrt(np.mean(e_q**2)) * 1000.0

    # Velocity RMSE [rad/s]
    rmse_dq = np.sqrt(np.mean(e_dq**2))

    return {
        "mae_q": float(mae_q),
        "mae_dq": float(mae_dq),
        "rmse_q": float(rmse_q),
        "rmse_dq": float(rmse_dq),
    }


# ============================================================
# 4. Simulate one experimental log
# ============================================================

def evaluate_log(model, log, use_mujoco=False):

    # Experimental position and velocity
    q_real = np.array(
        [entry["position"] for entry in log["entries"]]
    )

    dq_real = np.array(
        [entry["speed"] for entry in log["entries"]]
    )

    # --------------------------------------------------------
    # MuJoCo CPU Simulator
    # --------------------------------------------------------

    if use_mujoco:

        from bam import mujoco as mujoco_backend

        simulator = mujoco_backend.Simulator(
            model,
            command_delay=True,
        )

        q_sim, dq_sim, _ = simulator.rollout_log(
            log,
            reset_period=None,
        )

    # --------------------------------------------------------
    # BAM Reference Simulator
    # --------------------------------------------------------

    else:

        simulator = simulate.Simulator(model)

        q_sim, dq_sim, _ = simulator.rollout_log(
            log,
            reset_period=None,
            simulate_control=True,
        )

    # Compare simulation against experimental data
    return calculate_metrics(
        q_real,
        dq_real,
        q_sim,
        dq_sim,
    )


# ============================================================
# 5. Evaluate all six models
# ============================================================

def evaluate_models(logs, paramdir, use_mujoco=False):

    results = {}

    for model_name in MODEL_NAMES:

        param_file = paramdir / f"{model_name.lower()}.json"

        if not param_file.is_file():
            raise FileNotFoundError(param_file)

        print("\n" + "=" * 65)
        print(f"Evaluating {model_name}")
        print("=" * 65)

        model = load_model(str(param_file))

        results[model_name] = {
            metric: [] for metric in METRICS
        }

        for index, log in enumerate(logs, start=1):

            try:

                metrics = evaluate_log(
                    model,
                    log,
                    use_mujoco=use_mujoco,
                )

            except Exception as exc:

                raise RuntimeError(
                    f"{model_name}: failed to evaluate "
                    f"{log['filename']}"
                ) from exc

            for metric, value in metrics.items():

                results[model_name][metric].append(value)

            if index % 10 == 0 or index == len(logs):

                print(
                    f"  Progress: {index}/{len(logs)} logs"
                )

        for metric in METRICS:

            results[model_name][metric] = np.asarray(
                results[model_name][metric]
            )

    return results


# ============================================================
# 6. Print statistical results
# ============================================================

def print_results(results):

    print("\n" + "=" * 85)
    print("MODEL COMPARISON - EXPERIMENTAL VS SIMULATION")
    print("=" * 85)

    for metric, (title, unit) in METRICS.items():

        print(f"\n{title} [{unit}]")
        print("-" * 75)

        print(
            f"{'Model':<10}"
            f"{'Mean':>12}"
            f"{'Median':>12}"
            f"{'Std':>12}"
            f"{'Min':>12}"
            f"{'Max':>12}"
        )

        print("-" * 75)

        for model_name in MODEL_NAMES:

            values = results[model_name][metric]

            print(
                f"{model_name:<10}"
                f"{np.mean(values):>12.4f}"
                f"{np.median(values):>12.4f}"
                f"{np.std(values):>12.4f}"
                f"{np.min(values):>12.4f}"
                f"{np.max(values):>12.4f}"
            )

        best_mean = min(
            MODEL_NAMES,
            key=lambda name: np.mean(
                results[name][metric]
            ),
        )

        best_median = min(
            MODEL_NAMES,
            key=lambda name: np.median(
                results[name][metric]
            ),
        )

        print("-" * 75)
        print(f"Lowest mean:   {best_mean}")
        print(f"Lowest median: {best_median}")


# ============================================================
# 7. Plot boxplots
# ============================================================

def plot_boxplot(
    results,
    metric,
    backend_name,
    num_logs,
):

    title, unit = METRICS[metric]

    values = [
        results[model_name][metric]
        for model_name in MODEL_NAMES
    ]

    positions = np.arange(1, len(MODEL_NAMES) + 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.6,
        showmeans=True,
        meanline=True,
        patch_artist=True,
        boxprops=dict(
            facecolor="steelblue",
            alpha=0.6,
        ),
        medianprops=dict(
            color="black",
            linewidth=1.5,
        ),
        meanprops=dict(
            color="firebrick",
            linestyle="--",
            linewidth=1.5,
        ),
        flierprops=dict(
            marker="o",
            markerfacecolor="none",
            markeredgecolor="black",
            markersize=6,
        ),
    )

    # Annotate median values
    for pos, data in zip(positions, values):

        median = np.median(data)

        ax.text(
            pos + 0.35,
            median,
            f"{median:.2f}",
            ha="left",
            va="center",
            fontsize=9,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(MODEL_NAMES)

    ax.set_xlabel("Friction model")
    ax.set_ylabel(f"{title} [{unit}]")

    ax.set_title(
        f"{title} - Feetech STS3215\n"
        f"{backend_name} | {num_logs} experimental logs"
    )

    ax.set_xlim(0.5, len(MODEL_NAMES) + 0.8)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    ax.legend(
        [bp["medians"][0], bp["means"][0]],
        ["Median", "Mean"],
        loc="upper right",
    )

    fig.tight_layout()


# ============================================================
# 8. Main
# ============================================================

def main():

    args = parse_args()

    backend_name = (
        "MuJoCo CPU"
        if args.mujoco
        else "BAM Reference Simulator"
    )

    logs = Logs(str(args.logdir)).logs

    if not logs:
        raise RuntimeError(
            f"No experimental logs found in {args.logdir}"
        )

    logs = sorted(
        logs,
        key=lambda log: log["filename"],
    )

    print("=" * 65)
    print("FEETECH STS3215 - MODEL COMPARISON")
    print("=" * 65)

    print(f"Backend:       {backend_name}")
    print(f"Log directory: {args.logdir}")
    print(f"Parameters:    {args.paramdir}")
    print(f"Number of logs: {len(logs)}")
    print(f"Models:         {', '.join(MODEL_NAMES)}")

    # Evaluate all models
    results = evaluate_models(
        logs,
        args.paramdir,
        use_mujoco=args.mujoco,
    )

    # Print statistics
    print_results(results)

    # Generate four independent figures
    for metric in METRICS:

        plot_boxplot(
            results,
            metric,
            backend_name,
            len(logs),
        )

    plt.show()


if __name__ == "__main__":
    main()

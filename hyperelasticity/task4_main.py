"""Task 4: Concentric Sampled Deformation Gradients — Modular Generalization & Architecture Control."""

import datetime
import os
import time

from data import load_all_concentric_data
import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import losses as tl
from matplotlib import pyplot as plt
import models as tm
import numpy as np
from plot_recipes import (
    plot_componentwise_stress,
    plot_stress_parity,
    plot_task4_architecture_ablation,
    plot_task4_generalization_curves,
)
from task1_main import strain_energy

now = datetime.datetime.now

# ===========================================================================
# USER CONTROL PANEL — Change these settings to run one step at a time
# ===========================================================================
CONCENTRIC_DIR = (
    r"G:\Y_AXIS\Darmstadt\Studies\Sem_4\Tut_on_ML\Task_2\TutorialML"
    r"\TutorialMLinSolidMechanics\hyperelasticity\concentric"
)

# Select ONE mode per run:
#   "single_inspect" -> Fast 1-split check on chosen N_calib (inspect parity/curves)
#   "dataset_sweep"  -> Sweep N_CALIB_LIST across N_REPEATS (saves per-model .npz)
#   "arch_ablation"  -> Sweep (n_hidden, width) architectures (saves per-model .npz)
#   "plot_only"      -> Load existing .npz files and plot combined results immediately
MODE = "arch_ablation"

# Choose which model(s) to run in the active mode: ["pann"], ["naive_ffnn"], or ["pann", "naive_ffnn"]
MODELS_TO_RUN = ["pann","naive_ffnn"]

# --- Settings for MODE = "single_inspect" ---
INSPECT_N_CALIB = 4          # Try 2 or 4 first, then 64 to observe the contrast
INSPECT_STEPS = 15_000
INSPECT_TEST_CASES = 2       # Number of unseen test paths to plot in detail
DETAIL_N_CALIB = 80           # Calibration size at which Runs 1..5 are overlaid
DETAIL_TEST_CASES = 1        # Number of fixed test paths picked once for 3x3 plots

# --- Settings for MODE = "dataset_sweep" ---
N_CALIB_LIST = [1, 2, 4, 8, 16, 32, 64, 80]
N_REPEATS = 5                # Set to 1 or 2 for a fast dry-run, 5 for final curves
STEPS_SWEEP = 15_000

# --- Settings for MODE = "arch_ablation" ---
N_CALIB_ARCH = 64            # Fixed calibration path count while varying network size
STEPS_ARCH = 20_000
ARCH_GRIDS = {
    "pann": [(1, 1), (1, 2), (1, 4), (1, 8), (2, 8), (2, 16)],
    "naive_ffnn": [(1, 4), (1, 8), (2, 8), (2, 16), (3, 16), (3, 32)],
}

BATCH_SIZE = 32
# ===========================================================================


def combine_weighted_dataset_dict(
    dataset_dict: dict, weights_dict: dict | None = None
):
    """Concatenates selected load paths into single (F, P, weights) arrays."""
    F_list, P_list, weight_list = [], [], []

    for case_name, data in dataset_dict.items():
        F_case = data["F"]
        P_case = data["P"]
        n_samples = F_case.shape[0]

        F_list.append(F_case)
        P_list.append(P_case)

        w_val = (
            weights_dict[case_name]
            if (weights_dict is not None and case_name in weights_dict)
            else 1.0
        )
        weight_list.append(jnp.full((n_samples, 1, 1), w_val, dtype=jnp.float32))

    return (
        jnp.concatenate(F_list, axis=0),
        jnp.concatenate(P_list, axis=0),
        jnp.concatenate(weight_list, axis=0),
    )


def evaluate_stress_metrics(model_, dataset_dict: dict) -> tuple[float, float]:
    """Returns (mean_mse, relative_frobenius_error) evaluated path-by-path."""
    if not dataset_dict:
        return 0.0, 0.0

    batched_model = jax.vmap(model_)
    sq_err_sum = 0.0
    true_sq_sum = 0.0
    total_elements = 0

    for data in dataset_dict.values():
        P_true = data["P"]
        P_pred = batched_model(data["F"])
        diff = P_pred - P_true

        sq_err_sum += float(jnp.sum(diff ** 2))
        true_sq_sum += float(jnp.sum(P_true ** 2))
        total_elements += P_true.size

    mse = sq_err_sum / max(total_elements, 1)
    rel_err = float(np.sqrt(sq_err_sum)) / max(float(np.sqrt(true_sq_sum)), 1e-12)
    return mse, rel_err


def calibrate_model(
    model_type: str,
    F_train: jnp.ndarray,
    P_train: jnp.ndarray,
    weights_train: jnp.ndarray,
    init_key,
    fit_key,
    steps: int,
    batch_size: int = 32,
    width: int = 16,
    n_hidden: int | None = None,
):
    """Builds, calibrates with WeightedMSE, and finalizes either NaiveFFNN or PANN."""
    model = tm.build(
        model_type=model_type,
        key=init_key,
        width=width,
        n_hidden=n_hidden,
    )
    eff_batch = min(batch_size, F_train.shape[0])

    model, _ = klax.fit(
        model,
        (F_train, P_train, weights_train),
        batch_size=eff_batch,
        steps=steps,
        loss_fn=tl.WeightedMSE(),
        history=klax.HistoryCallback(log_every=steps + 1),
        key=fit_key,
    )
    return klax.finalize(model)


# ---------------------------------------------------------------------------
# MODE 1: Single-Split Visual Inspection
# ---------------------------------------------------------------------------
def run_single_inspection(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
):
    print("\n" + "#" * 85)
    print(f"MODE = 'single_inspect' | N_calib = {INSPECT_N_CALIB} | Models = {MODELS_TO_RUN}")
    print("#" * 85)

    rng = np.random.default_rng(seed=100)
    shuffled = list(rng.permutation(all_path_names))
    calib_subset = {k: concentric_data[k] for k in shuffled[:INSPECT_N_CALIB]}
    test_subset = {k: concentric_data[k] for k in shuffled[INSPECT_N_CALIB:]}

    F_train, P_train, w_train = combine_weighted_dataset_dict(calib_subset, loss_weights)
    sample_test_keys = list(test_subset.keys())[:INSPECT_TEST_CASES]
    sample_test_dict = {k: test_subset[k] for k in sample_test_keys}

    key = jrandom.PRNGKey(2026)

    for model_type in MODELS_TO_RUN:
        key, k_init, k_fit = jrandom.split(key, 3)
        t0 = time.perf_counter()
        model_ = calibrate_model(
            model_type=model_type,
            F_train=F_train,
            P_train=P_train,
            weights_train=w_train,
            init_key=k_init,
            fit_key=k_fit,
            steps=INSPECT_STEPS,
            batch_size=BATCH_SIZE,
        )
        dt = time.perf_counter() - t0

        train_mse, train_rel = evaluate_stress_metrics(model_, calib_subset)
        test_mse, test_rel = evaluate_stress_metrics(model_, test_subset)

        print(
            f"[{model_type.upper():<10s}] (N_calib={INSPECT_N_CALIB}, {dt:.1f}s) | "
            f"Train MSE={train_mse:.3e} ({train_rel*100:.2f}%) | "
            f"All-Test MSE={test_mse:.3e} ({test_rel*100:.2f}%)"
        )

        # Predict on selected test paths for parity & component inspection
        preds_sample = {
            k: {"P_pred": jax.vmap(model_)(d["F"])}
            for k, d in sample_test_dict.items()
        }
        plot_stress_parity(
            sample_test_dict,
            preds_sample,
            title_prefix=f"{model_type} (N_calib={INSPECT_N_CALIB}) Test Parity",
        )
        plot_componentwise_stress(
            sample_test_dict,
            preds_sample,
            title_prefix=f"{model_type} (N_calib={INSPECT_N_CALIB}) Test",
        )


# ---------------------------------------------------------------------------
# MODE 2: Sample-Complexity Sweep (Resumable per model)
# ---------------------------------------------------------------------------
def plot_multi_run_componentwise_stress(
    test_dict: dict,
    run_preds_list: list[dict],
    title_prefix: str = "Task 4 Multi-Run Stress Components",
):
    """
    Plots all 9 PK1 stress components (P_11 to P_33) for each fixed test path,
    overlaying Ground Truth against Run 1 .. Run N in a single 3x3 figure.
    """
    run_colors = plt.cm.tab10.colors[: len(run_preds_list)]

    for case_name, data in test_dict.items():
        P_true = np.array(data["P"])  # (N_steps, 3, 3)
        steps = np.arange(P_true.shape[0])

        fig, axes = plt.subplots(
            3, 3, figsize=(14.5, 10.2), sharex=True, layout="constrained"
        )

        for i in range(3):
            for j in range(3):
                ax = axes[i, j]
                ax.plot(
                    steps,
                    P_true[:, i, j],
                    color="black",
                    linewidth=2.3,
                    label="True",
                    zorder=10,
                )

                for r_idx, run_preds in enumerate(run_preds_list):
                    P_run = np.array(run_preds[case_name]["P_pred"])
                    ax.plot(
                        steps,
                        P_run[:, i, j],
                        color=run_colors[r_idx],
                        linestyle="--",
                        linewidth=1.6,
                        alpha=0.9,
                        label=f"Run {r_idx + 1}",
                    )

                ax.set_title(rf"$P_{{{i + 1}{j + 1}}}$", fontsize=11, fontweight="bold")
                ax.grid(True, linestyle="--", alpha=0.4)
                if j == 0:
                    ax.set_ylabel("PK1 Stress [MPa]", fontsize=9.5)
                if i == 2:
                    ax.set_xlabel("Load Step", fontsize=9.5)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(
            f"{title_prefix} — Test Case: '{case_name}'",
            fontsize=13,
            fontweight="bold",
        )
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=len(run_preds_list) + 1,
            fontsize=10,
            frameon=True,
        )
        plt.show()


def run_dataset_sweep(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
    base_dir: str,
):
    print("\n" + "#" * 85)
    print(f"MODE = 'dataset_sweep' | Models = {MODELS_TO_RUN} | Repeats = {N_REPEATS}")
    print("#" * 85)

    # Pick 2 random test paths ONCE so all 5 runs are plotted on the exact same trajectories
    rng_plot = np.random.default_rng(seed=42)
    plot_test_names = list(
        rng_plot.choice(all_path_names, size=DETAIL_TEST_CASES, replace=False)
    )
    plot_test_dict = {k: concentric_data[k] for k in plot_test_names}
    print(f"Fixed test paths selected for multi-run 3x3 plots: {plot_test_names}")

    n_sizes = len(N_CALIB_LIST)

    for m_idx, model_type in enumerate(MODELS_TO_RUN):
        test_mse_mat = np.zeros((n_sizes, N_REPEATS))
        test_rel_mat = np.zeros((n_sizes, N_REPEATS))
        train_mse_mat = np.zeros((n_sizes, N_REPEATS))
        detail_run_preds = []  # Stores Run 1..N_REPEATS predictions at DETAIL_N_CALIB

        # Use deterministic model-specific PRNG stream so separate runs are identical
        master_key = jrandom.PRNGKey(2026 if model_type == "naive_ffnn" else 7070)

        for rep in range(N_REPEATS):
            rng = np.random.default_rng(seed=100 + rep)
            shuffled_paths = list(rng.permutation(all_path_names))
            print(f"\n--- [{model_type.upper()}] Repetition {rep + 1} / {N_REPEATS} ---")

            for s_idx, n_calib in enumerate(N_CALIB_LIST):
                calib_subset = {k: concentric_data[k] for k in shuffled_paths[:n_calib]}
                test_subset = {k: concentric_data[k] for k in shuffled_paths[n_calib:]}

                F_train, P_train, w_train = combine_weighted_dataset_dict(
                    calib_subset, loss_weights
                )
                master_key, k_init, k_fit = jrandom.split(master_key, 3)

                t0 = time.perf_counter()
                model_ = calibrate_model(
                    model_type=model_type,
                    F_train=F_train,
                    P_train=P_train,
                    weights_train=w_train,
                    init_key=k_init,
                    fit_key=k_fit,
                    steps=STEPS_SWEEP,
                    batch_size=BATCH_SIZE,
                )
                dt = time.perf_counter() - t0

                tr_mse, _ = evaluate_stress_metrics(model_, calib_subset)
                te_mse, te_rel = evaluate_stress_metrics(model_, test_subset)

                train_mse_mat[s_idx, rep] = tr_mse
                test_mse_mat[s_idx, rep] = te_mse
                test_rel_mat[s_idx, rep] = te_rel

                # Record predictions on the 2 fixed test paths at DETAIL_N_CALIB
                if n_calib == DETAIL_N_CALIB:
                    detail_run_preds.append({
                        k: {"P_pred": jax.vmap(model_)(d["F"])}
                        for k, d in plot_test_dict.items()
                    })

                print(
                    f"  [Rep {rep + 1} | N_calib={n_calib:2d} | {model_type:<10s}] "
                    f"Train MSE={tr_mse:.3e} | Test MSE={te_mse:.3e} | "
                    f"Test RelErr={te_rel * 100:6.2f}% ({dt:.1f}s)"
                )

        # Plot P_11 .. P_33 comparing True vs Run 1, Run 2, Run 3, Run 4, Run 5
        if detail_run_preds:
            plot_multi_run_componentwise_stress(
                plot_test_dict,
                detail_run_preds,
                title_prefix=f"Task 4 {model_type.upper()} (N_calib={DETAIL_N_CALIB}): Runs 1–{N_REPEATS}",
            )

        save_file = os.path.join(base_dir, f"task4_sweep_{model_type}.npz")
        np.savez(
            save_file,
            n_calib_list=np.array(N_CALIB_LIST),
            train_mse=train_mse_mat,
            test_mse=test_mse_mat,
            test_rel_err=test_rel_mat,
        )
        print(f"\nSaved {model_type} sweep results to: {save_file}")

    load_and_plot_saved_results(base_dir, plot_arch=False)


# ---------------------------------------------------------------------------
# MODE 3: Architecture Ablation (Resumable per model)
# ---------------------------------------------------------------------------
def run_architecture_ablation(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
    base_dir: str,
):
    print("\n" + "#" * 85)
    print(f"MODE = 'arch_ablation' | N_calib = {N_CALIB_ARCH} | Models = {MODELS_TO_RUN}")
    print("#" * 85)

    rng = np.random.default_rng(seed=42)
    shuffled = list(rng.permutation(all_path_names))
    calib_subset = {k: concentric_data[k] for k in shuffled[:N_CALIB_ARCH]}
    test_subset = {k: concentric_data[k] for k in shuffled[N_CALIB_ARCH:]}

    F_train, P_train, w_train = combine_weighted_dataset_dict(calib_subset, loss_weights)

    for model_type in MODELS_TO_RUN:
        configs = ARCH_GRIDS[model_type]
        key = jrandom.PRNGKey(999 if model_type == "pann" else 555)

        rows = []
        print(f"\n--- Sweeping architectures for [{model_type.upper()}] ---")
        for n_hidden, width in configs:
            key, k_init, k_fit = jrandom.split(key, 3)

            tmp_model = tm.build(
                model_type=model_type, key=k_init, width=width, n_hidden=n_hidden
            )
            n_params = tm.count_parameters(tmp_model)

            t0 = time.perf_counter()
            model_ = calibrate_model(
                model_type=model_type,
                F_train=F_train,
                P_train=P_train,
                weights_train=w_train,
                init_key=k_init,
                fit_key=k_fit,
                steps=STEPS_ARCH,
                batch_size=BATCH_SIZE,
                width=width,
                n_hidden=n_hidden,
            )
            dt = time.perf_counter() - t0

            tr_mse, _ = evaluate_stress_metrics(model_, calib_subset)
            te_mse, te_rel = evaluate_stress_metrics(model_, test_subset)

            rows.append([n_hidden, width, n_params, tr_mse, te_mse, te_rel])
            print(
                f"  {model_type:<10s} ({n_hidden}x{width:2d}) | Params={n_params:5d} | "
                f"Train MSE={tr_mse:.3e} | Test MSE={te_mse:.3e} | "
                f"Test RelErr={te_rel * 100:6.2f}% ({dt:.1f}s)"
            )

        save_file = os.path.join(base_dir, f"task4_arch_{model_type}.npz")
        np.savez(save_file, rows=np.array(rows, dtype=np.float64))
        print(f"Saved {model_type} architecture results to: {save_file}")

    load_and_plot_saved_results(base_dir, plot_sweep=False)


# ---------------------------------------------------------------------------
# MODE 4: Load & Combine Any Saved .npz Files for Tables & Plots
# ---------------------------------------------------------------------------
def load_and_plot_saved_results(
    base_dir: str, plot_sweep: bool = True, plot_arch: bool = True
):
    if plot_sweep:
        sweep_results = {}
        n_list = None
        for m in ["naive_ffnn", "pann"]:
            fpath = os.path.join(base_dir, f"task4_sweep_{m}.npz")
            if os.path.exists(fpath):
                d = np.load(fpath)
                n_list = d["n_calib_list"].tolist()
                sweep_results[m] = {
                    "test_mse": d["test_mse"],
                    "test_rel_err": d["test_rel_err"],
                }

        if sweep_results and n_list is not None:
            print("\n" + "=" * 85)
            print("SAVED SAMPLE-COMPLEXITY SUMMARY (MEAN +/- STD)")
            print("=" * 85)
            for m, res in sweep_results.items():
                print(f"Model: {m.upper()}")
                for i, n_c in enumerate(n_list):
                    mse = res["test_mse"][i]
                    rel = res["test_rel_err"][i] * 100.0
                    print(
                        f"  N_calib={n_c:2d} | Test MSE={mse.mean():.2e} +/- {mse.std():.1e} | "
                        f"RelErr={rel.mean():6.2f}% +/- {rel.std():5.2f}%"
                    )
            print("=" * 85 + "\n")
            plot_task4_generalization_curves(n_list, sweep_results)

    if plot_arch:
        arch_results = {}
        for m in ["naive_ffnn", "pann"]:
            fpath = os.path.join(base_dir, f"task4_arch_{m}.npz")
            if os.path.exists(fpath):
                rows = np.load(fpath)["rows"]
                arch_results[m] = [
                    {
                        "n_hidden": int(r[0]),
                        "width": int(r[1]),
                        "n_params": int(r[2]),
                        "train_mse": float(r[3]),
                        "test_mse": float(r[4]),
                        "test_rel_err": float(r[5]),
                    }
                    for r in rows
                ]

        if arch_results:
            plot_task4_architecture_ablation(arch_results)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if MODE == "plot_only":
        load_and_plot_saved_results(base_dir, plot_sweep=True, plot_arch=True)
        return

    concentric_folder = (
        CONCENTRIC_DIR
        if os.path.isdir(CONCENTRIC_DIR)
        else os.path.join(base_dir, "concentric")
    )

    print("=" * 85)
    print(f"Loading concentric deformation gradients from:\n  {concentric_folder}")
    t0 = now()
    concentric_data = load_all_concentric_data(concentric_folder, strain_energy)
    all_path_names = sorted(concentric_data.keys())
    print(f"Loaded {len(all_path_names)} concentric load paths in {now() - t0}")

    loss_weights = {}
    for case_name, data in concentric_data.items():
        w_norm = tl.compute_load_path_norm(data["P"])
        loss_weights[case_name] = 1.0 / max(w_norm, 1e-12)
    print("=" * 85)

    if MODE == "single_inspect":
        run_single_inspection(concentric_data, loss_weights, all_path_names)
    elif MODE == "dataset_sweep":
        run_dataset_sweep(concentric_data, loss_weights, all_path_names, base_dir)
    elif MODE == "arch_ablation":
        run_architecture_ablation(concentric_data, loss_weights, all_path_names, base_dir)
    else:
        raise ValueError(f"Unknown MODE: {MODE}")


if __name__ == "__main__":
    main()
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
MODE = "single_inspect"

# Choose which model(s) to run in the active mode: ["pann"], ["naive_ffnn"], or ["pann", "naive_ffnn"]
MODELS_TO_RUN = ["pann", "naive_ffnn"]

# --- Settings for MODE = "single_inspect" ---
INSPECT_N_CALIB = 4          # Try 2 or 4 first, then 64 to observe the contrast
INSPECT_STEPS = 15_000
INSPECT_TEST_CASES = 2       # Number of unseen test paths to plot in detail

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
    """Returns (mean_mse, relative_frobenius_error) across all paths in dataset_dict."""
    F_all = jnp.concatenate([d["F"] for d in dataset_dict.values()], axis=0)
    P_true_all = jnp.concatenate([d["P"] for d in dataset_dict.values()], axis=0)

    P_pred_all = jax.vmap(model_)(F_all)
    diff = P_pred_all - P_true_all

    mse = float(jnp.mean(diff ** 2))
    rel_err = float(jnp.linalg.norm(diff)) / max(float(jnp.linalg.norm(P_true_all)), 1e-12)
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
def run_dataset_sweep(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
    base_dir: str,
):
    print("\n" + "#" * 85)
    print(f"MODE = 'dataset_sweep' | Models = {MODELS_TO_RUN} | Repeats = {N_REPEATS}")
    print("#" * 85)

    n_sizes = len(N_CALIB_LIST)

    for m_idx, model_type in enumerate(MODELS_TO_RUN):
        test_mse_mat = np.zeros((n_sizes, N_REPEATS))
        test_rel_mat = np.zeros((n_sizes, N_REPEATS))
        train_mse_mat = np.zeros((n_sizes, N_REPEATS))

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

                print(
                    f"  [Rep {rep + 1} | N_calib={n_calib:2d} | {model_type:<10s}] "
                    f"Train MSE={tr_mse:.3e} | Test MSE={te_mse:.3e} | "
                    f"Test RelErr={te_rel * 100:6.2f}% ({dt:.1f}s)"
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
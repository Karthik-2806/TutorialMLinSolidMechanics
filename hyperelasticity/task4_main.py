"""Task 4: Concentric Sampled Deformation Gradients — Generalization & Architecture Ablation."""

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
    plot_task4_architecture_ablation,
    plot_task4_generalization_curves,
)
from task1_main import strain_energy

now = datetime.datetime.now

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONCENTRIC_DIR = (
    r"G:\Y_AXIS\Darmstadt\Studies\Sem_4\Tut_on_ML\Task_2\TutorialML"
    r"\TutorialMLinSolidMechanics\hyperelasticity\concentric"
)

# Increasing number of calibration load paths (out of 100; rest are test)
N_CALIB_LIST = [1, 2, 4, 8, 16, 32, 64, 80]
N_REPEATS = 5

# Training hyperparameters (raise STEPS to 25_000–50_000 for final report plots if desired)
STEPS_SWEEP = 15_000
STEPS_ARCH = 20_000
BATCH_SIZE = 32

RUN_SAMPLE_COMPLEXITY_SWEEP = True
RUN_ARCHITECTURE_ABLATION = True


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
    """
    Evaluates finalized model on all load paths in `dataset_dict`.
    Returns:
        mean_mse     : Overall stress MSE across all test samples.
        rel_frob_err : Overall relative Frobenius error ||P_pred - P_true||_F / ||P_true||_F.
    """
    F_all = jnp.concatenate([d["F"] for d in dataset_dict.values()], axis=0)
    P_true_all = jnp.concatenate([d["P"] for d in dataset_dict.values()], axis=0)

    P_pred_all = jax.vmap(model_)(F_all)

    diff = P_pred_all - P_true_all
    mse = float(jnp.mean(diff ** 2))

    num = float(jnp.linalg.norm(diff))
    den = float(jnp.linalg.norm(P_true_all))
    rel_err = num / max(den, 1e-12)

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


def run_sample_complexity_sweep(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
    base_dir: str,
):
    """Runs the 5-repeat generalization study across N_CALIB_LIST for both models."""
    print("\n" + "#" * 85)
    print("TASK 4 (PART A): GENERALIZATION vs. NUMBER OF CONCENTRIC CALIBRATION PATHS")
    print("#" * 85)

    n_sizes = len(N_CALIB_LIST)
    results = {
        "naive_ffnn": {
            "test_mse": np.zeros((n_sizes, N_REPEATS)),
            "test_rel_err": np.zeros((n_sizes, N_REPEATS)),
            "train_mse": np.zeros((n_sizes, N_REPEATS)),
        },
        "pann": {
            "test_mse": np.zeros((n_sizes, N_REPEATS)),
            "test_rel_err": np.zeros((n_sizes, N_REPEATS)),
            "train_mse": np.zeros((n_sizes, N_REPEATS)),
        },
    }

    master_key = jrandom.PRNGKey(2026)

    for rep in range(N_REPEATS):
        # Independent random permutation of all 100 load paths for each repetition
        rng = np.random.default_rng(seed=100 + rep)
        shuffled_paths = list(rng.permutation(all_path_names))

        print(f"\n==================== REPETITION {rep + 1} / {N_REPEATS} ====================")

        for s_idx, n_calib in enumerate(N_CALIB_LIST):
            calib_names = shuffled_paths[:n_calib]
            test_names = shuffled_paths[n_calib:]

            calib_subset = {k: concentric_data[k] for k in calib_names}
            test_subset = {k: concentric_data[k] for k in test_names}

            F_train, P_train, w_train = combine_weighted_dataset_dict(
                calib_subset, loss_weights
            )

            for model_type in ["naive_ffnn", "pann"]:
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

                train_mse, _ = evaluate_stress_metrics(model_, calib_subset)
                test_mse, test_rel = evaluate_stress_metrics(model_, test_subset)

                results[model_type]["train_mse"][s_idx, rep] = train_mse
                results[model_type]["test_mse"][s_idx, rep] = test_mse
                results[model_type]["test_rel_err"][s_idx, rep] = test_rel

                print(
                    f"  [Rep {rep + 1} | N_calib={n_calib:2d} | {model_type:<10s}] "
                    f"Train MSE={train_mse:.3e} | Test MSE={test_mse:.3e} | "
                    f"Test RelErr={test_rel * 100:6.2f}% ({dt:.1f}s)"
                )

    # Save numerical sweep results so plots can be regenerated without retraining
    save_path = os.path.join(base_dir, "task4_generalization_results.npz")
    np.savez(
        save_path,
        n_calib_list=np.array(N_CALIB_LIST),
        naive_test_mse=results["naive_ffnn"]["test_mse"],
        naive_test_rel=results["naive_ffnn"]["test_rel_err"],
        pann_test_mse=results["pann"]["test_mse"],
        pann_test_rel=results["pann"]["test_rel_err"],
    )
    print(f"\nSaved Task 4 sweep results to: {save_path}")

    # Summary Table
    print("\n" + "=" * 95)
    print("TASK 4 SUMMARY TABLE (MEAN +/- STD ACROSS 5 REPETITIONS)")
    print("=" * 95)
    print(
        f"{'N_calib':>7} | {'Naive Test MSE':>21} | {'Naive RelErr (%)':>18} | "
        f"{'PANN Test MSE':>21} | {'PANN RelErr (%)':>17}"
    )
    print("-" * 95)
    for s_idx, n_calib in enumerate(N_CALIB_LIST):
        nm = results["naive_ffnn"]["test_mse"][s_idx]
        nr = results["naive_ffnn"]["test_rel_err"][s_idx] * 100.0
        pm = results["pann"]["test_mse"][s_idx]
        pr = results["pann"]["test_rel_err"][s_idx] * 100.0
        print(
            f"{n_calib:7d} | {nm.mean():.2e} +/- {nm.std():.1e} | "
            f"{nr.mean():6.2f} +/- {nr.std():5.2f} | "
            f"{pm.mean():.2e} +/- {pm.std():.1e} | "
            f"{pr.mean():6.2f} +/- {pr.std():5.2f}"
        )
    print("=" * 95 + "\n")

    plot_task4_generalization_curves(N_CALIB_LIST, results)
    return results


def run_architecture_ablation(
    concentric_data: dict,
    loss_weights: dict,
    all_path_names: list[str],
    n_calib_arch: int = 64,
):
    """
    Investigates required network size and smallest possible architecture for both
    NaiveFFNN and PANN on a fixed concentric split (e.g., 64 calib / 36 test paths).
    """
    print("\n" + "#" * 85)
    print(f"TASK 4 (PART B): ARCHITECTURE ABLATION (N_calib = {n_calib_arch} / 100 paths)")
    print("#" * 85)

    rng = np.random.default_rng(seed=42)
    shuffled = list(rng.permutation(all_path_names))
    calib_subset = {k: concentric_data[k] for k in shuffled[:n_calib_arch]}
    test_subset = {k: concentric_data[k] for k in shuffled[n_calib_arch:]}

    F_train, P_train, w_train = combine_weighted_dataset_dict(
        calib_subset, loss_weights
    )

    # (n_hidden, width) grids from ultra-compact to standard capacity
    arch_grids = {
        "pann": [(1, 2), (1, 4), (1, 8), (2, 8), (2, 16)],
        "naive_ffnn": [(1, 4), (1, 8), (2, 8), (2, 16), (3, 16), (3, 32)],
    }

    arch_results = {"pann": [], "naive_ffnn": []}
    key = jrandom.PRNGKey(999)

    for model_type, configs in arch_grids.items():
        print(f"\n--- Sweeping architectures for [{model_type.upper()}] ---")
        for n_hidden, width in configs:
            key, k_init, k_fit = jrandom.split(key, 3)

            tmp_model = tm.build(
                model_type=model_type, key=k_init, width=width, n_hidden=n_hidden
            )
            n_params = tm.count_parameters(tmp_model)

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

            train_mse, _ = evaluate_stress_metrics(model_, calib_subset)
            test_mse, test_rel = evaluate_stress_metrics(model_, test_subset)

            arch_results[model_type].append({
                "n_hidden": n_hidden,
                "width": width,
                "n_params": n_params,
                "train_mse": train_mse,
                "test_mse": test_mse,
                "test_rel_err": test_rel,
            })

            print(
                f"  {model_type:<10s} ({n_hidden}x{width:2d}) | Params={n_params:5d} | "
                f"Train MSE={train_mse:.3e} | Test MSE={test_mse:.3e} | "
                f"Test RelErr={test_rel * 100:6.2f}%"
            )

    plot_task4_architecture_ablation(arch_results)
    return arch_results


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Resolve concentric folder (uses explicit local path, falls back to local subfolder)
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

    # Precompute inverse load-path stress norm weights (1 / w_P) for all 100 paths
    loss_weights = {}
    for case_name, data in concentric_data.items():
        w_norm = tl.compute_load_path_norm(data["P"])
        loss_weights[case_name] = 1.0 / max(w_norm, 1e-12)
    print("Computed analytical PK1 stresses and Eq. (7) load-path weights for all paths.")
    print("=" * 85)

    if RUN_SAMPLE_COMPLEXITY_SWEEP:
        run_sample_complexity_sweep(
            concentric_data, loss_weights, all_path_names, base_dir
        )

    if RUN_ARCHITECTURE_ABLATION:
        run_architecture_ablation(
            concentric_data, loss_weights, all_path_names, n_calib_arch=64
        )


if __name__ == "__main__":
    main()
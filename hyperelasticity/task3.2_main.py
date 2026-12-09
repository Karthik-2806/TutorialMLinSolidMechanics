import datetime
import os
import time

from data import load_hyperelastic_data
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
    plot_energy_parity,
    plot_stress_parity,
    plot_W_comparison,
)
from verify_physics import (
    check_stress_free_reference,
    run_thermodynamic_assessment,
)

now = datetime.datetime.now


def combine_sobolev_dataset_dict(dataset_dict: dict,
                                 weights_W_dict: dict | None = None,
                                 weights_P_dict: dict | None = None,):
    """Concatenates selected load paths into (F, W, P, weight_W, weight_P) arrays."""
    F_list, W_list, P_list, wW_list, wP_list = [], [], [], [], []

    for case_name, data in dataset_dict.items():
        F_case = data["F"]
        W_case = data["W"]
        P_case = data["P"]
        n_samples = F_case.shape[0]

        F_list.append(F_case)
        W_list.append(W_case)
        P_list.append(P_case)

        w_w_val = (
            weights_W_dict[case_name]
            if (weights_W_dict is not None and case_name in weights_W_dict)
            else 1.0
        )
        w_p_val = (
            weights_P_dict[case_name]
            if (weights_P_dict is not None and case_name in weights_P_dict)
            else 1.0
        )

        wW_list.append(jnp.full((n_samples, 1), w_w_val, dtype=jnp.float32))
        wP_list.append(jnp.full((n_samples, 1, 1), w_p_val, dtype=jnp.float32))

    return (
        jnp.concatenate(F_list, axis=0),
        jnp.concatenate(W_list, axis=0),
        jnp.concatenate(P_list, axis=0),
        jnp.concatenate(wW_list, axis=0),
        jnp.concatenate(wP_list, axis=0),
    )


def evaluate_model_on_dataset(pann_model_, dataset_dict: dict, dataset_name: str):
    """Evaluates finalized PANN on both Stress P and Energy W for each load path."""
    print("=" * 75)
    print(f"EVALUATION ON [{dataset_name.upper()}]")
    print("=" * 75)

    pred_dict = {}
    metrics_dict = {}

    for case_name, data in dataset_dict.items():
        F = data["F"]
        P_true = data["P"]
        W_true = data["W"]

        P_pred = jax.vmap(pann_model_)(F)
        W_pred = jax.vmap(pann_model_.energy)(F)

        max_err_P = float(jnp.max(jnp.abs(P_pred - P_true)))
        mse_P = float(jnp.mean((P_pred - P_true) ** 2))
        max_err_W = float(jnp.max(jnp.abs(W_pred - W_true)))
        mse_W = float(jnp.mean((W_pred - W_true) ** 2))

        pred_dict[case_name] = {"P_pred": P_pred, "W_pred": W_pred}
        metrics_dict[case_name] = {
            "mse_P": mse_P,
            "max_P": max_err_P,
            "mse_W": mse_W,
            "max_W": max_err_W,
        }

        print(f"Case: '{case_name}' ({F.shape[0]} samples)")
        print(f"  [Stress P] : Max Abs Diff = {max_err_P:.4e} | MSE = {mse_P:.4e}")
        print(f"  [Energy W] : Max Abs Diff = {max_err_W:.4e} | MSE = {mse_W:.4e}")
        print("-" * 75)

    print()
    return pred_dict, metrics_dict


def train_sobolev_pann(
    train_tuple: tuple,
    loss_fn,
    init_key,
    fit_key,
    label: str,
    steps: int = 50_000,
    batch_size: int = 32,
):
    """Builds, calibrates, and finalizes a SobolevPANN instance."""
    model = tm.build(model_type="sobolev_pann", key=init_key)
    eff_batch_size = min(batch_size, train_tuple[0].shape[0])

    t1 = now()
    print(f"\n>>> [{label}] Calibration started at: {t1}")

    model, history = klax.fit(
        model,
        train_tuple,
        batch_size=eff_batch_size,
        steps=steps,
        loss_fn=loss_fn,
        history=klax.HistoryCallback(log_every=2500),
        key=fit_key,
    )

    t2 = now()
    print(f">>> [{label}] Completed in: {t2 - t1}")

    history.plot()
    plt.title(f"Training Loss: {label}")
    plt.show()

    model_ = klax.finalize(model)
    return model_.pann


def print_summary_table(summary_results: dict, title: str):
    """Prints a compact comparison table across experiments and load cases."""
    print("=" * 95)
    print(title)
    print("=" * 95)
    header = (
        f"{'Experiment':<28} | {'Load Case':<12} | {'MSE(P)':<11} | "
        f"{'Max|dP|':<11} | {'MSE(W)':<11} | {'Max|dW|':<11}"
    )
    print(header)
    print("-" * 95)
    for exp_name, case_metrics in summary_results.items():
        for case_name, m in case_metrics.items():
            print(
                f"{exp_name:<28} | {case_name:<12} | {m['mse_P']:<11.3e} | "
                f"{m['max_P']:<11.3e} | {m['mse_W']:<11.3e} | {m['max_W']:<11.3e}"
            )
        print("-" * 95)
    print()


def main():
    # 1. PRNG Keys
    key = jrandom.PRNGKey(time.time_ns())
    keys = jrandom.split(key, 4)

    # 2. Load Datasets
    base_dir = os.path.dirname(os.path.abspath(__file__))
    calib_folder = os.path.join(base_dir, "calibration")
    test_folder = os.path.join(base_dir, "test")

    calib_data = {
        "biaxial": load_hyperelastic_data(os.path.join(calib_folder, "biaxial.txt")),
        "pure_shear": load_hyperelastic_data(os.path.join(calib_folder, "pure_shear.txt")),
        "uniaxial": load_hyperelastic_data(os.path.join(calib_folder, "uniaxial.txt")),
    }

    test_data = {
        "biax_test": load_hyperelastic_data(os.path.join(test_folder, "biax_test.txt")),
        "mixed_test": load_hyperelastic_data(os.path.join(test_folder, "mixed_test.txt")),
    }

    all_data = {**calib_data, **test_data}

    # 3. Compute Load-Path Normalization Weights (1/w_W and 1/w_P)
    loss_weights_W = {}
    loss_weights_P = {}
    print("=" * 75)
    print("LOAD PATH NORMS & INVERSE WEIGHTS FOR ENERGY (W) AND STRESS (P)")
    print("=" * 75)
    for case_name, data in calib_data.items():
        w_W = tl.compute_energy_load_path_norm(data["W"])
        w_P = tl.compute_load_path_norm(data["P"])
        loss_weights_W[case_name] = 1.0 / w_W
        loss_weights_P[case_name] = 1.0 / w_P
        print(
            f"  '{case_name:12s}': 1/w_W = {loss_weights_W[case_name]:.4e} | "
            f"1/w_P = {loss_weights_P[case_name]:.4e}"
        )
    print("=" * 75)

    # =========================================================================
    # SUBDIVISION 4: (a) Energy Only, (b) Stress Only, (c) Both (Sobolev)
    # =========================================================================
    print("\n" + "#" * 80)
    print("TASK 3.2 - SUBDIVISION 4: ENERGY ONLY vs. STRESS ONLY vs. SOBOLEV (BOTH)")
    print("#" * 80)

    full_train_tuple = combine_sobolev_dataset_dict(
        calib_data, loss_weights_W, loss_weights_P
    )

    strategies = {
        "(a) Value Only (W)": tl.LossStrategy1_ValueOnly(),
        "(b) Gradient Only (P)": tl.LossStrategy3_GradientOnly(),
        "(c) Value + Grad (Sobolev)": tl.LossStrategy2_ValueAndGradient(),
    }

    sub4_summary = {}

    for strat_name, loss_fn in strategies.items():
        # Reuse keys[0] across all three so initial weights are identical
        pann_model_ = train_sobolev_pann(
            train_tuple=full_train_tuple,
            loss_fn=loss_fn,
            init_key=keys[0],
            fit_key=keys[1],
            label=f"Sub 4 - {strat_name}",
            steps=50_000,
            batch_size=32,
        )

        # Evaluate both Stress P and Energy W across all 5 cases
        all_preds, all_metrics = evaluate_model_on_dataset(
            pann_model_, all_data, f"Sub 4 {strat_name} - All Cases"
        )
        sub4_summary[strat_name] = all_metrics

        # Reference configuration check: P(I) and W(I)
        W_ref = float(pann_model_.energy(jnp.eye(3)))
        print(f"[{strat_name}] Reference Strain Energy W(F = I) = {W_ref:.4e} MJ/m^3")
        check_stress_free_reference(pann_model_)

        # Plots for both Stress P and Energy W
        calib_preds = {k: all_preds[k] for k in calib_data}
        test_preds = {k: all_preds[k] for k in test_data}

        plot_stress_parity(
            test_data, test_preds, title_prefix=f"Sub 4 {strat_name} - Test Stress"
        )
        plot_energy_parity(
            all_data, all_preds, title_prefix=f"Sub 4 {strat_name} - All Energy"
        )
        plot_W_comparison(all_data, all_preds)

    print_summary_table(
        sub4_summary,
        "SUBDIVISION 4 SUMMARY: STRESS & ENERGY ERRORS ACROSS LOSS STRATEGIES",
    )

    # =========================================================================
    # SUBDIVISION 5: Single-Load-Path Calibration & Cross-Path Extrapolation
    # =========================================================================
    print("\n" + "#" * 80)
    print("TASK 3.2 - SUBDIVISION 5: SINGLE-LOAD-PATH CALIBRATION & EXTRAPOLATION")
    print("#" * 80)

    single_paths = ["uniaxial", "pure_shear", "biaxial"]
    sub5_summary = {}

    for path_name in single_paths:
        single_calib_dict = {path_name: calib_data[path_name]}
        single_train_tuple = combine_sobolev_dataset_dict(
            single_calib_dict, loss_weights_W, loss_weights_P
        )

        exp_label = f"Calib: [{path_name} only]"
        pann_single_ = train_sobolev_pann(
            train_tuple=single_train_tuple,
            loss_fn=tl.LossStrategy2_ValueAndGradient(),
            init_key=keys[2],
            fit_key=keys[3],
            label=f"Sub 5 - {exp_label}",
            steps=50_000,
            batch_size=32,
        )

        # Evaluate interpolation on trained path + extrapolation on all other paths
        all_preds_single, all_metrics_single = evaluate_model_on_dataset(
            pann_single_, all_data, f"Sub 5 {exp_label} - All Cases"
        )
        sub5_summary[exp_label] = all_metrics_single

        # Thermodynamic consistency still holds even when calibrated on 1 load path
        run_thermodynamic_assessment(pann_single_)

        # Plot Stress & Energy across all 5 cases to inspect extrapolation
        plot_stress_parity(
            all_data,
            all_preds_single,
            title_prefix=f"Sub 5 ({path_name} only) - Stress",
        )
        plot_W_comparison(all_data, all_preds_single)

    print_summary_table(
        sub5_summary,
        "SUBDIVISION 5 SUMMARY: SINGLE-LOAD-PATH EXTRAPOLATION PERFORMANCE",
    )


if __name__ == "__main__":
    main()
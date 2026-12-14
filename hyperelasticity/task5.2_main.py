"""Task 5.2: Cubic Invariant-Based PANN (W^I) Calibration & Verification on BCC Data."""

import datetime
import os
import time
import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import losses as tl
from matplotlib import pyplot as plt
import models as tm
import numpy as np

from data import prepare_bcc_datasets
from plot_recipes import (
    plot_componentwise_stress,
    plot_energy_parity,
    plot_stress_parity,
    plot_W_comparison,
)
from verify_physics import (
    check_stress_free_reference,
    plot_angular_momentum_parity,
    plot_objectivity_energy_all_cases,
    plot_predicted_strain_energy_non_negativity,
    plot_reference_state_normalization,
    run_thermodynamic_assessment,
    plot_growth_condition,
)

now = datetime.datetime.now


class WeightedSobolevMSE(klax.Loss):
    """Combined weighted MSE on strain energy values W* and stress gradients P*."""
    alpha_W: float
    alpha_P: float

    def __init__(self, alpha_W: float = 1.0, alpha_P: float = 1.0):
        super().__init__()
        self.alpha_W = alpha_W
        self.alpha_P = alpha_P

    def __call__(self, model, batch, batch_axis=0):
        F, W_true, P_true, w_W, w_P = batch
        f_axis = batch_axis[0] if isinstance(batch_axis, tuple) else batch_axis

        if f_axis is None:
            W_pred = model.energy(F)
            P_pred = model(F)
        else:
            W_pred = jax.vmap(model.energy, in_axes=f_axis)(F)
            P_pred = jax.vmap(model, in_axes=f_axis)(F)

        loss_W = jnp.mean(w_W * (W_pred - W_true) ** 2)
        loss_P = jnp.mean(w_P * (P_pred - P_true) ** 2)
        return self.alpha_W * loss_W + self.alpha_P * loss_P

def combine_sobolev_dataset_dict(
    dataset_dict: dict,
    stress_weights: dict | None = None,
    energy_weights: dict | None = None,
):
    """Concatenates selected load paths into (F, W, P, w_W, w_P) arrays."""
    F_list, W_list, P_list, wW_list, wP_list = [], [], [], [], []

    for case_name, data in dataset_dict.items():
        F_case = data["F"]
        W_case = data["W"]
        P_case = data["P"]
        n_samples = F_case.shape[0]

        F_list.append(F_case)
        W_list.append(W_case)
        P_list.append(P_case)

        w_w = (
            energy_weights[case_name]
            if (energy_weights is not None and case_name in energy_weights)
            else 1.0
        )
        w_p = (
            stress_weights[case_name]
            if (stress_weights is not None and case_name in stress_weights)
            else 1.0
        )

        wW_list.append(jnp.full((n_samples,), w_w, dtype=jnp.float32))
        wP_list.append(jnp.full((n_samples, 1, 1), w_p, dtype=jnp.float32))

    return (
        jnp.concatenate(F_list, axis=0),
        jnp.concatenate(W_list, axis=0),
        jnp.concatenate(P_list, axis=0),
        jnp.concatenate(wW_list, axis=0),
        jnp.concatenate(wP_list, axis=0),
    )


def evaluate_cubic_pann(
    model_, dataset_scaled: dict, scale_a: float, dataset_name: str
):
    """Evaluates finalized CubicPANN on both scaled (P*, W*) and physical (P, W) units."""
    print("=" * 80)
    print(f"CUBIC PANN EVALUATION ON [{dataset_name.upper()}]")
    print("=" * 80)

    pred_dict = {}

    for case_name, data in dataset_scaled.items():
        F = data["F"]
        P_star_true = data["P"]
        W_star_true = data["W"]

        # Model predicts scaled quantities P* = dW*/dF and W*
        P_star_pred = jax.vmap(model_)(F)
        W_star_pred = jax.vmap(model_.energy)(F)

        # Scaled error metrics
        max_err_P_star = float(jnp.max(jnp.abs(P_star_pred - P_star_true)))
        mse_P_star = float(jnp.mean((P_star_pred - P_star_true) ** 2))
        max_err_W_star = float(jnp.max(jnp.abs(W_star_pred - W_star_true)))
        mse_W_star = float(jnp.mean((W_star_pred - W_star_true) ** 2))

        # Rescaled physical error metrics (P = P* / a, W = W* / a)
        max_err_P_phys = max_err_P_star / scale_a
        max_err_W_phys = max_err_W_star / scale_a

        pred_dict[case_name] = {"P_pred": P_star_pred, "W_pred": W_star_pred}

        print(f"Case: '{case_name}' ({F.shape[0]} samples)")
        print(
            f"  [Scaled Stress P*] : Max Abs Diff = {max_err_P_star:.4e} | "
            f"MSE = {mse_P_star:.4e} (Phys Max Err = {max_err_P_phys:.4e})"
        )
        print(
            f"  [Scaled Energy W*] : Max Abs Diff = {max_err_W_star:.4e} | "
            f"MSE = {mse_W_star:.4e} (Phys Max Err = {max_err_W_phys:.4e})"
        )
        print("-" * 80)

    print()
    return pred_dict


def main():
    # 1. PRNG Keys
    key = jrandom.PRNGKey(time.time_ns())
    keys = jrandom.split(key, 2)

    # 2. Directory Setup & Direct Load/Scale via data.py [Eq. (8)]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bcc_folder = os.path.join(base_dir, "BCC_dataset")

    _, _, full_calib_scaled, full_test_scaled, scale_a = prepare_bcc_datasets(bcc_folder)

    # 3. Select Task 5.2 Calibration (uniaxial + shear) & Test (bcc_test3) Subsets
    calib_scaled = {
        "uniaxial": full_calib_scaled["uniaxial"],
        "shear": full_calib_scaled["shear"],
    }
    test_scaled = {
        "bcc_test3": full_test_scaled["bcc_test3"],
    }

    print("=" * 80)
    print(f"TASK 5.2: CUBIC PANN (W^I) — SCALING FACTOR a = {scale_a:.6e} (via data.py)")
    print("=" * 80)

    # 4. Load-Path Norm Weights for Stress P* and Energy W* on Scaled Calibration Paths
    stress_weights = {}
    energy_weights = {}
    for case_name, data in calib_scaled.items():
        w_p = tl.compute_load_path_norm(data["P"])
        w_w = float(jnp.sqrt(jnp.mean(data["W"] ** 2)))
        stress_weights[case_name] = 1.0 / max(w_p, 1e-12)
        energy_weights[case_name] = 1.0 / max(w_w, 1e-12)
        print(
            f"  Calib Path '{case_name:10s}': "
            f"1/w*_P = {stress_weights[case_name]:.4e} | "
            f"1/w*_W = {energy_weights[case_name]:.4e}"
        )
    print("=" * 80)

    F_train, W_train, P_train, wW_train, wP_train = combine_sobolev_dataset_dict(
        calib_scaled, stress_weights, energy_weights
    )
    print(f"Total Task 5.2 calibration samples (uniaxial + shear): {F_train.shape[0]}\n")

    # 5. Build Cubic PANN Instance [I = (I1, I2, J, -J, I7, I11)]
    model = tm.build(model_type="cubic_pann", key=keys[0])
    print(model)

    # 6. Calibrate with klax.fit and WeightedSobolevMSE (Values + Gradients)
    t1 = now()
    print("Cubic PANN calibration started at:", t1)

    model, history = klax.fit(
        model,
        (F_train, W_train, P_train, wW_train, wP_train),
        batch_size=32,
        steps=50_000,
        loss_fn=WeightedSobolevMSE(alpha_W=1.0, alpha_P=1.0),
        history=klax.HistoryCallback(log_every=1000),
        key=keys[1],
    )

    t2 = now()
    print("Calibration completed in:", t2 - t1, "(sec)")

    history.plot()
    plt.title("Task 5.2 Cubic PANN Training Loss (Values + Gradients)")
    plt.show()

    # 7. Finalize & Evaluate on Calibration (uniaxial, shear) and Test (bcc_test3)
    model_ = klax.finalize(model)

    calib_preds = evaluate_cubic_pann(
        model_, calib_scaled, scale_a, "BCC Calibration (uniaxial + shear)"
    )
    test_preds = evaluate_cubic_pann(
        model_, test_scaled, scale_a, "BCC Test (bcc_test3: mixed shear-tension)"
    )

    # 8. Stress & Strain Energy Comparison Plots
    plot_stress_parity(
        calib_scaled, calib_preds, title_prefix="Task 5.2 Cubic PANN Calibration"
    )
    plot_componentwise_stress(
        calib_scaled, calib_preds, title_prefix="Task 5.2 Cubic PANN Calibration"
    )
    plot_stress_parity(
        test_scaled, test_preds, title_prefix="Task 5.2 Cubic PANN Test (bcc_test3)"
    )
    plot_componentwise_stress(
        test_scaled, test_preds, title_prefix="Task 5.2 Cubic PANN Test (bcc_test3)"
    )

    all_scaled = {**calib_scaled, **test_scaled}
    all_preds = {**calib_preds, **test_preds}
    plot_energy_parity(
        all_scaled, all_preds, title_prefix="Task 5.2 Cubic PANN Energy W*"
    )
    plot_W_comparison(all_scaled, all_preds)

    # 9. Physics Verification Checks
    W_star_ref = float(model_.energy(jnp.eye(3)))
    print(f"Reference Strain Energy W*(F = I) = {W_star_ref:.4e}")
    plot_growth_condition(model_)
    check_stress_free_reference(model_)
    plot_reference_state_normalization(model_)
    plot_predicted_strain_energy_non_negativity(model_)
    run_thermodynamic_assessment(model_)
    plot_angular_momentum_parity(
        test_scaled, test_preds, title_prefix="Task 5.2 Cubic PANN AngMom (test3)"
    )
    plot_objectivity_energy_all_cases(
        model_,
        calib_scaled,
        test_scaled,
        theta=np.pi / 4.0,
        title_prefix="Task 5.2 Cubic PANN Objectivity",
    )


if __name__ == "__main__":
    main()
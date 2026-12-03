"""Task 3.1: Physics-Augmented Neural Network (W^I) Calibration & Verification."""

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
from plot_recipes import plot_componentwise_stress, plot_stress_parity
from verify_physics import (
    check_stress_free_reference,
    plot_angular_momentum_parity,
    plot_growth_condition,
    plot_objectivity_energy_all_cases,
    plot_polyconvex_parity,
    plot_predicted_strain_energy_non_negativity,
    plot_reference_state_normalization,
    run_thermodynamic_assessment,
)

now = datetime.datetime.now


def combine_weighted_dataset_dict(
    dataset_dict: dict, weights_dict: dict = None
):
    """Concatenates all load paths into single (F, P, weights) arrays."""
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


def evaluate_model_on_dataset(model_, dataset_dict: dict, dataset_name: str):
    """Evaluates finalized PANN on both Stress P and Energy W for each load path."""
    print("=" * 70)
    print(f"PANN EVALUATION ON [{dataset_name.upper()}]")
    print("=" * 70)

    pred_dict = {}

    for case_name, data in dataset_dict.items():
        F = data["F"]
        P_true = data["P"]
        W_true = data["W"]

        # Predict P via __call__ (dW/dF) and W via energy()
        P_pred = jax.vmap(model_)(F)
        W_pred = jax.vmap(model_.energy)(F)

        max_err_P = jnp.max(jnp.abs(P_pred - P_true))
        mse_P = jnp.mean((P_pred - P_true) ** 2)
        max_err_W = jnp.max(jnp.abs(W_pred - W_true))
        mse_W = jnp.mean((W_pred - W_true) ** 2)

        pred_dict[case_name] = {"P_pred": P_pred, "W_pred": W_pred}

        print(f"Case: '{case_name}' ({F.shape[0]} samples)")
        print(f"  [Stress P] : Max Abs Diff = {max_err_P:.4e} | MSE = {mse_P:.4e}")
        print(f"  [Energy W] : Max Abs Diff = {max_err_W:.4e} | MSE = {mse_W:.4e}")
        print("-" * 70)

    print()
    return pred_dict


def main():
    # 1. PRNG Keys
    key = jrandom.PRNGKey(time.time_ns())
    keys = jrandom.split(key, 2)

    # 2. Directory Setup
    base_dir = r"C:\TutorialML\TutorialMLinSolidMechanics\hyperelasticity"
    calib_folder = os.path.join(base_dir, "calibration")
    test_folder = os.path.join(base_dir, "test")

    # 3. Load Datasets
    calib_data = {
        "biaxial": load_hyperelastic_data(
            os.path.join(calib_folder, "biaxial.txt")
        ),
        "pure_shear": load_hyperelastic_data(
            os.path.join(calib_folder, "pure_shear.txt")
        ),
        "uniaxial": load_hyperelastic_data(
            os.path.join(calib_folder, "uniaxial.txt")
        ),
    }

    test_data = {
        "biax_test": load_hyperelastic_data(
            os.path.join(test_folder, "biax_test.txt")
        ),
        "mixed_test": load_hyperelastic_data(
            os.path.join(test_folder, "mixed_test.txt")
        ),
    }

    # 4. Loss Weighting Strategy from Task 2.3 [Eq. (7)]
    print("=" * 75)
    print("TASK 3.1: PANN (W^I) — LOAD PATH NORM & LOSS WEIGHTS [Eq. (7)]")
    print("=" * 75)

    loss_weights = {}
    for case_name, data in calib_data.items():
        w_norm = tl.compute_load_path_norm(data["P"])
        loss_weight = 1.0 / w_norm
        loss_weights[case_name] = loss_weight
        print(
            f"  Load Path '{case_name:12s}': w = {w_norm:.4e} | Loss Weight (1/w)"
            f" = {loss_weight:.4e}"
        )
    print("=" * 75)

    F_train, P_train, weights_train = combine_weighted_dataset_dict(
        calib_data, loss_weights
    )
    print(f"Total calibration samples loaded: {F_train.shape[0]}\n")

    # 5. Build PANN Model Instance (W^I)
    model = tm.build(model_type="pann", key=keys[0])
    print(model)

    # 6. Calibrate using klax.fit with WeightedMSE
    t1 = now()
    print("PANN calibration started at:", t1)

    model, history = klax.fit(
        model,
        (F_train, P_train, weights_train),
        batch_size=32,
        steps=50_000,
        loss_fn=tl.WeightedMSE(),
        history=klax.HistoryCallback(log_every=1000),
        key=keys[1],
    )

    t2 = now()
    print("Calibration completed in:", t2 - t1, "(sec)")

    history.plot()
    plt.show()

    # 7. Finalize model for inference
    model_ = klax.finalize(model)

    # 8. Evaluate on Calibration and Test Datasets
    calib_preds = evaluate_model_on_dataset(
        model_, calib_data, "PANN Calibration Data"
    )
    test_preds = evaluate_model_on_dataset(
        model_, test_data, "PANN Test Data"
    )

    # -----------------------------------------------------------------------
    # 9. Stress Comparison Plots (Parity & Component-wise)
    # -----------------------------------------------------------------------
    plot_stress_parity(
        calib_data, calib_preds, title_prefix="Task 3.1 PANN Calibration"
    )
    plot_componentwise_stress(
        calib_data, calib_preds, title_prefix="Task 3.1 PANN Calibration"
    )
    plot_stress_parity(
        test_data, test_preds, title_prefix="Task 3.1 PANN Test (Extrapolation)"
    )
    plot_componentwise_stress(
        test_data, test_preds, title_prefix="Task 3.1 PANN Test (Extrapolation)"
    )

    # -----------------------------------------------------------------------
    # 10. Physics Verification Suite (Direct drop-in with verify_physics.py)
    # -----------------------------------------------------------------------
    # Objectivity: W(Q F) == W(F) (now fulfilled to machine precision)
    plot_objectivity_energy_all_cases(
        model_, calib_data, test_data, theta=np.pi / 4.0,
        title_prefix="Task 3.1 PANN Objectivity Verification"
    )

    # Thermodynamic consistency: closed-cycle work == 0 (now fulfilled)
    run_thermodynamic_assessment(model_)

    # Angular momentum balance: P F^T == F P^T (now fulfilled)
    plot_angular_momentum_parity(
        calib_data, calib_preds, title_prefix="Task 3.1 PANN AngMom (Calib)"
    )
    plot_angular_momentum_parity(
        test_data, test_preds, title_prefix="Task 3.1 PANN AngMom (Test)"
    )

    # Polyconvexity parity
    plot_polyconvex_parity(
        calib_data, model_, title_prefix="Task 3.1 PANN Polyconvex (Calib)"
    )
    plot_polyconvex_parity(
        test_data, model_, title_prefix="Task 3.1 PANN Polyconvex (Test)"
    )

    # Conditions NOT yet enforced by W^I alone (motivates normalization & growth terms):
    check_stress_free_reference(model_)
    plot_reference_state_normalization(model_)
    plot_predicted_strain_energy_non_negativity(model_)
    plot_growth_condition(model_)


if __name__ == "__main__":
    main()
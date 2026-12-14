"""Task 5.3: Deformation-Gradient-Based PANN (W^F) & Multi-Observer Objectivity Check."""

import datetime
import os
import time

from data import prepare_bcc_datasets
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
)
from verify_physics import (
    evaluate_multi_observer_invariance,
    plot_multi_observer_invariance_summary,
    plot_multi_observer_trajectories,
    sample_uniform_so3,
)

now = datetime.datetime.now

# ===========================================================================
# Configuration
# ===========================================================================
N_OBSERVERS = 20          # Number of random rotation matrices Q in SO(3)
STEPS_WF = 50_000         # Training steps for W^F (DeformationGradientPANN)
STEPS_WI_CHECK = 30_000   # Training steps for W^I reference check model
BATCH_SIZE = 32
WIDTH = 16
# ===========================================================================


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


def evaluate_unrotated_accuracy(
    model_, dataset_scaled: dict, scale_a: float, dataset_name: str
):
    """Evaluates standard unrotated (Q = I) stress and energy accuracy."""
    print("=" * 85)
    print(f"UNROTATED ACCURACY (Q = I) ON [{dataset_name.upper()}]")
    print("=" * 85)

    pred_dict = {}
    for case_name, data in dataset_scaled.items():
        F = data["F"]
        P_star_true = data["P"]
        W_star_true = data["W"]

        P_star_pred = jax.vmap(model_)(F)
        W_star_pred = jax.vmap(model_.energy)(F)

        max_err_P = float(jnp.max(jnp.abs(P_star_pred - P_star_true)))
        mse_P = float(jnp.mean((P_star_pred - P_star_true) ** 2))
        max_err_W = float(jnp.max(jnp.abs(W_star_pred - W_star_true)))
        mse_W = float(jnp.mean((W_star_pred - W_star_true) ** 2))

        pred_dict[case_name] = {"P_pred": P_star_pred, "W_pred": W_star_pred}

        print(f"Case '{case_name:<12s}' ({F.shape[0]:3d} samples):")
        print(
            f"  [Scaled P*] Max Abs Err = {max_err_P:.4e} | MSE = {mse_P:.4e} "
            f"(Phys Max Err = {max_err_P / scale_a:.4e})"
        )
        print(
            f"  [Scaled W*] Max Abs Err = {max_err_W:.4e} | MSE = {mse_W:.4e} "
            f"(Phys Max Err = {max_err_W / scale_a:.4e})"
        )
        print("-" * 85)

    print()
    return pred_dict


def main():
    # 1. PRNG Keys
    key = jrandom.PRNGKey(time.time_ns())
    k_obs, k_wi_init, k_wi_fit, k_wf_init, k_wf_fit = jrandom.split(key, 5)

    # 2. Load & Scale BCC Dataset via data.py [Eq. (8)]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bcc_folder = os.path.join(base_dir, "BCC_dataset")

    _, _, full_calib_scaled, full_test_scaled, scale_a = prepare_bcc_datasets(bcc_folder)

    # Use Section 5.2 calibration (uniaxial + shear) and test (bcc_test3) splits
    calib_scaled = {
        "uniaxial": full_calib_scaled["uniaxial"],
        "shear": full_calib_scaled["shear"],
    }
    test_scaled = {
        "bcc_test3": full_test_scaled["bcc_test3"],
    }
    all_scaled = {**calib_scaled, **test_scaled}

    # 3. Load-Path Norm Weights for Stress P* and Energy W*
    stress_weights = {
        name: 1.0 / max(tl.compute_load_path_norm(d["P"]), 1e-12)
        for name, d in calib_scaled.items()
    }
    energy_weights = {
        name: 1.0 / max(float(jnp.sqrt(jnp.mean(d["W"] ** 2))), 1e-12)
        for name, d in calib_scaled.items()
    }
    F_train, W_train, P_train, wW_train, wP_train = combine_sobolev_dataset_dict(
        calib_scaled, stress_weights, energy_weights
    )
    sobolev_loss = WeightedSobolevMSE(alpha_W=1.0, alpha_P=1.0)

    # 4. Sample M Uniformly Distributed Random Observers Q_m in SO(3)
    Q_observers = sample_uniform_so3(k_obs, n_observers=N_OBSERVERS)
    ortho_err = float(
        jnp.max(jnp.linalg.norm(
            jnp.einsum("mij,mkj->mik", Q_observers, Q_observers) - jnp.eye(3)[None, :, :],
            axis=(-2, -1),
        ))
    )
    det_err = float(jnp.max(jnp.abs(jnp.linalg.det(Q_observers) - 1.0)))
    print("=" * 85)
    print(f"SAMPLED {N_OBSERVERS} UNIFORM RANDOM OBSERVERS IN SO(3)")
    print(f"  Max Orthogonality Error ||Q Q^T - I||_F = {ortho_err:.3e}")
    print(f"  Max Determinant Error   |det(Q) - 1|    = {det_err:.3e}")
    print("=" * 85 + "\n")

    # =========================================================================
    # STEP A: Verify Multi-Observer Evaluator Using Invariant-Based Model W^I
    # =========================================================================
    print("STEP A: Calibrating invariant-based W^I (CubicPANN) to verify observer evaluator...")
    model_wi = tm.build(model_type="cubic_pann", width=WIDTH, key=k_wi_init)
    model_wi, _ = klax.fit(
        model_wi,
        (F_train, W_train, P_train, wW_train, wP_train),
        batch_size=BATCH_SIZE,
        steps=STEPS_WI_CHECK,
        loss_fn=sobolev_loss,
        key=k_wi_fit,
    )
    model_wi_ = klax.finalize(model_wi)

    wi_obs_results = evaluate_multi_observer_invariance(
        model_wi_,
        all_scaled,
        Q_observers,
        model_label="Invariant Model W^I (CubicPANN — Verification Check)",
    )
    plot_multi_observer_trajectories(
        wi_obs_results,
        all_scaled,
        title_prefix="Task 5.3 Evaluator Check: Invariant Model W^I (Exact Objectivity)",
    )

    # =========================================================================
    # STEP B: Calibrate Deformation-Gradient Model W^F (F, cof F, det F) in R^19
    # =========================================================================
    print("STEP B: Calibrating deformation-gradient-based W^F (DeformationGradientPANN)...")
    model_wf = tm.build(
        model_type="deformation_gradient_pann", width=WIDTH, key=k_wf_init
    )
    print(model_wf)

    t1 = now()
    print("W^F calibration started at:", t1)
    model_wf, history_wf = klax.fit(
        model_wf,
        (F_train, W_train, P_train, wW_train, wP_train),
        batch_size=BATCH_SIZE,
        steps=STEPS_WF,
        loss_fn=sobolev_loss,
        history=klax.HistoryCallback(log_every=1000),
        key=k_wf_fit,
    )
    t2 = now()
    print("W^F calibration completed in:", t2 - t1, "(sec)\n")

    history_wf.plot()
    plt.title("Task 5.3 Deformation-Gradient PANN (W^F) Training Loss")
    plt.show()

    model_wf_ = klax.finalize(model_wf)

    # Unrotated baseline accuracy (Q = I)
    calib_preds_wf = evaluate_unrotated_accuracy(
        model_wf_, calib_scaled, scale_a, "W^F Calibration (uniaxial + shear)"
    )
    test_preds_wf = evaluate_unrotated_accuracy(
        model_wf_, test_scaled, scale_a, "W^F Test (bcc_test3)"
    )

    plot_stress_parity(
        calib_scaled, calib_preds_wf, title_prefix="Task 5.3 W^F Unrotated Calibration"
    )
    plot_componentwise_stress(
        test_scaled, test_preds_wf, title_prefix="Task 5.3 W^F Unrotated Test (bcc_test3)"
    )

    # =========================================================================
    # STEP C: Evaluate & Visualize Multi-Observer Invariance Condition for W^F
    # =========================================================================
    wf_obs_results = evaluate_multi_observer_invariance(
        model_wf_,
        all_scaled,
        Q_observers,
        model_label="Deformation-Gradient Model W^F(F, cof F, det F)",
    )

    plot_multi_observer_trajectories(
        wf_obs_results,
        all_scaled,
        title_prefix="Task 5.3 Model W^F: Observer Dependence Across Random SO(3)",
    )
    plot_multi_observer_invariance_summary(
        wf_obs_results,
        title_prefix="Task 5.3 Model W^F: Objectivity Error Distribution (Calib vs. Test)",
    )


if __name__ == "__main__":
    main()
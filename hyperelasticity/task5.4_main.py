"""Task 5.4: Data Augmentation on SO(3) to Teach Approximate Objectivity to W^F (Values + Gradients)."""

import datetime
import os
import time

from data import augment_dataset_so3, prepare_bcc_datasets
import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import losses as tl
import models as tm
import numpy as np
from verify_physics import (
    evaluate_multi_observer_invariance,
    plot_multi_observer_trajectories,
    plot_task5_4_objectivity_convergence,
    sample_uniform_so3,
)

now = datetime.datetime.now

# ===========================================================================
# Configuration
# ===========================================================================
# 1 = unaugmented baseline (Q = I); [8, 16, 32, 64] = random SO(3) ensembles
OBSERVER_COUNTS = [1, 8, 16, 32, 64]
N_TEST_OBSERVERS = 25     # Disjoint unseen observers G_test in SO(3)
STEPS_WF = 50_000         # Training steps per augmentation level
BATCH_SIZE = 64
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
    base_dataset_dict: dict | None = None,
):
    """Concatenates selected load paths into (F, W, P, w_W, w_P) arrays."""
    F_list, W_list, P_list, wW_list, wP_list = [], [], [], [], []

    for case_name, data in dataset_dict.items():
        F_case = data["F"]
        P_case = data["P"]
        n_samples = F_case.shape[0]

        if "W" in data:
            W_case = data["W"]
        elif base_dataset_dict is not None and case_name in base_dataset_dict:
            W_base = base_dataset_dict[case_name]["W"]
            n_obs = n_samples // W_base.shape[0]
            W_case = jnp.tile(W_base, (n_obs,))
        else:
            raise KeyError(
                f"Strain energy 'W' missing for '{case_name}' and no base_dataset_dict provided."
            )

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


def evaluate_rotated_frame_accuracy(
    model_, dataset_dict: dict, Q_test_observers: jnp.ndarray
) -> dict:
    """
    Evaluates stress and energy accuracy across ALL unseen test observers
    Q_m in G_test by comparing P*(Q_m F) against Q_m P*_true and W*(Q_m F)
    against W*_true.
    """
    n_obs = Q_test_observers.shape[0]
    batched_energy = jax.vmap(model_.energy)
    batched_stress = jax.vmap(model_)

    acc_results = {}
    for case_name, data in dataset_dict.items():
        F = data["F"]  # (N, 3, 3)
        P_true = data["P"]  # (N, 3, 3)
        W_true = data["W"]  # (N,)
        n_samples = F.shape[0]

        F_rot = jnp.einsum("mij,njk->mnik", Q_test_observers, F).reshape(
            n_obs * n_samples, 3, 3
        )
        P_true_rot = jnp.einsum("mij,njk->mnik", Q_test_observers, P_true).reshape(
            n_obs * n_samples, 3, 3
        )
        W_true_rot = jnp.tile(W_true, (n_obs,))

        P_pred_rot = batched_stress(F_rot)
        W_pred_rot = batched_energy(F_rot)

        acc_results[case_name] = {
            "mse_P_rot": float(jnp.mean((P_pred_rot - P_true_rot) ** 2)),
            "max_err_P_rot": float(jnp.max(jnp.abs(P_pred_rot - P_true_rot))),
            "mse_W_rot": float(jnp.mean((W_pred_rot - W_true_rot) ** 2)),
        }

    return acc_results


def print_convergence_summary_table(sweep_results: dict, scale_a: float):
    """Prints a compact comparison table across |G_obj| sizes."""
    obs_counts = sorted(sweep_results.keys())
    print("\n" + "=" * 121)
    print(
        f"TASK 5.4 SUMMARY TABLE (VALUES + GRADIENTS): APPROXIMATE OBJECTIVITY CONVERGENCE (a = {scale_a:.4e})"
    )
    print("=" * 121)
    header = (
        f"{'|G_obj|':>7s} | {'Case':<10s} | "
        f"{'Max |W(QF)-W(F)|':>17s} | {'Mean |W(QF)-W(F)|':>17s} | "
        f"{'Max ||P(QF)-QP(F)||':>19s} | {'Rot-Frame P* MSE':>16s} | {'Rot-Frame W* MSE':>16s}"
    )
    print(header)
    print("-" * 121)

    for m in obs_counts:
        obs_eval = sweep_results[m]["obs_eval"]
        rot_acc = sweep_results[m]["rot_acc"]
        for case_name in obs_eval.keys():
            max_w = float(np.max(obs_eval[case_name]["energy_err"]))
            mean_w = float(np.mean(obs_eval[case_name]["energy_err"]))
            max_p = float(np.max(obs_eval[case_name]["stress_err"]))
            mse_p_rot = rot_acc[case_name]["mse_P_rot"]
            mse_w_rot = rot_acc[case_name]["mse_W_rot"]
            print(
                f"{m:7d} | {case_name:<10s} | "
                f"{max_w:17.4e} | {mean_w:17.4e} | "
                f"{max_p:19.4e} | {mse_p_rot:16.4e} | {mse_w_rot:16.4e}"
            )
        print("-" * 121)
    print()


def main():
    # 1. PRNG Keys
    master_key = jrandom.PRNGKey(2026)
    k_test_obs, k_sweep = jrandom.split(master_key, 2)

    # 2. Load & Scale BCC Dataset via data.py [Eq. (8)]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bcc_folder = os.path.join(base_dir, "BCC_dataset")

    _, _, full_calib_scaled, full_test_scaled, scale_a = prepare_bcc_datasets(bcc_folder)

    calib_scaled = {
        "uniaxial": full_calib_scaled["uniaxial"],
        "shear": full_calib_scaled["shear"],
    }
    test_scaled = {
        "bcc_test3": full_test_scaled["bcc_test3"],
    }
    all_scaled = {**calib_scaled, **test_scaled}

    # Load-path norm weights for Stress P* [Eq. (7)] and Energy W* (invariant under SO(3))
    stress_weights = {
        name: 1.0 / max(tl.compute_load_path_norm(d["P"]), 1e-12)
        for name, d in calib_scaled.items()
    }
    energy_weights = {
        name: 1.0 / max(float(jnp.sqrt(jnp.mean(d["W"] ** 2))), 1e-12)
        for name, d in calib_scaled.items()
    }
    sobolev_loss = WeightedSobolevMSE(alpha_W=1.0, alpha_P=1.0)

    # 3. Sample Disjoint Unseen Test Observers G_test in SO(3)
    Q_test_observers = sample_uniform_so3(k_test_obs, n_observers=N_TEST_OBSERVERS)
    print("=" * 85)
    print("TASK 5.4: SO(3) DATA AUGMENTATION SWEEP FOR W^F (VALUES + GRADIENTS)")
    print(f"  Training Observer Counts |G_obj| : {OBSERVER_COUNTS}")
    print(f"  Unseen Test Observers    |G_test|: {N_TEST_OBSERVERS} (independent SO(3) draw)")
    print("=" * 85 + "\n")

    # 4. Sweep |G_obj| in [1, 8, 16, 32, 64]
    sweep_results = {}
    loop_keys = jrandom.split(k_sweep, len(OBSERVER_COUNTS))

    for idx, n_obs in enumerate(OBSERVER_COUNTS):
        k_obs, k_init, k_fit = jrandom.split(loop_keys[idx], 3)

        if n_obs == 1:
            # Unaugmented baseline: G_obj = {I}
            Q_train_obs = jnp.eye(3, dtype=jnp.float32)[None, :, :]
            label = "Unaugmented Baseline (|G_obj| = 1, Q = I)"
        else:
            Q_train_obs = sample_uniform_so3(k_obs, n_observers=n_obs)
            label = f"Augmented W^F (|G_obj| = {n_obs} random SO(3) observers)"

        print(f">>> [{idx + 1}/{len(OBSERVER_COUNTS)}] {label}")

        # Construct D_tilde via Eq. (17) and assemble Sobolev targets (W*, P*)
        calib_aug = augment_dataset_so3(calib_scaled, Q_train_obs)
        F_train, W_train, P_train, wW_train, wP_train = combine_sobolev_dataset_dict(
            calib_aug,
            stress_weights=stress_weights,
            energy_weights=energy_weights,
            base_dataset_dict=calib_scaled,
        )
        print(f"    Augmented calibration samples: {F_train.shape[0]}")

        # Initialize & calibrate fresh DeformationGradientPANN (W^F) on values + gradients
        model_wf = tm.build(
            model_type="deformation_gradient_pann", width=WIDTH, key=k_init
        )
        t1 = now()
        model_wf, _ = klax.fit(
            model_wf,
            (F_train, W_train, P_train, wW_train, wP_train),
            batch_size=BATCH_SIZE,
            steps=STEPS_WF,
            loss_fn=sobolev_loss,
            history=klax.HistoryCallback(log_every=STEPS_WF + 1),
            key=k_fit,
        )
        t2 = now()
        print(f"    Training time: {t2 - t1}")

        model_wf_ = klax.finalize(model_wf)

        # Evaluate objectivity residuals & rotated-frame accuracy on G_test
        obs_eval = evaluate_multi_observer_invariance(
            model_wf_,
            all_scaled,
            Q_test_observers,
            model_label=label,
        )
        rot_acc = evaluate_rotated_frame_accuracy(
            model_wf_, all_scaled, Q_test_observers
        )

        sweep_results[n_obs] = {
            "model": model_wf_,
            "obs_eval": obs_eval,
            "rot_acc": rot_acc,
        }

    # 5. Print Summary Table & Convergence Curves
    print_convergence_summary_table(sweep_results, scale_a)
    plot_task5_4_objectivity_convergence(sweep_results)

    # 6. Visual Before-vs-After Trajectory Comparison (|G_obj|=1 vs max |G_obj|)
    first_m = OBSERVER_COUNTS[0]
    last_m = OBSERVER_COUNTS[-1]

    plot_multi_observer_trajectories(
        sweep_results[first_m]["obs_eval"],
        all_scaled,
        title_prefix=f"Before Augmentation (|G_obj| = {first_m}): Wide Observer Spread",
    )
    plot_multi_observer_trajectories(
        sweep_results[last_m]["obs_eval"],
        all_scaled,
        title_prefix=f"After SO(3) Augmentation (|G_obj| = {last_m}): Collapsed Observer Spread",
    )


if __name__ == "__main__":
    main()
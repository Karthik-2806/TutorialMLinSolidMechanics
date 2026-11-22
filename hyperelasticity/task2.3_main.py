"""Main script for Task 2.3: Naive FFNN Model Calibration with Loss Weighting."""

import datetime
import os

from data import load_hyperelastic_data
import jax
import numpy as np
import jax.numpy as jnp
import jax.random as jrandom
import klax
import losses as tl
from matplotlib import pyplot as plt
import models as tm
from plot_recipes import plot_componentwise_stress, plot_stress_parity
from verify_physics import (
    plot_objectivity_energy_all_cases,
)

now = datetime.datetime.now


def combine_weighted_dataset_dict(
    dataset_dict: dict, weights_dict: dict = None
):
  """Concatenates all load paths in a dataset dictionary into single (F, P, weights) arrays."""
  F_list, P_list, weight_list = [], [], []

  for case_name, data in dataset_dict.items():
    F_case = data["F"]
    P_case = data["P"]
    n_samples = F_case.shape[0]

    F_list.append(F_case)
    P_list.append(P_case)

    # Assign path weight (1/w) to every sample in this load path
    if weights_dict is not None and case_name in weights_dict:
      w_val = weights_dict[case_name]
    else:
      w_val = 1.0

    weight_list.append(jnp.full((n_samples, 1, 1), w_val, dtype=jnp.float32))

  F_all = jnp.concatenate(F_list, axis=0)
  P_all = jnp.concatenate(P_list, axis=0)
  weights_all = jnp.concatenate(weight_list, axis=0)

  return F_all, P_all, weights_all


def evaluate_model_on_dataset(model_, dataset_dict: dict, dataset_name: str):
  """Evaluates finalized model on each load path and returns pred_dict for plotting."""
  print("=" * 70)
  print(f"MODEL EVALUATION ON [{dataset_name.upper()}]")
  print("=" * 70)

  pred_dict = {}

  for case_name, data in dataset_dict.items():
    F = data["F"]
    P_true = data["P"]

    # Predict P using the trained FFNN
    P_pred = jax.vmap(model_)(F)

    diff_P = jnp.abs(P_pred - P_true)
    max_err_P = jnp.max(diff_P)
    mse_P = jnp.mean((P_pred - P_true) ** 2)

    pred_dict[case_name] = {"P_pred": P_pred}

    print(f"Case: '{case_name}' ({F.shape[0]} samples)")
    print(f"  [Stress P] : Max Abs Diff = {max_err_P:.4e} | MSE = {mse_P:.4e}")
    print("-" * 70)

  print()
  return pred_dict


def main():
  # 1. PRNG Keys
  key = jrandom.PRNGKey(42)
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

  # -----------------------------------------------------------------------
  # 4. Task 2.3: Calculate Load Path Norms w and Weights (1/w) [Eq. (7)]
  # -----------------------------------------------------------------------
  print("=" * 75)
  print("TASK 2.3: LOAD PATH NORM & LOSS WEIGHT CALCULATION [Eq. (7)]")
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

  # Construct weighted training tensors: (F_train, P_train, weights_train)
  F_train, P_train, weights_train = combine_weighted_dataset_dict(
      calib_data, loss_weights
  )
  print(f"Total calibration samples loaded: {F_train.shape[0]}\n")

  # 5. Build Naive FFNN Model Instance (M^S)
  model = tm.build(model_type="naive_ffnn", key=keys[0])

  # 6. Calibrate using klax.fit with WeightedMSE
  t1 = now()
  print("Weighted calibration started at:", t1)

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

  # Plot training loss history
  history.plot()
  plt.show()

  # 7. Finalize model for inference
  model_ = klax.finalize(model)

  # 8. Evaluate on Calibration and Test Datasets
  calib_preds = evaluate_model_on_dataset(
      model_, calib_data, "Weighted Calibration Data"
  )
  test_preds = evaluate_model_on_dataset(model_, test_data, "Test Data")

  # -----------------------------------------------------------------------
  # 9. Diagnostics & Parity Visualizations
  # -----------------------------------------------------------------------
  # Stress Parity on Calibration & Test Cases
  plot_stress_parity(
      calib_data, calib_preds, title_prefix="Task 2.3 Weighted Calibration"
  )
  plot_stress_parity(
      test_data, test_preds, title_prefix="Task 2.3 Weighted Test"
  )

  # Component-wise Stress curves
  plot_componentwise_stress(
      calib_data, calib_preds, title_prefix="Task 2.3 Weighted Calibration"
  )
  plot_componentwise_stress(
      test_data, test_preds, title_prefix="Task 2.3 Weighted Test"
  )

if __name__ == "__main__":
  main()
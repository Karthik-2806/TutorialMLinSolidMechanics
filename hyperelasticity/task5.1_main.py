"""Task 5.1: BCC Cubic Lattice Metamaterial — Data Preparation & Output Scaling (Eq. 8)."""

import os

from data import prepare_bcc_datasets
import jax.numpy as jnp
from plot_recipes import (
    plot_grouped_raw_data,
    plot_task1_1_raw_data,
    plot_task5_1_scaling_comparison,
)

# Optional manual override for scaling factor 'a' in Eq. (8); None = auto-compute
CUSTOM_SCALE_A: float | None = None


def print_dataset_diagnostics(dataset_dict: dict, label: str):
    """Prints sample counts and value ranges of F, P, and W for each BCC load path."""
    print("=" * 85)
    print(f"BCC DATASET SUMMARY: [{label.upper()}]")
    print("=" * 85)
    for case_name, data in dataset_dict.items():
        F = data["F"]
        P = data["P"]
        W = data["W"]
        print(
            f"  Case '{case_name:<12s}' | Samples={F.shape[0]:4d} | "
            f"F in [{float(jnp.min(F)):6.3f}, {float(jnp.max(F)):6.3f}] | "
            f"max|P|={float(jnp.max(jnp.abs(P))):.3e} | "
            f"W in [{float(jnp.min(W)):.3e}, {float(jnp.max(W)):.3e}]"
        )
    print("=" * 85 + "\n")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bcc_folder = os.path.join(base_dir, "BCC_dataset")

    # 1. Load & Scale BCC Calibration and Test Datasets directly via data.py [Eq. (8)]
    calib_raw, test_raw, calib_scaled, test_scaled, scale_a = prepare_bcc_datasets(
        bcc_folder, custom_scale_a=CUSTOM_SCALE_A
    )

    print_dataset_diagnostics(calib_raw, "Raw Calibration Data (Unscaled)")
    print_dataset_diagnostics(test_raw, "Raw Test Data (Unscaled)")

    print("=" * 85)
    print("OUTPUT NORMALIZATION FACTOR [Eq. (8): W* = a W(F), P* = a P]")
    print("=" * 85)
    print(f"  Active scale factor a = 1 / max|P_calib| : {scale_a:.6e}")
    print("=" * 85 + "\n")

    print_dataset_diagnostics(calib_scaled, "Scaled Calibration Data (P*, W*)")
    print_dataset_diagnostics(test_scaled, "Scaled Test Data (P*, W*)")

    # 2. Visualize Raw & Scaled BCC Data
    plot_task5_1_scaling_comparison(calib_raw, calib_scaled, scale_a)

    plot_task1_1_raw_data(
        calib_scaled,
        title_prefix=f"Task 5.1 Scaled BCC Calibration (a={scale_a:.2e})",
    )
    plot_task1_1_raw_data(
        test_scaled,
        title_prefix=f"Task 5.1 Scaled BCC Test (a={scale_a:.2e})",
    )

    all_scaled = {**calib_scaled, **test_scaled}
    plot_grouped_raw_data(
        all_scaled,
        title=f"Task 5.1: Scaled BCC Calibration vs. Test Trajectories (a={scale_a:.2e})",
    )


if __name__ == "__main__":
    main()
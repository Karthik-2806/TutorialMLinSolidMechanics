import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from matplotlib.path import Path
from scipy.spatial import ConvexHull


def plot_grouped_raw_data(group_dict: dict, title: str):
    """
    Plots F, P, and W for a specific group of load cases on a single set of shared axes.
    Calibration/Biax cases are solid lines; Test cases are dotted lines.
    Legend displays each case and component exactly once.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 12), layout="constrained")
    ax_F, ax_P, ax_W = axes

    comp_colors = plt.cm.tab10(np.linspace(0, 1, 9))
    comp_labels = [
        (0, 0, "11"), (0, 1, "12"), (0, 2, "13"),
        (1, 0, "21"), (1, 1, "22"), (1, 2, "23"),
        (2, 0, "31"), (2, 1, "32"), (2, 2, "33"),
    ]

    dataset_handles = []
    colors_W = plt.cm.tab10(np.linspace(0, 1, len(group_dict)))

    for col, (case_name, data) in enumerate(group_dict.items()):
        F = np.array(data["F"])
        P = np.array(data["P"])
        W = np.array(data["W"])
        
        steps = np.arange(len(W))

        # Distinct styling: dotted for test cases, solid for standard/biax cases
        is_test = "test" in case_name.lower()
        ls = ":" if is_test else "-"       
        lw = 2.0 if is_test else 1.5
        alpha = 1.0
        
        # Append proxy handle exactly ONCE per dataset/load-case
        dataset_handles.append(
            mlines.Line2D([], [], color="black", linestyle=ls, linewidth=lw, alpha=alpha, label=case_name)
        )

        # Plot F and P components
        for idx, (i, j, lbl) in enumerate(comp_labels):
            ax_F.plot(steps, F[:, i, j], color=comp_colors[idx], linestyle=ls, linewidth=lw, alpha=alpha)
            ax_P.plot(steps, P[:, i, j], color=comp_colors[idx], linestyle=ls, linewidth=lw, alpha=alpha)
            
        # Plot W
        ax_W.plot(steps, W, color=colors_W[col], linestyle=ls, linewidth=lw, alpha=alpha, label=case_name)

    # Build component handles exactly once
    comp_handles = [
        mlines.Line2D([], [], color=comp_colors[idx], linestyle="-", linewidth=2, label=rf"$_{{{lbl}}}$") 
        for idx, (_, _, lbl) in enumerate(comp_labels)
    ]

    combined_handles = dataset_handles + comp_handles

    # Format F subplot
    ax_F.set_title("Deformation Gradient F", fontsize=12, fontweight="bold")
    ax_F.set_ylabel(r"Deformation $F_{ij}$", fontsize=10)
    ax_F.grid(True, linestyle="--", alpha=0.4)
    ax_F.legend(handles=combined_handles, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=2, title="Datasets & Components")

    # Format P subplot
    ax_P.set_title("First Piola-Kirchhoff Stress P", fontsize=12, fontweight="bold")
    ax_P.set_ylabel(r"Stress $P_{ij}$", fontsize=10)
    ax_P.grid(True, linestyle="--", alpha=0.4)
    ax_P.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax_P.legend(handles=combined_handles, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=2, title="Datasets & Components")

    # Format W subplot
    ax_W.set_title("Strain Energy Density W", fontsize=12, fontweight="bold")
    ax_W.set_xlabel("Load Step / Time Step", fontsize=10)
    ax_W.set_ylabel(r"Energy $W$", fontsize=10)
    ax_W.grid(True, linestyle="--", alpha=0.4)
    ax_W.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Datasets")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.show()

# ===========================================================================
# TASK 1.1: Raw Data Visualization (F, P, W vs. Load Steps)
# ===========================================================================
def plot_task1_1_raw_data(dataset_dict: dict, title_prefix: str = "Calibration Data"):
    """
    Task 1.1: Plots F components, P components, and W scalar vs. Load Steps
    in a 3-row x N_cases-column grid. No von Mises or principal stretches.
    """
    n_cases = len(dataset_dict)
    fig, axes = plt.subplots(
        3, n_cases,
        figsize=(5.2 * n_cases, 10.5),
        layout="constrained",
        sharex="col"
    )

    if n_cases == 1:
        axes = np.expand_dims(axes, axis=1)

    comp_colors = plt.cm.tab10(np.linspace(0, 1, 9))
    comp_labels = [
        (0, 0, "11"), (0, 1, "12"), (0, 2, "13"),
        (1, 0, "21"), (1, 1, "22"), (1, 2, "23"),
        (2, 0, "31"), (2, 1, "32"), (2, 2, "33"),
    ]

    for col, (case_name, data) in enumerate(dataset_dict.items()):
        F = np.array(data["F"])  # (N, 3, 3)
        P = np.array(data["P"])  # (N, 3, 3)
        W = np.array(data["W"])  # (N,)
        steps = np.arange(len(W))

        ax_F = axes[0, col]
        ax_P = axes[1, col]
        ax_W = axes[2, col]

        # Row 0: Deformation Gradient F_ij vs Load Step
        for idx, (i, j, lbl) in enumerate(comp_labels):
            ax_F.plot(
                steps, F[:, i, j],
                color=comp_colors[idx], linewidth=1.8,
                marker="o", markersize=3, markevery=max(1, len(steps) // 15),
                label=rf"$F_{{{lbl}}}$"
            )
        ax_F.set_title(f"Case: {case_name}", fontsize=12, fontweight="bold")
        ax_F.set_ylabel(r"Deformation Gradient $F_{ij}$ [-]", fontsize=10)
        ax_F.grid(True, linestyle="--", alpha=0.4)
        if col == n_cases - 1:
            ax_F.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)

        # Row 1: First Piola-Kirchhoff Stress P_ij vs Load Step
        for idx, (i, j, lbl) in enumerate(comp_labels):
            ax_P.plot(
                steps, P[:, i, j],
                color=comp_colors[idx], linewidth=1.8,
                marker="o", markersize=3, markevery=max(1, len(steps) // 15),
                label=rf"$P_{{{lbl}}}$"
            )
        ax_P.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax_P.set_ylabel(r"PK1 Stress $P_{ij}$", fontsize=10)
        ax_P.grid(True, linestyle="--", alpha=0.4)
        if col == n_cases - 1:
            ax_P.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)

        # Row 2: Strain Energy Density W vs Load Step
        ax_W.plot(
            steps, W,
            color="crimson", linewidth=2.2,
            marker="o", markersize=3.5, markevery=max(1, len(steps) // 15),
            label=r"$W$"
        )
        ax_W.set_xlabel("Load Step / Time Step", fontsize=10)
        ax_W.set_ylabel(r"Strain Energy $W$", fontsize=10)
        ax_W.grid(True, linestyle="--", alpha=0.4)
        ax_W.legend(loc="upper left", fontsize=9)

    fig.suptitle(f"{title_prefix}: F, P, and W vs. Load Steps", fontsize=14, fontweight="bold")
    plt.show()

def plot_ml_domain_extrapolation(calib_preds: dict, test_preds: dict):
    """
    ML Domain Enclosure Check in Invariant Phase Space:
    1. Subplot 1: I1 vs. J  (Matrix distortion vs. Volumetric ratio)
    2. Subplot 2: I4 vs. J  (Fiber stretch vs. Volumetric ratio / Poisson coupling)
    3. Subplot 3: I5 vs. J  (Transverse area distortion vs. Volumetric ratio)

    Computes 2D Convex Hulls for calibration data in each projection and flags
    out-of-distribution (extrapolating) test points.
    """
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), layout="constrained")
    ax_i1, ax_i4, ax_i5 = axes

    # Define the 3 invariant projection pairs: (x_idx, y_idx, x_label, y_label, title, ax)
    # inv array layout: col 0 -> I1, col 1 -> J, col 2 -> I4, col 3 -> I5
    projections = [
        (0, 1, r"$I_1$ [-]", r"$J$ [-]", "Matrix Distortion vs. Volume ($I_1$ vs. $J$)", ax_i1),
        (2, 1, r"$I_4$ [-]", r"$J$ [-]", "Fiber Stretch vs. Volume ($I_4$ vs. $J$)", ax_i4),
        (3, 1, r"$I_5$ [-]", r"$J$ [-]", "Transverse Area vs. Volume ($I_5$ vs. $J$)", ax_i5),
    ]

    test_colors = ["#d62728", "#9467bd", "#e377c2", "#8c564b"]

    for x_idx, y_idx, x_lbl, y_lbl, subtitle, ax in projections:
        # Extract calibration points for the 2D pair
        Z_calib = np.vstack([
            np.array(pred["inv_pred"])[:, [x_idx, y_idx]]
            for pred in calib_preds.values()
        ])

        # Compute Calibration Convex Hull
        hull = ConvexHull(Z_calib)
        hull_path = Path(Z_calib[hull.vertices])
        hull_loop = np.append(hull.vertices, hull.vertices[0])

        # Plot Calibration points and convex boundary
        ax.scatter(Z_calib[:, 0], Z_calib[:, 1], color="#1f77b4", alpha=0.35, s=20, label="Calib Samples")
        ax.fill(Z_calib[hull.vertices, 0], Z_calib[hull.vertices, 1],
                color="#1f77b4", alpha=0.15, label="Calib Convex Hull")
        ax.plot(Z_calib[hull_loop, 0], Z_calib[hull_loop, 1],
                color="#1f77b4", lw=2.0, linestyle="-")

        # Evaluate test points against the hull
        for idx, (case_name, pred) in enumerate(test_preds.items()):
            Z_test = np.array(pred["inv_pred"])[:, [x_idx, y_idx]]
            is_inside = hull_path.contains_points(Z_test)
            outside_pct = (1.0 - np.mean(is_inside)) * 100.0

            color = test_colors[idx % len(test_colors)]
            ax.plot(Z_test[:, 0], Z_test[:, 1], color=color, lw=2.0, linestyle="--",
                    label=f"Test: {case_name} ({outside_pct:.1f}% OOD)")
            ax.scatter(Z_test[~is_inside, 0], Z_test[~is_inside, 1],
                       color=color, s=35, marker="x", zorder=5)

        ax.set_title(subtitle, fontsize=12, fontweight="bold")
        ax.set_xlabel(x_lbl, fontsize=11)
        ax.set_ylabel(y_lbl, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        "Extrapolation Verification: Calibration Invariant Domain vs. Test Trajectories (Coupled with $J$)",
        fontsize=14,
        fontweight="bold"
    )
    plt.show()
# ===========================================================================
# TASK 1.2 (Part 1): Invariants Validation (Plot 1: Calibration, Plot 2: Test)
# ===========================================================================
def plot_invariants_comparison(
    preds_dict: dict,
    inv_ref_dict: dict,
    title_prefix: str = "Calibration Data",
):
    """
    Task 1.2: Validates JAX-computed invariants against reference files in the
    'invariants' folder. Both True (solid) and Computed (dashed) are plotted.
    """
    n_cases = len(preds_dict)
    fig, axes = plt.subplots(
        1, n_cases,
        figsize=(5.5 * n_cases, 4.8),
        layout="constrained",
        sharey=False
    )

    if n_cases == 1:
        axes = [axes]

    inv_specs = [
        (0, r"$I_1$", "#1f77b4"),  # Blue
        (1, r"$J$",   "#2ca02c"),  # Green
        (2, r"$I_4$", "#d62728"),  # Red
        (3, r"$I_5$", "#9467bd"),  # Purple
    ]

    for ax, (case_name, pred_data) in zip(axes, preds_dict.items()):
        inv_comp = np.array(pred_data["inv_pred"])  # shape (N, 4): [I1, J, I4, I5]
        steps_comp = np.arange(len(inv_comp))

        # --- DIRECT MATCHING LOGIC ---
        # Grabs the explicitly assigned array from your manually loaded dictionary
        inv_true = inv_ref_dict.get(case_name)
        if inv_true is None:
            print(f"[Plot Warning] No invariant reference found for '{case_name}'.")

        # --- PLOTTING ---
        for idx, lbl, color in inv_specs:
            # 1. Plot Reference Invariant from folder (Thick semi-transparent solid line)
            if inv_true is not None and inv_true.shape[-1] > idx:
                # FIX: Independent x-axis prevents the (99,) vs (199,) dimension crash!
                steps_true = np.arange(len(inv_true)) 
                ax.plot(
                    steps_true, inv_true[:, idx],
                    color=color, linestyle="-", linewidth=3.5, alpha=0.4,
                    label=f"{lbl} (Folder True)"
                )

            # 2. Plot JAX Computed Invariant (Dashed line with circle markers)
            ax.plot(
                steps_comp, inv_comp[:, idx],
                color=color, linestyle="--", linewidth=1.6,
                marker="o", markersize=4, markevery=max(1, len(steps_comp) // 12),
                label=f"{lbl} (JAX Computed)"
            )

        ax.set_title(f"Case: {case_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Load Step / Time Step", fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel(r"Invariants ($I_1, J, I_4, I_5$)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.45)

        if ax is axes[-1]:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)

    fig.suptitle(
        f"{title_prefix}: Invariants Validation",
        fontsize=13,
        fontweight="bold"
    )
    plt.show()
# ===========================================================================
# TASK 1.2 (Part 2): 1 Combined Plot for Strain Energy W Across All 5 Cases
# ===========================================================================
def plot_W_comparison(all_cases_true: dict, all_cases_pred: dict):
    """
    Task 1.2: 1 combined plot showing W_true vs. W_computed across load steps
    for all 5 cases (3 calibration + 2 test).
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout="constrained")
    case_colors = plt.cm.tab10(np.linspace(0, 1, len(all_cases_true)))

    for color, (case_name, true_data) in zip(case_colors, all_cases_true.items()):
        W_true = np.array(true_data["W"])
        W_comp = np.array(all_cases_pred[case_name]["W_pred"])
        steps = np.arange(len(W_true))

        # True W from dataset (transparent solid line)
        ax.plot(
            steps, W_true,
            color=color, linestyle="-", linewidth=2.4, alpha=0.45,
            label=f"{case_name} (True $W$)"
        )
        # Computed W from JAX (Dashed line with circle markers)
        ax.plot(
            steps, W_comp,
            color=color, linestyle="--", linewidth=1.8,
            marker="o", markersize=4, markevery=max(1, len(steps) // 12),
            label=f"{case_name} (Computed $W$)"
        )

    ax.set_title("Strain Energy Density $W$ (Computed vs. True) Across All 5 Load Cases", fontsize=13, fontweight="bold")
    ax.set_xlabel("Load Step / Time Step", fontsize=11)
    ax.set_ylabel(r"Strain Energy Density $W$", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    plt.show()


# ===========================================================================
# TASK 1.2 (Part 3): Stress P (Computed grad W vs. True) Across All 5 Cases
# ===========================================================================
def plot_P_comparison(all_cases_true: dict, all_cases_pred: dict):
    """
    Task 1.2: Plots P_true vs. P_computed (from jax.grad(W)) vs. Load Step
    across all 5 load cases. Plots ALL 9 components of the stress tensor.
    """
    n_cases = len(all_cases_true)
    fig, axes = plt.subplots(
        1, n_cases,
        figsize=(5.5 * n_cases, 5.0), # slightly wider to fit the 2-column legend
        layout="constrained",
        sharey=False
    )

    if n_cases == 1:
        axes = [axes]

    # Generate 9 distinct colors for the 9 stress components
    colors = plt.cm.tab10(np.linspace(0, 1, 9))
    
    comp_specs = [
        (0, 0, "P_{11}", colors[0]),
        (0, 1, "P_{12}", colors[1]),
        (0, 2, "P_{13}", colors[2]),
        (1, 0, "P_{21}", colors[3]),
        (1, 1, "P_{22}", colors[4]),
        (1, 2, "P_{23}", colors[5]),
        (2, 0, "P_{31}", colors[6]),
        (2, 1, "P_{32}", colors[7]),
        (2, 2, "P_{33}", colors[8]),
    ]

    for ax, (case_name, true_data) in zip(axes, all_cases_true.items()):
        P_true = np.array(true_data["P"])
        P_comp = np.array(all_cases_pred[case_name]["P_pred"])
        steps = np.arange(len(P_true))

        for i, j, lbl, color in comp_specs:
            # True Stress (Solid semi-transparent line)
            ax.plot(
                steps, P_true[:, i, j],
                color=color, linestyle="-", linewidth=3.0, alpha=0.4,
                label=rf"${lbl}$ True"
            )
            # JAX Computed Stress (Dashed line + circle markers)
            ax.plot(
                steps, P_comp[:, i, j],
                color=color, linestyle="--", linewidth=1.6,
                marker="o", markersize=3.5, markevery=max(1, len(steps) // 12),
                label=rf"${lbl}$ JAX"
            )

        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(f"Case: {case_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Load Step / Time Step", fontsize=10)
        
        if ax is axes[0]:
            ax.set_ylabel(r"First Piola-Kirchhoff Stress $P_{ij}$", fontsize=10)
            
        ax.grid(True, linestyle="--", alpha=0.45)
        
        if ax is axes[-1]:
            # Use ncol=2 so the 18 legend entries don't run off the screen
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, ncol=2)

    fig.suptitle(
        r"First Piola-Kirchhoff Stress $\mathbf{P} = \partial W / \partial \mathbf{F}$ (All 9 Components)",
        fontsize=13,
        fontweight="bold"
    )
    plt.show()

def plot_stress_parity(dataset_dict: dict, pred_dict: dict, title_prefix: str = "Parity"):
    """
    Creates a separate standalone parity plot figure for each test case.
    Within each plot, the 9 components of the Piola-Kirchhoff stress tensor 
    are plotted with distinct colors.
    """
    component_labels = [
        "P_{11}", "P_{12}", "P_{13}",
        "P_{21}", "P_{22}", "P_{23}",
        "P_{31}", "P_{32}", "P_{33}"
    ]
    # Get 9 visually distinct colors from the tab10 colormap
    colors = plt.cm.tab10(np.linspace(0, 1, 9)) 
    
    for case_name, data in dataset_dict.items():
        # Create a new figure for each load case
        fig, ax = plt.subplots(figsize=(8, 5))
        
        P_true = np.array(data["P"])  # shape (N, 3, 3)
        P_pred = np.array(pred_dict[case_name]["P_pred"])  # shape (N, 3, 3)
        
        # Calculate dynamic bounds for the current case
        case_min = min(np.min(P_true), np.min(P_pred))
        case_max = max(np.max(P_true), np.max(P_pred))
        margin = (case_max - case_min) * 0.05
        
        # Draw the y = x perfect fit reference line
        ax.plot([case_min - margin, case_max + margin], 
                [case_min - margin, case_max + margin], 
                color='gray', linestyle='--', zorder=0, label="Perfect Fit (y=x)")
        
        # Loop through the 3x3 tensor and plot each component separately
        for i in range(3):
            for j in range(3):
                idx = i * 3 + j
                ax.scatter(
                    P_true[:, i, j], 
                    P_pred[:, i, j], 
                    alpha=0.7, 
                    s=25, 
                    color=colors[idx], 
                    label=f"${component_labels[idx]}$"
                )
        
        ax.set_xlim(case_min - margin, case_max + margin)
        ax.set_ylim(case_min - margin, case_max + margin)
        ax.set_xlabel("True Stress Components $P_{true}$")
        ax.set_ylabel("Predicted Stress Components $P_{pred}$")
        ax.set_title(f"{title_prefix}: {case_name}")
        
        # Place the legend outside the plot area to prevent overlapping data points
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), ncol=1)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def plot_componentwise_stress(dataset_dict: dict, pred_dict: dict, title_prefix: str = ""):
    """
    Plots all 9 components of the First Piola-Kirchhoff stress tensor P_ij (3x3 grid)
    against the load step / sample index for each case to compare the model fit.
    """
    comp_specs = [
        (0, 0, "11"), (0, 1, "12"), (0, 2, "13"),
        (1, 0, "21"), (1, 1, "22"), (1, 2, "23"),
        (2, 0, "31"), (2, 1, "32"), (2, 2, "33"),
    ]
    colors = plt.cm.tab10(np.linspace(0, 1, 9))

    for case_name, data in dataset_dict.items():
        P_true = np.array(data["P"])                    # (N, 3, 3)
        P_pred = np.array(pred_dict[case_name]["P_pred"])  # (N, 3, 3)
        samples = np.arange(P_true.shape[0])

        fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained", sharex=True)

        for idx, (i, j, lbl) in enumerate(comp_specs):
            ax = axes[i, j]
            # True stress (solid line)
            ax.plot(samples, P_true[:, i, j], color=colors[idx], linestyle="-",
                    linewidth=2.2, label=rf"$P_{{{lbl}}}$ True")
            # Predicted stress (dashed line with circle markers)
            ax.plot(samples, P_pred[:, i, j], color="black", linestyle="--",
                    linewidth=1.5, marker="o", markersize=3,
                    markevery=max(1, len(samples) // 12),
                    label=rf"$P_{{{lbl}}}$ Pred")

            ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
            ax.set_title(rf"$P_{{{lbl}}}$", fontsize=11, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="best", fontsize=8.5)

            if j == 0:
                ax.set_ylabel(r"Stress $P_{ij}$", fontsize=10)
            if i == 2:
                ax.set_xlabel("Load Step / Index", fontsize=10)

        fig.suptitle(f"{title_prefix} - {case_name}: All 9 Stress Components",
                     fontsize=13, fontweight="bold")
        plt.show()

def plot_energy_parity(dataset_dict: dict, pred_dict: dict, title_prefix: str = "Energy Parity"):
    """Plots True Strain Energy W_true vs. Predicted Strain Energy W_pred across cases."""
    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout="constrained")
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(dataset_dict), 3)))

    all_w = []
    for idx, (case_name, data) in enumerate(dataset_dict.items()):
        W_true = np.array(data["W"])
        W_pred = np.array(pred_dict[case_name]["W_pred"])
        all_w.extend([np.min(W_true), np.max(W_true), np.min(W_pred), np.max(W_pred)])

        is_test = "test" in case_name.lower()
        marker = "^" if is_test else "o"
        ax.scatter(
            W_true, W_pred,
            color=colors[idx], marker=marker, s=28, alpha=0.75,
            label=f"{case_name}"
        )

    w_min, w_max = min(all_w), max(all_w)
    margin = (w_max - w_min) * 0.05 if w_max != w_min else 1.0
    ax.plot(
        [w_min - margin, w_max + margin],
        [w_min - margin, w_max + margin],
        color="gray", linestyle="--", zorder=0, label="Perfect Fit (y=x)"
    )

    ax.set_xlim(w_min - margin, w_max + margin)
    ax.set_ylim(w_min - margin, w_max + margin)
    ax.set_xlabel(r"True Strain Energy $W_{\mathrm{true}}$ [$\mathrm{MJ/m^3}$]")
    ax.set_ylabel(r"Predicted Strain Energy $W_{\mathrm{pred}}$ [$\mathrm{MJ/m^3}$]")
    ax.set_title(f"{title_prefix}: Strain Energy $W$", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.show()

def plot_task4_generalization_curves(
    n_calib_list: list[int],
    results: dict,
    title: str = "Task 4: Generalization vs. Calibration Load Paths (5 Repeats)",
):
    """
    Plots Test MSE and Relative Frobenius Error vs. Number of Calibration Load Paths
    for NaiveFFNN and PANN, showing mean trends and min-max bands.
    """
    n_arr = np.array(n_calib_list, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")

    styles = {
        "naive_ffnn": ("Naive FFNN ($M^S$)", "#d62728", "s", "--"),
        "pann": ("PANN ($W^I$)", "#1f77b4", "o", "-"),
    }

    for model_key, (label, color, marker, ls) in styles.items():
        if model_key not in results:
            continue

        mse_mat = np.array(results[model_key]["test_mse"])        # (n_sizes, n_repeats)
        rel_mat = np.array(results[model_key]["test_rel_err"])    # (n_sizes, n_repeats)

        # Panel 1: Test MSE (log-log)
        mse_mean = np.mean(mse_mat, axis=1)
        mse_min = np.min(mse_mat, axis=1)
        mse_max = np.max(mse_mat, axis=1)

        ax1.plot(n_arr, mse_mean, color=color, marker=marker, linestyle=ls, linewidth=2.2, label=f"{label} (mean)")
        ax1.fill_between(n_arr, mse_min, mse_max, color=color, alpha=0.18, label=f"{label} (min–max)")

        # Panel 2: Relative Frobenius Error % (log-log)
        rel_mean = np.mean(rel_mat, axis=1) * 100.0
        rel_min = np.min(rel_mat, axis=1) * 100.0
        rel_max = np.max(rel_mat, axis=1) * 100.0

        ax2.plot(n_arr, rel_mean, color=color, marker=marker, linestyle=ls, linewidth=2.2, label=f"{label} (mean)")
        ax2.fill_between(n_arr, rel_min, rel_max, color=color, alpha=0.18, label=f"{label} (min–max)")

    for ax, ylabel, subtitle in [
        (ax1, r"Test Stress MSE [$\mathrm{(MPa)^2}$]", "Unseen Test Paths: Mean Squared Error"),
        (ax2, r"Test Relative Frobenius Error [%]", "Unseen Test Paths: Relative Stress Error"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(n_arr)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Number of Calibration Load Paths $N_{\\mathrm{calib}}$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(subtitle, fontsize=12, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.show()


def plot_task4_architecture_ablation(
    arch_results: dict,
    title: str = "Task 4: Smallest Architecture — Test Error vs. Parameter Count",
):
    """Plots Test Relative Stress Error vs. Trainable Parameter Count for both models."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4), layout="constrained")

    styles = {
        "naive_ffnn": ("Naive FFNN ($M^S$)", "#d62728", "s", "--"),
        "pann": ("PANN ($W^I$)", "#1f77b4", "o", "-"),
    }

    for model_key, (label, color, marker, ls) in styles.items():
        if model_key not in arch_results or len(arch_results[model_key]) == 0:
            continue

        entries = sorted(arch_results[model_key], key=lambda d: d["n_params"])
        params = [d["n_params"] for d in entries]
        rel_err = [d["test_rel_err"] * 100.0 for d in entries]

        ax.plot(params, rel_err, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=7, label=label)
        for d in entries:
            ax.annotate(
                f"({d['n_hidden']}x{d['width']})",
                (d["n_params"], d["test_rel_err"] * 100.0),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color=color,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Trainable Parameters", fontsize=11)
    ax.set_ylabel("Test Relative Frobenius Error [%]", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=10)
    plt.show()

def plot_task5_1_scaling_comparison(
    raw_calib: dict,
    scaled_calib: dict,
    scale_a: float,
    title: str = "Task 5.1: BCC Output Scaling Verification (Eq. 8)",
):
    """
    Compares unscaled (P, W) vs. scaled (P* = a P, W* = a W) across calibration paths
    to verify that components of P* are distributed around O(1).
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), layout="constrained")
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(raw_calib), 3)))

    for idx, case_name in enumerate(raw_calib.keys()):
        P_raw = np.array(raw_calib[case_name]["P"])
        W_raw = np.array(raw_calib[case_name]["W"])
        P_scl = np.array(scaled_calib[case_name]["P"])
        W_scl = np.array(scaled_calib[case_name]["W"])
        steps = np.arange(len(W_raw))
        c = colors[idx]

        # Plot dominant normal stress P_11 and shear P_12 (raw vs scaled)
        axes[0, 0].plot(steps, P_raw[:, 0, 0], color=c, lw=1.8, label=f"{case_name} ($P_{{11}}$)")
        axes[0, 0].plot(steps, P_raw[:, 0, 1], color=c, lw=1.3, ls="--", alpha=0.75)

        axes[0, 1].plot(steps, P_scl[:, 0, 0], color=c, lw=1.8, label=f"{case_name} ($P^*_{{11}}$)")
        axes[0, 1].plot(steps, P_scl[:, 0, 1], color=c, lw=1.3, ls="--", alpha=0.75)

        axes[1, 0].plot(steps, W_raw, color=c, lw=2.0, label=case_name)
        axes[1, 1].plot(steps, W_scl, color=c, lw=2.0, label=case_name)

    axes[0, 0].set_title("Unscaled Stress $P_{11}$ (solid) & $P_{12}$ (dashed)", fontweight="bold")
    axes[0, 0].set_ylabel(r"Original Stress $P_{ij}$")

    axes[0, 1].set_title(rf"Scaled Stress $P^* = a P$ ($a = {scale_a:.3e}$)", fontweight="bold")
    axes[0, 1].set_ylabel(r"Scaled Stress $P^*_{ij} \sim \mathcal{O}(1)$")
    axes[0, 1].axhline(1.0, color="gray", ls=":", lw=1.0)
    axes[0, 1].axhline(-1.0, color="gray", ls=":", lw=1.0)

    axes[1, 0].set_title("Unscaled Strain Energy $W$", fontweight="bold")
    axes[1, 0].set_xlabel("Load Step")
    axes[1, 0].set_ylabel(r"Original Energy $W$")

    axes[1, 1].set_title(rf"Scaled Strain Energy $W^* = a W$", fontweight="bold")
    axes[1, 1].set_xlabel("Load Step")
    axes[1, 1].set_ylabel(r"Scaled Energy $W^*$")

    for ax in axes.ravel():
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.show()
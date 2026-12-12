import os
import jax
import numpy as np
import jax.numpy as jnp


def load_hyperelastic_data(file_path: str):
    """Loads a single test file containing 19 columns:

    Cols 0-8:   F components flattened (row-major)
    Cols 9-17:  P components flattened (row-major)
    Col 18:     W (strain energy density scalar)
    """
    raw_data = np.loadtxt(file_path)
    raw_jax = jnp.array(raw_data, dtype=jnp.float32)

    # Reshape F and P into 3x3 matrices and W into a 1D scalar array
    F = raw_jax[:, 0:9].reshape(-1, 3, 3)
    P = raw_jax[:, 9:18].reshape(-1, 3, 3)
    W = raw_jax[:, 18]

    return {"F": F, "P": P, "W": W}


def load_invariant_data(file_path: str):
    """
    Loads a single invariant reference file and explicitly returns it 
    as an (N, 4) JAX array [I1, J, I4, I5].
    """
    raw_data = np.loadtxt(file_path)
    inv_jax = jnp.array(raw_data, dtype=jnp.float32)
    
    # Ensure it is 2D (N, 4) even if it loaded as a flat 1D array
    if inv_jax.ndim == 1:
        inv_jax = inv_jax.reshape(-1, 4)
        
    return inv_jax

#----Task 4---------------------------------------------------------------------------------

def load_concentric_F_data(file_path: str) -> jnp.ndarray:
    """Loads a single concentric load-path file containing flattened F (Cols 0-8)."""
    raw_data = np.loadtxt(file_path)
    raw_jax = jnp.array(raw_data, dtype=jnp.float32)

    if raw_jax.ndim == 1:
        raw_jax = raw_jax.reshape(1, -1)

    return raw_jax[:, 0:9].reshape(-1, 3, 3)


def load_all_concentric_data(folder_path: str, analytical_energy_fn) -> dict:
    """
    Loads all .txt concentric deformation gradient files in `folder_path` and
    generates exact strain energy W and PK1 stress P = dW/dF using the Sec. 1.2
    analytical model.
    """
    txt_files = sorted(
        f for f in os.listdir(folder_path) if f.lower().endswith(".txt")
    )
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in: {folder_path}")

    # Vectorized & JIT-compiled analytical evaluation: returns (W, P)
    eval_W_and_P = jax.jit(jax.vmap(jax.value_and_grad(analytical_energy_fn)))

    concentric_data = {}
    for fname in txt_files:
        case_name = os.path.splitext(fname)[0]
        F = load_concentric_F_data(os.path.join(folder_path, fname))
        W, P = eval_W_and_P(F)
        concentric_data[case_name] = {"F": F, "P": P, "W": W}

    return concentric_data

def _compute_trapezoidal_work(F: jnp.ndarray, P: jnp.ndarray) -> jnp.ndarray:
    """Fallback work integral W = int P : dF if a file contains only (F, S) columns."""
    if F.shape[0] <= 1:
        return jnp.zeros((F.shape[0],), dtype=jnp.float32)
    dF = jnp.diff(F, axis=0)
    P_mid = 0.5 * (P[:-1] + P[1:])
    dW = jnp.sum(P_mid * dF, axis=(-2, -1))
    return jnp.concatenate([jnp.zeros((1,), dtype=jnp.float32), jnp.cumsum(dW)])


def load_bcc_file(file_path: str) -> dict:
    """
    Loads a single BCC metamaterial load-path file from CPShub/sim-data.
    Maps repository notation (F, S, W) -> tutorial notation (F, P, W):
      Cols 0-8:   F components flattened (row-major)
      Cols 9-17:  S (PK1 stress P) components flattened (row-major)
      Col 18:     W (strain energy density scalar, if present)
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    if not lines:
        raise ValueError(f"Empty data file: {file_path}")

    delimiter = "," if "," in lines[-1] else None
    try:
        raw_data = np.loadtxt(file_path, delimiter=delimiter, comments="#")
    except ValueError:
        # Retry skipping a 1-line text header if present
        raw_data = np.loadtxt(file_path, delimiter=delimiter, comments="#", skiprows=1)

    raw_jax = jnp.array(raw_data, dtype=jnp.float32)
    if raw_jax.ndim == 1:
        raw_jax = raw_jax.reshape(1, -1)

    F = raw_jax[:, 0:9].reshape(-1, 3, 3)
    P = raw_jax[:, 9:18].reshape(-1, 3, 3)
    W = (
        raw_jax[:, 18]
        if raw_jax.shape[1] >= 19
        else _compute_trapezoidal_work(F, P)
    )

    return {"F": F, "P": P, "W": W}


def compute_output_scaling_factor(calib_data: dict) -> float:
    """
    Computes scaling factor a >= 0 from calibration stress data so that
    P* = a * P has components of order O(1) [Eq. (8)].
    """
    P_all = jnp.concatenate([d["P"] for d in calib_data.values()], axis=0)
    max_abs_P = float(jnp.max(jnp.abs(P_all)))
    return 1.0 / max(max_abs_P, 1e-12)


def scale_hyperelastic_dataset(dataset_dict: dict, scale_a: float) -> dict:
    """Applies Eq. (8): W* = a * W(F), P* = a * P (F remains unscaled)."""
    if scale_a < 0.0:
        raise ValueError(f"Scaling factor a must be >= 0, got {scale_a}")

    scaled_dict = {}
    for case_name, data in dataset_dict.items():
        scaled_dict[case_name] = {
            "F": data["F"],
            "P": scale_a * data["P"],
            "W": scale_a * data["W"],
        }
    return scaled_dict

def prepare_bcc_datasets(
    bcc_folder: str, custom_scale_a: float | None = None
) -> tuple[dict, dict, dict, dict, float]:
    """
    Loads all BCC calibration and test paths, computes the Eq. (8) output
    scaling factor a >= 0 from the full calibration set, and returns:
        (calib_raw, test_raw, calib_scaled, test_scaled, scale_a)
    """
    calib_raw = {
        "biaxial": load_bcc_file(os.path.join(bcc_folder, "BCC_biaxial.txt")),
        "planar": load_bcc_file(os.path.join(bcc_folder, "BCC_planar.txt")),
        "shear": load_bcc_file(os.path.join(bcc_folder, "BCC_shear.txt")),
        "uniaxial": load_bcc_file(os.path.join(bcc_folder, "BCC_uniaxial.txt")),
        "volumetric": load_bcc_file(os.path.join(bcc_folder, "BCC_volumetric.txt")),
    }

    test_raw = {
        "bcc_test1": load_bcc_file(os.path.join(bcc_folder, "BCC_test1.txt")),
        "bcc_test2": load_bcc_file(os.path.join(bcc_folder, "BCC_test2.txt")),
        "bcc_test3": load_bcc_file(os.path.join(bcc_folder, "BCC_test3.txt")),
    }

    scale_a = (
        compute_output_scaling_factor(calib_raw)
        if custom_scale_a is None
        else float(custom_scale_a)
    )

    calib_scaled = scale_hyperelastic_dataset(calib_raw, scale_a)
    test_scaled = scale_hyperelastic_dataset(test_raw, scale_a)

    return calib_raw, test_raw, calib_scaled, test_scaled, scale_a

def augment_dataset_so3(dataset_dict: dict, Q_observers: jnp.ndarray) -> dict:
    """
    Task 5.4: Extends dataset D = {F, W, P} with artificial observers
    Q_obj in G_obj subset SO(3) according to Eq. (17):
        D_tilde = union_{Q_obj in G_obj} {Q_obj F, W, Q_obj P}
    """
    n_obs = Q_observers.shape[0]
    augmented_dict = {}

    for case_name, data in dataset_dict.items():
        F = data["F"]  # (N, 3, 3)
        P = data["P"]  # (N, 3, 3)
        W = data["W"]  # (N,)
        n_samples = F.shape[0]

        # Rotate F and P on the left for every observer Q_m in G_obj
        F_aug = jnp.einsum("mij,njk->mnik", Q_observers, F).reshape(
            n_obs * n_samples, 3, 3
        )
        P_aug = jnp.einsum("mij,njk->mnik", Q_observers, P).reshape(
            n_obs * n_samples, 3, 3
        )
        # Scalar strain energy W is invariant under observer rotations
        W_aug = jnp.tile(W, (n_obs,))

        augmented_dict[case_name] = {
            "F": F_aug,
            "P": P_aug,
            "W": W_aug,
        }

    return augmented_dict
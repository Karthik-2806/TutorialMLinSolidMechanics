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
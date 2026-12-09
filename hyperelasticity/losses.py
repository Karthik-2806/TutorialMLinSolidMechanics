"""Loss functions supporting unweighted and weighted batches for hyperelasticity models."""

import equinox as eqx
import jax
import jax.numpy as jnp


def compute_load_path_norm(P: jnp.ndarray) -> float:
  r"""Calculates the discrete L^2 / Frobenius norm of a load path D according to Eq. (7):

      w = \frac{1}{\#(D)} \sum_{j=1}^{\#(D)} \|\mathbf{P}^j\|_F

  Parameters
  ----------
  P : jnp.ndarray or np.ndarray of shape (N, 3, 3)
      First Piola-Kirchhoff stress tensors along the load path.

  Returns
  -------
  float
      The mean Frobenius norm w of the load path.
  """
  # Compute the Frobenius norm ||P^j||_F = sqrt(sum_ab (P_ab)^2) for each sample j
  frob_norms = jnp.linalg.norm(P, axis=(-2, -1))  # shape: (N,)

  # Average across all elements in the load path
  w = jnp.mean(frob_norms)
  return float(w)


class MSE(eqx.Module):
  """Mean Squared Error loss for unweighted positional tuple batches: (F, P)."""

  def __call__(self, model, batch, batch_axis=0):
    F, P_true = batch
    P_pred = jax.vmap(model)(F)
    return jnp.mean((jnp.ravel(P_pred) - jnp.ravel(P_true)) ** 2)


class WeightedMSE(eqx.Module):
  """Weighted Mean Squared Error loss for positional tuple batches: (F, P, weight).

  Applies the inverse load-path norm 1/w to each sample:
      Loss = mean( weight * (P_pred - P_true)^2 )
  """

  def __call__(self, model, batch, batch_axis=0):
    F, P_true, weight = batch

    # Vectorized model forward pass
    P_pred = jax.vmap(model)(F)

    # Ensure weight broadcasts against stress tensor shape (batch, 3, 3)
    if weight.ndim == 1:
      weight = weight[:, None, None]
    elif weight.ndim == 2:
      weight = weight[:, :, None]

    # Weighted squared error averaged across the batch
    return jnp.mean(weight * ((P_pred - P_true) ** 2))

def compute_energy_load_path_norm(W: jnp.ndarray) -> float:
    r"""Calculates the discrete L^1 norm of scalar strain energy W along a load path D:

        w_W = \frac{1}{\#(D)} \sum_{j=1}^{\#(D)} |W^j|
    """
    w = jnp.mean(jnp.abs(W))
    return float(jnp.maximum(w, 1e-12))


class LossStrategy1_ValueOnly(eqx.Module):
    """Strategy 1 (Case a): Train ONLY on scalar strain energy values W."""

    def __call__(self, model, batch, batch_axis=0):
        F, W_true, P_true, weight_W, weight_P = batch

        # Vectorize over all points in the batch: returns (W_pred, P_pred)
        W_pred, _ = jax.vmap(model)(F)

        w_w = jnp.ravel(weight_W)
        loss_val = jnp.mean(w_w * ((jnp.ravel(W_pred) - jnp.ravel(W_true)) ** 2))
        return loss_val


class LossStrategy2_ValueAndGradient(eqx.Module):
    """Strategy 2 (Case c - Sobolev): Train on BOTH energy W and stress P = dW/dF."""

    grad_weight: float = 1.0

    def __call__(self, model, batch, batch_axis=0):
        F, W_true, P_true, weight_W, weight_P = batch

        # Vectorize to get arrays of shape (batch_size,) and (batch_size, 3, 3)
        W_pred, P_pred = jax.vmap(model)(F)

        # 1. Weighted error on scalar energy values W
        w_w = jnp.ravel(weight_W)
        loss_val = jnp.mean(w_w * ((jnp.ravel(W_pred) - jnp.ravel(W_true)) ** 2))

        # 2. Weighted error on PK1 stress gradients P
        if weight_P.ndim == 1:
            weight_P = weight_P[:, None, None]
        elif weight_P.ndim == 2:
            weight_P = weight_P[:, :, None]
        loss_grad = jnp.mean(weight_P * ((P_pred - P_true) ** 2))

        return loss_val + self.grad_weight * loss_grad


class LossStrategy3_GradientOnly(eqx.Module):
    """Strategy 3 (Case b): Train ONLY on analytical stress gradients P = dW/dF."""

    def __call__(self, model, batch, batch_axis=0):
        F, W_true, P_true, weight_W, weight_P = batch

        # Vectorize over the batch
        _, P_pred = jax.vmap(model)(F)

        if weight_P.ndim == 1:
            weight_P = weight_P[:, None, None]
        elif weight_P.ndim == 2:
            weight_P = weight_P[:, :, None]

        loss_grad = jnp.mean(weight_P * ((P_pred - P_true) ** 2))
        return loss_grad
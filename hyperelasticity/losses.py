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
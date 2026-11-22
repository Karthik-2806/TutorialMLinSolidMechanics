"""Model implementations for Hyperelasticity (Tasks 2 & 3)."""

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import he_normal
from jaxtyping import PRNGKeyArray
import klax


class NaiveFFNN(eqx.Module):
    """
    Task 2.1: Naive FFNN model M^S.
    Maps the 6 independent components of C = F^T F to the 9 components of P.
    """

    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, key: PRNGKeyArray):
        keys = jax.random.split(key, 3)
        self.layers = (
            klax.nn.Linear(6, 16, weight_init=he_normal(), key=keys[0]),
            klax.nn.Linear(16, 16, weight_init=he_normal(), key=keys[1]),
            klax.nn.Linear(16, 9, weight_init=he_normal(), key=keys[2]),
        )

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    def __call__(self, F: jnp.ndarray) -> jnp.ndarray:
        C = F.T @ F
        x = jnp.array([
            C[0, 0],
            C[1, 1],
            C[2, 2],
            C[0, 1],
            C[1, 2],
            C[0, 2],
        ])
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return x.reshape(3, 3)


class NonNegativeLinear(eqx.Module):
    """Linear layer enforcing strictly non-negative weights W = softplus(W_raw) >= 0."""

    weight: jnp.ndarray
    bias: jnp.ndarray | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        key: PRNGKeyArray,
    ):
        # Shift He-normal init slightly negative so softplus(weight) starts small & positive
        self.weight = he_normal()(key, (out_features, in_features)) - 1.5
        self.bias = jnp.zeros((out_features,)) if use_bias else None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        W_pos = jax.nn.softplus(self.weight)
        y = W_pos @ x
        if self.bias is not None:
            y = y + self.bias
        return y


class PANN(eqx.Module):
    """
    Task 3.1: Physics-Augmented Neural Network W^I.
    Uses an ICNN with strictly non-negative weights (including the first layer)
    mapping invariants I = (I1, J, -J, I4, I5) to scalar strain energy W,
    and differentiates w.r.t. F to yield PK1 stress P = dW/dF.
    """

    first_layer: NonNegativeLinear
    hidden_layers: tuple[NonNegativeLinear, ...]
    passthrough_layers: tuple[NonNegativeLinear, ...]
    out_layer_z: NonNegativeLinear
    out_layer_x: NonNegativeLinear

    def __init__(self, *, width: int = 16, key: PRNGKeyArray):
        keys = jax.random.split(key, 5)

        # First hidden layer: strictly non-negative to preserve polyconvexity
        self.first_layer = NonNegativeLinear(5, width, use_bias=True, key=keys[0])

        # Hidden-to-hidden (z -> z) and input passthrough (I -> z) layers (all W >= 0)
        self.hidden_layers = (
            NonNegativeLinear(width, width, use_bias=True, key=keys[1]),
        )
        self.passthrough_layers = (
            NonNegativeLinear(5, width, use_bias=False, key=keys[2]),
        )

        # Output layer mapping to scalar strain energy W
        self.out_layer_z = NonNegativeLinear(width, 1, use_bias=True, key=keys[3])
        self.out_layer_x = NonNegativeLinear(5, 1, use_bias=False, key=keys[4])

    @staticmethod
    def compute_invariants(F: jnp.ndarray) -> jnp.ndarray:
        """Computes invariant vector I = (I1, J, -J, I4, I5) from Eq. (4) & (5)."""
        G_ti = jnp.diag(jnp.array([4.0, 0.5, 0.5], dtype=F.dtype))

        C = F.T @ F
        J = jnp.linalg.det(F)
        I1 = jnp.trace(C)

        C_inv = jnp.linalg.inv(C)
        cof_C = (J ** 2) * C_inv.T

        I4 = jnp.trace(C @ G_ti)
        I5 = jnp.trace(cof_C @ G_ti)

        return jnp.array([I1, J, -J, I4, I5])

    def energy(self, F: jnp.ndarray) -> jnp.ndarray:
        """Evaluates scalar hyperelastic potential W^I(F)."""
        x = self.compute_invariants(F)

        # Smooth, convex, non-decreasing softplus activations
        z = jax.nn.softplus(self.first_layer(x))
        for wz, wx in zip(self.hidden_layers, self.passthrough_layers):
            z = jax.nn.softplus(wz(z) + wx(x))

        W = self.out_layer_z(z) + self.out_layer_x(x)
        return jnp.squeeze(W)

    def __call__(self, F: jnp.ndarray) -> jnp.ndarray:
        """Computes first Piola-Kirchhoff stress P = dW^I / dF."""
        return jax.grad(self.energy)(F)


def build(*, model_type: str, key: PRNGKeyArray):
    if model_type == "naive_ffnn":
        return NaiveFFNN(key=key)
    elif model_type == "pann":
        return PANN(key=key)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
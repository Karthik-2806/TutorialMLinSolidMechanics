from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import he_normal
from jaxtyping import PRNGKeyArray
import klax


class NaiveFFNN(eqx.Module):
    """
    Task 2.1 & Task 4: Naive FFNN model M^S.
    Maps the 6 independent components of C = F^T F to the 9 components of P.
    Default (width=16, n_hidden=3) matches Task 2 exactly.
    """

    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, width: int = 16, n_hidden: int = 3, key: PRNGKeyArray):
        if n_hidden < 1:
            raise ValueError("n_hidden must be >= 1")

        keys = jax.random.split(key, n_hidden + 1)
        layer_list = [
            klax.nn.Linear(6, width, weight_init=he_normal(), key=keys[0])
        ]
        for idx in range(1, n_hidden):
            layer_list.append(
                klax.nn.Linear(width, width, weight_init=he_normal(), key=keys[idx])
            )
        layer_list.append(
            klax.nn.Linear(width, 9, weight_init=he_normal(), key=keys[-1])
        )

        self.layers = tuple(layer_list)
        self.activations = tuple([jax.nn.softplus] * n_hidden + [lambda x: x])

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
    Task 3.1 & Task 4: Physics-Augmented Neural Network W^I.
    Uses an ICNN with strictly non-negative weights (including the first layer)
    mapping invariants I = (I1, J, -J, I4, I5) to scalar strain energy W,
    and differentiates w.r.t. F to yield PK1 stress P = dW/dF.
    Default (width=16, n_hidden=2) matches Task 3 exactly.
    """

    first_layer: NonNegativeLinear
    hidden_layers: tuple[NonNegativeLinear, ...]
    passthrough_layers: tuple[NonNegativeLinear, ...]
    out_layer_z: NonNegativeLinear
    out_layer_x: NonNegativeLinear

    def __init__(self, *, width: int = 16, n_hidden: int = 2, key: PRNGKeyArray):
        if n_hidden < 1:
            raise ValueError("n_hidden must be >= 1")

        n_extra = n_hidden - 1
        keys = jax.random.split(key, 3 + 2 * n_extra)

        # First hidden layer: strictly non-negative to preserve polyconvexity
        self.first_layer = NonNegativeLinear(5, width, use_bias=True, key=keys[0])

        # Hidden-to-hidden (z -> z) and input passthrough (I -> z) layers (all W >= 0)
        hidden_list = []
        pass_list = []
        for idx in range(n_extra):
            hidden_list.append(
                NonNegativeLinear(width, width, use_bias=True, key=keys[1 + 2 * idx])
            )
            pass_list.append(
                NonNegativeLinear(5, width, use_bias=False, key=keys[2 + 2 * idx])
            )

        self.hidden_layers = tuple(hidden_list)
        self.passthrough_layers = tuple(pass_list)

        # Output layer mapping to scalar strain energy W
        self.out_layer_z = NonNegativeLinear(width, 1, use_bias=True, key=keys[-2])
        self.out_layer_x = NonNegativeLinear(5, 1, use_bias=False, key=keys[-1])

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


class SobolevPANN(eqx.Module):
    """
    Wraps PANN to output both scalar strain energy value W and
    PK1 stress gradient P = dW/dF.
    """

    pann: PANN

    def __init__(self, *, width: int = 16, n_hidden: int = 2, key: PRNGKeyArray):
        self.pann = PANN(width=width, n_hidden=n_hidden, key=key)

    def energy(self, F: jnp.ndarray) -> jnp.ndarray:
        """Evaluates scalar hyperelastic potential W^I(F)."""
        return self.pann.energy(F)

    def __call__(self, F: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns (W_pred, P_pred) in a single value_and_grad pass."""
        value_pred, gradient_pred = jax.value_and_grad(self.pann.energy)(F)
        return value_pred, gradient_pred


def count_parameters(model: eqx.Module) -> int:
    """Returns total number of trainable scalar parameters in an Equinox module."""
    arrays = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    return int(sum(a.size for a in arrays))


def build(
    *,
    model_type: str,
    key: PRNGKeyArray,
    width: int = 16,
    n_hidden: int | None = None,
):
    if model_type == "naive_ffnn":
        return NaiveFFNN(
            width=width,
            n_hidden=3 if n_hidden is None else n_hidden,
            key=key,
        )
    elif model_type == "pann":
        return PANN(
            width=width,
            n_hidden=2 if n_hidden is None else n_hidden,
            key=key,
        )
    elif model_type == "sobolev_pann":
        return SobolevPANN(
            width=width,
            n_hidden=2 if n_hidden is None else n_hidden,
            key=key,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
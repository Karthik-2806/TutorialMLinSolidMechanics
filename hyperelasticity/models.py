"""Model implementations for Hyperelasticity (Tasks 2, 3, 4 & 5)."""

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
    Task 3.1 & Task 4: Physics-Augmented Neural Network W^I for transverse isotropy.
    Sequential ICNN (without skip connections) mapping invariants
    I = (I1, J, -J, I4, I5) in R^5 to scalar strain energy W^I,
    and differentiating w.r.t. F to yield PK1 stress P = dW^I / dF.
    Default (width=16, n_hidden=2) matches Task 3.
    """

    layers: tuple[NonNegativeLinear, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, width: int = 16, n_hidden: int = 2, key: PRNGKeyArray):
        if n_hidden < 1:
            raise ValueError("n_hidden must be >= 1")

        keys = jax.random.split(key, n_hidden + 1)
        layer_list = [
            NonNegativeLinear(5, width, use_bias=True, key=keys[0])
        ]
        for idx in range(1, n_hidden):
            layer_list.append(
                NonNegativeLinear(width, width, use_bias=True, key=keys[idx])
            )
        layer_list.append(
            NonNegativeLinear(width, 1, use_bias=True, key=keys[-1])
        )

        self.layers = tuple(layer_list)
        self.activations = tuple([jax.nn.softplus] * n_hidden + [lambda x: x])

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
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return jnp.squeeze(x)

    def __call__(self, F: jnp.ndarray) -> jnp.ndarray:
        """Computes first Piola-Kirchhoff stress P = dW^I / dF."""
        return jax.grad(self.energy)(F)


class SobolevPANN(eqx.Module):
    """
    Task 3.2: Wraps PANN to output both scalar strain energy value W and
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


class CubicPANN(eqx.Module):
    """
    Task 5.2: Physics-Augmented Neural Network W^I for cubic anisotropy.
    Sequential ICNN (without skip connections) mapping cubic invariants
    I = (I1, I2, J, -J, I7, I11) in R^6 [Eq. (9)-(11)] to scalar energy W^I,
    and differentiating w.r.t. F to yield PK1 stress P = dW^I / dF.
    """

    layers: tuple[NonNegativeLinear, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, width: int = 16, key: PRNGKeyArray):
        keys = jax.random.split(key, 4)

        self.layers = (
            NonNegativeLinear(6, width, use_bias=True, key=keys[0]),
            NonNegativeLinear(width, width, use_bias=True, key=keys[1]),
            NonNegativeLinear(width, width, use_bias=True, key=keys[2]),
            NonNegativeLinear(width, 1, use_bias=True, key=keys[3]),
        )

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    @staticmethod
    def compute_invariants(F: jnp.ndarray) -> jnp.ndarray:
        """Computes cubic invariants I = (I1, I2, J, -J, I7, I11) [Eq. (9)-(11)]."""
        C = F.T @ F
        J = jnp.linalg.det(F)
        I1 = jnp.trace(C)

        C_inv = jnp.linalg.inv(C)
        cof_C = (J ** 2) * C_inv.T
        I2 = jnp.trace(cof_C)

        # G_cub = sum_{i=1}^3 e_i \otimes e_i \otimes e_i \otimes e_i
        # Double contraction C : G_cub : C = C_11^2 + C_22^2 + C_33^2
        I7 = jnp.sum(jnp.diag(C) ** 2)
        I11 = jnp.sum(jnp.diag(cof_C) ** 2)

        return jnp.array([I1, I2, J, -J, I7, I11])

    def energy(self, F: jnp.ndarray) -> jnp.ndarray:
        """Evaluates scalar hyperelastic potential W^I(F)."""
        x = self.compute_invariants(F)
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return jnp.squeeze(x)

    def __call__(self, F: jnp.ndarray) -> jnp.ndarray:
        """Computes first Piola-Kirchhoff stress P = dW^I / dF."""
        return jax.grad(self.energy)(F)

class DeformationGradientPANN(eqx.Module):
    """
    Task 5.3: Deformation-gradient-based polyconvex NN model W^F.
    Sequential ICNN (without skip connections) mapping
    (F, cof F, det F) in R^19 [Eq. (12)] to scalar strain energy W^F,
    and differentiating w.r.t. F to yield PK1 stress P = dW^F / dF.

    Note: The first hidden layer uses unrestricted weights (klax.nn.Linear)
    because (F, cof F, det F) are the direct convex arguments of P, while all
    subsequent layers enforce non-negative weights (NonNegativeLinear) to
    preserve convexity.
    """

    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, width: int = 16, key: PRNGKeyArray):
        keys = jax.random.split(key, 3)

        self.layers = (
            klax.nn.Linear(19, width, weight_init=he_normal(), key=keys[0]),
            NonNegativeLinear(width, width, use_bias=True, key=keys[1]),
            NonNegativeLinear(width, 1, use_bias=True, key=keys[2]),
        )

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    @staticmethod
    def compute_polyconvex_inputs(F: jnp.ndarray) -> jnp.ndarray:
        """Assembles input vector x = (F, cof F, det F) in R^19 [Eq. (12)]."""
        J = jnp.linalg.det(F)
        cof_F = J * jnp.linalg.inv(F).T
        return jnp.concatenate([
            F.ravel(),
            cof_F.ravel(),
            jnp.array([J], dtype=F.dtype),
        ])

    def energy(self, F: jnp.ndarray) -> jnp.ndarray:
        """Evaluates scalar hyperelastic potential W^F(F)."""
        x = self.compute_polyconvex_inputs(F)
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return jnp.squeeze(x)

    def __call__(self, F: jnp.ndarray) -> jnp.ndarray:
        """Computes first Piola-Kirchhoff stress P = dW^F / dF."""
        return jax.grad(self.energy)(F)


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
    elif model_type == "cubic_pann":
        return CubicPANN(width=width, key=key)
    elif model_type == "deformation_gradient_pann":
        return DeformationGradientPANN(width=width, key=key)
    elif model_type == "sobolev_pann":
        return SobolevPANN(
            width=width,
            n_hidden=2 if n_hidden is None else n_hidden,
            key=key,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
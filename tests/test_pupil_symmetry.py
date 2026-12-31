"""Symmetry of VariablePupil about the prysm optical axis (index N // 2)."""

import numpy as np
import pytest

from dygdug.coropt import VariablePupil


def _flip(a, axis):
    """Mirror about index N // 2; for even N the unpaired index 0 is kept."""
    N = a.shape[axis]
    c = N // 2
    lo = 2 * c - N + 1
    out = a.copy()
    src = np.take(a, np.arange(lo, N), axis=axis)
    idx = [slice(None), slice(None)]
    idx[axis] = slice(lo, N)
    out[tuple(idx)] = np.flip(src, axis=axis)
    return out


@pytest.mark.parametrize("N", [32, 33])
@pytest.mark.parametrize("symmetry", ["mirror", "quadrant"])
def test_update_is_symmetric_about_optical_axis(N, symmetry):
    pupil = VariablePupil.annular(1.0, N, 0.1, 0.5, symmetry=symmetry)
    x = np.random.default_rng(0).uniform(0, 1, pupil.n_params)
    pupil.update(x)
    d = np.asarray(pupil.data)
    np.testing.assert_array_equal(d, _flip(d, 1))
    if symmetry == "quadrant":
        np.testing.assert_array_equal(d, _flip(d, 0))


@pytest.mark.parametrize("symmetry", ["mirror", "quadrant"])
def test_ones_reproduce_symmetric_base_pupil(symmetry):
    # With every parameter at 1, the pupil equals the unconstrained pupil
    # except the unpaired edge row/column, which symmetry zeroes.
    N = 64
    full = np.asarray(VariablePupil.annular(1.0, N, 0.1, 0.5).data)
    full[:, 0] = 0
    if symmetry == "quadrant":
        full[0, :] = 0
    pupil = VariablePupil.annular(1.0, N, 0.1, 0.5, symmetry=symmetry)
    pupil.update(np.ones(pupil.n_params))
    np.testing.assert_allclose(np.asarray(pupil.data), full, atol=1e-15)


@pytest.mark.parametrize("N", [32, 33])
@pytest.mark.parametrize("symmetry", ["mirror", "quadrant"])
def test_fold_is_adjoint_of_update(N, symmetry):
    pupil = VariablePupil.annular(1.0, N, 0.1, 0.5, symmetry=symmetry)
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, pupil.n_params)
    dx = rng.normal(size=pupil.n_params)
    g = rng.normal(size=pupil.data.shape)
    pupil.update(x)
    d0 = np.asarray(pupil.data).copy()
    pupil.update(x + dx)
    dd = np.asarray(pupil.data) - d0
    assert np.isclose(pupil.fold(g) @ dx, np.sum(g * dd), rtol=1e-12)

"""Tests for the stateful LP optimizers in dygdug.optimizers.

Low-resolution (64-pixel pupil) apodized-pupil Lyot coronagraph; CPU only.
"""


import numpy as truenp
import pytest
import scipy.optimize
from prysm.propagation import prepare_executor

from dygdug.coropt import VariablePupil
from dygdug.masks import FPM, ImgSamplingSpec, Pupil, annular_mask
from dygdug.models import Coronagraph, PolychromaticExecutor
from dygdug.optimizers import HiGHS, InteriorPoint, Simplex, linprog_highs

D = 10.95e3
NPUP = 64
NFOC = 64
WVL = 1.0
EFL = 13.66 * D
LAMD = WVL / D * EFL
PPL = 3
CONTRAST = 1e-7


def _coro(symmetry=None, poly=False, nfoc=NFOC, edge_zeroed=False):
    pupil = VariablePupil.annular(D, NPUP, 0.1 * D / 2, D / 2, symmetry=symmetry)
    if edge_zeroed:
        data = pupil.data.copy()
        data[0, :] = 0
        data[:, 0] = 0
        pupil = VariablePupil(data, pupil.dx)
    if poly:
        ex = PolychromaticExecutor.from_wavelengths(
            [0.95, 1.0, 1.05], D / NPUP, NPUP, LAMD / PPL, nfoc, EFL
        )
    else:
        ex = prepare_executor(
            pupil_dx=D / NPUP, pupil_samples=NPUP, focal_dx=LAMD / PPL,
            focal_samples=nfoc, wavelength=WVL, efl=EFL, focal_shift=(0, 0),
            kind="mdft",
        )
    fpm = FPM.annular(N=nfoc, lamD=LAMD, px_per_lamD=PPL, inner_radius=2.5, outer_radius=8)
    lyot = Pupil.annular(D, NPUP, 0.1 * D / 2, 0.8 * D / 2)
    return Coronagraph(pupil=pupil, fpm=fpm, lyot_stop=lyot, executor=ex)


def _dark_hole(nfoc=NFOC):
    iss = ImgSamplingSpec.from_N_lamD_px_per_lamD(nfoc, LAMD, PPL)
    return truenp.asarray(annular_mask(iss, iwa=3, owa=5, theta_min=-90, theta_max=90))


def _quadrant(dh):
    c = dh.shape[0] // 2
    out = truenp.zeros_like(dh)
    out[: c + 1, : c + 1] = dh[: c + 1, : c + 1]
    return out


def test_matrices_match_hand_assembly():
    coro = _coro()
    dh = _dark_hole()
    opt = InteriorPoint(coro, dh, CONTRAST, wvl=WVL)

    pupil = coro.pupil
    dh_idx = truenp.flatnonzero(dh.ravel())
    n, m = pupil.n_params, dh_idx.size
    A = truenp.empty((m, n), complex)
    Ebar = truenp.zeros((NFOC, NFOC), complex)
    for k, i in enumerate(dh_idx):
        Ebar.ravel()[i] = 1
        coro.reverse(Ebar, WVL)
        A[k] = truenp.conj(coro.adjoint_at_entrance_pupil.ravel()[pupil._mask_idx])
        Ebar.ravel()[i] = 0
    pupil.update(truenp.zeros(n))
    b = coro.forward(WVL).ravel()[dh_idx].copy()
    pupil.update(truenp.ones(n))
    norm = float(truenp.max(truenp.abs(coro.forward(WVL, include_fpm=False)) ** 2))
    rn = 1 / truenp.sqrt(norm)
    M, bo = A * rn, b * rn
    A_ref = truenp.vstack([M.real, -M.real, M.imag, -M.imag])
    b_ref = truenp.sqrt(CONTRAST / 2) + truenp.concatenate([-bo.real, bo.real, -bo.imag, bo.imag])

    truenp.testing.assert_allclose(opt.A_ub, A_ref, rtol=0, atol=1e-14)
    truenp.testing.assert_allclose(opt.b_ub, b_ref, rtol=0, atol=1e-14)
    truenp.testing.assert_array_equal(opt.c, -truenp.ones(n))


def test_build_restores_pupil_and_affine_model():
    coro = _coro()
    x = truenp.random.default_rng(0).uniform(0, 1, coro.pupil.n_params)
    coro.pupil.update(x)
    before = coro.pupil.data.copy()
    opt = InteriorPoint(coro, _dark_hole(), CONTRAST, wvl=WVL)
    truenp.testing.assert_array_equal(coro.pupil.data, before)

    E_lp = opt.predicted_field(x)[0]
    E = coro.forward(WVL).ravel()[opt._dh_idx] / truenp.sqrt(opt.normalization[0])
    assert truenp.max(truenp.abs(E_lp - E)) < 1e-12 * truenp.max(truenp.abs(E))


@pytest.fixture(scope="module")
def solved():
    out = {}
    for cls in (InteriorPoint, Simplex, HiGHS):
        opt = cls(_coro(), _dark_hole(), CONTRAST, wvl=WVL)
        out[cls.__name__] = (opt, opt.solve())
    return out


@pytest.mark.parametrize("name", ["InteriorPoint", "Simplex", "HiGHS"])
def test_solve_meets_contrast_and_loads_pupil(solved, name):
    opt, res = solved[name]
    assert res.status == 0
    assert opt.dark_hole_intensity().max() <= CONTRAST * (1 + 1e-6)
    truenp.testing.assert_allclose(
        opt.pupil.data.ravel()[opt.pupil._mask_idx], res.x, rtol=0, atol=0
    )
    assert opt.result is res and opt.x is res.x


@pytest.mark.parametrize("name", ["InteriorPoint", "Simplex"])
def test_solvers_agree_on_optimum(solved, name):
    ref = solved["HiGHS"][1]
    res = solved[name][1]
    assert abs(res.fun - ref.fun) <= 1e-8 * abs(ref.fun)


def test_simplex_returns_vertex(solved):
    # A vertex has at most (row count) fractional entries.
    opt, res = solved["Simplex"]
    frac = int(truenp.sum((res.x > 1e-9) & (res.x < 1 - 1e-9)))
    assert frac <= opt.A_ub.shape[0]


@pytest.mark.parametrize("name", ["Simplex", "HiGHS"])
def test_simplex_duals_satisfy_kkt(solved, name):
    opt, res = solved[name]
    assert res.dual_residual < 1e-8
    assert res.primal_residual < 1e-12
    # Row duals are nonnegative up to round-off relative to their scale.
    assert float(res.y.min()) >= -1e-12 * float(truenp.abs(res.y).max())


def test_set_contrast_reuses_jacobian_and_warm_start():
    opt = InteriorPoint(_coro(), _dark_hole(), CONTRAST, wvl=WVL)
    A = opt.A_ub
    r1 = opt.solve()
    opt.set_contrast(1e-8)
    assert opt.A_ub is A
    r2 = opt.solve(x0=r1.x)
    assert r2.status == 0
    assert opt.dark_hole_intensity().max() <= 1e-8 * (1 + 1e-6)
    assert r2.fun > r1.fun  # deeper contrast costs throughput


def test_quadrant_symmetry_matches_full_problem():
    dh = _dark_hole()
    sym = InteriorPoint(_coro("quadrant"), _quadrant(dh), CONTRAST, wvl=WVL)
    full = HiGHS(_coro(edge_zeroed=True), dh, CONTRAST, wvl=WVL)
    assert sym.symmetry_error < 1e-10
    assert sym.A_ub.shape[0] < full.A_ub.shape[0] / 3
    assert sym.solve().status == 0 and full.solve().status == 0
    assert abs(sym.throughput() - full.throughput()) < 1e-6

    # The unconstrained three quadrants hold the contrast too.
    sym.pupil.update(sym.x)
    I = truenp.abs(sym.coro.forward(WVL)) ** 2 / sym.normalization[0]
    assert I[dh].max() <= CONTRAST * (1 + 1e-6)


def test_symmetry_breaking_model_warns():
    # Even focal grid whose FPM transmits on the unpaired first row/column.
    nfoc = 48
    with pytest.warns(UserWarning, match="not preserved"):
        opt = InteriorPoint(_coro("quadrant", nfoc=nfoc), _quadrant(_dark_hole(nfoc)),
                            CONTRAST, wvl=WVL)
    assert opt.symmetry_error > 1e-3


def test_polychromatic():
    opt = InteriorPoint(_coro(poly=True), _dark_hole(), CONTRAST)
    assert opt.wvl == [0.95, 1.0, 1.05]
    assert opt.A_ub.shape[0] == 3 * 4 * int(_dark_hole().sum())
    assert opt.solve().status == 0
    I = opt.dark_hole_intensity()
    assert I.shape == (3, int(_dark_hole().sum()))
    assert I.max() <= CONTRAST * (1 + 1e-6)


@pytest.mark.parametrize("cls", [InteriorPoint, Simplex, HiGHS])
def test_infeasible_is_reported(cls):
    # The apodizer can barely transmit, so the frozen rim pixels' field
    # cannot be cancelled to the contrast floor.
    opt = cls(_coro(), _dark_hole(), 1e-12, wvl=WVL, upper_bounds=1e-3)
    assert opt.solve().status == 2


def test_input_validation():
    coro = _coro()
    dh = _dark_hole()
    with pytest.raises(ValueError, match="wvl is required"):
        InteriorPoint(coro, dh, CONTRAST)
    with pytest.raises(ValueError, match="contrasts for"):
        InteriorPoint(coro, dh, [1e-7, 1e-8], wvl=WVL)
    with pytest.raises(ValueError, match="at least one"):
        InteriorPoint(coro, truenp.zeros_like(dh), CONTRAST, wvl=WVL)
    with pytest.raises(ValueError, match="shape"):
        InteriorPoint(coro, dh[:-1, :-1], CONTRAST, wvl=WVL)
    coro_ph = _coro()
    coro_ph.pupil = VariablePupil(coro_ph.pupil.data, coro_ph.pupil.dx, mode="phase")
    with pytest.raises(ValueError, match="amplitude-mode"):
        InteriorPoint(coro_ph, dh, CONTRAST, wvl=WVL)
    coro_fixed = _coro()
    coro_fixed.pupil = Pupil.annular(D, NPUP, 0.1 * D / 2, D / 2)
    with pytest.raises(TypeError, match="VariablePupil"):
        InteriorPoint(coro_fixed, dh, CONTRAST, wvl=WVL)
    opt = InteriorPoint(coro, dh, CONTRAST, wvl=WVL)
    with pytest.raises(ValueError, match="no solution"):
        opt.throughput()


def test_linprog_highs_matches_scipy():
    rng = truenp.random.default_rng(3)
    m, n = 20, 60
    A = rng.standard_normal((m, n))
    b = A @ rng.uniform(0.2, 0.8, n) + rng.uniform(0.1, 1.0, m)
    c = rng.standard_normal(n)
    ref = scipy.optimize.linprog(c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
    res = linprog_highs(c, A, b)
    assert res.status == 0
    assert abs(res.fun - ref.fun) <= 1e-9 * (1 + abs(ref.fun))
    assert res.dual_residual < 1e-9

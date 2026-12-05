"""Imaginary-time MPS (TEBD) and single-site reduced density matrices."""

import numpy as np
import pytest
from scipy.linalg import expm

from tn4qa.mps import MatrixProductState
from tn4qa.tebd import imaginary_time_mps

_P = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]),
}


def _dense(terms):
    """Site 0 = first kron factor (the order of MatrixProductState.to_dense_array)."""
    n = len(next(iter(terms)))
    h = np.zeros((2**n, 2**n), dtype=complex)
    for label, c in terms.items():
        m = np.array([[1.0 + 0j]])
        for ch in label:
            m = np.kron(m, _P[ch])
        h += c * m
    return h


def _mis_like(n, h, seed=0):
    rng = np.random.default_rng(seed)
    ham = {}
    for v in range(n):
        ham["I" * v + "Z" + "I" * (n - v - 1)] = float(rng.uniform(-1, 1))
        if h:
            ham["I" * v + "X" + "I" * (n - v - 1)] = -h
    for _ in range(int(1.5 * n)):
        u, v = sorted(rng.choice(n, 2, replace=False))
        lab = ["I"] * n
        lab[u] = lab[v] = "Z"
        ham["".join(lab)] = ham.get("".join(lab), 0) + 0.5
    return ham


def _fidelity(mps, psi):
    phi = mps.to_dense_array().reshape(-1)
    return abs(np.vdot(phi, psi)) ** 2 / (
        np.vdot(phi, phi).real * np.vdot(psi, psi).real
    )


def _exact(ham, tau):
    n = len(next(iter(ham)))
    plus = np.ones(2**n) / np.sqrt(2**n)
    psi = expm(-tau * _dense(ham)) @ plus
    return psi / np.linalg.norm(psi)


def test_imaginary_time_without_field_is_exact():
    # Diagonal H: every Trotter factor commutes, amplitudes are exp(-tau E(x)) / Z^(1/2).
    ham = _mis_like(8, 0.0)
    mps = imaginary_time_mps(ham, 0.7, max_mps_bond=16, dt=0.7)
    assert _fidelity(mps, _exact(ham, 0.7)) == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize("tau", [0.5, 1.5])
def test_imaginary_time_with_field_matches_exact(tau):
    ham = _mis_like(10, 0.4)
    mps = imaginary_time_mps(ham, tau, max_mps_bond=16, dt=0.02)
    assert _fidelity(mps, _exact(ham, tau)) > 0.999
    norm = mps.compute_inner_product(mps).real
    assert norm == pytest.approx(1, abs=1e-10)


def test_imaginary_time_approaches_the_ground_state():
    ham = _mis_like(8, 0.4)
    w, v = np.linalg.eigh(_dense(ham))
    mps = imaginary_time_mps(ham, 8.0, max_mps_bond=16, dt=0.1)
    assert _fidelity(mps, v[:, 0]) > 0.99


@pytest.mark.parametrize("complex_", [False, True])
def test_single_site_rdms_match_the_statevector(complex_):
    rng = np.random.default_rng(1)
    n, chi = 9, 3
    arrays = []
    for v in range(n):
        shape = (1 if v == 0 else chi, 1 if v == n - 1 else chi, 2)
        a = rng.normal(size=shape)
        arrays.append(a + 1j * rng.normal(size=shape) if complex_ else a + 0j)
    mps = MatrixProductState.from_lrp_arrays(arrays)
    psi = mps.to_dense_array().reshape(-1)
    psi = psi / np.linalg.norm(psi)
    rdms = mps.single_site_rdms()
    assert rdms.shape == (n, 2, 2)
    for v in range(n):
        m = psi.reshape(2**v, 2, 2 ** (n - v - 1))
        exact = np.einsum("asb,atb->st", m, m.conj())
        assert np.allclose(rdms[v], exact, atol=1e-12)


def test_compress_keeps_the_largest_schmidt_values():
    # Exact rank 4, stored with bonds of 8 in a scrambled gauge: compressing to 4 must return the
    # same state. (The old compress truncated raw, non-canonical tensors and lost weight here.)
    rng = np.random.default_rng(2)
    n, chi = 8, 4
    arrays = []
    for v in range(n):
        shape = (1 if v == 0 else chi, 1 if v == n - 1 else chi, 2)
        arrays.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    for k in range(n - 1):
        g = rng.normal(size=(chi, 2 * chi)) + 1j * rng.normal(size=(chi, 2 * chi))
        arrays[k] = np.einsum("lrd,rs->lsd", arrays[k], g)
        arrays[k + 1] = np.einsum("sr,rbd->sbd", np.linalg.pinv(g), arrays[k + 1])
    mps = MatrixProductState.from_lrp_arrays(arrays)
    psi = mps.to_dense_array().reshape(-1)
    assert max(mps.bond_dims) == 2 * chi
    mps.compress(chi)
    assert max(mps.bond_dims) <= chi
    phi = mps.to_dense_array().reshape(-1)
    assert abs(np.vdot(psi, phi)) ** 2 / (
        np.vdot(psi, psi).real * np.vdot(phi, phi).real
    ) == pytest.approx(1, abs=1e-10)
    assert np.vdot(phi, phi).real == pytest.approx(np.vdot(psi, psi).real, rel=1e-10)


def test_compress_ranks_schmidt_values_not_raw_tensor_entries():
    # Sites 0 and 1 carry Schmidt values (1, 0.01), stored in a gauge where the small component
    # has the larger tensor entries. Truncating to one state must keep the large Schmidt value
    # (fidelity ~ 1 - 1e-4); ranking the raw tensor's singular values keeps the wrong one.
    rng = np.random.default_rng(3)
    sigma, gauge = np.array([1.0, 0.01]), np.array([1e-3, 1.0])
    l = np.linalg.qr(rng.normal(size=(2, 2)))[0]  # columns: left Schmidt vectors
    r = np.linalg.qr(rng.normal(size=(2, 2)))[0]  # columns: right Schmidt vectors
    a0 = (l * gauge).reshape(1, 2, 2).transpose(0, 2, 1)  # [left=1, right=b, phys]
    a1 = np.zeros((2, 1, 2))
    for b in range(2):
        a1[b, 0] = sigma[b] / gauge[b] * r[:, b]
    rest = [np.array([[[0.6, 0.8]]]), np.array([[[1.0, 0.0]]])]
    mps = MatrixProductState.from_lrp_arrays(
        [a0 + 0j, a1 + 0j] + [x + 0j for x in rest]
    )
    psi = mps.to_dense_array().reshape(-1)
    mps.compress(1)
    phi = mps.to_dense_array().reshape(-1)
    fid = abs(np.vdot(psi, phi)) ** 2 / (
        np.vdot(psi, psi).real * np.vdot(phi, phi).real
    )
    assert fid == pytest.approx(1 / (1 + 1e-4), abs=1e-10)

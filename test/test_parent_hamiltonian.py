"""ParentHamiltonian: projectors, block size, Pauli expansion, diagnostics and Trotter circuits."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from tn4qa.mpo import MatrixProductOperator
from tn4qa.mps import MatrixProductState
from tn4qa.tn_methods.parent_hamiltonian import ParentHamiltonian, pauli_expansion

_P = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]),
}


def _random_lrp(n, chi, seed, complex_=True, first=None):
    rng = np.random.default_rng(seed)
    out = []
    for v in range(n):
        lb = 1 if v == 0 else (first if (v == 1 and first) else chi)
        rb = 1 if v == n - 1 else (first if (v == 0 and first) else chi)
        a = rng.normal(size=(lb, rb, 2))
        out.append(a + 1j * rng.normal(size=a.shape) if complex_ else a + 0j)
    return out


def _mps(arrays):
    mps = MatrixProductState.from_lrp_arrays(arrays)
    mps.normalise()
    return mps


def _pauli_matrix(terms, n):
    h = np.zeros((2**n, 2**n), dtype=complex)
    for label, c in terms.items():
        m = np.array([[1.0 + 0j]])
        for ch in label:
            m = np.kron(m, _P[ch])
        h += c * m
    return h


def _little_endian(psi_big):
    """Site 0 most significant -> qubit 0 least significant (Qiskit)."""
    n = int(np.log2(len(psi_big)))
    return psi_big.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


@pytest.mark.parametrize("complex_", [False, True])
def test_parent_hamiltonian_annihilates_its_mps(complex_):
    # <psi|H|psi> = sum_s ||Pi_s psi||^2 >= 0, and it is 0 only if every projector annihilates psi.
    # With the Gram matrix conjugated (tn4qa <= 0.0.25) the complex case gives an O(1) value.
    mps = _mps(_random_lrp(6, 2, seed=4, complex_=complex_))
    ph = ParentHamiltonian(mps)
    h = MatrixProductOperator.from_hamiltonian(ph.hamiltonian)
    assert abs(mps.compute_expectation_value(h)) < 1e-10
    assert abs(ph.residual(mps)) < 1e-12


@pytest.mark.parametrize("chi,complex_", [(2, False), (2, True), (3, True)])
def test_projectors_are_a_frustration_free_parent_hamiltonian(chi, complex_):
    n = 8
    mps = _mps(_random_lrp(n, chi, seed=3, complex_=complex_))
    psi = mps.to_dense_array().reshape(-1)
    ph = ParentHamiltonian(mps)
    assert 2**ph.block_size > chi * chi
    L = ph.block_size
    for s, p in ph.projectors:
        assert np.allclose(p @ p, p) and np.allclose(p, p.conj().T)
        v = psi.reshape(2**s, 2**L, -1)
        assert (
            np.linalg.norm(np.einsum("ij,ajb->aib", p, v)) < 1e-10
        )  # each window annihilates psi
    # the Pauli expansion reproduces the sum of projectors (T9)
    assert np.allclose(_pauli_matrix(ph.hamiltonian, n), ph.matrix(), atol=1e-12)
    w = ph.lowest_eigenvalues(3)
    assert abs(w[0]) < 1e-10 and w[1] > 1e-6  # unique, gapped ground state (T10)


def test_pauli_expansion_of_a_random_matrix():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    c = pauli_expansion(m)
    rebuilt = sum(
        c[a, b, d] * np.kron(np.kron(_P["IXYZ"[a]], _P["IXYZ"[b]]), _P["IXYZ"[d]])
        for a in range(4)
        for b in range(4)
        for d in range(4)
    )
    assert np.allclose(rebuilt, m, atol=1e-12)


def test_block_size_uses_every_window_not_the_first_bond():
    # First bond is at most 2; interior bonds 4. The old rule looked only at the first bond
    # (block 3), skipped windows and left a degenerate ground state.
    mps = _mps(_random_lrp(10, 4, seed=4, complex_=False))
    ph = ParentHamiltonian(mps)
    assert ph.block_size == 5 and len(ph.projectors) == 6
    w = ph.lowest_eigenvalues(2)
    assert abs(w[0]) < 1e-10 and w[1] > 1e-6
    with pytest.raises(ValueError, match="empty null space"):
        ParentHamiltonian(mps, block_size=3)


def test_block_size_when_the_first_bond_is_one():
    # Site 0 unentangled, interior bonds 2: the old rule chose block size 1.
    arrays = _random_lrp(8, 2, seed=5, first=1)
    ph = ParentHamiltonian(_mps(arrays))
    assert ph.schmidt_ranks[0] == 1 and ph.block_size == 3
    w = ph.lowest_eigenvalues(2)
    assert abs(w[0]) < 1e-10 and w[1] > 1e-6


def test_schmidt_truncation_reports_infidelity_and_opens_a_gap():
    # A product state plus a small entangling perturbation: exactly, the parent Hamiltonian has
    # near-zero modes; truncating the negligible Schmidt values gives the product state's parent
    # Hamiltonian (block size 1, unique ground state, gap 1) at a small, reported infidelity.
    n = 8
    rng = np.random.default_rng(6)
    arrays = []
    for v in range(n):
        lb, rb = (1 if v == 0 else 2), (1 if v == n - 1 else 2)
        t = 1e-2 * rng.normal(size=(lb, rb, 2)) + 0j
        t[0, 0] = [np.cos(0.3 * v), np.sin(0.3 * v)]
        arrays.append(t)
    mps = _mps(arrays)
    exact = ParentHamiltonian(mps)
    trunc = ParentHamiltonian(mps, schmidt_tol=1e-2)
    assert exact.truncation_infidelity < 1e-12 and exact.block_size == 3
    assert 1e-10 < trunc.truncation_infidelity < 1e-4
    assert trunc.block_size == 1 and trunc.schmidt_ranks == [1] * (n - 1)
    w = trunc.lowest_eigenvalues(2)
    assert abs(w[0]) < 1e-12 and w[1] == pytest.approx(1)
    # psi is no longer annihilated exactly: <psi|H|psi> sums the leakage over the windows
    assert abs(exact.residual(mps)) < 1e-12 and 1e-10 < trunc.residual(mps) < 1e-3


def test_degenerate_ground_space_with_too_short_windows():
    # Parent Hamiltonian of a GHZ-like state with block size 2: (|x> + |not x>) shares every
    # 2-site window support with the other branch combination, so the kernel is 2-dimensional.
    n, x = 6, [0, 1, 1, 0, 1, 0]
    arrays = []
    for v in range(n):
        t = np.zeros((1 if v == 0 else 2, 1 if v == n - 1 else 2, 2), complex)
        for b in range(2):
            t[0 if v == 0 else b, 0 if v == n - 1 else b, x[v] ^ b] = 1
        arrays.append(t)
    ph = ParentHamiltonian(_mps(arrays), block_size=2)
    w = ph.lowest_eigenvalues(3)
    assert int((w < 1e-10).sum()) == 2


@pytest.mark.parametrize("order", [1, 2])
def test_trotter_circuit_leaves_the_warm_start_invariant_and_converges(order):
    n = 8
    mps = _mps(_random_lrp(n, 2, seed=7))
    ph = ParentHamiltonian(mps)
    build = ph.trotter_circuit if order == 1 else ph.trotter_circuit_order2
    psi = _little_endian(mps.to_dense_array().reshape(-1))
    for t in (0.3, 1.5, 3.0):
        out = Statevector(psi).evolve(build(t, 1)).data
        assert abs(np.vdot(psi, out)) ** 2 == pytest.approx(1, abs=1e-12)
    # on a generic state the error against exact exp(-iHt) falls with the number of steps
    rng = np.random.default_rng(8)
    phi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    phi /= np.linalg.norm(phi)
    h = ph.matrix()
    exact_minus = _little_endian(expm(-0.8j * h) @ _big(phi))
    exact_plus = _little_endian(expm(+0.8j * h) @ _big(phi))
    errs = []
    for steps in (1, 4, 16):
        out = Statevector(phi).evolve(build(0.8, steps)).data
        errs.append(1 - abs(np.vdot(exact_minus, out)) ** 2)
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-3
    # the default sign is e^{-iHt}, not e^{+iHt}
    out = Statevector(phi).evolve(build(0.8, 16)).data
    assert 1 - abs(np.vdot(exact_plus, out)) ** 2 > 10 * errs[2]
    out = Statevector(phi).evolve(build(0.8, 16, sign=+1)).data
    assert 1 - abs(np.vdot(exact_plus, out)) ** 2 < 1e-3


def _big(psi_little):
    return _little_endian(psi_little)  # the bit reversal is its own inverse


def test_transpiled_trotter_circuit_is_still_invariant():
    mps = _mps(_random_lrp(6, 2, seed=9, complex_=False))
    ph = ParentHamiltonian(mps)
    qc = ph.trotter_circuit(1.1, 2, basis_gates=["cx", "u"])
    assert set(qc.count_ops()) <= {"cx", "u"}
    psi = _little_endian(mps.to_dense_array().reshape(-1))
    assert abs(np.vdot(psi, Statevector(psi).evolve(qc).data)) ** 2 == pytest.approx(
        1, abs=1e-10
    )


def test_block_unitary_is_exact():
    mps = _mps(_random_lrp(6, 2, seed=10))
    ph = ParentHamiltonian(mps)
    s, p = ph.projectors[2]
    assert np.allclose(ph.block_unitary(s, 0.7), expm(-0.7j * p))
    assert np.allclose(ph.block_unitary(s, 0.7, sign=+1), expm(0.7j * p))

import numpy as np
from qiskit.quantum_info import Statevector

from tn4qa.mps import MatrixProductState
from tn4qa.tn_methods.mps_to_circuit import MPSAnalyticDecomposition


def reverse_qubits(s):
    n = len(s.data)
    num_qubits = int(np.log2(n))
    new_s = np.zeros((n,), dtype=complex)
    for i in range(n):
        bin_i = bin(i)[2:].zfill(num_qubits)
        reversed_bin_i = bin_i[::-1]
        reversed_i = int(reversed_bin_i, 2)
        s_val = s[reversed_i]
        new_s[i] = s_val
    return new_s


def get_statevec(qcirc):
    s = Statevector.from_instruction(qcirc)
    new_s = reverse_qubits(s)
    return new_s


def test_mps_to_circuit_staircase():
    ## Should check even and odd num_qubits
    num_qubits = 7
    mps = MatrixProductState.random_quantum_state_mps(num_qubits, 2, 2)
    state_exact = mps.to_dense_array()
    mapper = MPSAnalyticDecomposition(mps, max_layers=10, target_fidelity=1 - 1e-2)
    # Convert MPS to Quantum Circuit
    qc_exact = mapper.bond_dim_2_to_qc_exact(mps)
    # Verify that the circuits produce the same state as the MPS
    state_stair = get_statevec(qc_exact)
    assert np.allclose(state_stair.data, state_exact)

    num_qubits = 8
    mps = MatrixProductState.random_quantum_state_mps(num_qubits, 2, 2)
    state_exact = mps.to_dense_array()
    mapper = MPSAnalyticDecomposition(mps, max_layers=10, target_fidelity=1 - 1e-2)
    # Convert MPS to Quantum Circuit
    qc_staircase = mapper.bond_dim_2_to_qc_exact(mps)
    # Verify that the circuits produce the same state as the MPS
    state_stair = get_statevec(qc_staircase)
    assert np.allclose(state_stair.data, state_exact)


def test_mps_to_circuit_middle_out():
    num_qubits = 7
    mps = MatrixProductState.random_quantum_state_mps(num_qubits, 2, 2)
    state_exact = mps.to_dense_array()
    mapper = MPSAnalyticDecomposition(mps, max_layers=10, target_fidelity=1 - 1e-2)
    # Convert MPS to Quantum Circuit
    qc_middle_out = mapper.bond_dim_2_to_qc_middle_out(mps)
    # Verify that the circuits produce the same state as the MPS
    state_middle_out = get_statevec(qc_middle_out)

    assert np.allclose(state_middle_out.data, state_exact)


def _fidelity(mps, qc):
    psi = mps.to_dense_array()
    phi = get_statevec(qc)
    return abs(np.vdot(psi, phi)) ** 2 / (
        np.vdot(psi, psi).real * np.vdot(phi, phi).real
    )


def _random_lrp(n, chi, rng, left=1, right=1):
    out = []
    for v in range(n):
        lb = left if v == 0 else chi
        rb = right if v == n - 1 else chi
        out.append(rng.normal(size=(lb, rb, 2)) + 1j * rng.normal(size=(lb, rb, 2)))
    return out


import pytest  # noqa: E402

from tn4qa.tn_methods.mps_to_circuit import UnitaryExtensionError  # noqa: E402, F401


@pytest.mark.parametrize("n", [10, 11, 13, 16])
@pytest.mark.parametrize(
    "routine", ["bond_dim_2_to_qc_exact", "bond_dim_2_to_qc_middle_out"]
)
def test_fidelity_with_the_mps(n, routine):
    rng = np.random.default_rng(n)
    mps = MatrixProductState.from_lrp_arrays(_random_lrp(n, 2, rng))
    mps.normalise()
    qc = getattr(MPSAnalyticDecomposition(mps, 1, 1.0, seed=0), routine)(mps)
    assert _fidelity(mps, qc) == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize(
    "routine", ["bond_dim_2_to_qc_exact", "bond_dim_2_to_qc_middle_out"]
)
def test_state_that_factorises_into_pieces(routine):
    # Two entangled blocks of 6 sites joined by a bond of size 1: the middle-out routine
    # decomposes each piece about its own middle.
    rng = np.random.default_rng(1)
    mps = MatrixProductState.from_lrp_arrays(
        _random_lrp(6, 2, rng) + _random_lrp(6, 2, rng)
    )
    mps.normalise()
    qc = getattr(MPSAnalyticDecomposition(mps, 1, 1.0, seed=0), routine)(mps)
    assert _fidelity(mps, qc) == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize(
    "routine", ["bond_dim_2_to_qc_exact", "bond_dim_2_to_qc_middle_out"]
)
def test_padded_product_state(routine):
    rng = np.random.default_rng(2)
    n, bits = 7, [0, 1, 1, 0, 1, 0, 1]
    arrays = []
    for v, b in enumerate(bits):  # stored bond 2, second channel unreachable
        t = np.zeros((1 if v == 0 else 2, 1 if v == n - 1 else 2, 2), complex)
        t[0, 0, b] = 1
        if 0 < v < n - 1:
            t[1, 1] = rng.normal(size=2)
        if v == n - 1:
            t[1, 0] = rng.normal(size=2)
        arrays.append(t)
    mps = MatrixProductState.from_lrp_arrays(arrays)
    qc = getattr(MPSAnalyticDecomposition(mps, 1, 1.0, seed=0), routine)(mps)
    assert _fidelity(mps, qc) == pytest.approx(1, abs=1e-10)


def test_rank_above_two_is_refused_and_input_is_not_modified():
    rng = np.random.default_rng(3)
    mps3 = MatrixProductState.from_lrp_arrays(_random_lrp(6, 3, rng))
    with pytest.raises(ValueError, match="Schmidt rank"):
        MPSAnalyticDecomposition(mps3, 1, 1.0).bond_dim_2_to_qc_exact(mps3)
    mps = MatrixProductState.from_lrp_arrays(_random_lrp(8, 2, rng))
    before = [t.copy() for t in mps.to_lrp_arrays()]
    MPSAnalyticDecomposition(mps, 1, 1.0).bond_dim_2_to_qc_middle_out(mps)
    assert all(np.array_equal(a, b) for a, b in zip(before, mps.to_lrp_arrays()))


def test_seed_fixes_the_gate_angles():
    # Two-site pieces use a random completion of the unitary; the seed makes it reproducible.
    rng = np.random.default_rng(4)
    mps = MatrixProductState.from_lrp_arrays(
        _random_lrp(2, 2, rng) + _random_lrp(2, 2, rng) + _random_lrp(2, 2, rng)
    )
    mps.normalise()

    def angles(seed):
        from qiskit import transpile

        qc = MPSAnalyticDecomposition(mps, 1, 1.0, seed=seed).bond_dim_2_to_qc_exact(
            mps
        )
        qc = transpile(qc, basis_gates=["rx", "ry", "rz", "cx"], optimization_level=0)
        return [float(p) for inst in qc.data for p in inst.operation.params]

    assert angles(7) == angles(7)

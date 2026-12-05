"""DMRG: orientation of the returned MPS, seeding and scratch directory.

The orientation tests would have caught tn4qa 0.0.11-0.0.21 returning the MPS site-reversed and
bit-flipped relative to the Pauli strings it was given (the energy was right, the state was not).
"""

import gc
import os

import numpy as np
import pytest

from tn4qa.dmrg import DMRG
from tn4qa.mpo import MatrixProductOperator
from tn4qa.mps import MatrixProductState

_P = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]),
}


def _dense(terms: dict[str, float]) -> np.ndarray:
    """Dense matrix with character i of a Pauli string acting on qubit i (qubit 0 = first kron factor)."""
    n = len(next(iter(terms)))
    h = np.zeros((2**n, 2**n), dtype=complex)
    for label, c in terms.items():
        m = np.array([[1.0 + 0j]])
        for ch in label:
            m = np.kron(m, _P[ch])
        h += c * m
    return h


def _single(n: int, v: int, ch: str) -> str:
    return "I" * v + ch + "I" * (n - v - 1)


def test_classical_ground_state_is_returned_in_site_order():
    # Unique ground state 0111 (x_v = 1 where the field is positive). Its reversal (1110), flip (1000)
    # and reversed flip (0001) are all different, so any of those transformations fails the test.
    fields = [-1.0, 0.7, 0.4, 1.3]
    ham = {_single(4, v, "Z"): f for v, f in enumerate(fields)}
    ham["ZZII"] = 0.1
    _, mps = DMRG(ham, 2, seed=1).run(6)
    counts = mps.sample_bitstrings(50, seed=0)
    assert set(counts) == {"0111"}


def test_entangled_ground_state_matches_exact_diagonalisation():
    # MIS-like Hamiltonian (odd-Z terms, so a bit flip changes the energy) with a transverse field.
    rng = np.random.default_rng(3)
    n = 8
    ham = {_single(n, v, "Z"): float(rng.uniform(-1, 1)) for v in range(n)}
    for u in range(n - 1):
        ham["I" * u + "ZZ" + "I" * (n - u - 2)] = float(rng.uniform(0.2, 1.0))
    ham["Z" + "I" * (n - 2) + "Z"] = 0.5
    for v in range(n):
        ham[_single(n, v, "X")] = 0.3
    w, vecs = np.linalg.eigh(_dense(ham))
    gs = vecs[:, 0]

    energy, mps = DMRG(ham, 8, seed=2).run(16)
    assert energy == pytest.approx(w[0], abs=1e-6)
    for v in range(n):
        z = _single(n, v, "Z")
        exact = np.real(np.vdot(gs, _dense({z: 1.0}) @ gs))
        got = np.real(
            mps.compute_expectation_value(
                MatrixProductOperator.from_hamiltonian({z: 1.0})
            )
        )
        assert got == pytest.approx(exact, abs=1e-4), f"<Z_{v}>"


def _frustrated(n=10):
    rng = np.random.default_rng(11)
    ham = {}
    for u in range(n):
        for v in rng.choice([x for x in range(n) if x != u], 2, replace=False):
            lab = ["I"] * n
            lab[u] = lab[int(v)] = "Z"
            ham["".join(lab)] = 0.5
    return ham


def test_same_seed_gives_the_same_run():
    ham = _frustrated()
    runs = []
    for _ in range(2):
        energy, mps = DMRG(ham, 2, seed=5).run(8)
        runs.append(
            (
                energy,
                max(mps.sample_bitstrings(20, seed=0).items(), key=lambda kv: kv[1])[0],
            )
        )
    assert runs[0][0] == pytest.approx(runs[1][0], abs=1e-10)
    assert runs[0][1] == runs[1][1]


def test_seed_zero_is_reproducible_and_none_follows_numpy():
    ham = _frustrated()
    e0 = [DMRG(ham, 2, seed=0).run(8)[0] for _ in range(2)]
    assert e0[0] == pytest.approx(e0[1], abs=1e-10)
    seeds = []
    for _ in range(2):
        np.random.seed(123)
        seeds.append(DMRG(ham, 2).seed)
    assert seeds[0] == seeds[1]
    with pytest.raises(ValueError):
        DMRG(ham, 2, seed=-1)


def test_default_scratch_is_private_and_removed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dmrg = DMRG(_frustrated(), 2, seed=1)
    dmrg.run(4)
    scratch = dmrg.scratch
    assert os.path.isdir(scratch) and not os.path.exists(tmp_path / "nodex")
    del dmrg
    gc.collect()
    assert not os.path.exists(scratch)


def _tfield(n=10, h=0.3):
    ham = dict(_frustrated(n))
    for v in range(n):
        ham[_single(n, v, "X")] = h
    return ham


def test_energy_is_that_of_the_returned_mps():
    ham = _tfield()
    dmrg = DMRG(ham, 2, seed=3)
    energy, mps = dmrg.run(10)
    direct = np.real(
        mps.compute_expectation_value(MatrixProductOperator.from_hamiltonian(ham))
    )
    assert energy == pytest.approx(direct, abs=1e-10)
    assert dmrg.energy_reported == pytest.approx(energy, rel=1e-2)
    assert len(dmrg.sweep_energies) == len(dmrg.discarded_weights) > 0


def test_bond_dimensions_are_schmidt_ranks():
    n = 6
    fields = [-1.0, 0.7, 0.4, 1.3, -0.2, 0.9]
    _, product = DMRG(
        {_single(n, v, "Z"): f for v, f in enumerate(fields)}, 4, seed=1
    ).run(8)
    assert product.bond_dims == [1] * (n - 1)
    _, mps = DMRG(_tfield(), 4, seed=1).run(10)
    ranks = [len(s) for s in mps.schmidt_values()]
    assert mps.bond_dims == ranks and max(ranks) > 1


def test_canonicalised_keeps_the_state_and_drops_padding():
    rng = np.random.default_rng(5)
    n, bits = 6, [0, 1, 1, 0, 1, 0]
    arrays = []
    for v, b in enumerate(
        bits
    ):  # product state stored with bond 2; the second channel is unreachable
        t = np.zeros((1 if v == 0 else 2, 1 if v == n - 1 else 2, 2), complex)
        t[0, 0, b] = 1
        if 0 < v < n - 1:
            t[1, 1] = rng.normal(size=2)
        if v == n - 1:
            t[1, 0] = rng.normal(size=2)
        arrays.append(t)
    padded = MatrixProductState.from_lrp_arrays(arrays)
    canon = padded.canonicalised()
    assert padded.bond_dims == [2] * (n - 1) and canon.bond_dims == [1] * (n - 1)
    ov = canon.compute_inner_product(padded)
    norm = padded.compute_inner_product(padded)
    assert abs(ov) ** 2 / abs(norm) == pytest.approx(1)


def test_explicit_scratch_is_used(tmp_path):
    dmrg = DMRG(_frustrated(), 2, seed=1, scratch=str(tmp_path / "mine"))
    dmrg.run(4)
    assert os.listdir(tmp_path / "mine")


def _asymmetric_tfield(n, seed=0):
    """Frustrated ZZ couplings, a transverse field and random Z fields (no global-flip symmetry,
    so a single bit-flipped site changes the energy)."""
    rng = np.random.default_rng(seed)
    ham = dict(_frustrated(n))
    for v in range(n):
        ham[_single(n, v, "X")] = -0.2
        ham[_single(n, v, "Z")] = float(rng.uniform(-0.3, 0.3))
    return ham


@pytest.mark.parametrize("sweeps", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("chi", [2, 8])
def test_well_formed_after_any_number_of_sweeps(sweeps, chi):
    # After an odd number of sweeps block2 returns the last tensor as (left, phys, 1); flipping
    # its last axis left that site bit-flipped. The energy of the returned MPS exposes it.
    n = 16
    ham = _asymmetric_tfield(n)
    energy, mps = DMRG(ham, chi, seed=3).run(sweeps)
    norm = mps.compute_inner_product(mps).real
    direct = mps.compute_expectation_value(
        MatrixProductOperator.from_hamiltonian(ham)
    ).real
    assert norm == pytest.approx(1, abs=1e-10)
    assert direct / norm == pytest.approx(energy, abs=1e-10)
    assert len(mps.bond_dims) == n - 1 and max(mps.bond_dims) <= chi


def _run_in_subprocess(seed):
    energy, mps = DMRG(_frustrated(), 2, seed=seed).run(8)
    return energy, max(mps.sample_bitstrings(20, seed=0).items(), key=lambda kv: kv[1])[
        0
    ]


def test_parallel_runs_from_one_directory_do_not_interfere(tmp_path, monkeypatch):
    import concurrent.futures
    import multiprocessing

    monkeypatch.chdir(tmp_path)
    seeds = [1, 2, 3, 4]
    serial = [_run_in_subprocess(s) for s in seeds]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(4, mp_context=ctx) as pool:
        parallel = list(pool.map(_run_in_subprocess, seeds))
    for (e1, b1), (e2, b2) in zip(serial, parallel):
        assert e1 == pytest.approx(e2, abs=1e-10) and b1 == b2
    assert not os.path.exists(tmp_path / "nodex")

"""Parent Hamiltonian of a qubit MPS as a sum of local projectors.

For an MPS |psi> and a block length L, every window of L consecutive sites s .. s+L-1 has a support:
the span of the states (A_s ... A_{s+L-1})_{ab} over all boundary indices a, b. The window projector
Pi_s projects onto the orthogonal complement of that support, so Pi_s |psi> = 0 for every s and

    H = sum_s Pi_s  >= 0,   H |psi> = 0

(H is frustration free). Every factor exp(-i t Pi_s) = 1 + (e^{-it} - 1) Pi_s leaves |psi> unchanged,
which is what makes a block-by-block Trotter circuit of H leave |psi> exactly invariant.

Local index convention of every window matrix: site ``start`` is the most significant bit, i.e. the
order of ``np.kron`` over the sites ``start, start + 1, ...`` (the same order as ``matrix()`` and
``MatrixProductState.to_dense_array``). Pauli strings: character i acts on site i.
"""

from collections import defaultdict
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import DiagonalGate, UnitaryGate

from tn4qa.mpo import MatrixProductOperator
from tn4qa.mps import MatrixProductState, canonicalise_lrp

# ── Pauli matrices ─────────────────────────────────────────────────────────────

_PAULI_NAMES = ["I", "X", "Y", "Z"]
_PAULI_MATS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_SIGMA = np.array([_PAULI_MATS[p] for p in _PAULI_NAMES])


# ── numpy helpers on [left, right, phys] tensors ───────────────────────────────


def _grow(block: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(l, r, phys...) x (r, r', d) -> (l, r', phys..., d)."""
    out = np.tensordot(block, t, axes=([1], [0]))  # (l, phys..., r', d)
    k = block.ndim - 2
    return out.transpose([0, k + 1] + list(range(1, k + 1)) + [k + 2])


def _window_tensor(arrays: list, start: int, length: int) -> np.ndarray:
    """Contract sites start .. start+length-1 into (chi_left, chi_right, d, ..., d)."""
    b = arrays[start]
    for k in range(start + 1, start + length):
        b = _grow(b, arrays[k])
    return b


def _mps_overlap(a: list, b: list) -> complex:
    """<a|b> for two MPS given as [left, right, phys] arrays."""
    env = np.ones((1, 1), dtype=complex)
    for x, y in zip(a, b):
        env = np.einsum("ab,acs,bds->cd", env, x.conj(), y)
    return complex(env[0, 0])


def window_rdm(arrays: list, start: int, length: int) -> np.ndarray:
    """Reduced density matrix of sites start .. start+length-1 of a normalised or unnormalised MPS
    ([left, right, phys] arrays, any gauge), as a (2^L, 2^L) matrix with site ``start`` the most
    significant bit, normalised to unit trace."""
    left = np.ones((1, 1), dtype=complex)
    for x in arrays[:start]:
        left = np.einsum("ab,acs,bds->cd", left, x.conj(), x)
    right = np.ones((1, 1), dtype=complex)
    for x in reversed(arrays[start + length :]):
        right = np.einsum("cd,acs,bds->ab", right, x.conj(), x)
    w = _window_tensor(arrays, start, length)
    lb, rb = w.shape[:2]
    m = w.reshape(lb, rb, -1)
    # rho[s, s'] = sum m[a, b, s] m*[a', b', s'] left[a', a] right[b', b]  (left/right are bra-ket)
    rho = np.einsum("abs,ABt,Aa,Bb->st", m, m.conj(), left, right)
    return rho / np.trace(rho)


def pauli_expansion(matrix: np.ndarray) -> np.ndarray:
    """Coefficients c[a_0, ..., a_{L-1}] with matrix = sum c * sigma_{a_0} (x) ... (x) sigma_{a_{L-1}},
    for a (2^L, 2^L) matrix whose first kron factor is site 0 of the window. a = 0, 1, 2, 3 is I, X,
    Y, Z. Cost O(L 4^L 4), instead of 4^L dense traces."""
    L = int(round(np.log2(matrix.shape[0])))
    x = matrix.reshape([2] * (2 * L))  # (out_0 .. out_{L-1}, in_0 .. in_{L-1})
    x = x.transpose([a for j in range(L) for a in (j, L + j)]).reshape([4] * L)
    sig = _SIGMA.transpose(0, 2, 1).reshape(4, 4)  # sig[a, (o, i)] = sigma_a[i, o]
    for j in range(L):
        x = np.moveaxis(np.tensordot(sig, x, axes=([1], [j])), 0, j)
    return x / 2**L


def choose_block_size(ranks: list) -> int:
    """Smallest L with 2^L > chi_left * chi_right for every window of L sites, from the bond
    dimensions (Schmidt ranks) of an N-site MPS (len(ranks) = N - 1). This guarantees a non-empty
    null space in every window."""
    n = len(ranks) + 1
    bonds = [1] + list(ranks) + [1]
    L = 1
    while L < n and any(2**L <= bonds[s] * bonds[s + L] for s in range(n - L + 1)):
        L += 1
    return L


# ── ParentHamiltonian class ────────────────────────────────────────────────────


class ParentHamiltonian:
    """
    Parent Hamiltonian H = sum_s Pi_s of a qubit MPS (see the module docstring).

    Parameters
    ----------
    mps         : the MPS (qubits; any gauge, bonds may be padded).
    block_size  : sites per window. Default: the smallest L with 2^L > chi_left * chi_right on
                  every window, from the actual Schmidt ranks. A window whose null space is empty
                  raises ValueError (it would otherwise contribute nothing and leave |psi> a
                  degenerate ground state).
    null_tol    : singular values of a window's boundary map below null_tol times the largest are
                  treated as zero (relative tolerance, applied in canonical gauge).
    schmidt_tol : Schmidt values below schmidt_tol times the largest on each bond are dropped
                  before the construction. The default keeps the state exact; a larger value builds
                  the parent Hamiltonian of a truncated state (see ``truncation_infidelity``), which
                  can remove near-zero modes caused by negligible Schmidt values.
    pauli_tol   : Pauli coefficients below this are dropped from ``hamiltonian``.
    build_mpo   : also build an MPO of the Pauli sum.

    Attributes
    ----------
    hamiltonian           : {pauli_string: real coefficient}, including the identity string
    projectors            : [(start, Pi)] with Pi a (2^L, 2^L) Hermitian projector
    block_size, N, d, chi : window length, number of sites, 2, largest Schmidt rank used
    schmidt_values        : normalised Schmidt values kept on every bond
    truncation_infidelity : 1 - |<psi_truncated|psi>|^2 (0 up to rounding when schmidt_tol is tiny)
    state                 : the (truncated, canonical, normalised) MPS that H is the parent of
    mpo                   : MPO of the Pauli sum, or None
    """

    def __init__(
        self,
        mps: MatrixProductState,
        block_size: Optional[int] = None,
        null_tol: float = 1e-10,
        schmidt_tol: float = 1e-12,
        pauli_tol: float = 1e-12,
        build_mpo: bool = False,
    ):
        self.null_tol = null_tol
        self.schmidt_tol = schmidt_tol
        self.pauli_tol = pauli_tol
        original = mps.to_lrp_arrays()
        self.N = len(original)
        self.d = original[0].shape[-1]
        if self.d != 2:
            raise ValueError(
                "ParentHamiltonian supports qubit MPS (physical dimension 2) only"
            )

        self._arrays, self.schmidt_values = canonicalise_lrp(original, schmidt_tol)
        self.schmidt_ranks = [len(s) for s in self.schmidt_values]
        self.chi = max(self.schmidt_ranks, default=1)
        norm = abs(_mps_overlap(original, original))
        self.truncation_infidelity = float(
            max(0.0, 1 - abs(_mps_overlap(self._arrays, original)) ** 2 / norm)
        )
        self.state = MatrixProductState.from_lrp_arrays(self._arrays)

        self.block_size = (
            choose_block_size(self.schmidt_ranks)
            if block_size is None
            else int(block_size)
        )
        if not 1 <= self.block_size <= self.N:
            raise ValueError(f"block_size must be between 1 and {self.N}")
        self.projectors = [
            (s, self._window_projector(s)) for s in range(self.N - self.block_size + 1)
        ]
        self.hamiltonian = self._build_hamiltonian()
        self.mpo = self._build_mpo() if build_mpo else None

    # ── construction ───────────────────────────────────────────────────────────

    def _window_projector(self, start: int) -> np.ndarray:
        L = self.block_size
        w = _window_tensor(self._arrays, start, L)
        lb, rb = w.shape[:2]
        m = w.reshape(
            lb * rb, 2**L
        )  # rows: the block states |v_ab> (site start most significant)
        _, sv, vh = np.linalg.svd(m, full_matrices=True)
        rank = int((sv > self.null_tol * sv[0]).sum())
        if rank == 2**L:
            raise ValueError(
                f"window [{start}, {start + L - 1}] has an empty null space; increase block_size"
            )
        q = vh[:rank].T  # columns: orthonormal basis of the support (kets)
        return np.eye(2**L, dtype=complex) - q @ q.conj().T

    def _build_hamiltonian(self) -> dict:
        h = defaultdict(float)
        L = self.block_size
        for start, p in self.projectors:
            c = pauli_expansion(p)
            for idx in zip(*np.nonzero(np.abs(c) > self.pauli_tol)):
                local = "".join(_PAULI_NAMES[a] for a in idx)
                label = "I" * start + local + "I" * (self.N - start - L)
                h[label] += float(c[idx].real)
        return {k: v for k, v in h.items() if abs(v) > self.pauli_tol}

    # ── public helpers ─────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"ParentHamiltonian(N={self.N}, chi={self.chi}, block_size={self.block_size}, "
            f"windows={len(self.projectors)}, terms={len(self.hamiltonian)})"
        )

    def print_hamiltonian(
        self, max_terms: Optional[int] = None, sort_by: str = "weight"
    ) -> None:
        """Pretty-print the Pauli-string decomposition ('weight' or 'string' order)."""
        items = list(self.hamiltonian.items())
        if sort_by == "weight":
            items.sort(key=lambda x: -abs(x[1]))
        else:
            items.sort(key=lambda x: x[0])
        if max_terms is not None:
            items = items[:max_terms]
        width = self.N
        print(f"\n{'Pauli string':<{width + 2}}  Coefficient")
        print("─" * (width + 18))
        for pstr, w in items:
            print(f"  {pstr}  {w:+.8f}")
        print(f"\n  {len(self.hamiltonian)} terms total")

    def matrix(self) -> np.ndarray:
        """The full 2^N x 2^N matrix, site 0 the most significant bit (small N only: 12 sites is
        128 MB as a real matrix). Real if every projector is real."""
        dim = 2**self.N
        real = all(np.allclose(p.imag, 0) for _, p in self.projectors)
        h = np.zeros((dim, dim), dtype=float if real else complex)
        L = self.block_size
        for start, p in self.projectors:
            local = p.real if real else p
            h += np.kron(
                np.kron(np.eye(2**start), local), np.eye(2 ** (self.N - start - L))
            )
        return h

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """H |psi> for a statevector with site 0 the most significant bit."""
        out = np.zeros_like(psi, dtype=complex)
        L = self.block_size
        for start, p in self.projectors:
            v = psi.reshape(2**start, 2**L, 2 ** (self.N - start - L))
            out += np.einsum("ij,ajb->aib", p, v).reshape(-1)
        return out

    # ── diagnostics ────────────────────────────────────────────────────────────

    def residual(self, mps: Optional[MatrixProductState] = None) -> float:
        """<phi|H|phi> / <phi|phi> = sum_s Tr(Pi_s rho_s) for an MPS phi (default: ``self.state``,
        for which it is 0 up to rounding). Any N."""
        arrays = self._arrays if mps is None else mps.to_lrp_arrays()
        L = self.block_size
        return float(
            sum(
                np.real(np.trace(p @ window_rdm(arrays, s, L)))
                for s, p in self.projectors
            )
        )

    def lowest_eigenvalues(self, k: int = 6, max_sites: int = 12) -> np.ndarray:
        """The k lowest eigenvalues of H by dense diagonalisation (N <= max_sites; the 12-site
        default keeps the matrix at or below 128 MB real / 256 MB complex).

        Near-product states give clusters of near-zero eigenvalues, on which Lanczos converges
        very slowly and a "kernel within a tolerance" is ill-defined; for larger N use DMRG with
        excited-state projection on the parent MPO."""
        if self.N > max_sites:
            raise ValueError(f"dense diagonalisation limited to {max_sites} sites")
        return np.linalg.eigvalsh(self.matrix())[:k]

    # ── block-by-block Trotter circuits ────────────────────────────────────────

    def block_unitary(self, start: int, t: float, sign: int = -1) -> np.ndarray:
        """exp(sign * i * t * Pi_start) = 1 + (e^{sign i t} - 1) Pi_start, as a (2^L, 2^L) matrix
        (site ``start`` the most significant bit). Exact; leaves |psi> unchanged."""
        if sign not in (-1, 1):
            raise ValueError("sign must be -1 or +1")
        p = dict(self.projectors)[start]
        return np.eye(p.shape[0], dtype=complex) + (np.exp(sign * 1j * t) - 1) * p

    def _partition_layers(self) -> list:
        """Windows in brickwork order: layer l holds the windows starting at l, l + L, ...
        (disjoint, so they commute)."""
        L = self.block_size
        starts = [s for s, _ in self.projectors]
        return [[s for s in starts if s % L == layer] for layer in range(L)]

    def _block_gate(self, start: int, t: float, sign: int) -> QuantumCircuit:
        """exp(sign i t Pi_start) as W . diag(phases) . W^dagger on the window's qubits."""
        L = self.block_size
        p = dict(self.projectors)[start]
        evals, w = np.linalg.eigh(p)
        ones = evals > 0.5
        phases = np.where(ones, np.exp(sign * 1j * t), 1.0)
        qc = QuantumCircuit(L, name=f"exp_Pi_{start}")
        # Qiskit is little-endian: its first qubit is the least significant bit, and in our window
        # matrices site `start` is the most significant, so the window's qubits go in reverse.
        local = list(range(L))[::-1]
        qc.append(UnitaryGate(w.conj().T, label="W_dag"), local)
        qc.append(DiagonalGate(list(phases)), local)
        qc.append(UnitaryGate(w, label="W"), local)
        return qc

    def trotter_circuit(
        self,
        t: float,
        n_steps: int = 1,
        sign: int = -1,
        basis_gates: Optional[list] = None,
        optimization_level: int = 1,
        barrier: bool = False,
    ) -> QuantumCircuit:
        """First-order Trotter circuit for exp(sign * i * t * H) (default sign -1: e^{-iHt}).

        One step applies exp(sign i (t / n_steps) Pi_s) for every window, in brickwork order. Each
        factor is exact and leaves |psi> unchanged, so the circuit leaves |psi> exactly invariant
        for every t and n_steps; the Trotter error (between overlapping windows) only affects
        states orthogonal to |psi>. Qubit i of the circuit is site i.

        If ``basis_gates`` is given the circuit is transpiled to it; otherwise it contains one
        ``UnitaryGate`` W, one ``DiagonalGate`` and one W^dagger per window and step.
        """
        return self._trotter(
            t, n_steps, sign, basis_gates, optimization_level, barrier, order=1
        )

    def trotter_circuit_order2(
        self,
        t: float,
        n_steps: int = 1,
        sign: int = -1,
        basis_gates: Optional[list] = None,
        optimization_level: int = 1,
        barrier: bool = False,
    ) -> QuantumCircuit:
        """Second-order (symmetric) Trotter circuit for exp(sign i t H): each step applies all
        window factors for t/(2 n_steps) forwards, then again in reverse. Same invariance as
        ``trotter_circuit``."""
        return self._trotter(
            t, n_steps, sign, basis_gates, optimization_level, barrier, order=2
        )

    def _trotter(
        self, t, n_steps, sign, basis_gates, optimization_level, barrier, order
    ):
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        L = self.block_size
        order_starts = [s for layer in self._partition_layers() for s in layer]
        dt = t / n_steps / order
        gates = {s: self._block_gate(s, dt, sign) for s in order_starts}
        seq = order_starts if order == 1 else order_starts + order_starts[::-1]
        qc = QuantumCircuit(self.N)
        for step in range(n_steps):
            for s in seq:
                qc.compose(gates[s], qubits=list(range(s, s + L)), inplace=True)
            if barrier and step < n_steps - 1:
                qc.barrier()
        if basis_gates is not None:
            qc = transpile(
                qc, basis_gates=basis_gates, optimization_level=optimization_level
            )
        return qc

    # ── MPO ────────────────────────────────────────────────────────────────────

    def _build_mpo(self) -> MatrixProductOperator:
        """MPO of the Pauli sum, with one bond channel per Pauli string."""
        return MatrixProductOperator.from_hamiltonian(self.hamiltonian)

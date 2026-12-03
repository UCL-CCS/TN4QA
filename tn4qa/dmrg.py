from __future__ import annotations

import tempfile

import numpy as np
from pyblock2.algebra.io import MPSTools
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from .mps import MatrixProductState


def _block2_seed(seed: int) -> int:
    """Map any non-negative seed to a non-zero 32-bit block2 seed.

    block2's ``Random.rand_seed(0)`` seeds from the clock, so 0 cannot be passed through as is.
    """
    s = int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0])
    return s or 1


class DMRG:
    def __init__(
        self,
        hamiltonian: dict[str, complex],
        max_mps_bond: int = 16,
        initial_mps: MatrixProductState | None = None,
        seed: int | None = None,
        scratch: str | None = None,
        n_threads: int = 4,
    ) -> DMRG:
        """DMRG ground state of a Pauli Hamiltonian, run with block2.

        Args:
            hamiltonian: Pauli strings (character i acts on qubit i) and their coefficients.
            max_mps_bond: The largest bond dimension used in the sweeps.
            initial_mps: Optional initial state; a random bond-dimension-2 MPS otherwise.
            seed: Seed for block2's random number generator, which draws the random initial
                MPS. If None, one is drawn from numpy's global generator, so ``np.random.seed``
                makes runs reproducible. The seed used is stored as ``self.seed``.
            scratch: Directory for block2's files. If None, a fresh temporary directory is
                used and removed when this object is garbage collected (block2's own default,
                ``./nodex``, is shared by every run started from the same directory).
            n_threads: Number of threads block2 uses.
        """
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.seed = int(seed)
        if scratch is None:
            self._scratch_dir = tempfile.TemporaryDirectory(prefix="tn4qa_dmrg_")
            scratch = self._scratch_dir.name
        self.scratch = scratch
        self.n_threads = n_threads
        self.hamiltonian = hamiltonian
        pauli = {
            key: value for key, value in hamiltonian.items() if np.abs(value) > 1e-12
        }
        pauli = list(pauli.items())
        self.pauli_terms = pauli
        self.nqubits = len(self.pauli_terms[0][0])
        self.max_bond = max_mps_bond

        self.driver = self.set_driver()
        self.mpo = self.set_mpo()
        self.initial_state = initial_mps
        if initial_mps is not None:
            self.noise_type = "Perturbative"
        else:
            self.noise_type = None

        self.ket = self.set_initial_state(initial_mps)
        self.energy = None
        self.mps = None
        return

    def set_driver(self):
        driver_obj = DMRGDriver(
            scratch=self.scratch, symm_type=SymmetryTypes.SGB, n_threads=self.n_threads
        )
        driver_obj.initialize_system(
            n_sites=self.nqubits,
            pauli_mode=True,
        )
        return driver_obj

    def set_mpo(self):
        mpo = self.driver.get_mpo_any_pauli(self.pauli_terms)
        return mpo

    def set_initial_state(self, initial_mps: MatrixProductState | None):
        # Everything random in the run (the initial MPS, the noise) comes from block2's generator.
        self.driver.bw.b.Random.rand_seed(_block2_seed(self.seed))
        if not initial_mps:
            ket = self.driver.get_random_mps(tag="GS", bond_dim=2, nroots=1)
            ket = self.driver.get_random_mps(tag="GS", bond_dim=2, nroots=1)
        else:
            arrays = []
            for t in initial_mps.tensors:
                array = t.to_dense()
                array[...] = array[..., ::-1]
                arrays.append(array)
            initial_mps = MatrixProductState.from_arrays(arrays)

            for bidx in range(1, initial_mps.num_sites):
                if initial_mps.tensors[bidx].data.shape[0] == 1:
                    initial_mps = initial_mps.expand_bond_dimension(1, bidx)
            initial_mps.update_bond_information()
            self.initial_state = initial_mps
            initial_mps.reshape("pud")
            tensor_list = [
                initial_mps.tensors[i].to_dense() for i in range(initial_mps.num_sites)
            ]
            tensor_list[0] = np.expand_dims(tensor_list[0], axis=1)
            tensor_list[-1] = np.expand_dims(tensor_list[-1], axis=2)
            ket = get_mps_from_tensors(
                self.driver,
                tag="GS",
                tensors=tensor_list,
                bond_dim=initial_mps.bond_dimension,
            )
        return ket

    def run(
        self,
        nsweeps: int,
        bond_dims: list[int] | None = None,
        noises: list[int] | None = None,
        thrds: list[int] | None = None,
    ):
        if not bond_dims:
            start_bd = 2
            if self.initial_state is not None:
                start_bd = self.initial_state.bond_dimension
            bond_dims = [
                round(start_bd + i * (self.max_bond - start_bd) / max(1, (nsweeps - 1)))
                for i in range(nsweeps)
            ]
        if not noises:
            noises = (
                [1e-1] * max(1, nsweeps // 4)
                + [1e-2] * max(1, nsweeps // 4)
                + [1e-4] * max(1, nsweeps // 4)
                + [1e-6] * max(1, nsweeps - 3 * (nsweeps // 4) - 1)
                + [0]
            )
        if not thrds:
            thrds = [1e-12] * len(bond_dims)
        # block2 reports the energy of the last two-site optimisation, before that step's
        # truncation; keep it, but return the energy of the MPS that is actually returned.
        self.energy_reported = self.driver.dmrg(
            self.mpo,
            self.ket,
            n_sweeps=nsweeps,
            bond_dims=bond_dims,
            noises=noises,
            thrds=thrds,
            noise_type=self.noise_type,
            iprint=0,
        )
        sweep_bond_dims, discarded, sweep_energies = self.driver.get_dmrg_results()
        self.sweep_bond_dims = [int(b) for b in sweep_bond_dims]
        self.discarded_weights = [float(w) for w in discarded]
        self.sweep_energies = [float(np.real(np.ravel(e)[0])) for e in sweep_energies]
        ket = self.driver.adjust_mps(self.ket, dot=1)[0]
        norm = self.driver.expectation(ket, self.driver.get_identity_mpo(), ket)
        self.energy = float(np.real(self.driver.expectation(ket, self.mpo, ket) / norm))
        self.mps = self.ket_to_tn4qa_mps()
        return self.energy, self.mps

    def ket_to_tn4qa_mps(self):
        """The current block2 ket as a tn4qa MPS: normalised, right-canonical, with every bond
        cut to its Schmidt rank (block2 stores bonds larger than the rank)."""
        ket = self.driver.adjust_mps(self.ket, dot=1)[0]
        pyket = MPSTools.from_block2(ket)

        arrays = []
        for tensor in pyket.tensors:
            array = np.array(tensor.blocks[0].reduced)
            # print(array.shape)
            arrays.append(array)

        # block2's layout is (left, phys, right). Depending on where the last sweep ended, a
        # boundary tensor comes back either 2-D or 3-D with a bond of size 1 (after an odd
        # number of sweeps the last tensor is (left, phys, 1)). Drop that bond explicitly:
        # flipping the last axis of a 3-D boundary would flip the size-1 bond instead of the
        # physical index and silently return the boundary site bit-flipped.
        first, last = arrays[0], arrays[-1]
        if first.ndim == 3:
            if first.shape[0] != 1:
                raise ValueError(
                    f"unexpected first tensor shape {first.shape} from block2"
                )
            first = first[0]
        if last.ndim == 3:
            if last.shape[2] != 1:
                raise ValueError(
                    f"unexpected last tensor shape {last.shape} from block2"
                )
            last = last[:, :, 0]
        if first.ndim != 2 or last.ndim != 2:
            raise ValueError(
                f"unexpected boundary tensor shapes {first.shape}, {last.shape} from block2"
            )

        # block2's basis states are in the opposite order to tn4qa's: flip every physical index.
        arrays[0] = first[::-1, :].copy()  # (phys, right)
        arrays[-1] = last[:, ::-1].copy()  # (left, phys)
        for k in range(1, len(arrays) - 1):
            arrays[k] = arrays[k][:, ::-1, :].copy()  # (left, phys, right)

        mps = MatrixProductState.from_arrays(arrays, shape="upd")
        return mps.canonicalised()


def get_mps_from_tensors(self, tag, tensors, bond_dim=None, center=0, target=None):
    """
    Initialize an MPS from a list of explicit dense numpy tensors.

    Args:
        tensors : list[np.ndarray]
            List of n_sites tensors, each of shape (left_bond, phys_dim, right_bond).
            Boundary tensors should have a dummy size-1 index on the open boundary side,
            i.e. site 0 has shape (1, phys, right) and site n-1 has shape (left, phys, 1).
    """
    bw = self.bw

    if target is None:
        target = self.target

    max_bd = bond_dim or max(t.shape[2] for t in tensors[:-1])

    mps_info = bw.brs.MPSInfo(self.n_sites, self.vacuum, target, self.ghamil.basis)
    mps_info.tag = tag
    mps_info.set_bond_dimension_full_fci(self.left_vacuum, self.vacuum)
    mps_info.set_bond_dimension(max_bd)
    mps_info.bond_dim = max_bd

    mps = bw.bs.MPS(self.n_sites, center, 1)
    mps.initialize(mps_info)
    # No random_canonicalize here

    for i in range(self.n_sites):
        ts = mps.tensors[i]
        phys, left, right = tensors[i].shape
        data = tensors[i].transpose(1, 0, 2).reshape(phys, left * right).ravel()
        ts[0] = data

    mps.save_mutable()
    mps.save_data()
    mps_info.save_mutable()
    mps_info.save_data(self.scratch + "/%s-mps_info.bin" % tag)

    # No adjust_mps here — let the first DMRG sweep canonicalize it
    return mps

"""ParentHamiltonian: the result must annihilate the MPS it was built from, real or complex."""

import io
from contextlib import redirect_stdout

import numpy as np
import pytest

from tn4qa.mpo import MatrixProductOperator
from tn4qa.mps import MatrixProductState
from tn4qa.tn_methods.parent_hamiltonian import ParentHamiltonian


def _random_mps(n: int, chi: int, seed: int, complex_: bool) -> MatrixProductState:
    """Random MPS in tn4qa's default 'udp' layout: (down, phys), (up, down, phys)..., (up, phys)."""
    rng = np.random.default_rng(seed)

    def draw(*shape):
        a = rng.normal(size=shape)
        return a + 1j * rng.normal(size=shape) if complex_ else a + 0j

    arrays = [draw(chi, 2)] + [draw(chi, chi, 2) for _ in range(n - 2)] + [draw(chi, 2)]
    mps = MatrixProductState.from_arrays(arrays)
    mps.normalise()
    return mps


@pytest.mark.parametrize("complex_", [False, True])
def test_parent_hamiltonian_annihilates_its_mps(complex_):
    # <psi|H|psi> = sum_s ||Pi_s psi||^2 >= 0, and it is 0 only if every projector annihilates psi.
    # With the Gram matrix conjugated (tn4qa <= 0.0.25) the complex case gives an O(1) value.
    mps = _random_mps(6, 2, seed=4, complex_=complex_)
    with redirect_stdout(io.StringIO()):
        ph = ParentHamiltonian(mps)
    h = MatrixProductOperator.from_hamiltonian(ph.hamiltonian)
    assert abs(mps.compute_expectation_value(h)) < 1e-10

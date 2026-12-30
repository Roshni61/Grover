import math

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from grover import (
    classical_sudoku_solutions, create_diffuser, create_sudoku_oracle,
    create_target_oracle, exact_probabilities, optimal_iterations,
    run_grover, sudoku_prepare, theoretical_success,
)
from grover.core import total_probability
from grover.sudoku import N_VARS, N_TOTAL


def test_diffuser_is_inversion_about_mean():
    n = 3
    N = 2 ** n
    s = np.full(N, 1 / math.sqrt(N))
    expected = 2 * np.outer(s, s) - np.eye(N)
    got = Operator(create_diffuser(n)).data
    # equal up to a global phase of -1
    assert np.allclose(got, expected) or np.allclose(got, -expected)


@pytest.mark.parametrize("target", ["0", "101", "1011", "0000", "1111"])
def test_target_oracle_flips_only_target(target):
    n = len(target)
    U = Operator(create_target_oracle(target)).data
    diag = np.diag(U)
    assert np.allclose(U, np.diag(diag))
    idx = int(target, 2)  # Qiskit index == int of little-endian bitstring
    expected = np.ones(2 ** n)
    expected[idx] = -1
    assert np.allclose(diag, expected)


def test_optimal_iterations_match_handbook():
    assert optimal_iterations(4, 1) == 3
    assert optimal_iterations(4, 2) == 2
    assert optimal_iterations(2, 1) == 1


def test_theory_values():
    assert theoretical_success(4, 1, 3) == pytest.approx(0.9613, abs=1e-4)
    assert theoretical_success(4, 2, 1) == pytest.approx(0.78125, abs=1e-5)


@pytest.mark.parametrize("n", range(2, 9))
def test_exact_matches_theory(n):
    target = "1" * n
    k = optimal_iterations(n, 1)
    p = exact_probabilities(create_target_oracle(target), create_diffuser(n), k)[target]
    assert p == pytest.approx(theoretical_success(n, 1, k), abs=1e-9)


def test_overshoot_reduces_probability():
    o, d = create_target_oracle("1011"), create_diffuser(4)
    p = [exact_probabilities(o, d, k)["1011"] for k in range(0, 8)]
    assert p[3] == max(p)
    assert p[5] < p[3] and p[4] < p[3]


def test_sampler_finds_target():
    counts = run_grover(create_target_oracle("1011"), create_diffuser(4), 3, shots=1024)
    assert max(counts, key=counts.get) == "1011"
    assert counts["1011"] / 1024 > 0.9


def test_sudoku_classical_reference():
    assert classical_sudoku_solutions() == ["0110", "1001"]


def test_sudoku_oracle_is_clean_and_correct():
    """Ancillas return to |0>, and exactly the valid boards get phase -1."""
    oracle = create_sudoku_oracle()
    sols = set(classical_sudoku_solutions())
    for x in range(2 ** N_VARS):
        bits = format(x, "04b")
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(N_TOTAL)
        for i in range(N_VARS):
            if bits[N_VARS - 1 - i] == "1":
                qc.x(i)
        sudoku_prepare(qc)
        before = Statevector(qc)
        after = before.evolve(oracle)
        # state must be (+-1) * before  -> ancillas uncomputed, only phase changed
        ratio = np.vdot(before.data, after.data)
        assert abs(abs(ratio) - 1) < 1e-9
        assert (ratio.real < 0) == (bits in sols)


def test_sudoku_grover_two_iterations():
    n = 4
    probs = exact_probabilities(create_sudoku_oracle(), create_diffuser(n), 2, n, sudoku_prepare)
    assert total_probability(probs, ["0110", "1001"]) == pytest.approx(
        theoretical_success(4, 2, 2), abs=1e-9)


def test_broken_oracle_fails():
    from grover.sudoku import create_sudoku_oracle as mk
    probs = exact_probabilities(mk(uncompute=False), create_diffuser(4), 2, 4, sudoku_prepare)
    assert total_probability(probs, ["0110", "1001"]) < 0.5

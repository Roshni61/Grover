"""Universal Grover components: diffuser, target oracle, iterator, theory.

Bit-order convention
--------------------
Qiskit is little-endian: qubit 0 is the RIGHT-most character of a bitstring.
`create_target_oracle("1011")` therefore marks the state whose qubit 3 = 1,
qubit 2 = 0, qubit 1 = 1, qubit 0 = 1, and it is measured as the string "1011".
"""
from __future__ import annotations

import math
from typing import Callable, Iterable

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector


# --------------------------------------------------------------------------
# Theory helpers
# --------------------------------------------------------------------------
def _theta(n_qubits: int, n_solutions: int) -> float:
    """Half rotation angle: sin(theta) = sqrt(M/N)."""
    N = 2 ** n_qubits
    if not 1 <= n_solutions < N:
        raise ValueError("need 1 <= n_solutions < 2**n_qubits")
    return math.asin(math.sqrt(n_solutions / N))


def optimal_iterations(n_qubits: int, n_solutions: int = 1) -> int:
    """Iteration count that maximises success: round(pi/(4*theta) - 1/2)."""
    theta = _theta(n_qubits, n_solutions)
    return max(0, round(math.pi / (4 * theta) - 0.5))


def theoretical_success(n_qubits: int, n_solutions: int, k: int) -> float:
    """Ideal success probability after k iterations: sin^2((2k+1)*theta)."""
    return math.sin((2 * k + 1) * _theta(n_qubits, n_solutions)) ** 2


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _mcz(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Multi-controlled Z across `qubits` (phase -1 on |11...1>).

    Implemented as H - MCX - H on the last qubit. This is mathematically
    identical to qc.mcp(pi, controls, target) but transpiles to fewer CX
    gates (14 vs 20 for a 4-qubit MCZ), which matters on noisy hardware.
    """
    if len(qubits) == 1:
        qc.z(qubits[0])
    else:
        qc.h(qubits[-1])
        qc.mcx(qubits[:-1], qubits[-1])
        qc.h(qubits[-1])


def create_diffuser(n: int) -> QuantumCircuit:
    """Inversion about the mean on n qubits: H^n X^n MCZ X^n H^n."""
    if n < 1:
        raise ValueError("n must be >= 1")
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))
    _mcz(qc, list(range(n)))
    qc.x(range(n))
    qc.h(range(n))
    return qc


def create_target_oracle(target: str) -> QuantumCircuit:
    """Phase oracle flipping the sign of exactly one basis state `target`."""
    if not target or set(target) - {"0", "1"}:
        raise ValueError("target must be a non-empty string of 0s and 1s")
    n = len(target)
    qc = QuantumCircuit(n, name=f"Oracle({target})")
    zeros = [i for i in range(n) if target[n - 1 - i] == "0"]  # little-endian
    if zeros:
        qc.x(zeros)
    _mcz(qc, list(range(n)))
    if zeros:
        qc.x(zeros)
    return qc


def build_grover_circuit(
    oracle: QuantumCircuit,
    diffuser: QuantumCircuit,
    iterations: int,
    n_search: int | None = None,
    prepare: Callable[[QuantumCircuit], None] | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """H on search qubits -> (oracle, diffuser) x iterations -> measure.

    The first `n_search` qubits are the search register. Any extra qubits
    (ancillas / phase-kickback output) are managed by `oracle` and `prepare`.
    """
    n_total = oracle.num_qubits
    n_search = diffuser.num_qubits if n_search is None else n_search
    if iterations < 0:
        raise ValueError("iterations must be >= 0")

    qr = QuantumRegister(n_total, "q")
    qc = QuantumCircuit(qr)
    qc.h(range(n_search))
    if prepare is not None:
        prepare(qc)
    for _ in range(iterations):
        qc.compose(oracle, qubits=range(n_total), inplace=True)
        qc.compose(diffuser, qubits=range(n_search), inplace=True)
    if measure:
        cr = ClassicalRegister(n_search, "meas")
        qc.add_register(cr)
        qc.measure(range(n_search), cr)
    return qc


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def run_grover(
    oracle: QuantumCircuit,
    diffuser: QuantumCircuit,
    iterations: int,
    shots: int = 1024,
    n_search: int | None = None,
    prepare: Callable[[QuantumCircuit], None] | None = None,
    seed: int | None = 42,
) -> dict[str, int]:
    """Run Grover with StatevectorSampler and return measurement counts."""
    qc = build_grover_circuit(oracle, diffuser, iterations, n_search, prepare)
    sampler = StatevectorSampler(seed=seed)
    result = sampler.run([qc], shots=shots).result()[0]
    return dict(result.data["meas"].get_counts())


def exact_probabilities(
    oracle: QuantumCircuit,
    diffuser: QuantumCircuit,
    iterations: int,
    n_search: int | None = None,
    prepare: Callable[[QuantumCircuit], None] | None = None,
) -> dict[str, float]:
    """Noise-free, shot-noise-free probabilities over the search register."""
    n_search = diffuser.num_qubits if n_search is None else n_search
    qc = build_grover_circuit(oracle, diffuser, iterations, n_search, prepare, measure=False)
    sv = Statevector(qc)
    return sv.probabilities_dict(qargs=list(range(n_search)))


def total_probability(probs: dict[str, float], targets: Iterable[str]) -> float:
    """Sum probability mass on the winning bitstrings."""
    return float(sum(probs.get(t, 0.0) for t in targets))

"""Depolarising noise model + noisy execution on Aer."""
from __future__ import annotations

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

BASIS = ["u", "cx"]


def build_noise_model(p1: float = 0.001, p2: float = 0.02) -> NoiseModel:
    """Depolarising error: p1 on 1-qubit gates, p2 on CX gates."""
    nm = NoiseModel(basis_gates=BASIS)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["u"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return nm


def run_noisy(
    qc: QuantumCircuit,
    shots: int = 8192,
    p1: float = 0.001,
    p2: float = 0.02,
    seed: int = 7,
) -> tuple[dict[str, int], dict[str, int]]:
    """Transpile to {u, cx}, run with noise. Returns (counts, gate_counts)."""
    backend = AerSimulator(noise_model=build_noise_model(p1, p2), seed_simulator=seed)
    tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=seed)
    counts = backend.run(tqc, shots=shots).result().get_counts()
    return dict(counts), {k: int(v) for k, v in tqc.count_ops().items()}

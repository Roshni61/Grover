"""Grover Search Engine & Quantum Mini-Sudoku Solver (Qiskit 2.x)."""
from .core import (
    create_diffuser,
    create_target_oracle,
    build_grover_circuit,
    run_grover,
    exact_probabilities,
    optimal_iterations,
    theoretical_success,
)
from .sudoku import (
    SUDOKU_EDGES,
    classical_sudoku_solutions,
    create_sudoku_oracle,
    sudoku_prepare,
)
from .noise import build_noise_model, run_noisy

__all__ = [
    "create_diffuser", "create_target_oracle", "build_grover_circuit",
    "run_grover", "exact_probabilities", "optimal_iterations",
    "theoretical_success", "SUDOKU_EDGES", "classical_sudoku_solutions",
    "create_sudoku_oracle", "sudoku_prepare", "build_noise_model", "run_noisy",
]

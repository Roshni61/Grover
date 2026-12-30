"""2x2 binary Sudoku as a Boolean-satisfiability phase oracle.

Grid            Qubits            Rules (adjacent cells must differ)
 v0 v1          q0 q1             v0 != v1,  v0 != v2
 v2 v3          q2 q3             v1 != v3,  v2 != v3

Register layout (9 qubits):
    q0-q3  variable (search) qubits     q4-q7  clause ancillas     q8  output
The output qubit is prepared in |-> so that the multi-controlled X onto it
becomes a phase flip (phase kickback).
"""
from __future__ import annotations

from itertools import product

from qiskit import QuantumCircuit

SUDOKU_EDGES: list[tuple[int, int]] = [(0, 1), (0, 2), (1, 3), (2, 3)]
N_VARS = 4
N_CLAUSES = len(SUDOKU_EDGES)
OUT_QUBIT = N_VARS + N_CLAUSES  # = 8
N_TOTAL = OUT_QUBIT + 1


def classical_sudoku_solutions() -> list[str]:
    """Brute-force reference answer, as Qiskit-style bitstrings (v3 v2 v1 v0)."""
    sols = []
    for bits in product([0, 1], repeat=N_VARS):  # bits[i] = v_i
        if all(bits[a] != bits[b] for a, b in SUDOKU_EDGES):
            sols.append("".join(str(bits[i]) for i in reversed(range(N_VARS))))
    return sorted(sols)


def create_sudoku_oracle(uncompute: bool = True) -> QuantumCircuit:
    """Phase oracle that flips the sign of every valid 2x2 board.

    uncompute=False builds a deliberately BROKEN oracle (clause qubits left
    entangled) to demonstrate why uncomputation matters.
    """
    qc = QuantumCircuit(N_TOTAL, name="SudokuOracle" if uncompute else "BrokenOracle")

    def compute_clauses() -> None:
        for c, (a, b) in enumerate(SUDOKU_EDGES):
            qc.cx(a, N_VARS + c)   # clause = a XOR b
            qc.cx(b, N_VARS + c)

    compute_clauses()
    qc.mcx(list(range(N_VARS, N_VARS + N_CLAUSES)), OUT_QUBIT)  # all clauses true
    if uncompute:
        # inverse of compute_clauses: CNOTs are self-inverse, apply in reverse
        for c, (a, b) in reversed(list(enumerate(SUDOKU_EDGES))):
            qc.cx(b, N_VARS + c)
            qc.cx(a, N_VARS + c)
    return qc


def sudoku_prepare(qc: QuantumCircuit) -> None:
    """Put the output qubit into |-> = (|0> - |1>)/sqrt(2)."""
    qc.x(OUT_QUBIT)
    qc.h(OUT_QUBIT)

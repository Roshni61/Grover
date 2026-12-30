# Grover Search Engine & Quantum Mini-Sudoku Solver

**Live Interactive Demo:** https://grover-wheat.vercel.app  
**GitHub Repository:** https://github.com/Roshni61/Grover

Internship project (Quantum Computing Internship Handbook, **Project 17**).
Built with Qiskit 2.x, qiskit-aer, NumPy and Matplotlib.

## What it does
* **Universal Grover engine** – diffuser (`create_diffuser`), single-target phase oracle
  (`create_target_oracle`), iterator (`build_grover_circuit` / `run_grover`) and
  closed-form theory (`optimal_iterations`, `theoretical_success`).
* **Mini-Sudoku SAT solver** – 2x2 binary Sudoku (adjacent cells must differ) encoded as a
  Boolean-constraint phase oracle using CNOT-XOR clause qubits, a multi-controlled X onto a
  |-> output qubit (phase kickback) and full ancilla uncomputation. Finds both valid boards
  `0110` and `1001` out of 16.
* **Experiments** – overshoot sweep, Sudoku sweep, uncompute pitfall, noise models,
  noise-sensitivity sweep, quadratic-scaling check.

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q          # 21 tests
python demo.py               # search for '1011' among 16 items
python demo.py --sudoku      # solve the Sudoku
python experiments.py        # regenerate every figure/table in results/ (~15 s)
```

## Layout
```
grover/core.py     diffuser, oracle, iterator, theory helpers
grover/sudoku.py   Sudoku constraint oracle
grover/noise.py    depolarising noise model (Aer)
experiments.py     all experiments -> results/*.png, results.json, results_summary.md
tests/             pytest suite
```

## Bit-order note
Qiskit is little-endian (qubit 0 = right-most character). Sudoku boards print as
`v3 v2 v1 v0`; both solutions (`0110`, `1001`) are palindromes so the reading is unambiguous.

## Headline results (1024 shots unless noted)
| Experiment | Ideal | Noisy (2% CX error, 8192 shots) |
|---|---|---|
| Search '1011', k=3 | 96.1% (theory 96.13%) | 26.3% |
| Search '1011', k=5 (overshoot) | 12.6% | 7.8% |
| Mini-Sudoku, k=2 | 94.5% (theory 94.53%) | 28.3% |
| Mini-Sudoku, k=1 | 78.1% | 38.6% |
See `results/results_summary.md` and the report for details and discrepancies with the handbook's
reference table.

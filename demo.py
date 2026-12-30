"""Quick demo:  python demo.py            (simple search)
              python demo.py --sudoku   (solve the 2x2 binary Sudoku)"""
import argparse

from grover import (classical_sudoku_solutions, create_diffuser, create_sudoku_oracle,
                    create_target_oracle, optimal_iterations, run_grover, sudoku_prepare)

ap = argparse.ArgumentParser()
ap.add_argument("--sudoku", action="store_true")
ap.add_argument("--target", default="1011", help="bitstring to search for")
ap.add_argument("--shots", type=int, default=1024)
a = ap.parse_args()

if a.sudoku:
    k = optimal_iterations(4, 2)
    counts = run_grover(create_sudoku_oracle(), create_diffuser(4), k, a.shots, 4, sudoku_prepare)
    print(f"Mini-Sudoku, k={k} iterations, {a.shots} shots")
    for s, c in sorted(counts.items(), key=lambda kv: -kv[1])[:4]:
        print(f"  {s}: {c}")
    print("classical brute-force solutions:", classical_sudoku_solutions())
else:
    n = len(a.target)
    k = optimal_iterations(n, 1)
    counts = run_grover(create_target_oracle(a.target), create_diffuser(n), k, a.shots)
    best = max(counts, key=counts.get)
    print(f"Searching N={2**n} items for '{a.target}' with k={k} Grover iterations")
    print(f"most frequent result: {best}  ({counts[best]}/{a.shots})")

"""Run every experiment of the project and write figures + results to ./results."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.quantum_info import Statevector

from grover import (
    build_grover_circuit, classical_sudoku_solutions, create_diffuser,
    create_sudoku_oracle, create_target_oracle, exact_probabilities,
    optimal_iterations, run_grover, run_noisy, sudoku_prepare,
    theoretical_success,
)
from grover.core import total_probability

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SHOTS = 1024
NOISY_SHOTS = 8192
TARGET = "1011"
SUDOKU_SOLS = classical_sudoku_solutions()
R: dict = {}  # everything that goes into results.json

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": .3})
BLUE, RED, GREEN, GREY = "#2b6cb0", "#c53030", "#2f855a", "#718096"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def draw(qc, name):
    try:
        fig = qc.draw("mpl", fold=-1)
        fig.savefig(OUT / name, bbox_inches="tight", dpi=130)
        plt.close(fig)
    except Exception as e:  # fall back to text diagram
        (OUT / name.replace(".png", ".txt")).write_text(str(qc.draw("text", fold=-1)))
        print("mpl drawer unavailable, wrote text diagram:", e)


# ---------------------------------------------------------------- 1. circuits
oracle4 = create_target_oracle(TARGET)
diff4 = create_diffuser(4)
sud_oracle = create_sudoku_oracle()
draw(oracle4.decompose(), "fig1a_target_oracle.png")
draw(diff4.decompose(), "fig1b_diffuser.png")
draw(sud_oracle, "fig1c_sudoku_oracle.png")
draw(build_grover_circuit(sud_oracle, diff4, 2, 4, sudoku_prepare), "fig1d_sudoku_full_circuit.png")

# ------------------------------------------- 2. inversion about the mean (n=3)
n3, tgt3 = 3, "101"
o3, d3 = create_target_oracle(tgt3), create_diffuser(n3)
from qiskit import QuantumCircuit
qc = QuantumCircuit(n3); qc.h(range(n3))
s0 = Statevector(qc)
s1 = s0.evolve(o3)
s2 = s1.evolve(d3)
# remove the global -1 the MCZ-based diffuser introduces, so amplitudes read naturally
labels = [format(i, "03b") for i in range(8)]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for a, sv, title in zip(ax, (s0, s1, s2), ("(a) uniform superposition", "(b) after oracle (phase flip)", "(c) after diffuser")):
    amp = np.real(sv.data)
    if title.startswith("(c)"):
        amp = -amp  # global phase of the diffuser, purely cosmetic
    a.bar(labels, amp, color=[RED if l == tgt3 else BLUE for l in labels])
    a.axhline(np.mean(amp), color=GREEN, ls="--", lw=1, label=f"mean = {np.mean(amp):.3f}")
    a.set_title(title, fontsize=9); a.tick_params(axis="x", rotation=60); a.legend(fontsize=7, loc="lower left")
ax[0].set_ylabel("amplitude")
save(fig, "fig2_inversion_about_mean.png")
R["amplitudes_n3"] = {"uniform": np.real(s0.data).round(4).tolist(),
                      "after_oracle": np.real(s1.data).round(4).tolist(),
                      "after_diffuser": (-np.real(s2.data)).round(4).tolist()}

# ------------------------------------- 3. iteration sweep / overshoot (n = 4)
ks = list(range(0, 9))
theory = [theoretical_success(4, 1, k) for k in ks]
exact = [exact_probabilities(oracle4, diff4, k)[TARGET] for k in ks]
sampled, noisy = [], []
gate_info = {}
for k in ks:
    counts = run_grover(oracle4, diff4, k, shots=SHOTS)
    sampled.append(counts.get(TARGET, 0) / SHOTS)
    qc_k = build_grover_circuit(oracle4, diff4, k)
    nc, ops = run_noisy(qc_k, shots=NOISY_SHOTS)
    noisy.append(nc.get(TARGET, 0) / NOISY_SHOTS)
    gate_info[k] = ops
R["sweep_n4"] = {"k": ks, "theory": theory, "exact": exact, "sampled_1024": sampled,
                 "noisy_8192_p2=2%": noisy, "gate_counts": gate_info}

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(ks, theory, "-", color=GREY, lw=2, label="theory sin²((2k+1)θ)")
ax.plot(ks, exact, "o", color=BLUE, ms=7, label="exact statevector")
ax.plot(ks, sampled, "s--", color=GREEN, label=f"StatevectorSampler ({SHOTS} shots)")
ax.plot(ks, noisy, "^--", color=RED, label="noisy Aer (2% CX error)")
ax.axvline(optimal_iterations(4), color="k", ls=":", lw=1)
ax.annotate("optimal k = 3", (3, 1.0), xytext=(3.2, 1.02), fontsize=8)
ax.set_xlabel("Grover iterations k"); ax.set_ylabel(f"P(measure '{TARGET}')")
ax.set_title("Amplitude overshooting, n = 4 qubits (N = 16)"); ax.set_ylim(0, 1.1); ax.legend(fontsize=8)
save(fig, "fig3_overshoot_n4.png")

# --------------------------------------------------------- 4. Mini-Sudoku solver
n = 4
sud_k = list(range(0, 6))
sud_theory = [theoretical_success(4, 2, k) for k in sud_k]
sud_exact, sud_sampled, sud_noisy = [], [], []
for k in sud_k:
    pr = exact_probabilities(sud_oracle, diff4, k, n, sudoku_prepare)
    sud_exact.append(total_probability(pr, SUDOKU_SOLS))
    c = run_grover(sud_oracle, diff4, k, SHOTS, n, sudoku_prepare)
    sud_sampled.append(sum(c.get(s, 0) for s in SUDOKU_SOLS) / SHOTS)
    qk = build_grover_circuit(sud_oracle, diff4, k, n, sudoku_prepare)
    nc, _ = run_noisy(qk, shots=NOISY_SHOTS)
    sud_noisy.append(sum(nc.get(s, 0) for s in SUDOKU_SOLS) / NOISY_SHOTS)
R["sudoku_sweep"] = {"k": sud_k, "theory": sud_theory, "exact": sud_exact,
                     "sampled_1024": sud_sampled, "noisy_8192": sud_noisy,
                     "solutions": SUDOKU_SOLS}

# histograms for k=2 (ideal) and k=2 (noisy)
k_opt = optimal_iterations(4, 2)
ideal_counts = run_grover(sud_oracle, diff4, k_opt, SHOTS, n, sudoku_prepare)
q_opt = build_grover_circuit(sud_oracle, diff4, k_opt, n, sudoku_prepare)
noisy_counts, noisy_ops = run_noisy(q_opt, shots=NOISY_SHOTS)
R["sudoku_counts_k2_ideal"] = ideal_counts
R["sudoku_counts_k2_noisy"] = noisy_counts
R["sudoku_k2_noisy_gate_counts"] = noisy_ops
states = [format(i, "04b") for i in range(16)]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
ax[0].bar(states, [ideal_counts.get(s, 0) / SHOTS for s in states],
          color=[GREEN if s in SUDOKU_SOLS else BLUE for s in states])
ax[0].set_title(f"Ideal (StatevectorSampler, {SHOTS} shots, k={k_opt})")
ax[1].bar(states, [noisy_counts.get(s, 0) / NOISY_SHOTS for s in states],
          color=[GREEN if s in SUDOKU_SOLS else RED for s in states])
ax[1].set_title(f"Noisy (2% CX error, {NOISY_SHOTS} shots, k={k_opt})")
for a in ax:
    a.tick_params(axis="x", rotation=90); a.set_xlabel("board  v3 v2 v1 v0")
ax[0].set_ylabel("probability")
save(fig, "fig4_sudoku_histogram.png")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(sud_k, sud_theory, "-", color=GREY, lw=2, label="theory (M = 2)")
ax.plot(sud_k, sud_exact, "o", color=BLUE, ms=7, label="exact statevector")
ax.plot(sud_k, sud_sampled, "s--", color=GREEN, label=f"sampler ({SHOTS} shots)")
ax.plot(sud_k, sud_noisy, "^--", color=RED, label="noisy (2% CX error)")
ax.set_xlabel("Grover iterations k"); ax.set_ylabel("P(valid board)")
ax.set_title("Mini-Sudoku: probability of a valid board"); ax.set_ylim(0, 1.1); ax.legend(fontsize=8)
save(fig, "fig5_sudoku_iterations.png")

# ------------------------------------------- 5. importance of uncomputation
broken = create_sudoku_oracle(uncompute=False)
p_good = total_probability(exact_probabilities(sud_oracle, diff4, 2, n, sudoku_prepare), SUDOKU_SOLS)
p_bad = total_probability(exact_probabilities(broken, diff4, 2, n, sudoku_prepare), SUDOKU_SOLS)
p_rand = 2 / 16
R["uncompute_test"] = {"with_uncompute": p_good, "without_uncompute": p_bad, "random_guess": p_rand}
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar(["random\nguess", "no\nuncompute", "with\nuncompute"], [p_rand, p_bad, p_good],
       color=[GREY, RED, GREEN])
for i, v in enumerate([p_rand, p_bad, p_good]):
    ax.text(i, v + .02, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylim(0, 1.1); ax.set_ylabel("P(valid board), k = 2"); ax.set_title("Why ancillas must be uncomputed")
save(fig, "fig6_uncompute.png")

# ------------------------------------------------------ 6. quadratic scaling
ns = list(range(2, 21))
classical_avg = [2 ** m / 2 for m in ns]
grover_q = [optimal_iterations(m, 1) for m in ns]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.semilogy(ns, classical_avg, "o-", color=RED, label="classical average  N/2")
ax.semilogy(ns, grover_q, "s-", color=BLUE, label="Grover oracle calls  ≈ (π/4)√N")
ax.set_xlabel("qubits n  (N = 2ⁿ)"); ax.set_ylabel("oracle queries")
ax.set_title("Quadratic speed-up in oracle queries"); ax.legend()
save(fig, "fig7_scaling.png")

ver_ns = list(range(2, 13))
ver = []
for m in ver_ns:
    t = "1" * m
    k = optimal_iterations(m, 1)
    p = exact_probabilities(create_target_oracle(t), create_diffuser(m), k)[t]
    ver.append({"n": m, "N": 2 ** m, "k_opt": k, "classical_avg": 2 ** m / 2,
                "P_success_exact": p, "P_theory": theoretical_success(m, 1, k)})
R["scaling_verification"] = ver

# ------------------------------------------------ 6b. noise sensitivity sweep
p2_grid = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]
q_simple = build_grover_circuit(oracle4, diff4, 3)
q_sud = build_grover_circuit(sud_oracle, diff4, 2, 4, sudoku_prepare)
ns_simple, ns_sud = [], []
for p2 in p2_grid:
    c, _ = run_noisy(q_simple, shots=NOISY_SHOTS, p1=p2 / 20, p2=p2)
    ns_simple.append(c.get(TARGET, 0) / NOISY_SHOTS)
    c, _ = run_noisy(q_sud, shots=NOISY_SHOTS, p1=p2 / 20, p2=p2)
    ns_sud.append(sum(c.get(s, 0) for s in SUDOKU_SOLS) / NOISY_SHOTS)
R["noise_sweep"] = {"p2": p2_grid, "simple_k3": ns_simple, "sudoku_k2": ns_sud}
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot([100 * p for p in p2_grid], ns_simple, "o-", color=BLUE, label=f"simple search '{TARGET}', k=3")
ax.plot([100 * p for p in p2_grid], ns_sud, "s-", color=GREEN, label="Mini-Sudoku, k=2")
ax.axhline(1 / 16, color=GREY, ls=":", label="random guess (1 target / 16)")
ax.set_xlabel("CX depolarising error (%)"); ax.set_ylabel("success probability")
ax.set_title("Noise sensitivity of Grover circuits"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
save(fig, "fig8_noise_sweep.png")

# ------------------------------------------------ 7. benchmark comparison table
bench = {
    "simple_k3": {"handbook_ideal": 0.961, "ours_ideal": exact[3], "handbook_noisy": 0.754, "ours_noisy": noisy[3]},
    "simple_k5_overshoot": {"handbook_ideal": 0.137, "ours_ideal": exact[5], "handbook_noisy": 0.092, "ours_noisy": noisy[5]},
    "sudoku_k2": {"handbook_ideal": 1.00, "ours_ideal": sud_exact[2], "handbook_noisy": 0.680, "ours_noisy": sud_noisy[2]},
    "sudoku_k1": {"handbook_ideal": 0.781, "ours_ideal": sud_exact[1], "handbook_noisy": 0.623, "ours_noisy": sud_noisy[1]},
}
R["benchmark_comparison"] = bench

(OUT / "results.json").write_text(json.dumps(R, indent=2, default=float))

# human-readable summary
lines = ["# Results summary\n", "## Simple search n=4, target 1011\n",
         "| k | theory | exact | sampler (1024) | noisy (8192) |", "|---|---|---|---|---|"]
for i, k in enumerate(ks):
    lines.append(f"| {k} | {theory[i]:.4f} | {exact[i]:.4f} | {sampled[i]:.4f} | {noisy[i]:.4f} |")
lines += ["\n## Mini-Sudoku (valid boards 0110, 1001)\n",
          "| k | theory | exact | sampler (1024) | noisy (8192) |", "|---|---|---|---|---|"]
for i, k in enumerate(sud_k):
    lines.append(f"| {k} | {sud_theory[i]:.4f} | {sud_exact[i]:.4f} | {sud_sampled[i]:.4f} | {sud_noisy[i]:.4f} |")
lines += ["\n## Uncomputation test (k=2)\n",
          f"- with uncompute: {p_good:.4f}\n- without uncompute: {p_bad:.4f}\n- random guess: {p_rand:.4f}"]
(OUT / "results_summary.md").write_text("\n".join(lines))
print("\n".join(lines))
print("\nSudoku k=2 sampler counts:", ideal_counts)
print("Sudoku k=2 noisy top:", sorted(noisy_counts.items(), key=lambda kv: -kv[1])[:4])
print("Sudoku k=2 noisy gate counts:", noisy_ops)
print("gate counts simple k=3:", gate_info[3])

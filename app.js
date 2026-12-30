/* Grover Search Engine & Quantum Mini-Sudoku Solver — Interactive Dashboard */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const pct = (v, d = 2) => `${(v * 100).toFixed(d)}%`;
const toBits = (x, n) => x.toString(2).padStart(n, "0");

// ---------------------------------------------------------------------------
// Theory helpers (mirrors grover/core.py)
// ---------------------------------------------------------------------------
function thetaFor(n, m) {
  return Math.asin(Math.sqrt(m / 2 ** n));
}
function optimalK(n, m = 1) {
  const th = thetaFor(n, m);
  return Math.max(0, Math.round(Math.PI / (4 * th) - 0.5));
}
function theoreticalSuccess(n, m, k) {
  return Math.sin((2 * k + 1) * thetaFor(n, m)) ** 2;
}

// Multinomial sampling from a discrete probability vector
function sampleCounts(probs, shots) {
  const counts = new Array(probs.length).fill(0);
  const cdf = new Array(probs.length);
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    cdf[i] = acc;
  }
  cdf[cdf.length - 1] = 1;
  for (let s = 0; s < shots; s++) {
    const r = Math.random();
    let lo = 0;
    let hi = cdf.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < r) lo = mid + 1;
      else hi = mid;
    }
    counts[lo]++;
  }
  return counts;
}

// ---------------------------------------------------------------------------
// Single-Target Grover Statevector Simulation
// ---------------------------------------------------------------------------
function simulateSingleTarget(n, targetIdx, k, mode) {
  const N = 2 ** n;
  const amp = new Array(N).fill(1 / Math.sqrt(N));

  for (let step = 0; step < k; step++) {
    // Oracle phase flip
    amp[targetIdx] = -amp[targetIdx];
    // If inspecting the final step right after oracle
    if (mode === "oracle" && step === k - 1) {
      return amp;
    }
    // Diffuser: inversion about mean
    let sum = 0;
    for (let i = 0; i < N; i++) sum += amp[i];
    const mean = sum / N;
    for (let i = 0; i < N; i++) amp[i] = 2 * mean - amp[i];
  }
  return amp;
}

function applyDepolarizing(probs, k, pPerIter) {
  if (pPerIter <= 0 || k === 0) return probs.slice();
  const N = probs.length;
  // Simple phenomenological depolarizing damping across k Grover iterations
  const keep = (1 - pPerIter) ** k;
  const uniform = 1 / N;
  return probs.map((p) => keep * p + (1 - keep) * uniform);
}

// ---------------------------------------------------------------------------
// 2x2 Binary Mini-Sudoku Quantum Simulation (mirrors grover/sudoku.py)
// ---------------------------------------------------------------------------
const SUDOKU_EDGES = [[0, 1], [0, 2], [1, 3], [2, 3]];

function sudokuClausesMask(x) {
  let mask = 0;
  for (let c = 0; c < SUDOKU_EDGES.length; c++) {
    const [a, b] = SUDOKU_EDGES[c];
    const va = (x >> a) & 1;
    const vb = (x >> b) & 1;
    if (va !== vb) mask |= 1 << c;
  }
  return mask;
}

const SUDOKU_SOLUTIONS = [];
for (let x = 0; x < 16; x++) {
  if (sudokuClausesMask(x) === 0b1111) SUDOKU_SOLUTIONS.push(x);
}
const SUDOKU_SOL_SET = new Set(SUDOKU_SOLUTIONS);

// Simulates the exact 8-qubit statevector (4 search + 4 clause ancillas, output in |->)
function simulateSudoku(k, uncompute) {
  const N_X = 16;
  const N_A = 16;
  // State index: x * 16 + a
  let state = new Float64Array(N_X * N_A);
  for (let x = 0; x < N_X; x++) state[x * N_A] = 0.25; // |s>|0000>

  for (let step = 0; step < k; step++) {
    const next = new Float64Array(N_X * N_A);
    // Oracle
    for (let x = 0; x < N_X; x++) {
      const cMask = sudokuClausesMask(x);
      for (let a = 0; a < N_A; a++) {
        const val = state[x * N_A + a];
        if (val === 0) continue;
        const afterClause = a ^ cMask;
        const phase = afterClause === 0b1111 ? -1 : 1;
        const finalA = uncompute ? a : afterClause;
        next[x * N_A + finalA] += phase * val;
      }
    }
    state = next;

    // Diffuser on search register x only (identity on ancillas a)
    for (let a = 0; a < N_A; a++) {
      let sum = 0;
      for (let x = 0; x < N_X; x++) sum += state[x * N_A + a];
      const mean = sum / N_X;
      for (let x = 0; x < N_X; x++) {
        state[x * N_A + a] = 2 * mean - state[x * N_A + a];
      }
    }
  }

  // Trace out ancillas to get measurement probability per x
  const probs = new Array(N_X).fill(0);
  for (let x = 0; x < N_X; x++) {
    let p = 0;
    for (let a = 0; a < N_A; a++) {
      const v = state[x * N_A + a];
      p += v * v;
    }
    probs[x] = p;
  }
  return probs;
}

// ---------------------------------------------------------------------------
// SVG Bar Chart Renderer
// ---------------------------------------------------------------------------
function renderBarChart(container, values, labels, options = {}) {
  const {
    signed = false,
    highlightSet = new Set(),
    highlightColor = "#a78bfa",
    defaultColor = "#22d3ee",
    maxY = null,
    meanLine = null,
    height = 250,
  } = options;

  const n = values.length;
  const W = Math.max(520, n * (n <= 16 ? 38 : 22));
  const pad = { top: 18, right: 16, bottom: n <= 16 ? 44 : 52, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  let yMin = 0;
  let yMax = maxY ?? Math.max(0.05, ...values.map((v) => Math.abs(v)));
  if (signed) {
    const absMax = Math.max(0.35, ...values.map((v) => Math.abs(v))) * 1.12;
    yMin = -absMax;
    yMax = absMax;
  } else {
    yMax = Math.min(1, yMax * 1.12);
    if (yMax < 0.1) yMax = 0.1;
  }
  const yScale = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;
  const zeroY = yScale(0);

  const ticks = signed ? [yMax * 0.85, yMax * 0.425, 0, yMin * 0.425, yMin * 0.85] : [0, yMax * 0.25, yMax * 0.5, yMax * 0.75, yMax];
  const gridSvg = ticks
    .map((t) => {
      const y = yScale(t);
      const lbl = signed ? t.toFixed(2) : `${Math.round(t * 100)}%`;
      return `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="${t === 0 ? "none" : "3,4"}" />
              <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">${lbl}</text>`;
    })
    .join("");

  const slotW = plotW / n;
  const barW = Math.max(6, slotW * 0.68);
  const rotateLabels = n > 16;

  const barsSvg = values
    .map((v, i) => {
      const x = pad.left + i * slotW + (slotW - barW) / 2;
      const yVal = yScale(v);
      const top = Math.min(yVal, zeroY);
      const h = Math.max(1.5, Math.abs(yVal - zeroY));
      const color = highlightSet.has(i) ? highlightColor : defaultColor;
      const cx = x + barW / 2;
      const labelY = pad.top + plotH + 16;
      const textTransform = rotateLabels ? `transform="rotate(-55 ${cx} ${labelY})"` : "";
      const textAnchor = rotateLabels ? "end" : "middle";
      const valText = signed ? v.toFixed(3) : pct(v);
      return `<g>
        <rect x="${x.toFixed(1)}" y="${top.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${color}" fill-opacity="0.9">
          <title>${labels[i]}: ${valText}</title>
        </rect>
        <text x="${cx.toFixed(1)}" y="${labelY}" text-anchor="${textAnchor}" ${textTransform} fill="${highlightSet.has(i) ? "#f8fafc" : "#94a3b8"}" font-size="${n > 16 ? 8.5 : 10}" font-family="JetBrains Mono, monospace" font-weight="${highlightSet.has(i) ? 700 : 400}">${labels[i]}</text>
      </g>`;
    })
    .join("");

  const meanSvg =
    signed && meanLine !== null
      ? `<line x1="${pad.left}" y1="${yScale(meanLine)}" x2="${W - pad.right}" y2="${yScale(meanLine)}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,4" />
         <text x="${W - pad.right}" y="${yScale(meanLine) - 5}" text-anchor="end" fill="#f59e0b" font-size="10" font-family="JetBrains Mono, monospace">mean = ${meanLine.toFixed(3)}</text>`
      : "";

  container.innerHTML = `<svg viewBox="0 0 ${W} ${height}" xmlns="http://www.w3.org/2000/svg">
    ${gridSvg}
    <line x1="${pad.left}" y1="${zeroY}" x2="${W - pad.right}" y2="${zeroY}" stroke="rgba(148,163,184,0.45)" stroke-width="1" />
    ${barsSvg}
    ${meanSvg}
  </svg>`;
}

// ---------------------------------------------------------------------------
// Wire Single-Target Simulator
// ---------------------------------------------------------------------------
let searchMode = "prob";
const searchN = $("#search-n");
const searchTarget = $("#search-target");
const searchK = $("#search-k");
const searchShots = $("#search-shots");
const searchNoise = $("#search-noise");

function sanitizeTarget(n) {
  let raw = searchTarget.value.replace(/[^01]/g, "");
  if (raw.length === 0) raw = "1".padStart(n, "0");
  if (raw.length < n) raw = raw.padStart(n, "0");
  if (raw.length > n) raw = raw.slice(raw.length - n);
  return raw;
}

function updateSearchSim(validateOnly = false) {
  const n = Number(searchN.value);
  const N = 2 ** n;
  const kOpt = optimalK(n, 1);
  const maxK = Math.max(8, kOpt * 2 + 2);
  searchK.max = String(maxK);
  if (Number(searchK.value) > maxK) searchK.value = String(kOpt);
  const k = Number(searchK.value);

  $("#search-n-val").textContent = String(n);
  $("#search-N-val").textContent = String(N);
  $("#search-k-val").textContent = String(k);
  $("#search-kopt-val").textContent = String(kOpt);

  const errEl = $("#search-target-error");
  let targetStr = searchTarget.value.trim();
  if (!/^[01]+$/.test(targetStr) || targetStr.length !== n) {
    if (!validateOnly) {
      targetStr = sanitizeTarget(n);
      searchTarget.value = targetStr;
      errEl.textContent = "";
    } else {
      errEl.textContent = `Enter exactly ${n} bits (0 or 1).`;
      return;
    }
  } else {
    errEl.textContent = "";
  }

  const targetIdx = parseInt(targetStr, 2);
  const noiseP = Number(searchNoise.value);
  $("#search-noise-val").textContent = `${(noiseP * 100).toFixed(0)}%`;

  const th = thetaFor(n, 1);
  const pTheory = theoreticalSuccess(n, 1, k);
  const amps = simulateSingleTarget(n, targetIdx, k, searchMode === "oracle" ? "oracle" : "full");
  const exactProbs = amps.map((a) => a * a);
  const noisyProbs = applyDepolarizing(exactProbs, k, noiseP);
  const shots = Number(searchShots.value);
  const counts = sampleCounts(noisyProbs, shots);
  const pSampled = counts[targetIdx] / shots;

  $("#m-search-theory").textContent = pct(pTheory);
  $("#m-search-exact").textContent = pct(noisyProbs[targetIdx]);
  $("#m-search-sampled").textContent = `${counts[targetIdx]}/${shots} (${pct(pSampled, 1)})`;
  $("#m-search-theta").textContent = `${((th * 180) / Math.PI).toFixed(2)}°`;
  $("#m-search-classical").textContent = `${N / 2} queries`;

  const labels = Array.from({ length: N }, (_, i) => toBits(i, n));
  const hi = new Set([targetIdx]);

  if (searchMode === "amp" || searchMode === "oracle") {
    const mean = amps.reduce((a, b) => a + b, 0) / N;
    $("#search-chart-title").textContent =
      searchMode === "oracle"
        ? `Signed amplitudes after Oracle on iteration ${k} (before Diffuser)`
        : `Signed amplitudes after ${k} complete Grover iteration${k === 1 ? "" : "s"}`;
    renderBarChart($("#search-chart"), amps, labels, {
      signed: true,
      highlightSet: hi,
      meanLine: mean,
    });
  } else {
    $("#search-chart-title").textContent = `Measurement probability per basis state${noiseP > 0 ? " (with noise)" : ""}`;
    renderBarChart($("#search-chart"), noisyProbs, labels, {
      signed: false,
      highlightSet: hi,
      maxY: 1,
    });
  }
}

searchN.addEventListener("input", () => {
  const n = Number(searchN.value);
  searchTarget.maxLength = n;
  searchTarget.value = n === 4 ? "1011" : sanitizeTarget(n);
  searchK.value = String(optimalK(n, 1));
  updateSearchSim();
});
searchTarget.addEventListener("input", () => updateSearchSim(true));
searchTarget.addEventListener("blur", () => updateSearchSim(false));
searchK.addEventListener("input", () => updateSearchSim());
searchShots.addEventListener("change", () => updateSearchSim());
searchNoise.addEventListener("input", () => updateSearchSim());
$("#search-resample").addEventListener("click", () => updateSearchSim());
$("#search-rand-target").addEventListener("click", () => {
  const n = Number(searchN.value);
  searchTarget.value = toBits(Math.floor(Math.random() * 2 ** n), n);
  updateSearchSim();
});
$("#search-set-opt").addEventListener("click", () => {
  searchK.value = String(optimalK(Number(searchN.value), 1));
  updateSearchSim();
});
$("#search-set-over").addEventListener("click", () => {
  const kOpt = optimalK(Number(searchN.value), 1);
  searchK.value = String(Math.min(Number(searchK.max), kOpt + 2));
  updateSearchSim();
});
$$(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    searchMode = btn.dataset.mode;
    updateSearchSim();
  });
});

// ---------------------------------------------------------------------------
// Wire 2x2 Mini-Sudoku Simulator
// ---------------------------------------------------------------------------
const boardBits = [0, 1, 1, 0]; // [v0, v1, v2, v3] -> bitstring v3 v2 v1 v0 = 0110
const sudokuK = $("#sudoku-k");
const sudokuUncompute = $("#sudoku-uncompute");
const sudokuShots = $("#sudoku-shots");

function renderBoardPreview() {
  $$("#sudoku-board .cell").forEach((cell) => {
    const idx = Number(cell.dataset.idx);
    const val = boardBits[idx];
    cell.textContent = String(val);
    cell.classList.toggle("is-one", val === 1);
  });
  const bitStr = `${boardBits[3]}${boardBits[2]}${boardBits[1]}${boardBits[0]}`;
  $("#board-bitstr").textContent = bitStr;
  let allOk = true;
  for (const [a, b] of SUDOKU_EDGES) {
    const ok = boardBits[a] !== boardBits[b];
    if (!ok) allOk = false;
    const el = $(`#rule-${a}${b}`);
    el.classList.toggle("ok", ok);
    el.classList.toggle("fail", !ok);
    el.textContent = `v${a} ≠ v${b} ${ok ? "✓" : "✗"}`;
  }
  const statusEl = $("#board-status");
  statusEl.textContent = allOk ? "Valid solution ✓" : "Constraint violated ✗";
  statusEl.className = allOk ? "status-valid" : "status-invalid";
}

function updateSudokuSim() {
  const k = Number(sudokuK.value);
  const uncompute = sudokuUncompute.checked;
  const shots = Number(sudokuShots.value);
  $("#sudoku-k-val").textContent = String(k);

  const probs = simulateSudoku(k, uncompute);
  const validProb = SUDOKU_SOLUTIONS.reduce((s, idx) => s + probs[idx], 0);
  const cleanTheory = theoreticalSuccess(4, 2, k);
  const counts = sampleCounts(probs, shots);
  const sampledValid = SUDOKU_SOLUTIONS.reduce((s, idx) => s + counts[idx], 0);

  const simEl = $("#m-sudoku-sim");
  simEl.textContent = pct(validProb);
  simEl.className = validProb >= 0.7 ? "accent-emerald" : validProb >= 0.35 ? "accent-amber" : "";
  $("#m-sudoku-theory").textContent = pct(cleanTheory);
  $("#m-sudoku-sampled").textContent = `${sampledValid}/${shots} (${pct(sampledValid / shots, 1)})`;

  $("#sudoku-warning").classList.toggle("hidden", uncompute);

  const labels = Array.from({ length: 16 }, (_, i) => toBits(i, 4));
  renderBarChart($("#sudoku-chart"), probs, labels, {
    highlightSet: SUDOKU_SOL_SET,
    highlightColor: "#34d399",
    defaultColor: "#475569",
    maxY: 0.55,
  });
}

$$("#sudoku-board .cell").forEach((cell) => {
  cell.addEventListener("click", () => {
    const idx = Number(cell.dataset.idx);
    boardBits[idx] = 1 - boardBits[idx];
    renderBoardPreview();
  });
});
sudokuK.addEventListener("input", updateSudokuSim);
sudokuUncompute.addEventListener("change", updateSudokuSim);
sudokuShots.addEventListener("change", updateSudokuSim);
$("#sudoku-resample").addEventListener("click", updateSudokuSim);

// ---------------------------------------------------------------------------
// Load & Render Qiskit results/results.json
// ---------------------------------------------------------------------------
let QISKIT_DATA = null;
let activeTab = "sweep_n4";

function renderLineChartSVG(series, xLabels, title, yFormat = (v) => v.toFixed(2)) {
  const W = 760;
  const H = 250;
  const pad = { top: 28, right: 24, bottom: 38, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const allY = series.flatMap((s) => s.values);
  const yMax = Math.max(...allY) * 1.08 || 1;
  const yMin = 0;

  const xScale = (i) => pad.left + (xLabels.length <= 1 ? plotW / 2 : (i / (xLabels.length - 1)) * plotW);
  const yScale = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * plotH;

  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map((f) => {
      const val = yMin + f * (yMax - yMin);
      const y = yScale(val);
      return `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3,4" />
              <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">${yFormat(val)}</text>`;
    })
    .join("");

  const xTicks = xLabels
    .map((lbl, i) => `<text x="${xScale(i)}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">${lbl}</text>`)
    .join("");

  const lines = series
    .map((s) => {
      const pts = s.values.map((v, i) => `${xScale(i).toFixed(1)},${yScale(v).toFixed(1)}`).join(" ");
      const dots = s.values
        .map((v, i) => `<circle cx="${xScale(i).toFixed(1)}" cy="${yScale(v).toFixed(1)}" r="3.5" fill="${s.color}"><title>${s.name} (${xLabels[i]}): ${yFormat(v)}</title></circle>`)
        .join("");
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2.4" points="${pts}" />${dots}`;
    })
    .join("");

  const legend = series
    .map((s, idx) => `<g transform="translate(${pad.left + idx * 180}, 14)"><rect width="12" height="3" y="-4" fill="${s.color}" /><text x="18" fill="#cbd5e1" font-size="11">${s.name}</text></g>`)
    .join("");

  return `<div class="inline-svg-chart">
    <div class="small muted" style="margin-bottom:8px;">${title}</div>
    <svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${legend}${grid}${xTicks}${lines}</svg>
  </div>`;
}

function renderTab(tab) {
  activeTab = tab;
  const box = $("#tab-content");
  if (!QISKIT_DATA) return;

  if (tab === "sweep_n4") {
    const s = QISKIT_DATA.sweep_n4;
    const rows = s.k
      .map((k, i) => {
        const gc = s.gate_counts[String(k)] || {};
        return `<tr class="${k === 3 ? "highlight-row" : ""}">
          <td>k = ${k}${k === 3 ? " (optimal)" : k === 5 ? " (overshoot)" : ""}</td>
          <td>${pct(s.theory[i])}</td>
          <td>${pct(s.exact[i])}</td>
          <td>${pct(s.sampled_1024[i])}</td>
          <td>${pct(s["noisy_8192_p2=2%"][i])}</td>
          <td>${gc.cx ?? 0}</td>
        </tr>`;
      })
      .join("");
    box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Iteration</th><th>Theory</th><th>Exact SV</th><th>Sampled (1024)</th><th>Noisy 2% CX (8192)</th><th>CX Gates</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` +
      renderLineChartSVG(
        [
          { name: "Exact / Theory", color: "#22d3ee", values: s.exact },
          { name: "Sampled (1024)", color: "#a78bfa", values: s.sampled_1024 },
          { name: "Noisy 2% CX", color: "#f59e0b", values: s["noisy_8192_p2=2%"] },
        ],
        s.k.map((k) => `k=${k}`),
        "Single-target search n=4 ('1011'): success probability vs Grover iterations",
        (v) => `${Math.round(v * 100)}%`
      );
  } else if (tab === "sudoku_sweep") {
    const s = QISKIT_DATA.sudoku_sweep;
    const u = QISKIT_DATA.uncompute_test;
    const rows = s.k
      .map((k, i) => `<tr class="${k === 2 ? "highlight-row" : ""}">
        <td>k = ${k}${k === 2 ? " (optimal)" : ""}</td>
        <td>${pct(s.theory[i])}</td>
        <td>${pct(s.exact[i])}</td>
        <td>${pct(s.sampled_1024[i])}</td>
        <td>${pct(s.noisy_8192[i])}</td>
      </tr>`)
      .join("");
    box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Iteration</th><th>Theory</th><th>Exact SV</th><th>Sampled (1024)</th><th>Noisy 2% CX (8192)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <p class="small muted" style="margin-top:14px;">
      Uncomputation test (k=2): <strong>with uncompute = ${pct(u.with_uncompute)}</strong> ·
      <strong>without uncompute = ${pct(u.without_uncompute)}</strong> ·
      random guess = ${pct(u.random_guess)}.
      Transpiled noisy circuit (k=2): <code>${QISKIT_DATA.sudoku_k2_noisy_gate_counts.cx} CX</code>,
      <code>${QISKIT_DATA.sudoku_k2_noisy_gate_counts.u} u</code>,
      <code>${QISKIT_DATA.sudoku_k2_noisy_gate_counts.measure} measure</code>.
    </p>` +
      renderLineChartSVG(
        [
          { name: "Exact / Theory", color: "#34d399", values: s.exact },
          { name: "Noisy 2% CX", color: "#f59e0b", values: s.noisy_8192 },
        ],
        s.k.map((k) => `k=${k}`),
        "Mini-Sudoku total success probability (0110 + 1001) across k = 0..5",
        (v) => `${Math.round(v * 100)}%`
      );
  } else if (tab === "scaling") {
    const arr = QISKIT_DATA.scaling_verification;
    const rows = arr
      .map((r) => `<tr>
        <td>n = ${r.n}</td>
        <td>${r.N}</td>
        <td>${r.k_opt}</td>
        <td>${r.classical_avg.toFixed(0)}</td>
        <td>${(r.classical_avg / r.k_opt).toFixed(1)}×</td>
        <td>${pct(r.P_success_exact)}</td>
      </tr>`)
      .join("");
    box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Qubits</th><th>Search Space N</th><th>Grover k<sub>opt</sub></th><th>Classical Avg (N/2)</th><th>Speedup Factor</th><th>Exact P<sub>success</sub></th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` +
      renderLineChartSVG(
        [
          { name: "Classical avg (N/2)", color: "#fb7185", values: arr.map((r) => r.classical_avg) },
          { name: "Grover k_opt (~√N)", color: "#22d3ee", values: arr.map((r) => r.k_opt) },
        ],
        arr.map((r) => `n=${r.n}`),
        "Quadratic speedup: classical average queries N/2 vs optimal Grover iterations",
        (v) => v >= 100 ? v.toFixed(0) : v.toFixed(1)
      );
  } else if (tab === "noise") {
    const ns = QISKIT_DATA.noise_sweep;
    const rows = ns.p2
      .map((p2, i) => `<tr>
        <td>p₂ = ${(p2 * 100).toFixed(1)}%</td>
        <td>${pct(ns.simple_k3[i])}</td>
        <td>${pct(ns.sudoku_k2[i])}</td>
      </tr>`)
      .join("");
    box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Two-Qubit CX Error (p₂)</th><th>Simple Search (k=3)</th><th>Mini-Sudoku (k=2)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>` +
      renderLineChartSVG(
        [
          { name: "Simple Search (k=3)", color: "#22d3ee", values: ns.simple_k3 },
          { name: "Mini-Sudoku (k=2)", color: "#34d399", values: ns.sudoku_k2 },
        ],
        ns.p2.map((p) => `${(p * 100).toFixed(1)}%`),
        "Depolarizing noise sensitivity: success probability vs CX gate error rate",
        (v) => `${Math.round(v * 100)}%`
      );
  } else if (tab === "compare") {
    const bc = QISKIT_DATA.benchmark_comparison;
    const labelMap = {
      simple_k3: "Search '1011', k=3",
      simple_k5_overshoot: "Search '1011', k=5 (overshoot)",
      sudoku_k2: "Mini-Sudoku, k=2",
      sudoku_k1: "Mini-Sudoku, k=1",
    };
    const rows = Object.entries(bc)
      .map(([key, v]) => `<tr>
        <td>${labelMap[key] || key}</td>
        <td>${pct(v.handbook_ideal)}</td>
        <td>${pct(v.ours_ideal)}</td>
        <td>${pct(v.handbook_noisy)}</td>
        <td>${pct(v.ours_noisy)}</td>
      </tr>`)
      .join("");
    box.innerHTML = `<div class="table-wrap"><table class="data-table">
      <thead><tr><th>Benchmark</th><th>Handbook Ideal</th><th>Ours Ideal</th><th>Handbook Noisy</th><th>Ours Noisy (2% CX)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <p class="small muted" style="margin-top:14px;">
      Ideal results agree closely with closed-form theory (note: Mini-Sudoku k=2 theoretical peak is
      <code>94.53%</code>, not 100%, because <code>sin²(5·arcsin(√(2/16))) = 0.9453125</code>).
      Noisy probabilities reflect a realistic 2% depolarizing CX error across transpiled <code>{u, cx}</code> circuits.
    </p>`;
  }
}

$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderTab(btn.dataset.tab);
  });
});

// ---------------------------------------------------------------------------
// Figures Gallery + Lightbox
// ---------------------------------------------------------------------------
const FIGURES = [
  { file: "fig1a_target_oracle.png", title: "Fig 1a · Target Oracle", cap: "Single-target phase oracle marking |1011⟩." },
  { file: "fig1b_diffuser.png", title: "Fig 1b · Grover Diffuser", cap: "Inversion-about-the-mean circuit (H^n X^n MCZ X^n H^n)." },
  { file: "fig1c_sudoku_oracle.png", title: "Fig 1c · Mini-Sudoku Oracle", cap: "9-qubit XOR clause oracle with phase kickback and uncomputation." },
  { file: "fig1d_sudoku_full_circuit.png", title: "Fig 1d · Full Sudoku Circuit", cap: "Complete Grover iteration circuit for 2×2 binary Mini-Sudoku." },
  { file: "fig2_inversion_about_mean.png", title: "Fig 2 · Inversion About Mean", cap: "n=3 amplitude evolution: uniform → oracle → diffuser." },
  { file: "fig3_overshoot_n4.png", title: "Fig 3 · Overshoot Sweep (n=4)", cap: "Theory, exact, sampled, and noisy probability across k=0..8." },
  { file: "fig4_sudoku_histogram.png", title: "Fig 4 · Sudoku Histogram (k=2)", cap: "Ideal vs noisy counts showing peaks on 0110 and 1001." },
  { file: "fig5_sudoku_iterations.png", title: "Fig 5 · Sudoku Iteration Sweep", cap: "Ideal and noisy success probability across k=0..5." },
  { file: "fig6_uncompute.png", title: "Fig 6 · Uncomputation Pitfall", cap: "Clean oracle (94.5%) vs broken entangled oracle (45.3%)." },
  { file: "fig7_scaling.png", title: "Fig 7 · Quadratic Scaling", cap: "O(√N) Grover iterations vs O(N/2) classical average queries." },
  { file: "fig8_noise_sweep.png", title: "Fig 8 · Noise Sensitivity", cap: "Success probability decay vs depolarizing CX error rate." },
];

function renderFigures() {
  const grid = $("#figures-grid");
  grid.innerHTML = FIGURES.map(
    (f, i) => `<article class="fig-card" data-idx="${i}" tabindex="0" role="button" aria-label="Open ${f.title}">
      <div class="fig-thumb"><img src="./results/${f.file}" alt="${f.title}" loading="lazy" /></div>
      <div class="fig-meta">
        <div class="fig-title">${f.title}</div>
        <div class="fig-cap">${f.cap}</div>
      </div>
    </article>`
  ).join("");

  const openLb = (idx) => {
    const f = FIGURES[idx];
    $("#lightbox-img").src = `./results/${f.file}`;
    $("#lightbox-img").alt = f.title;
    $("#lightbox-caption").textContent = `${f.title} — ${f.cap}`;
    $("#lightbox").classList.remove("hidden");
  };

  $$(".fig-card").forEach((card) => {
    card.addEventListener("click", () => openLb(Number(card.dataset.idx)));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openLb(Number(card.dataset.idx));
      }
    });
  });
}

$("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
$("#lightbox").addEventListener("click", (e) => {
  if (e.target.id === "lightbox") $("#lightbox").classList.add("hidden");
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") $("#lightbox").classList.add("hidden");
});

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
renderBoardPreview();
updateSearchSim();
updateSudokuSim();
renderFigures();

fetch("./results/results.json")
  .then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  })
  .then((data) => {
    QISKIT_DATA = data;
    renderTab(activeTab);
  })
  .catch((err) => {
    $("#tab-content").innerHTML = `<p class="muted">Could not load <code>results/results.json</code> (${err.message}).</p>`;
  });

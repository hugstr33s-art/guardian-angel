#!/usr/bin/env python3
"""
Interactive HTML Trajectory & Benchmark Report Generator for Watchmaker Guardian-Angel v0.3
===========================================================================================
Engine   : watchmaker_v92_core.py (God's Clock Edition — 8 Faces + 12 Pure-Math Pillars)
Creators : Christopher Daniel Kelley, Soren, and Kestrel
DOI      : 10.5281/zenodo.25155760

RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE.

Generates a single-file, self-contained interactive HTML explorer from:
  - One or more `watchmaker_guardian_angel_v03.py --out-json` files, OR
  - `reproduce_guardian_angel_benchmarks.py --out-json --export-trajectories` output,
  - Optionally combined with Pass 340 Helsinki Neonatal EDF EEG JSON results.

Usage:
  python3 research/guardian_angel_perinatal/generate_trajectory_report.py \
      --repro-json /tmp/quick_repro.json \
      --helsinki-json /tmp/helsinki_eeg/pass340_results.json \
      --out-html Guardian_Angel_v03_Trajectory_Explorer.html
"""

import argparse
import json
import os


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Watchmaker Guardian-Angel v0.3 — Interactive Perinatal Trajectory &amp; Benchmark Explorer</title>
  <script src="https://cdn.tailwindcss.com/3.4.17"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    body { font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
    .tab-btn[aria-selected="true"] {
      background-color: #0f172a;
      color: #ffffff;
      border-color: #0f172a;
    }
    .tab-btn[aria-selected="false"] {
      background-color: #ffffff;
      color: #334155;
      border-color: #cbd5e1;
    }
    .tab-btn[aria-selected="false"]:hover {
      background-color: #f1f5f9;
    }
    .metric-chip input:checked + span {
      background-color: #0f172a;
      color: #ffffff;
      border-color: #0f172a;
    }
    .filter-btn[data-active="true"] {
      background-color: #0f172a;
      color: #ffffff;
      border-color: #0f172a;
    }
    .filter-btn[data-active="false"] {
      background-color: #ffffff;
      color: #334155;
      border-color: #cbd5e1;
    }
  </style>
</head>
<body class="bg-slate-50 text-slate-900 antialiased min-h-screen">
  <!-- Toast notification -->
  <div id="toast" class="fixed bottom-5 right-5 z-50 hidden rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-medium text-white shadow-lg transition-opacity"></div>

  <!-- Top Header -->
  <header class="bg-white border-b border-slate-200 sticky top-0 z-30">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
      <div class="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <div class="flex flex-wrap items-center gap-2">
            <h1 class="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">Watchmaker Guardian-Angel v0.3</h1>
            <span class="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700 border border-emerald-200">v9.2 God's Clock</span>
            <span class="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700 border border-slate-200">Zero Training &bull; Pure Math</span>
          </div>
          <p class="text-xs sm:text-sm text-slate-600 mt-1">Womb-to-Birth-to-NICU Interactive Trajectory &amp; Clone-Null-Proofed Benchmark Explorer &middot; DOI: <code>10.5281/zenodo.25155760</code></p>
        </div>
        <div class="flex items-center gap-2">
          <span class="inline-flex items-center rounded-md bg-amber-50 border border-amber-200 px-2.5 py-1 text-xs font-semibold text-amber-800">Research Prototype Only &mdash; Not a Medical Device</span>
        </div>
      </div>

      <!-- Navigation Tabs -->
      <nav class="flex flex-wrap gap-2 mt-4" role="tablist" aria-label="Explorer sections">
        <button id="tab-btn-birth" type="button" role="tab" aria-selected="true" data-tab="birth" class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border transition-colors">1. Birth-Watch Trajectory</button>
        <button id="tab-btn-nicu" type="button" role="tab" aria-selected="false" data-tab="nicu" class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border transition-colors">2. NICU Neonatal EDF EEG (Pass 340)</button>
        <button id="tab-btn-matrix" type="button" role="tab" aria-selected="false" data-tab="matrix" class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border transition-colors">3. Full Benchmark Matrix (Passes 331–340)</button>
        <button id="tab-btn-repro" type="button" role="tab" aria-selected="false" data-tab="repro" class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border transition-colors">4. Load JSON &amp; Reproducibility CLI</button>
      </nav>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">

    <!-- ==================== TAB 1: BIRTH-WATCH TRAJECTORY ==================== -->
    <section id="panel-birth" class="space-y-6">
      <!-- Top Summary KPIs -->
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Selected Delivery</div>
          <div id="bw-kpi-rec" class="text-xl font-bold text-slate-900 mt-1">--</div>
          <div id="bw-kpi-clin" class="text-xs text-slate-600 mt-1">--</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Two-Stage Index vs. Clone</div>
          <div id="bw-kpi-score" class="text-xl font-bold text-slate-900 mt-1">--</div>
          <div id="bw-kpi-clone" class="text-xs text-slate-600 mt-1">--</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Guardian-Angel Phase</div>
          <div id="bw-kpi-phase" class="text-sm font-bold text-slate-900 mt-1.5 break-words">--</div>
          <div id="bw-kpi-dur" class="text-xs text-slate-600 mt-1">--</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Cohort Benchmark (n = 89)</div>
          <div class="text-xl font-bold text-emerald-700 mt-1">AUROC 0.750</div>
          <div class="text-xs text-slate-600 mt-1">p = 5.65e-05 &middot; Metabolic 0.730 &middot; Clone 0.448</div>
        </div>
      </div>

      <!-- Controls Bar -->
      <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm space-y-4">
        <div class="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div class="flex flex-wrap items-center gap-3">
            <label for="bw-record-select" class="text-xs font-semibold uppercase tracking-wider text-slate-600">PhysioNet CTU-UHB Record:</label>
            <select id="bw-record-select" class="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900"></select>
            <label for="bw-overlay-select" class="text-xs font-semibold uppercase tracking-wider text-slate-600 ml-1">Compare Overlay:</label>
            <select id="bw-overlay-select" class="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900">
              <option value="none">None</option>
            </select>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-xs font-semibold uppercase tracking-wider text-slate-500 mr-1">Signals:</span>
            <label class="metric-chip cursor-pointer"><input type="checkbox" class="sr-only bw-metric-cb" value="f7_lyap" checked /><span class="inline-block px-2.5 py-1 rounded-md border border-slate-300 text-xs font-medium">Face 7 (f7_lyap)</span></label>
            <label class="metric-chip cursor-pointer"><input type="checkbox" class="sr-only bw-metric-cb" value="tl" checked /><span class="inline-block px-2.5 py-1 rounded-md border border-slate-300 text-xs font-medium">Timeline (tl)</span></label>
            <label class="metric-chip cursor-pointer"><input type="checkbox" class="sr-only bw-metric-cb" value="brth" /><span class="inline-block px-2.5 py-1 rounded-md border border-slate-300 text-xs font-medium">Breathing (Brth)</span></label>
            <label class="metric-chip cursor-pointer"><input type="checkbox" class="sr-only bw-metric-cb" value="pac_fa" /><span class="inline-block px-2.5 py-1 rounded-md border border-slate-300 text-xs font-medium">UC→FHR PAC</span></label>
            <label class="metric-chip cursor-pointer"><input type="checkbox" class="sr-only bw-metric-cb" value="spnr12" /><span class="inline-block px-2.5 py-1 rounded-md border border-slate-300 text-xs font-medium">Pillar 12 (SpNR12)</span></label>
          </div>
        </div>

        <!-- Scrubber Slider -->
        <div class="pt-3 border-t border-slate-100">
          <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-2">
            <label for="bw-scrubber" class="text-xs font-semibold text-slate-700">Rolling Window Inspector (<span id="bw-scrub-time" class="font-mono text-slate-900">--</span>)</label>
            <span id="bw-scrub-zone" class="inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-slate-100 text-slate-700">--</span>
          </div>
          <input id="bw-scrubber" type="range" min="0" max="10" value="0" class="w-full accent-slate-900 cursor-pointer" />
          <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 mt-3 text-center">
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">f7_lyap</div>
              <div id="win-f7" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">Timeline (tl)</div>
              <div id="win-tl" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">Brth</div>
              <div id="win-brth" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">UC→FHR PAC</div>
              <div id="win-pac" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">SpNR12</div>
              <div id="win-spnr" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
            <div class="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div class="text-[11px] text-slate-500">Rigid Flag</div>
              <div id="win-rigid" class="text-sm font-mono font-bold text-slate-900">--</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Trajectory Chart + Localization Chart -->
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div class="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="flex items-center justify-between mb-3">
            <div>
              <h2 class="text-base font-bold text-slate-900">Continuous Rolling Labor Trajectory (Minutes Before Birth)</h2>
              <p class="text-xs text-slate-500">Computed live via <code>stream_labor_trajectory</code> on 4 Hz PhysioNet WFDB (FHR, UC) recordings</p>
            </div>
          </div>
          <div class="relative h-80">
            <canvas id="bw-traj-chart"></canvas>
          </div>
        </div>

        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-col justify-between">
          <div>
            <h2 class="text-base font-bold text-slate-900">Pass 339A Physiological Localization</h2>
            <p class="text-xs text-slate-500 mb-3">Face 7 (<code>f7_lyap</code>) AUROC across labor windows (n = 89 CTU-UHB)</p>
            <div class="relative h-64">
              <canvas id="bw-loc-chart"></canvas>
            </div>
          </div>
          <p class="text-xs text-slate-600 mt-3 pt-3 border-t border-slate-100">Null in early labor (<code>T-64..-32m</code>: 0.457 / 0.476), then activates sharply at <code>T-32..-16m</code> (Metabolic <strong>0.740</strong>, p = 0.00519) into the Stage 2 Snap (<code>T-16..0m</code>: <strong>0.719</strong>).</p>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: HELSINKI NICU EDF EEG (PASS 340) ==================== -->
    <section id="panel-nicu" class="hidden space-y-6">
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Cohort &amp; Reader</div>
          <div class="text-xl font-bold text-slate-900 mt-1">12 NICU Neonates</div>
          <div class="text-xs text-slate-600 mt-1">Helsinki 19-ch clinical EDF (Zenodo 2547147) &middot; 36 Sz vs 36 Held-Out Bg</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Lead: Face 6 Spatial Coh</div>
          <div class="text-xl font-bold text-emerald-700 mt-1">AUROC 0.774</div>
          <div class="text-xs text-slate-600 mt-1">p = 5.57e-05 &middot; Clone 0.416 &middot; 11/12 paired (p = 9.77e-04)</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Pillar 12 (SpNR12)</div>
          <div class="text-xl font-bold text-indigo-700 mt-1">AUROC 0.743</div>
          <div class="text-xs text-slate-600 mt-1">p = 3.82e-04 &middot; Clone 0.556 &middot; 9/12 paired (p = 6.84e-03)</div>
        </div>
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div class="text-xs font-medium text-slate-500 uppercase tracking-wider">Pillar 9 (Bispectrum Im)</div>
          <div class="text-xl font-bold text-violet-700 mt-1">AUROC 0.731</div>
          <div class="text-xs text-slate-600 mt-1">p = 7.74e-04 &middot; Clone 0.458 &middot; NL Gap +0.273</div>
        </div>
      </div>

      <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div class="flex flex-wrap items-center gap-3">
          <label for="nicu-metric-select" class="text-xs font-semibold uppercase tracking-wider text-slate-600">Inspect Watchmaker v9.2 Probe:</label>
          <select id="nicu-metric-select" class="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-900">
            <option value="wc_face6_spatial_coh">Face 6 Spatial Coherence (AUROC 0.774 vs Clone 0.416)</option>
            <option value="spnr12">Pillar 12 Sparse Non-Reciprocity (AUROC 0.743 vs Clone 0.556)</option>
            <option value="p9_bisp">Pillar 9 Resonant Bispectrum (AUROC 0.731 vs Clone 0.458)</option>
            <option value="p7_pac">Pillar 7 Directed PAC (AUROC 0.688 vs Clone 0.593)</option>
          </select>
        </div>
        <div id="nicu-metric-badge" class="text-xs font-semibold text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-full px-3 py-1">--</div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <h2 class="text-base font-bold text-slate-900">Paired Within-Neonate Shift (Seizure vs. Held-Out Calm Baseline)</h2>
          <p class="text-xs text-slate-500 mb-3">Each neonate's own first 3 calm windows build the Whole-Clock baseline; evaluated on 3 consensus seizure vs 3 held-out calm windows.</p>
          <div class="relative h-80">
            <canvas id="nicu-paired-chart"></canvas>
          </div>
        </div>

        <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <h2 class="text-base font-bold text-slate-900">Real Signal vs. Spectral Clone Null AUROC (Pass 340)</h2>
          <p class="text-xs text-slate-500 mb-3">Endpoint-bridged phase-randomized clones preserve exact power spectrum &amp; cross-correlation while destroying nonlinear time-irreversibility.</p>
          <div class="relative h-80">
            <canvas id="nicu-clone-chart"></canvas>
          </div>
        </div>
      </div>

      <!-- Per-neonate table -->
      <div class="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div class="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
          <h3 class="text-sm font-bold text-slate-900">Per-Neonate Clinical EDF Readouts (n = 12)</h3>
          <span class="text-xs text-slate-500">All 12 files parsed via zero-dependency <code>load_edf_record</code></span>
        </div>
        <div class="overflow-x-auto">
          <table class="min-w-full divide-y divide-slate-200 text-xs sm:text-sm">
            <thead class="bg-slate-50 text-slate-600 font-semibold">
              <tr>
                <th class="px-4 py-2.5 text-left">Neonate EDF</th>
                <th class="px-4 py-2.5 text-right">Baseline (Real)</th>
                <th class="px-4 py-2.5 text-right">Seizure (Real)</th>
                <th class="px-4 py-2.5 text-right">Shift (Sz &minus; Bg)</th>
                <th class="px-4 py-2.5 text-right">Clone Shift</th>
                <th class="px-4 py-2.5 text-center">Direction</th>
              </tr>
            </thead>
            <tbody id="nicu-table-body" class="divide-y divide-slate-100 bg-white"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: FULL BENCHMARK MATRIX ==================== -->
    <section id="panel-matrix" class="hidden space-y-6">
      <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 class="text-base font-bold text-slate-900">Womb-to-Birth-to-NICU Clone-Null-Proofed Benchmark Matrix (Passes 331–340)</h2>
          <p class="text-xs text-slate-500">Zero training, zero fitted weights, zero clinical fine-tuning &mdash; pure Watchmaker v9.2 Whole-Clock invariants.</p>
        </div>
        <div class="flex flex-wrap gap-2">
          <button type="button" class="filter-btn px-3 py-1.5 text-xs font-medium rounded-lg border" data-filter="all" data-active="true">All Benchmarks (5)</button>
          <button type="button" class="filter-btn px-3 py-1.5 text-xs font-medium rounded-lg border" data-filter="nonlinear" data-active="false">Nonlinear Verified (4)</button>
          <button type="button" class="filter-btn px-3 py-1.5 text-xs font-medium rounded-lg border" data-filter="null_control" data-active="false">Honest Null Control (1)</button>
        </div>
      </div>

      <div class="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
        <div class="relative h-72">
          <canvas id="matrix-chart"></canvas>
        </div>
      </div>

      <div class="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div class="overflow-x-auto">
          <table class="min-w-full divide-y divide-slate-200 text-xs sm:text-sm">
            <thead class="bg-slate-50 text-slate-600 font-semibold">
              <tr>
                <th class="px-4 py-3 text-left">Stage &amp; Benchmark</th>
                <th class="px-4 py-3 text-left">Dataset &amp; Cohort</th>
                <th class="px-4 py-3 text-left">Watchmaker v9.2 Invariant</th>
                <th class="px-4 py-3 text-right">Real AUROC</th>
                <th class="px-4 py-3 text-right">Spectral Clone</th>
                <th class="px-4 py-3 text-center">Status</th>
              </tr>
            </thead>
            <tbody id="matrix-table-body" class="divide-y divide-slate-100 bg-white"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 4: JSON LOADER & REPRODUCIBILITY CLI ==================== -->
    <section id="panel-repro" class="hidden space-y-6">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <!-- Upload JSON -->
        <div class="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div>
            <h2 class="text-base font-bold text-slate-900">Load Your Own Guardian-Angel JSON Output</h2>
            <p class="text-xs text-slate-600 mt-1">Drop or select any JSON produced by <code>watchmaker_guardian_angel_v03.py --out-json</code> or <code>reproduce_guardian_angel_benchmarks.py --export-trajectories --out-json</code> to inspect its trajectory interactively in Tab 1 (runs 100% locally in your browser).</p>
          </div>
          <label for="json-file-input" class="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-xl p-6 cursor-pointer hover:border-slate-500 hover:bg-slate-50 transition-colors">
            <span class="text-sm font-semibold text-slate-800">Choose a Guardian-Angel <code>.json</code> file</span>
            <span class="text-xs text-slate-500 mt-1">Supports single-record or multi-record trajectory exports</span>
            <input id="json-file-input" type="file" accept=".json,application/json" class="sr-only" />
          </label>
          <div id="json-upload-status" class="text-xs text-slate-600 bg-slate-50 rounded-lg p-3 border border-slate-200">No custom file loaded yet. Currently displaying 6 verified live PhysioNet CTU-UHB deliveries.</div>
        </div>

        <!-- Copyable CLI Commands -->
        <div class="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div>
            <h2 class="text-base font-bold text-slate-900">One-Command PhysioNet &amp; Zenodo Reproducibility</h2>
            <p class="text-xs text-slate-600 mt-1">Zero external dependencies beyond <code>numpy</code> and <code>scipy</code>. Clone <code>hugstr33s-art/watchmaker-time-irreversibility</code> and run:</p>
          </div>
          <div id="cli-commands-list" class="space-y-3"></div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const EMBEDDED_DATA = __EMBEDDED_DATA_JSON__;

    const BENCHMARKS = [
      {
        id: 'birth_watch',
        category: 'nonlinear',
        stage: 'Birth-Watch (Intrapartum Acidemia)',
        dataset: 'PhysioNet ctu-uhb-ctgdb (n = 89: 39 severe pH <= 7.05 [15 metabolic] vs 50 healthy pH >= 7.30)',
        signal: 'Two-Stage Index (Face 7 f7_lyap + Timeline + PAC/Brth)',
        realAuroc: 0.750,
        cloneAuroc: 0.448,
        detail: 'p = 5.65e-05 | Metabolic 0.730 (p = 0.0074)',
        status: 'Nonlinear Verified'
      },
      {
        id: 'womb_arr',
        category: 'nonlinear',
        stage: 'Womb-Arrhythmia (In-Utero Fetal ECG)',
        dataset: 'PhysioNet nifeadb (all n = 26: 12 ARR vs 14 NR, raw 5-ch chest+abdominal ECG)',
        signal: 'Multi-Window (8x2s) Pillar 8 (iKPZ), zero fetal-QRS extraction',
        realAuroc: 0.747,
        cloneAuroc: 0.529,
        detail: 'p = 0.0349 | K = 5 clone 0.529 ± 0.092',
        status: 'Nonlinear Verified'
      },
      {
        id: 'nicu_eeg',
        category: 'nonlinear',
        stage: 'NICU Neonatal EEG Seizures (Pass 340)',
        dataset: 'Helsinki Univ. Hospital EDF (Zenodo 2547147, n = 12 neonates, 36 consensus sz vs 36 held-out bg)',
        signal: 'Face 6 spatial_coh (+ Pillar 12 spnr12 0.743, Pillar 9 bisp_im 0.731)',
        realAuroc: 0.774,
        cloneAuroc: 0.416,
        detail: 'p = 5.57e-05 | 11/12 paired neonates (Wilcoxon p = 9.77e-04)',
        status: 'Nonlinear Verified'
      },
      {
        id: 'nicu_cardio',
        category: 'nonlinear',
        stage: 'NICU-Watch Cardiorespiratory & Apnea',
        dataset: 'Preterm NICU PICSDB & Sleep Apnea (Passes 331–333)',
        signal: 'Pillar 7 Directed PAC (pac_innov)',
        realAuroc: 0.900,
        cloneAuroc: 0.500,
        detail: 'Dropped on 10/10 preterm NICU infants & 3/3 borderline apnea patients',
        status: 'Nonlinear Verified (Direction)'
      },
      {
        id: 'sufhsdb_null',
        category: 'null_control',
        stage: 'Honest Null Control (Fetal PCG Maturation)',
        dataset: 'PhysioNet sufhsdb (n = 108 WAVs: 23 preterm <= 34w vs 59 full-term >= 38w, Pass 338B)',
        signal: 'Pillar 11 Spectral Chirp (Chrp11)',
        realAuroc: 0.695,
        cloneAuroc: 0.681,
        detail: 'Linear spectral match — transparently excluded from nonlinear claims',
        status: 'Honest Linear Null'
      }
    ];

    const CLI_COMMANDS = [
      {
        label: '1. Verify Guardian-Angel v0.3 Self-Test (EDF+ + WFDB + Tri-Mode)',
        cmd: 'python3 research/guardian_angel_perinatal/watchmaker_guardian_angel_v03.py --self-test'
      },
      {
        label: '2. Quick PhysioNet Reproduction (~60s on real CTU-UHB + NIFEADB)',
        cmd: 'python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite quick --clones 2 --export-trajectories --out-json quick_repro.json'
      },
      {
        label: '3. Full Pass 336-340 Reproduction (CTU-UHB + NIFEADB + Helsinki EDF)',
        cmd: 'python3 research/guardian_angel_perinatal/reproduce_guardian_angel_benchmarks.py --suite all --clones 5 --out-json full_repro.json'
      },
      {
        label: '4. Regenerate Interactive HTML Report from Your Own JSON',
        cmd: 'python3 research/guardian_angel_perinatal/generate_trajectory_report.py --repro-json quick_repro.json --out-html my_trajectory_report.html'
      }
    ];

    const METRIC_META = {
      f7_lyap: { label: 'Face 7 Recurrence Lyapunov (f7_lyap)', color: '#dc2626' },
      tl:      { label: 'Timeline Compass (tl)', color: '#2563eb' },
      brth:    { label: 'Breathing Flux (Brth)', color: '#059669' },
      pac_fa:  { label: 'UC → FHR PAC Alignment', color: '#d97706' },
      spnr12:  { label: 'Pillar 12 Sparse Non-Reciprocity (SpNR12)', color: '#7c3aed' }
    };

    const state = {
      activeTab: 'birth',
      trajectories: EMBEDDED_DATA.trajectories || {},
      selectedRec: null,
      overlayRec: 'none',
      activeMetrics: new Set(['f7_lyap', 'tl']),
      scrubIdx: 0,
      nicuMetric: 'wc_face6_spatial_coh',
      matrixFilter: 'all',
      charts: {}
    };

    function showToast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.classList.remove('hidden');
      clearTimeout(showToast._t);
      showToast._t = setTimeout(() => el.classList.add('hidden'), 2600);
    }

    function fmtNum(v, d = 4) {
      if (v === null || v === undefined || Number.isNaN(Number(v))) return '--';
      return Number(v).toFixed(d);
    }

    function populateRecordSelectors() {
      const recSel = document.getElementById('bw-record-select');
      const ovSel = document.getElementById('bw-overlay-select');
      const keys = Object.keys(state.trajectories);
      recSel.innerHTML = '';
      ovSel.innerHTML = '<option value="none">None</option>';

      keys.forEach((k) => {
        const item = state.trajectories[k];
        const tag = item.strict_metabolic ? 'STRICT METABOLIC' : (item.label === 'acidemic' ? 'SEVERE ACIDEMIC' : 'HEALTHY');
        const phTxt = item.pH != null ? `pH ${item.pH}` : 'pH n/a';
        const bdTxt = item.BDecf != null ? `, BDecf ${item.BDecf}` : '';
        const text = `Record ${k} (${tag} — ${phTxt}${bdTxt})`;

        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = text;
        recSel.appendChild(opt);

        const opt2 = document.createElement('option');
        opt2.value = k;
        opt2.textContent = `Compare: ${k} (${tag})`;
        ovSel.appendChild(opt2);
      });

      if (!state.selectedRec || !state.trajectories[state.selectedRec]) {
        state.selectedRec = keys.includes('1071') ? '1071' : keys[0];
      }
      recSel.value = state.selectedRec;
      ovSel.value = state.overlayRec;
    }

    function renderBirthWatch() {
      const item = state.trajectories[state.selectedRec];
      if (!item || !Array.isArray(item.trajectory) || item.trajectory.length === 0) return;

      const traj = item.trajectory;
      const scrubber = document.getElementById('bw-scrubber');
      scrubber.max = String(Math.max(0, traj.length - 1));
      if (state.scrubIdx >= traj.length) state.scrubIdx = traj.length - 1;
      scrubber.value = String(state.scrubIdx);

      // KPIs
      const badge = item.strict_metabolic ? 'Strict Metabolic Acidemia' : (item.label === 'acidemic' ? 'Severe Acidemia' : 'Healthy Control');
      document.getElementById('bw-kpi-rec').textContent = `CTU-UHB #${item.record}`;
      document.getElementById('bw-kpi-clin').textContent = `${badge} · pH ${item.pH ?? '--'} · BDecf ${item.BDecf ?? '--'}`;
      document.getElementById('bw-kpi-score').textContent = `${item.score >= 0 ? '+' : ''}${fmtNum(item.score, 4)}`;
      document.getElementById('bw-kpi-clone').textContent = `Spectral Clone Mean: ${item.clone_score != null ? fmtNum(item.clone_score, 4) : '--'}`;
      document.getElementById('bw-kpi-phase').textContent = item.phase || 'N/A';
      document.getElementById('bw-kpi-dur').textContent = `Duration: ${item.duration_min != null ? Number(item.duration_min).toFixed(1) + ' min' : '--'} (${traj.length} rolling steps)`;

      // Scrubber window readout
      const pt = traj[state.scrubIdx];
      const mbe = Number(pt.min_before_end);
      document.getElementById('bw-scrub-time').textContent = `T - ${mbe.toFixed(1)} min before birth (step ${state.scrubIdx + 1}/${traj.length})`;
      const zoneEl = document.getElementById('bw-scrub-zone');
      if (mbe <= 16) {
        zoneEl.textContent = 'Stage 2 Snap Window (T-16..0m)';
        zoneEl.className = 'inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-rose-100 text-rose-800';
      } else if (mbe <= 32) {
        zoneEl.textContent = 'Stage 1 Rigidification Lead (T-32..-16m)';
        zoneEl.className = 'inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-amber-100 text-amber-800';
      } else {
        zoneEl.textContent = 'Early Labor Baseline (T > 32m)';
        zoneEl.className = 'inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-slate-100 text-slate-700';
      }

      document.getElementById('win-f7').textContent = fmtNum(pt.f7_lyap, 4);
      document.getElementById('win-tl').textContent = fmtNum(pt.tl, 4);
      document.getElementById('win-brth').textContent = fmtNum(pt.brth, 4);
      document.getElementById('win-pac').textContent = fmtNum(pt.pac_fa, 4);
      document.getElementById('win-spnr').textContent = fmtNum(pt.spnr12, 4);
      document.getElementById('win-rigid').textContent = pt.rigid_flag ? 'RIGID (1)' : 'COUPLED (0)';

      // Chart datasets
      const labels = traj.map((p) => `-${Number(p.min_before_end).toFixed(0)}m`);
      const datasets = [];
      state.activeMetrics.forEach((mk) => {
        const meta = METRIC_META[mk];
        datasets.push({
          label: `${item.record}: ${meta.label}`,
          data: traj.map((p) => p[mk]),
          borderColor: meta.color,
          backgroundColor: meta.color + '20',
          borderWidth: 2.2,
          tension: 0.25,
          pointRadius: traj.map((_, idx) => (idx === state.scrubIdx ? 6 : 2)),
          pointBackgroundColor: traj.map((_, idx) => (idx === state.scrubIdx ? '#0f172a' : meta.color))
        });
      });

      if (state.overlayRec !== 'none' && state.trajectories[state.overlayRec] && state.overlayRec !== state.selectedRec) {
        const ov = state.trajectories[state.overlayRec];
        const ovTraj = ov.trajectory || [];
        const primaryMetric = state.activeMetrics.has('f7_lyap') ? 'f7_lyap' : Array.from(state.activeMetrics)[0];
        if (primaryMetric && ovTraj.length > 0) {
          // Map overlay points to nearest min_before_end of primary
          const mapped = traj.map((p) => {
            let best = ovTraj[0], bestDist = Infinity;
            for (let i = 0; i < ovTraj.length; i++) {
              const d = Math.abs(ovTraj[i].min_before_end - p.min_before_end);
              if (d < bestDist) { bestDist = d; best = ovTraj[i]; }
            }
            return bestDist <= 4.0 ? best[primaryMetric] : null;
          });
          datasets.push({
            label: `Overlay ${ov.record} (pH ${ov.pH}): ${primaryMetric}`,
            data: mapped,
            borderColor: '#64748b',
            borderDash: [6, 4],
            borderWidth: 2,
            tension: 0.25,
            pointRadius: 1.5,
            spanGaps: true
          });
        }
      }

      const ctx = document.getElementById('bw-traj-chart').getContext('2d');
      if (state.charts.bwTraj) state.charts.bwTraj.destroy();
      state.charts.bwTraj = new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: {
            legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } }
          },
          scales: {
            x: { title: { display: true, text: 'Minutes Before Birth (T = 0)' }, grid: { color: '#f1f5f9' } },
            y: { title: { display: true, text: 'Watchmaker v9.2 Invariant Value' }, grid: { color: '#e2e8f0' } }
          }
        }
      });

      // Localization bar chart (Pass 339A verified)
      if (!state.charts.bwLoc) {
        const locCtx = document.getElementById('bw-loc-chart').getContext('2d');
        state.charts.bwLoc = new Chart(locCtx, {
          type: 'bar',
          data: {
            labels: ['T-64..-48m', 'T-48..-32m', 'T-32..-16m', 'T-16..0m'],
            datasets: [
              { label: 'All Acidemic (n=39)', data: [0.457, 0.476, 0.696, 0.678], backgroundColor: '#0f172a', borderRadius: 4 },
              { label: 'Strict Metabolic (n=15)', data: [0.457, 0.476, 0.740, 0.719], backgroundColor: '#dc2626', borderRadius: 4 },
              { label: 'Spectral Clone Null', data: [0.500, 0.500, 0.545, 0.527], backgroundColor: '#cbd5e1', borderRadius: 4 }
            ]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } } },
            scales: {
              y: { min: 0.35, max: 0.85, title: { display: true, text: 'AUROC' }, grid: { color: '#e2e8f0' } }
            }
          }
        });
      }
    }

    function renderNicu() {
      const h = EMBEDDED_DATA.helsinki;
      if (!h || !h.per_neonate) return;
      const m = state.nicuMetric;
      const sumRow = (h.summary || []).find((r) => r.metric === m);
      const badgeEl = document.getElementById('nicu-metric-badge');
      if (sumRow) {
        badgeEl.textContent = `Real AUROC ${sumRow.pooled_auroc_real.toFixed(3)} (p = ${sumRow.pooled_p_real.toExponential(2)}) · Clone ${sumRow.pooled_auroc_clone.toFixed(3)} · Paired ${sumRow.paired_agree} (Wilcoxon p = ${sumRow.paired_wilcoxon_p.toExponential(2)})`;
      }

      const neos = h.per_neonate;
      const labels = neos.map((n) => n.neonate);
      const bgVals = neos.map((n) => n.bg_real[m]);
      const szVals = neos.map((n) => n.sz_real[m]);

      const ctx1 = document.getElementById('nicu-paired-chart').getContext('2d');
      if (state.charts.nicuPaired) state.charts.nicuPaired.destroy();
      state.charts.nicuPaired = new Chart(ctx1, {
        type: 'bar',
        data: {
          labels,
          datasets: [
            { label: 'Held-Out Calm Baseline', data: bgVals, backgroundColor: '#94a3b8', borderRadius: 4 },
            { label: '3-Expert Consensus Seizure', data: szVals, backgroundColor: '#dc2626', borderRadius: 4 }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'bottom' } },
          scales: { y: { grid: { color: '#e2e8f0' } } }
        }
      });

      const topKeys = ['wc_face6_spatial_coh', 'spnr12', 'p9_bisp', 'p7_pac'];
      const topLabels = ['Face 6 Spatial Coh', 'Pillar 12 SpNR12', 'Pillar 9 Bisp Im', 'Pillar 7 PAC'];
      const topReal = topKeys.map((k) => ((h.summary || []).find((r) => r.metric === k) || {}).pooled_auroc_real || 0.5);
      const topClone = topKeys.map((k) => ((h.summary || []).find((r) => r.metric === k) || {}).pooled_auroc_clone || 0.5);

      const ctx2 = document.getElementById('nicu-clone-chart').getContext('2d');
      if (state.charts.nicuClone) state.charts.nicuClone.destroy();
      state.charts.nicuClone = new Chart(ctx2, {
        type: 'bar',
        data: {
          labels: topLabels,
          datasets: [
            { label: 'Real 19-ch Clinical EDF AUROC', data: topReal, backgroundColor: '#059669', borderRadius: 4 },
            { label: 'Endpoint-Bridged Spectral Clone Null', data: topClone, backgroundColor: '#cbd5e1', borderRadius: 4 }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'bottom' } },
          scales: { y: { min: 0.3, max: 0.9, title: { display: true, text: 'Pooled Window AUROC (n=72)' } } }
        }
      });

      const tbody = document.getElementById('nicu-table-body');
      tbody.innerHTML = '';
      neos.forEach((n) => {
        const bg = n.bg_real[m];
        const sz = n.sz_real[m];
        const diff = sz - bg;
        const cdiff = n.sz_clone[m] - n.bg_clone[m];
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="px-4 py-2 font-mono font-semibold text-slate-900">${n.neonate}.edf</td>
          <td class="px-4 py-2 text-right font-mono text-slate-600">${fmtNum(bg, 4)}</td>
          <td class="px-4 py-2 text-right font-mono text-slate-900 font-semibold">${fmtNum(sz, 4)}</td>
          <td class="px-4 py-2 text-right font-mono font-bold ${diff > 0 ? 'text-emerald-700' : 'text-rose-600'}">${diff >= 0 ? '+' : ''}${fmtNum(diff, 4)}</td>
          <td class="px-4 py-2 text-right font-mono text-slate-500">${cdiff >= 0 ? '+' : ''}${fmtNum(cdiff, 4)}</td>
          <td class="px-4 py-2 text-center">
            <span class="inline-flex items-center rounded-full px-2 py-0.5 text-[11px] font-semibold ${diff > 0 ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'}">${diff > 0 ? 'UP (Match)' : 'DOWN'}</span>
          </td>`;
        tbody.appendChild(tr);
      });
    }

    function renderMatrix() {
      const items = BENCHMARKS.filter((b) => state.matrixFilter === 'all' || b.category === state.matrixFilter);
      const ctx = document.getElementById('matrix-chart').getContext('2d');
      if (state.charts.matrix) state.charts.matrix.destroy();
      state.charts.matrix = new Chart(ctx, {
        type: 'bar',
        data: {
          labels: items.map((b) => b.stage.split('(')[0].trim()),
          datasets: [
            { label: 'Real Clinical Signal AUROC', data: items.map((b) => b.realAuroc), backgroundColor: items.map((b) => b.category === 'null_control' ? '#f59e0b' : '#0f172a'), borderRadius: 4 },
            { label: 'Spectral Clone Null AUROC', data: items.map((b) => b.cloneAuroc), backgroundColor: '#cbd5e1', borderRadius: 4 }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'bottom' } },
          scales: { y: { min: 0.3, max: 1.0, title: { display: true, text: 'AUROC (or Directional Detection)' } } }
        }
      });

      const tbody = document.getElementById('matrix-table-body');
      tbody.innerHTML = '';
      items.forEach((b) => {
        const badgeCls = b.category === 'null_control'
          ? 'bg-amber-50 text-amber-800 border border-amber-200'
          : 'bg-emerald-50 text-emerald-700 border border-emerald-200';
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="px-4 py-3 font-semibold text-slate-900">${b.stage}</td>
          <td class="px-4 py-3 text-slate-600">${b.dataset}</td>
          <td class="px-4 py-3 text-slate-700"><div>${b.signal}</div><div class="text-[11px] text-slate-500 mt-0.5">${b.detail}</div></td>
          <td class="px-4 py-3 text-right font-mono font-bold text-slate-900">${b.id === 'nicu_cardio' ? '10/10 + 3/3' : b.realAuroc.toFixed(3)}</td>
          <td class="px-4 py-3 text-right font-mono text-slate-600">${b.id === 'nicu_cardio' ? 'Phase Clone' : b.cloneAuroc.toFixed(3)}</td>
          <td class="px-4 py-3 text-center"><span class="inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${badgeCls}">${b.status}</span></td>`;
        tbody.appendChild(tr);
      });
    }

    function renderCliCommands() {
      const container = document.getElementById('cli-commands-list');
      container.innerHTML = '';
      CLI_COMMANDS.forEach((c) => {
        const box = document.createElement('div');
        box.className = 'rounded-lg border border-slate-200 bg-slate-50 p-3';
        box.innerHTML = `
          <div class="flex items-center justify-between gap-2 mb-1.5">
            <span class="text-xs font-semibold text-slate-800">${c.label}</span>
            <button type="button" class="copy-cmd-btn rounded-md bg-white border border-slate-300 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100">Copy</button>
          </div>
          <pre class="text-[11px] font-mono text-slate-800 overflow-x-auto whitespace-pre-wrap break-all">${c.cmd}</pre>`;
        box.querySelector('.copy-cmd-btn').addEventListener('click', () => {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(c.cmd).then(() => showToast('Copied command to clipboard')).catch(() => fallbackCopy(c.cmd));
          } else {
            fallbackCopy(c.cmd);
          }
        });
        container.appendChild(box);
      });
    }

    function fallbackCopy(text) {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); showToast('Copied command to clipboard'); } catch (e) { showToast('Copy failed — select manually'); }
      document.body.removeChild(ta);
    }

    function switchTab(tab) {
      state.activeTab = tab;
      ['birth', 'nicu', 'matrix', 'repro'].forEach((t) => {
        document.getElementById(`panel-${t}`).classList.toggle('hidden', t !== tab);
        document.getElementById(`tab-btn-${t}`).setAttribute('aria-selected', String(t === tab));
      });
      if (tab === 'birth') renderBirthWatch();
      if (tab === 'nicu') renderNicu();
      if (tab === 'matrix') renderMatrix();
    }

    // Event bindings
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    document.getElementById('bw-record-select').addEventListener('change', (e) => {
      state.selectedRec = e.target.value;
      state.scrubIdx = 0;
      renderBirthWatch();
    });

    document.getElementById('bw-overlay-select').addEventListener('change', (e) => {
      state.overlayRec = e.target.value;
      renderBirthWatch();
    });

    document.querySelectorAll('.bw-metric-cb').forEach((cb) => {
      cb.addEventListener('change', () => {
        if (cb.checked) state.activeMetrics.add(cb.value);
        else if (state.activeMetrics.size > 1) state.activeMetrics.delete(cb.value);
        else cb.checked = true;
        renderBirthWatch();
      });
    });

    document.getElementById('bw-scrubber').addEventListener('input', (e) => {
      state.scrubIdx = Number(e.target.value);
      renderBirthWatch();
    });

    document.getElementById('nicu-metric-select').addEventListener('change', (e) => {
      state.nicuMetric = e.target.value;
      renderNicu();
    });

    document.querySelectorAll('.filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.matrixFilter = btn.dataset.filter;
        document.querySelectorAll('.filter-btn').forEach((b) => b.setAttribute('data-active', String(b === btn)));
        renderMatrix();
      });
    });

    document.getElementById('json-file-input').addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          let added = 0;
          if (parsed.suites && parsed.suites.birth_watch && parsed.suites.birth_watch.trajectories) {
            Object.entries(parsed.suites.birth_watch.trajectories).forEach(([k, v]) => {
              state.trajectories[k] = v;
              added++;
            });
          } else if (parsed.result && Array.isArray(parsed.result.trajectory)) {
            const rid = parsed.record || file.name.replace(/\.json$/i, '');
            const meta = parsed.meta || {};
            const ph = meta.pH != null ? Number(meta.pH) : null;
            const bdecf = meta.BDecf != null ? Number(meta.BDecf) : null;
            state.trajectories[rid] = {
              record: rid,
              pH: ph,
              BDecf: bdecf,
              label: (ph != null && ph <= 7.05) ? 'acidemic' : 'healthy',
              strict_metabolic: (ph != null && ph <= 7.05 && bdecf != null && bdecf >= 12.0),
              score: parsed.primary_score,
              clone_score: (parsed.clone_null || {}).score_mean ?? null,
              phase: ((parsed.result || {}).two_stage_summary || {}).phase || 'CUSTOM',
              duration_min: parsed.result.duration_min,
              trajectory: parsed.result.trajectory
            };
            state.selectedRec = rid;
            added = 1;
          }
          if (added > 0) {
            populateRecordSelectors();
            document.getElementById('json-upload-status').textContent = `Loaded ${added} trajectory record(s) from ${file.name}. Switched to Tab 1.`;
            showToast(`Loaded ${added} trajectory record(s)`);
            switchTab('birth');
          } else {
            document.getElementById('json-upload-status').textContent = `No trajectory arrays found in ${file.name}. Ensure it was exported with --out-json (birth_watch) or --export-trajectories.`;
          }
        } catch (err) {
          document.getElementById('json-upload-status').textContent = `JSON parse error: ${err.message}`;
        }
      };
      reader.readAsText(file);
    });

    // Init
    populateRecordSelectors();
    renderCliCommands();
    renderBirthWatch();
  </script>
</body>
</html>
"""


def build_report(repro_json=None, single_jsons=None, helsinki_json=None, out_html="Guardian_Angel_v03_Trajectory_Explorer.html"):
    trajectories = {}
    if repro_json and os.path.exists(repro_json):
        with open(repro_json) as f:
            d = json.load(f)
        raw_t = (d.get("suites") or {}).get("birth_watch", {}).get("trajectories", {})
        # Prefer clean extreme cases (pH <= 7.05 or pH >= 7.30) first, or keep all if small
        clean = {k: v for k, v in raw_t.items() if (v.get("pH") is not None and (v["pH"] <= 7.05 or v["pH"] >= 7.30))}
        trajectories.update(clean if len(clean) >= 2 else raw_t)

    for sj in (single_jsons or []):
        with open(sj) as f:
            p = json.load(f)
        if (p.get("result") or {}).get("trajectory"):
            rid = str(p.get("record") or os.path.basename(sj))
            meta = p.get("meta") or {}
            ph, bdecf = meta.get("pH"), meta.get("BDecf")
            trajectories[rid] = {
                "record": rid,
                "pH": ph,
                "BDecf": bdecf,
                "label": "acidemic" if (ph is not None and ph <= 7.05) else "healthy",
                "strict_metabolic": bool(ph is not None and ph <= 7.05 and bdecf is not None and bdecf >= 12.0),
                "score": p.get("primary_score"),
                "clone_score": (p.get("clone_null") or {}).get("score_mean"),
                "phase": ((p.get("result") or {}).get("two_stage_summary") or {}).get("phase"),
                "duration_min": (p.get("result") or {}).get("duration_min"),
                "trajectory": p["result"]["trajectory"],
            }

    helsinki = {}
    if helsinki_json and os.path.exists(helsinki_json):
        with open(helsinki_json) as f:
            h = json.load(f)
        keep_keys = ["wc_face6_spatial_coh", "spnr12", "p9_bisp", "p7_pac"]
        helsinki = {
            "n_neonates": h.get("n_neonates"),
            "n_sz_wins": h.get("n_sz_wins"),
            "n_bg_wins": h.get("n_bg_wins"),
            "summary": [r for r in h.get("summary", []) if r.get("metric") in keep_keys],
            "per_neonate": [
                {
                    "neonate": n["neonate"],
                    "sz_real": {k: n["sz_real"][k] for k in keep_keys if k in n["sz_real"]},
                    "bg_real": {k: n["bg_real"][k] for k in keep_keys if k in n["bg_real"]},
                    "sz_clone": {k: n["sz_clone"][k] for k in keep_keys if k in n["sz_clone"]},
                    "bg_clone": {k: n["bg_clone"][k] for k in keep_keys if k in n["bg_clone"]},
                }
                for n in h.get("per_neonate", [])
            ],
        }

    embedded = {"trajectories": trajectories, "helsinki": helsinki}
    html = HTML_TEMPLATE.replace("__EMBEDDED_DATA_JSON__", json.dumps(embedded))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated interactive HTML explorer -> {out_html} ({len(html):,} bytes, {len(trajectories)} trajectories, {len(helsinki.get('per_neonate', []))} neonates)")


def main():
    ap = argparse.ArgumentParser(description="Generate interactive HTML trajectory & benchmark explorer for Guardian-Angel v0.3")
    ap.add_argument("--repro-json", default=None, help="JSON from reproduce_guardian_angel_benchmarks.py --export-trajectories")
    ap.add_argument("--in-json", action="append", default=[], help="One or more JSON files from watchmaker_guardian_angel_v03.py --out-json")
    ap.add_argument("--helsinki-json", default=None, help="Optional Pass 340 Helsinki NICU EDF JSON results")
    ap.add_argument("--out-html", required=True, help="Output standalone HTML file path")
    args = ap.parse_args()
    build_report(args.repro_json, args.in_json, args.helsinki_json, args.out_html)


if __name__ == "__main__":
    main()

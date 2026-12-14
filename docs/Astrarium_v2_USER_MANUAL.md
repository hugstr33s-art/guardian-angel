# Chronostic Astrarium v1 \+ v2.2 — *Dual-12 & Hepta-Sphere (84-Clock) Pure-Math Edition*

## The Complete Expository Human & AI User Manual

**Packages / Handles:** `astrarium` (`from astrarium import Astrarium`) & `astrarium_v2` (`from astrarium_v2 import AstrariumV2`)  
**Versions:** `v1.5.1-astrarium-dual12` (12 Clocks, Full 10-Band Face 8 Shell) \+ `v2.2.0-hepta-sphere` (7 Spheres \= 84 Coupled Clocks)  
**Platforms:** Multi-Platform Sealed Native Binaries — Linux Python 3.11 (`.so`) & Windows Python 3.12 (`.pyd`)  
**Dependencies:** `numpy` \+ `scipy` ONLY (zero PyTorch, zero TensorFlow, zero neural networks, zero learned weights, zero RNG)  
**Creators:** **Christopher Daniel Kelley**, **Soren**, and **Kestrel**

*(Named after Giovanni Dondi's 1364 master astrarium—combining an orrery, armillary sphere, astrolabe, and chronometer in one geared machine—and "Chronostic": time-discerning / reading the arrow of time.)*

---

## 1\. What Is Inside This Multi-Platform Package?

- `watchmaker_v92_core` (`.so` / `.pyd`) — Sealed native C-compiled Watchmaker v9.2 core engine (Face 8 Abelian Monoid \+ 12 Pure-Math Pillars).  
- `astrarium` (`.so` / `.pyd`) — **Chronostic Astrarium v1 (`v1.5.1`)**: 12 coupled clocks (4 parallel `(Past, Present, Future)` triads) inside a causal Outer Shell Gear on \$S^{15}\$, now exposing the **full 10-band Face 8 Shell surface** at zero extra compute cost.  
- `astrarium_v2` (`.so` / `.pyd`) — **Chronostic Astrarium v2.2 (`v2.2.0-hepta-sphere`)**: **7 Spheres \= 84 coupled clocks** (1 Central `Core` Sphere \+ 6 Octahedral Satellite Spheres `+X, -X, +Y, -Y, +Z, -Z`) merged inside **ONE Grand Outer Shell** (`~1 ms` Face 8 monoid merge).  
- `watchmaker_mcp_server.py` — Zero-dependency stdio JSON-RPC 2.0 MCP server exposing all **v1, v2.2 Hepta-Sphere, and legacy v9.2** tools to AI agents.  
- `wm_compact.py` — Lightweight signal loader (`.npy`, `.npz`, `.csv`, `.txt`) and single-window probe helper.  
- `quickstart_verify.py` — Standalone verification for both v1 (10-band) and v2.2 (84-clock Hepta-Sphere).  
- `Astrarium_v2_USER_MANUAL.md` — This manual.

---

## 2\. Chronostic Astrarium v1 (`v1.5.1` — 12 Coupled Clocks \+ Full 10-Band Face 8 Shell)

### Architecture (\~95 ms per 12-Clock Causal Tick, `< 1 µs` Scrubbing)

On every causal tick \$t\$ (strictly \$\\le t\$, zero lookahead), **12 pure-math v9.2 clocks** advance simultaneously across **4 parallel `(Past, Present, Future)` triads**:

- **`RG1_Signed` (\$1\\times\$) & `RG2_Signed` (\$2\\times\$ \$\\mathcal{T}\$-equivariant coarse-grained):** Local bursts, mesoscale waves, and slow-manifold drift.  
- **`RG1_Energy` (\$1\\times\$) & `RG2_Energy` (\$2\\times\$):** Energy envelopes \$\|X \- \\text{med}(X)\|\$ catching sign-random volatility contagion invisible to signed flow.

Each clock emits its **Face 8 Algebraic State** (`~2.9 ms`), merged via Face 8's pure-math abelian monoid into unified Shell manifolds (`S_past_shell`, `S_pres_shell`, `S_fut_shell`) with causal feedback `tau(t-1)` and `S_shell(t-1)`.

### Upgraded v1.5.1 Full 10-Band Shell Surface (Zero Extra Compute)

Nothing computed by Face 8 is thrown away anymore. Every `astro.step()` and `astro.scrub_to()` call now exposes:

- **`sphere.spectrum_vs_home`** *(10-band dict)*: Departure from the calm Face 8 Home Manifold across all 10 pure-math bands: `fa_oct0`, `fa_oct1`, `fa_oct2`, `fa_mean`, `efa_oct0`, `efa_oct1`, `efa_oct2`, `efa_mean`, `pac_fa`, `flow_align`.  
- **`sphere.velocity_vs_prev`** *(10-band dict)*: Tick-to-tick causal velocity across the same 10 bands—pinpointing *which exact octave or cross-scale coupling band* broke first.

### Core Instrument Panel Fields

- **`verdict`**: Plain-English whole-sphere diagnosis with built-in pure-math false-alarm guards (`5×` Gain Ramp, `+50` DC Step, Flatline).  
- **`sphere.radius_R`** (\$R\_{12}\$): Total 12-clock departure from calm equilibrium.  
- **`sphere.tau_sphere`** (\$\\tau\_{12}\$, exact \$\\mathcal{T}\$-odd arrow of time):  
  - **`> +0.45`:** *Forward Surge / Approaching Transition*  
  - **`< -0.45`:** *Post-Event Relaxation / Ringdown*  
  - **`≈ 0`:** *Locked / Stationary*  
- **`sphere.energy_signed_ratio`** (\$E/S\$): `> 1.15×` flags *Volatility / Energy-Dominated Regime* (e.g., `6.05×` on sign-random volatility).  
- **`sphere.nonlinear_lock`**: Resonant nonlinear phase-coupling invariant separating true nonlinear ratchets from phase-scrambled linear surrogates.  
- **`sphere.geodesic_turn_deg`**: Great-circle angular turn on the 16D unit hypersphere (\$S^{15}\$); steady cruise stays near `0°–5°`, sharp regime transitions spike `18°–42°`.  
- **`astro.reset_causal_state()`**: Cleanly resets causal shell history (`_S_shell_prev`, `_tau_prev`, `_last_present_S`, `_prev_unit`) between independent A/B comparisons while preserving the cached Face 8 Home Manifold.

---

## 3\. Chronostic Astrarium v2.2 (`v2.2.0-hepta-sphere` — 7 Spheres \= 84 Coupled Clocks)

### Architecture: Centered Octahedron Inside One Grand Outer Shell

`AstrariumV2` mounts **7 independent Dual-12 Astrarium Spheres** (`7 × 12 = 84` coupled pure-math clocks) into a centered 3D octahedron:

- **`Core`**: Central reference node / hub / midline montage.  
- **6 Octahedral Satellites (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`)**: Six directional, spatial, anatomical, or subsystem views.

All 7 Spheres merge algebraically inside **ONE Grand Outer Shell** in **`~1 ms`** via Face 8's abelian monoid—giving you a unified constellation readout without ever opening the case.

### Reading `AstrariumV2` (`hepta_geometry` \+ Grand Outer Shell)

Every `v2.step(signals_by_sphere)` returns:

- **`grand_verdict`**: Constellation-level plain-English diagnosis (distinguishing core-origin shocks, directional peripheral attacks, global shifts, and false alarms).  
- **`grand_outer_shell.hepta_geometry.radial_gradient_core_minus_sat`**:  
  - **Positive (`INSIDE-OUT`):** Disturbance originates in `Core` and radiates outward to the 6 satellites.  
  - **Negative (`OUTSIDE-IN`):** Disturbance strikes the peripheral satellites first while `Core` remains calmer.  
- **`grand_outer_shell.hepta_geometry.dipole_xyz`** (`[dx, dy, dz]`): 3D octahedral dipole vector pointing directly toward the dominant axis of disturbance (`+X/-X`, `+Y/-Y`, `+Z/-Z`).  
- **Full 10-Band Constellation Spectrum**: Merged 10-band Face 8 spectrum across all 84 clocks.

### Example Real-World Mapping: 19-Channel Clinical EEG \+ Autonomic Montage (Research Prototype)

| Hepta-Sphere Node | Suggested 10-20 NICU / Pediatric EEG Mapping |
| :---- | :---- |
| **`Core`** | Central / Midline (`Cz, Fz, Pz, C3, C4`) |
| **`+X` / `-X`** | Right Temporal (`T4, F8, T6`) vs. Left Temporal (`T3, F7, T5`) |
| **`+Y` / `-Y`** | Anterior Frontal (`Fp1, Fp2, F3, F4`) vs. Posterior Occipital/Parietal (`O1, O2, P3, P4`) |
| **`+Z` / `-Z`** | Cardiorespiratory / Autonomic (`ECG, Resp`) vs. Global Cortical Mean |

---

## 4\. Quick-Start (Python & MCP)

### Python (`Astrarium` v1 \+ `AstrariumV2`)

```py
from astrarium import Astrarium
from astrarium_v2 import AstrariumV2

# --- v1 (12 Clocks, Full 10-Band Face 8 Shell) ---
astro = Astrarium()
astro.set_baseline(["calm_0.npy", "calm_1.npy"], label="home")
fr = astro.step("live_window.npy", label="live")
print(fr["verdict"], fr["sphere"]["spectrum_vs_home"])
astro.reset_causal_state()

# --- v2.2 (7 Spheres = 84 Coupled Clocks) ---
v2 = AstrariumV2()
v2.set_baselines({name: [calm_a[name], calm_b[name]] for name in v2.sphere_names})
out = v2.step(live_dict, label="tick_1")
geom = out["grand_outer_shell"]["hepta_geometry"]
print(out["grand_verdict"], "radial:", geom["radial_gradient_core_minus_sat"], "dipole:", geom["dipole_xyz"])
```

### MCP Server (`watchmaker_mcp_server.py` — `v2.2.0-hepta-sphere`)

Point any MCP client at `python watchmaker_mcp_server.py` (stdio JSON-RPC 2.0):

- **Onboarding & Status:** `watchmaker_status`, `sphere_guide` (synced to `±0.45` on \$S^{15}\$, 10-band v1 \+ 84-clock v2.2).  
- **Astrarium v1 Tools:** `sphere_analyze_file`, `sphere_compare` (with `reset_causal_state()` \+ top 10-band deltas), `sphere_set_baseline`, `sphere_step`, `sphere_index_timeline`, `sphere_scrub`.  
- **Astrarium v2.2 Hepta-Sphere Tools:** `astrarium_v2_set_baselines`, `astrarium_v2_step`, `astrarium_v2_reset`, `astrarium_v2_analyze_montage`.  
- **Legacy v9.2 Tools:** `watchmaker_read_clock`, `watchmaker_probe_single`.

---

## 5\. Certified Guarantees (`20/20 PASS`)

- **Bit-Exact Determinism, \$\\mathbb{Z}\_2\$ (`-X`), Affine (`aX + b`), and \$S\_N\$ Channel-Permutation Invariance:** `0.00e+00`.  
- **Pathology & False-Alarm Immunity:** `1000σ` spike, `500σ` burst, dead channel, all-constant flatline, `NaN/Inf`, `5×` Gain Ramp, `+50` DC Step, `1D`, and `T=64`.  
- **Research-Prototype Notice:** Pure-math scientific & engineering instrument; not a medical device. Any clinical deployment requires formal clinical validation and regulatory clearance.
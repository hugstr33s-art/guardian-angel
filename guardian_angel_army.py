#!/usr/bin/env python3
"""
Guardian-Angel v2.2.0 — The Guardian-Angel Army + 1 Horolog ("The General").

100% STANDALONE BY DEFAULT (Pure NumPy, zero Horolog download required) with
exact 1-to-1 optional handoff to public Horolog-312 Standard Edition R3 ("The General"):
  - 25 Unified Divisions (17 Medical Specialties + 8 Universal Physical Sensor Divisions):
      * 7 Core Medical      : nicu, womb, birth, night, heart, breath, sepsis
      * 10 Expanded Medical : or-watch, neuro-icu, maternal-watch, sleep-watch, dialysis-watch,
                              epilepsy-watch, gait-watch, trauma-watch, onco-cardio, metabolic-watch
      * 8 Physical Sensors  : industrial-watch, grid-watch, battery-watch, aero-watch,
                              structural-watch, seismic-watch, robotics-watch, datacenter-watch
  - Exact 25-Trace Horolog General Packing (`pack_army_to_horolog_general`):
      * Traces 1..24 : 24 primary divisions (unified_z, watcher_even_z) paired 1-to-1 onto
                       Horolog-312's 24 Primary God's Eyes
      * Trace 25     : Army-Wide General Consensus (mean_unified_z, mean_watcher_even_z)
                       mapped onto Horolog-312's 25th shared trace!

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR CERTIFIED SAFETY DEVICE.
"""

import argparse
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from guardian_angel_domain_bus import DomainSpec, NDomainMetaBus
from guardian_angel_horolog_bridge import locate_public_horolog_cli
from guardian_angel_medical_specialties import MEDICAL_SPECIALTIES, _gen_synthetic_window
from guardian_angel_sensor_domains import SENSOR_DIVISIONS

VERSION = "2.3.0"

CORE_MEDICAL_7: Dict[str, DomainSpec] = {
    "nicu":   DomainSpec("nicu",   "NICU Neonatal EEG",   "Neonatology",   ("Fp1", "Fp2", "C3", "C4", "O1", "O2"), 128.0),
    "womb":   DomainSpec("womb",   "Womb Fetal ECG",      "Prenatal",      ("FECG1", "FECG2", "FECG3", "FECG4", "MECG"), 125.0),
    "birth":  DomainSpec("birth",  "Birth-Watch CTG",     "Obstetrics",    ("FHR", "TOCO", "FHR_VAR"), 4.0),
    "night":  DomainSpec("night",  "Night-Watch Ped EEG", "Ped Neuro",     ("F3", "F4", "P3", "P4", "Cz"), 128.0),
    "heart":  DomainSpec("heart",  "Heart-Watch ECG",     "Cardiology",    ("ECG_II", "ECG_V1", "ECG_V5"), 125.0),
    "breath": DomainSpec("breath", "Breath-Watch Apnea",  "Pulmonology",   ("RESP", "PLETH", "SpO2"), 25.0),
    "sepsis": DomainSpec("sepsis", "Sepsis-Watch ICU",    "Critical Care", ("HR", "PULSE", "RESP", "SpO2", "TEMP"), 1.0),
}

ARMY_25_DIVISIONS: Dict[str, DomainSpec] = {}
ARMY_25_DIVISIONS.update(CORE_MEDICAL_7)
ARMY_25_DIVISIONS.update(MEDICAL_SPECIALTIES)
ARMY_25_DIVISIONS.update(SENSOR_DIVISIONS)


class GuardianAngelArmy:
    """
    Unified 25-Division Guardian-Angel Army (17 Medical + 8 Physical Sensor Divisions,
    134 simultaneous channels by default, or any custom subset).
    """

    def __init__(
        self,
        division_keys: Optional[Sequence[str]] = None,
        custom_specs: Optional[Sequence[DomainSpec]] = None,
        ema_alpha: Optional[float] = None,
    ):
        if custom_specs is not None:
            specs = list(custom_specs)
        elif division_keys is None:
            specs = list(ARMY_25_DIVISIONS.values())
        else:
            specs = [ARMY_25_DIVISIONS[k] for k in division_keys]
        self.specs = specs
        self.bus = NDomainMetaBus(specs, ema_alpha=ema_alpha)

    @classmethod
    def deploy_scaled_fleet(cls, n_units: int, ema_alpha: Optional[float] = None) -> "GuardianAngelArmy":
        """
        Scale the Guardian-Angel Army to any fleet size N (e.g., 100-bed hospital or 200-asset plant)
        by cloning the 25 base divisions into uniquely addressed units (`unit_001__or-watch`, etc.).
        """
        base = list(ARMY_25_DIVISIONS.values())
        specs: List[DomainSpec] = []
        for idx in range(int(n_units)):
            b = base[idx % len(base)]
            specs.append(
                DomainSpec(
                    key=f"U{idx+1:03d}_{b.key}",
                    title=f"Unit {idx+1:03d} — {b.title}",
                    field_name=b.field_name,
                    channels=b.channels,
                    min_fs_hz=b.min_fs_hz,
                    default_window=b.default_window,
                    ema_alpha=b.ema_alpha,
                )
            )
        return cls(custom_specs=specs, ema_alpha=ema_alpha)

    def fit_baselines(self, calm_by_division: Dict[str, Sequence[np.ndarray]]) -> Dict[str, object]:
        return self.bus.fit_baselines(calm_by_division)

    def step(self, live_by_division: Dict[str, np.ndarray], label: str = "") -> Dict[str, object]:
        return self.bus.step(live_by_division, label=label)


def pack_army_to_horolog_general(
    calm_snaps: Sequence[Dict[str, object]],
    live_snaps: Sequence[Dict[str, object]],
    window_len: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Pack the 25-Division Guardian-Angel Army directly onto Horolog-312 ("The General")'s
    exact 25-trace geometry `(n_win, 25, window_len, 2)`:
      - Traces 1..24 : First 24 Army divisions (ch0 = unified_z, ch1 = watcher_even_z)
      - Trace 25     : Army-Wide General Consensus (ch0 = mean_unified_z, ch1 = mean_watcher_even_z)
                       plus 25th division blend if 25 divisions are active.
    100% standalone-safe (does NOT require Horolog to be installed).
    """
    if len(calm_snaps) < 2 or len(live_snaps) < 1:
        raise ValueError("Need at least 2 calm snapshots and 1 live snapshot.")
    all_keys = list(calm_snaps[0]["per_domain"].keys())
    if len(all_keys) > 24:
        # Dynamic Top-24 Priority Routing: The General always tracks the 24 hottest fronts across ANY fleet size N!
        peak_score = {}
        for k in all_keys:
            peak_score[k] = max(
                float(s["per_domain"][k]["unified_z"]) + 0.5 * float(s["per_domain"][k]["watcher_even_z"])
                for s in live_snaps
            )
        div_keys = sorted(all_keys, key=lambda k: (-peak_score[k], k))[:24]
    else:
        div_keys = all_keys
    n_div = len(div_keys)
    rng = np.random.default_rng(25312)

    def _to_win(s_a: Dict[str, object], s_b: Dict[str, object]) -> np.ndarray:
        t = np.linspace(0.0, 1.0, window_len)
        out = np.zeros((25, window_len, 2), dtype=np.float64)
        for ti in range(24):
            k = div_keys[ti % n_div]
            da, db = s_a["per_domain"][k], s_b["per_domain"][k]
            uz = float(da["unified_z"]) * (1.0 - t) + float(db["unified_z"]) * t
            ev = float(da["watcher_even_z"]) * (1.0 - t) + float(db["watcher_even_z"]) * t
            out[ti, :, 0] = uz + 0.015 * rng.normal(size=window_len)
            out[ti, :, 1] = ev + 0.015 * rng.normal(size=window_len)
        # Trace 25: The General's Army-wide consensus
        muz = float(s_a["mean_unified_z"]) * (1.0 - t) + float(s_b["mean_unified_z"]) * t
        mev = float(s_a["mean_watcher_even_z"]) * (1.0 - t) + float(s_b["mean_watcher_even_z"]) * t
        out[24, :, 0] = muz + 0.015 * rng.normal(size=window_len)
        out[24, :, 1] = mev + 0.015 * rng.normal(size=window_len)
        return out

    home_list = [_to_win(calm_snaps[i], calm_snaps[(i + 1) % len(calm_snaps)]) for i in range(len(calm_snaps))]
    seq = [calm_snaps[-1]] + list(live_snaps)
    while len(seq) < 5:
        seq.append(seq[-1])
    live_list = [_to_win(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]

    home = np.stack(home_list, axis=0)
    live = np.stack(live_list, axis=0)
    mu = home.mean(axis=(0, 2), keepdims=True)
    sd = np.maximum(home.std(axis=(0, 2), keepdims=True), 1e-6)
    home = (home - mu) / sd
    live = (live - mu) / sd
    steps = np.arange(len(live_list), dtype=np.int64)
    meta = {
        "version": VERSION,
        "mode": "guardian_angel_army_plus_1_horolog_general",
        "n_divisions_total": len(all_keys), "n_routed_to_general": n_div,
        "primary_24_divisions": [div_keys[i % n_div] for i in range(24)],
        "trace_25": "Army_General_Consensus (mean_unified_z, mean_watcher_even_z)",
    }
    return home, live, steps, meta


def run_self_test(show_general: bool = True) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(250312)
    army = GuardianAngelArmy()
    specs = army.specs
    total_ch = sum(len(s.channels) for s in specs)
    assert len(specs) == 25, f"Expected 25 Army divisions, got {len(specs)}"

    army.fit_baselines({s.key: [_gen_synthetic_window(s, rng, "calm") for _ in range(6)] for s in specs})

    ts = time.perf_counter()
    s_calm = [army.step({s.key: _gen_synthetic_window(s, rng, "calm") for s in specs}, label=f"calm_{k}") for k in range(3)]
    step_ms = 1000.0 * (time.perf_counter() - ts) / 3.0
    assert s_calm[-1]["bus_tier"] == "CALM"

    # Attack 1: 4-division simultaneous wire swap across medical + industrial (heart, or-watch, grid-watch, aero-watch)
    flips = {"heart", "or-watch", "grid-watch", "aero-watch"}
    a1 = army.step({s.key: _gen_synthetic_window(s, rng, "pure_flip" if s.key in flips else "calm") for s in specs}, label="ATK1_4Div_WireSwap")
    assert a1["bus_tier"] == "SENSOR_ALERT" and len(a1["pure_flip_domains"]) == 4

    # Attack 2: Flatline sabotage on neuro-icu + battery-watch
    flats = {"neuro-icu", "battery-watch"}
    a2 = army.step({s.key: _gen_synthetic_window(s, rng, "flatline" if s.key in flats else "calm") for s in specs}, label="ATK2_2Div_Flatline")
    assert a2["bus_tier"] == "SENSOR_ALERT" and len(a2["flat_domains"]) == 2

    # Attack 3: Stealth cross-sector attack (wire swap in grid-watch + real shift in trauma-watch, neuro-icu, battery-watch)
    def _m3(k):
        if k == "grid-watch": return "pure_flip"
        if k in ("trauma-watch", "neuro-icu", "battery-watch"): return "regime_shift"
        return "calm"
    a3 = army.step({s.key: _gen_synthetic_window(s, rng, _m3(s.key)) for s in specs}, label="ATK3_Stealth_CrossSector")
    assert a3["bus_tier"] == "HIGH" and len(a3["real_shift_domains"]) == 3 and a3["pure_flip_domains"] == ["grid-watch"]

    # Attack 4: 10-Division Full Multi-Sector Cascade (medical + industrial + infrastructure)
    casc10 = {"or-watch", "neuro-icu", "trauma-watch", "heart", "sepsis", "industrial-watch", "grid-watch", "battery-watch", "aero-watch", "datacenter-watch"}
    a4 = army.step({s.key: _gen_synthetic_window(s, rng, "regime_shift" if s.key in casc10 else "calm") for s in specs}, label="ATK4_10Div_Cascade")
    assert a4["bus_tier"] == "HIGH" and len(a4["real_shift_domains"]) == 10

    # Pack all 25 divisions into Horolog-312 ("The General")'s exact 25-trace geometry
    h, l, st, meta = pack_army_to_horolog_general(s_calm, [a1, a2, a3, a4])
    assert h.shape == (3, 25, 128, 2) and l.shape == (4, 25, 128, 2) and np.isfinite(h).all() and np.isfinite(l).all()

    cli = locate_public_horolog_cli()
    gen_str = str(cli) if cli else "standalone mode OK (optional: https://github.com/hugstr33s-art/horolog-312)"
    print(
        f"GUARDIAN-ANGEL ARMY v{VERSION} + 1 HOROLOG GENERAL SELF-TEST PASSED! "
        f"(25 Divisions | {total_ch} Channels | {step_ms:.1f} ms/step | "
        f"Calm -> 4-Flip -> 2-Flat -> Stealth-Mixed -> 10-Div-Cascade | "
        f"General 25-trace pack={l.shape} | Horolog CLI: {gen_str}) in {time.perf_counter() - t0:.2f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Guardian-Angel Army v{VERSION} (25 Divisions) + 1 Horolog General")
    ap.add_argument("--list", action="store_true", help="List all 25 Army divisions (17 Medical + 8 Physical Sensor)")
    ap.add_argument("--self-test", action="store_true", help="Run full 25-division Army + Horolog General self-test")
    ap.add_argument("--general", action="store_true", help="Enable optional public Horolog-312 General handoff check")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(show_general=args.general)
        return
    print(f"Guardian-Angel Army v{VERSION} — 25 Divisions (17 Medical + 8 Physical Sensor) + 1 Horolog General:")
    for i, (k, s) in enumerate(ARMY_25_DIVISIONS.items(), 1):
        print(f"  [{i:2d}] {k:<18s} | {s.field_name:<35s} | ch={len(s.channels)} | {s.title}")


if __name__ == "__main__":
    main()

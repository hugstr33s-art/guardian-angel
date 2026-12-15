#!/usr/bin/env python3
"""
GUARDIAN-ANGEL v1.1.0 — CHRONOSTIC ASTRARIUM v4 HELIC EDITION COMPLIANCE & 12+1 COUNCIL READER

Provides:
  1. Universal v4-compliant (12, 7, 128, 2) vertex-seat adapters for all Guardian-Angel
     Tier-1 organ sub-parts (Night-Watch, Heart-Watch, Breath-Watch, Sepsis-Watch, Birth-Watch).
  2. Exact 12 + 1 v4 Helic Edition Regular Grouping:
       - 12 complete Guardian Angels (4 families x 3 Angels x 4 organs = 48 organ monitors, 5,040 clocks)
       - + 1 Chronostic Astrarium v4 — Helic Edition (4 Members x 12 Vertices x 7 Seats = 4,032 clocks)
       - Exact 1-to-1 geometry: each of the 4 tetrahedral Members (A=Static, B=Adaptive, C=Hybrid,
         D=Asym Apex) mounts its 3 Angels x 4 Organs = 12 icosahedral vertices (V01..V12).
  3. Full continuous-history v4 Field Decoder + Unintended Artifact Auditor:
       - inner_motion.turn_deg, velocity_vs_prev.fa_mean, pole-safe normalized spin
         (||oriented_area_xyz|| / sum(unmerged_magnitude)), by_separation (same_vertex vs opposite),
         5-neighbor 512-angle 2D FFT chiral wave |+1 - -1| & quadrupole (+2 + -2), 6 tetrahedral
         contact_ends (AB..AD), inverse_pair pole proximity, and per-vertex v2.3 asymmetry/guardrails.
       - Audits unintended artifacts: dipole-cancellation poles in compare(), inverse_pair poles,
         single-window transient blips vs sustained ramps, and indirect_D closure error.

Locates the user's local Chronostic Astrarium v4 Helic Edition kit via ASTRARIUM_V4_DIR or
standard sibling paths (never bundles private compiled binaries or private source in this repo).

RESEARCH PROTOTYPE ONLY — NOT A CLINICAL OR MEDICAL DEVICE.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def locate_v4_helic_dir() -> Path:
    """Locate a local Chronostic Astrarium v4 Helic Edition kit directory."""
    candidates = []
    env_dir = os.environ.get("ASTRARIUM_V4_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    for base in (ROOT.parent, ROOT.parent.parent, Path.home()):
        candidates.extend([
            base / "astrarium_v4_helic" / "Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU",
            base / "Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU",
            base / "chronostic-astrarium-v4",
        ])
    for c in candidates:
        if c.is_dir() and (c / "gears.py").is_file() and (c / "members.py").is_file():
            return c
    raise FileNotFoundError(
        "Chronostic Astrarium v4 Helic Edition kit not found. "
        "Set ASTRARIUM_V4_DIR=/path/to/Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU."
    )


def _diff1(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.diff(x)])


def _roll_std(x: np.ndarray, w: int = 9) -> np.ndarray:
    k = np.ones(w, dtype=np.float64) / w
    m1 = np.convolve(x, k, mode="same")
    m2 = np.convolve(x * x, k, mode="same")
    return np.sqrt(np.maximum(0.0, m2 - m1 * m1))


def to_v4_member_frame(
    signal_mat: np.ndarray,
    modality: str = "generic",
    seed: int = 0,
    dither: float = 1e-3,
) -> np.ndarray:
    """
    Convert any Tier-1 Guardian-Angel organ window (T, C) into a v4-compliant
    dense finite float64 (12, 7, 128, 2) vertex-seat tensor.

    Slices the window into 12 chronological icosahedral vertices (V01..V12) and constructs
    7 complementary physical seat views (Core, +X, -X, +Y, -Y, +Z, -Z) per vertex.
    Includes a small numerical dither to prevent zero-variance NaNs on flat segments.
    """
    arr = np.asarray(signal_mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, _diff1(arr)])
    if arr.shape[1] == 1:
        arr = np.column_stack([arr[:, 0], _diff1(arr[:, 0])])
    arr = np.where(np.isfinite(arr), arr, 0.0)

    T, C = arr.shape
    rng = np.random.default_rng(int(seed) + 17)
    out = np.zeros((12, 7, 128, 2), dtype=np.float64)

    # Pick primary 2 channels (preserving spatial diversity for multi-channel EEG/ECG/ICU)
    for v in range(12):
        # Overlapping or contiguous vertex slice across time T
        if T >= 12 * 128:
            s0 = int(v * (T - 128) / 11)
            seg = arr[s0 : s0 + 128]
        elif T >= 128:
            s0 = int(v * max(0, T - 128) / 11)
            idx = np.linspace(s0, min(T - 1, s0 + max(128, T // 4) - 1), 128).astype(int)
            seg = arr[idx]
        else:
            idx = np.linspace(0, max(0, T - 1), 128)
            seg = np.column_stack([np.interp(idx, np.arange(T), arr[:, c]) for c in range(C)])

        c0 = seg[:, v % C] if (modality == "neuro" and C >= 4) else seg[:, 0]
        c1 = seg[:, (v + 1) % C] if (modality == "neuro" and C >= 4) else seg[:, min(1, C - 1)]
        c2 = seg[:, min(2, C - 1)]
        c3 = seg[:, min(3, C - 1)]

        eps = dither * rng.standard_normal((128, 2))
        def pair(a, b):
            return np.column_stack([a, b]) + eps

        out[v, 0] = pair(c0, c1)
        out[v, 1] = pair(_diff1(c0), _diff1(c1))
        out[v, 2] = pair(np.abs(c0), np.abs(c1))
        out[v, 3] = pair(c0, np.roll(c0, 3))
        out[v, 4] = pair(c1, np.roll(c1, 3))
        out[v, 5] = pair(c0 + c2, c1 - c3) if C >= 3 else pair(c0 + c1, c0 - c1)
        out[v, 6] = pair(_roll_std(c0), _roll_std(c1))

    return out


def pack_12_angels_to_v4_tetrahedron(angel_series_list: list, angels_12_spec: list, seed: int = 0) -> np.ndarray:
    """
    Exact 12 + 1 v4 Helic Edition Regular Grouping mapper:
      - 4 Members (A=Static, B=Adaptive, C=Hybrid, D=Asym Apex)
      - 12 Vertices per Member = 3 Angels in that family x 4 Organs (Neuro, Card, Resp, Hemo)
      - 7 Seats per Vertex = 7 complementary telemetry pairs over 128 interpolated steps.
    Returns dense finite float64 array of shape (4, 12, 7, 128, 2).
    """
    fam_order = ("Static", "Adaptive", "Hybrid", "Asym")
    org_order = ("neuro", "card", "resp", "hemo")
    n_pts = len(angel_series_list)
    idx_src = np.linspace(0.0, max(0, n_pts - 1), n_pts) if n_pts > 1 else np.array([0.0])
    idx_dst = np.linspace(0.0, max(0, n_pts - 1), 128)
    rng = np.random.default_rng(7000 + int(seed))
    out = np.zeros((4, 12, 7, 128, 2), dtype=np.float64)

    def _interp(vals):
        v = np.asarray(vals, dtype=np.float64)
        if v.size == 1:
            return np.full(128, float(v[0]), dtype=np.float64)
        return np.interp(idx_dst, idx_src, v)

    for m_idx, fam in enumerate(fam_order):
        fam_angels = [nm for nm, cfg in angels_12_spec if cfg["family"] == fam]
        v_idx = 0
        for nm in fam_angels[:3]:
            meta_uz = _interp([s[nm]["meta_uz"] for s in angel_series_list])
            meta_tau = _interp([s[nm]["meta_tau"] for s in angel_series_list])
            meta_R = _interp([s[nm]["meta_R"] for s in angel_series_list])
            gr = _interp([float(s[nm].get("gr", 0)) for s in angel_series_list])
            for org in org_order:
                org_key = f"t1_{org}"
                org_z = _interp([float(s[nm].get(org_key, 0.0)) for s in angel_series_list])
                eps = 1e-3 * rng.standard_normal((128, 2))
                def pair(a, b):
                    return np.column_stack([a, b]) + eps
                out[m_idx, v_idx, 0] = pair(org_z, meta_uz)
                out[m_idx, v_idx, 1] = pair(_diff1(org_z), _diff1(meta_uz))
                out[m_idx, v_idx, 2] = pair(org_z, meta_tau)
                out[m_idx, v_idx, 3] = pair(meta_uz, meta_R)
                out[m_idx, v_idx, 4] = pair(meta_tau, meta_R)
                out[m_idx, v_idx, 5] = pair(org_z - meta_uz, gr)
                out[m_idx, v_idx, 6] = pair(_roll_std(org_z), _roll_std(meta_uz))
                v_idx += 1
    return out


class V4HelicFieldDecoder:
    """
    Continuous-history Chronostic Astrarium v4 Helic Edition runner, full-field decoder,
    and unintended-artifact auditor.
    """

    PAIR_NAMES = ("AB", "BC", "CA", "CD", "BD", "AD")

    def __init__(self, v4_dir: Path | None = None):
        self.v4_dir = Path(v4_dir) if v4_dir else locate_v4_helic_dir()
        if str(self.v4_dir) not in sys.path:
            sys.path.insert(0, str(self.v4_dir))
        import gears
        import surface_io
        import members as v4_members

        self.gears = gears
        self.surface_io = surface_io
        self.v4_members = v4_members
        self.Member = v4_members.Member
        self.ctx = v4_members.EngineContext() if hasattr(v4_members, "EngineContext") else None
        self.kind = self.ctx.kind if self.ctx is not None else v4_members.engine()
        self.layout = surface_io.load(self.v4_dir / "recordings/original/A-layout.json")
        self.layouts = [self.layout] * 4

        # Exact 5-neighbor icosahedral spatial order (from inspect_field.py)
        order = []
        for n in gears.V:
            near = np.where(np.isclose(gears.V @ n, 1.0 / math.sqrt(5.0)))[0]
            u = gears.V[near[0]] - n * (n @ gears.V[near[0]])
            e = u / np.linalg.norm(u)
            order.append(near[np.argsort(np.arctan2(gears.V[near] @ np.cross(n, e), gears.V[near] @ e))])
        self.ORDER = np.array(order)
        self.ANGULAR = np.arange(512) * 2.0 * math.pi / (gears.RADIUS * 512)
        self.members = None
        self.step_idx = 0
        self.history = []

    def lock_home(self, home_tensor: np.ndarray) -> None:
        """Lock baseline across all 4 Counterpoints (48 nested v2.3s = 4,032 clocks)."""
        h = np.asarray(home_tensor, dtype=np.float64)
        if h.ndim != 6 or h.shape[1:4] != (4, 12, 7) or h.shape[4] < 128 or h.shape[5] < 2:
            raise ValueError(f"Expected (W, 4, 12, 7, >=128, >=2), got {h.shape}")
        self.members = self.ctx.new_layer(h) if self.ctx is not None else [self.Member(self.kind, h[:, i]) for i in range(4)]
        self.step_idx = 0
        self.history = []

    def step_decode(self, live_frame: np.ndarray) -> dict:
        """Advance all 4 Counterpoints synchronously by one interval and decode the full v4 field."""
        if self.members is None:
            raise RuntimeError("Call lock_home() before step_decode().")
        x = np.asarray(live_frame, dtype=np.float64)
        if x.shape[:3] != (4, 12, 7) or x.shape[3] < 128 or x.shape[4] < 2:
            raise ValueError(f"Expected (4, 12, 7, >=128, >=2), got {x.shape}")

        idx = self.step_idx
        faces = [m.step(x[j], idx) for j, m in enumerate(self.members)]
        data = self.gears.validate(faces, self.layouts, idx)

        # Full-cycle 512-angle equal-pitch 2D FFT (inspect_field.py protocol)
        sw = self.gears.sweep(data, self.ANGULAR, "equal", "equal_size")
        out_ring = sw["outward"][:, :, self.ORDER]  # (512, 4, 12, 5)
        freq = np.fft.fftn(out_ring, axes=(0, 3)) / (512 * 5)
        power = np.abs(freq[1]) ** 2  # (4, 12, 5) modes [0, +1, +2, -2, -1]
        tot = power.sum(-1, keepdims=True)
        frac = power / np.where(tot == 0, 1.0, tot)
        mf = frac.mean(axis=1)  # (4, 5)
        chiral = np.abs(mf[:, 1] - mf[:, 4])  # |(+1) - (-1)|
        quad = mf[:, 2] + mf[:, 3]  # (+2) + (-2)

        # Five-site & opposite geometric invariants
        raw = data[0].reshape(4, 12)[:, self.ORDER]
        centered = raw - raw.mean(-1, keepdims=True)
        one = centered + np.roll(centered, 1, -1) + np.roll(centered, -1, -1)
        two = one + np.roll(one, 1, -1) + np.roll(one, -1, -1)
        other = np.roll(centered, 2, -1) + np.roll(centered, -2, -1)
        five_site_gap = float(np.max(np.abs(two - one - centered)))
        opposite_gap = float(np.max(np.abs(one + other)))
        indirect_D_err = float(np.max(np.abs(sw["outward"][:, 3] - sw["indirect_D"])))

        # 336-seat Find-Peak across all 4 shells x 12 vertices x 7 seats (from v4 Helic Portable UI)
        acts_336 = np.array([f["outer_shell"]["seat_activity"]["values"] for f in faces], dtype=np.float64)
        pk_flat = int(np.argmax(acts_336))
        pk_m, pk_v, pk_s = np.unravel_index(pk_flat, acts_336.shape)
        peak_336_val = float(acts_336[pk_m, pk_v, pk_s])
        peak_336_loc = f"{'ABCD'[pk_m]}/V{pk_v + 1:02d}/{self.gears.SEATS[pk_s]}"

        # Contact loads at 0 deg (endpoint 0) + symmetric 512-angle both-endpoint RMS (helic-field-2)
        c_ends = sw["contact_ends"]
        c_norms = np.linalg.norm(c_ends[0, :, :, 0], axis=1)
        c_norms_sym = np.sqrt(np.mean(np.sum(np.square(c_ends), axis=2), axis=(0, 2)))
        min_inv_denom = np.min(np.abs(sw["inverse_pair"][:, :, :, 1]), axis=(0, 2))
        closure_ok = bool(indirect_D_err <= 1e-12 * max(1.0, float(np.max(np.abs(sw["outward"])))))

        # Per-member native + nested v2.3 channels
        vel_fa, mean_turn, raw_spin, norm_spin, norm_spin_global, opp_ratio, max_v23_asym, n_guardrails = [], [], [], [], [], [], [], []
        for f in faces:
            oshell = f["outer_shell"]
            vel_fa.append(float(oshell["velocity_vs_prev"].get("fa_mean", np.nan)))
            if idx > 0:
                tvals = [t for row in oshell["inner_motion"]["turn_deg"] for t in row if t is not None]
                mean_turn.append(float(np.mean(tvals)) if tvals else np.nan)
            else:
                mean_turn.append(np.nan)
            rel = oshell["relationships_vs_home"]
            spin_arr = np.asarray(rel["oriented_area_xyz"], dtype=np.float64)
            mass_arr = np.asarray(rel["numerics"]["unmerged_magnitude"], dtype=np.float64)
            rs = float(np.linalg.norm(spin_arr))
            raw_spin.append(rs)
            # Per-(view, band) pole-isolated normalized spin (helic-field-2) + legacy global ratio
            norm_spin.append(float(np.linalg.norm(spin_arr / (mass_arr[..., None] + 1e-9))))
            norm_spin_global.append(rs / (float(mass_arr.sum()) + 1e-9))
            sep = rel["by_separation"]
            same_mag = float(np.linalg.norm(sep["same_vertex"]))
            opp_mag = float(np.linalg.norm(sep["opposite"]))
            opp_ratio.append(opp_mag / (same_mag + 1e-9))
            asyms = [
                float(v["grand_outer_shell"]["spatial_topology"].get("asymmetry_ratio") or 1.0)
                for v in f["vertices"].values()
            ]
            max_v23_asym.append(max(asyms))
            n_guardrails.append(len(oshell.get("guardrail_alerts", {})))

        # Unintended Artifact Audit
        artifacts = []
        for m_i, m_nm in enumerate("ABCD"):
            if raw_spin[m_i] > 500.0:
                artifacts.append(f"DIPOLE_CANCELLATION_POLE({m_nm}:raw_spin={raw_spin[m_i]:.1f},norm_spin={norm_spin[m_i]:.3f})")
            if min_inv_denom[m_i] < 1e-4:
                artifacts.append(f"INVERSE_PAIR_POLE({m_nm}:min_denom={min_inv_denom[m_i]:.2e})")
        if indirect_D_err > 1e-10:
            artifacts.append(f"INDIRECT_D_RESIDUAL({indirect_D_err:.2e})")
        if five_site_gap > 1e-10 or opposite_gap > 1e-10:
            artifacts.append(f"GEOMETRY_GAP(five={five_site_gap:.2e},opp={opposite_gap:.2e})")

        rec = {
            "step": idx,
            "peak_336_val": peak_336_val,
            "peak_336_loc": peak_336_loc,
            "vel_fa": vel_fa,
            "mean_turn_deg": mean_turn,
            "schema": "helic-field-2",
            "raw_spin": raw_spin,
            "norm_spin": norm_spin,
            "norm_spin_global": norm_spin_global,
            "opp_to_same_ratio": opp_ratio,
            "max_v23_asym": max_v23_asym,
            "n_guardrails": n_guardrails,
            "contact_load": dict(zip(self.PAIR_NAMES, [float(v) for v in c_norms])),
            "contact_load_sym": dict(zip(self.PAIR_NAMES, [float(v) for v in c_norms_sym])),
            "top_contact_edge": self.PAIR_NAMES[int(np.argmax(c_norms))],
            "top_contact_edge_sym": self.PAIR_NAMES[int(np.argmax(c_norms_sym))],
            "chiral_wave": [float(v) for v in chiral],
            "quad_wave": [float(v) for v in quad],
            "min_inv_denom": [float(v) for v in min_inv_denom],
            "indirect_D_err": indirect_D_err,
            "closure_ok": closure_ok,
            "five_site_gap": five_site_gap,
            "opposite_gap": opposite_gap,
            "artifacts": artifacts,
        }
        self.history.append(rec)
        self.step_idx += 1
        return rec


def run_self_test() -> int:
    print("=== GUARDIAN-ANGEL v4 HELIC EDITION COMPLIANCE SELF-TEST ===")
    t0 = time.perf_counter()
    v4_dir = locate_v4_helic_dir()
    print(f"Located v4 Helic kit: {v4_dir.name}", flush=True)

    # 1. Verify Tier-1 sub-part adapter (12, 7, 128, 2) on synthetic neuro/cardiac/resp/hemo
    rng = np.random.default_rng(404811)
    t = np.linspace(0.0, 60.0, 2048)
    neuro_f = to_v4_member_frame(0.2 * rng.standard_normal((2048, 8)) + np.sin(2 * np.pi * 9.5 * t)[:, None], "neuro", 1)
    card_f = to_v4_member_frame(np.column_stack([np.sin(2 * np.pi * 1.2 * t), np.cos(2 * np.pi * 1.2 * t)]), "cardiac", 2)
    resp_f = to_v4_member_frame(np.column_stack([np.sin(2 * np.pi * 0.25 * t), np.full(2048, 98.0)]), "respiratory", 3)
    hemo_f = to_v4_member_frame(np.column_stack([np.full(2048, 85.0), np.full(2048, 98.0)]), "hemo", 4)
    for nm, arr in (("neuro", neuro_f), ("card", card_f), ("resp", resp_f), ("hemo", hemo_f)):
        assert arr.shape == (12, 7, 128, 2) and np.isfinite(arr).all(), f"Bad v4 frame for {nm}"
    print("PASS  Tier-1 sub-part v4 adapters (all 4 organs -> finite (12, 7, 128, 2))", flush=True)

    # 2. Verify continuous 2-window v4 Helic decode + artifact auditor (4,032 live clocks)
    home = np.stack([np.stack([card_f, resp_f, hemo_f, neuro_f], axis=0)], axis=0)
    live0 = np.stack([card_f, resp_f, hemo_f, neuro_f], axis=0) + 0.01 * rng.standard_normal((4, 12, 7, 128, 2))
    # Perturb Member A (V01, +X) on window 1
    live1 = live0.copy()
    tt = np.arange(128)[:, None] / 128.0
    live1[0, 0, 1] += 6.0 * np.sin(2 * np.pi * (6 * tt + 3 * tt * tt) + np.arange(2))

    dec = V4HelicFieldDecoder(v4_dir)
    dec.lock_home(home)
    r0 = dec.step_decode(live0)
    r1 = dec.step_decode(live1)
    assert r0["indirect_D_err"] < 1e-10 and r1["indirect_D_err"] < 1e-10
    assert r0["five_site_gap"] < 1e-10 and r1["five_site_gap"] < 1e-10
    assert all(np.isfinite(r1["norm_spin"])) and all(np.isfinite(r1["mean_turn_deg"]))
    print(f"PASS  Window 0: indirect_D_err={r0['indirect_D_err']:.2e} | norm_spin={np.round(r0['norm_spin'], 3)}", flush=True)
    print(f"PASS  Window 1: indirect_D_err={r1['indirect_D_err']:.2e} | mean_turn={np.round(r1['mean_turn_deg'], 2)} | chiral_D={r1['chiral_wave'][3]:.4f}", flush=True)
    print(f"      Artifact audit W1: {r1['artifacts'] or ['CLEAN']}", flush=True)
    print(f"ALL v4 HELIC COMPLIANCE CHECKS PASSED in {time.perf_counter() - t0:.1f}s")
    return 0




def run_v4_helic_isolated(home_tensor: np.ndarray, live_tensors: list, v4_dir: Path | None = None) -> list:
    """
    Run V4HelicFieldDecoder in a fresh isolated Python interpreter so v4's members.engine()
    never conflicts with already-loaded Guardian-Angel v2.3 modules in the parent process.
    """
    import json, subprocess, tempfile
    live_arr = np.stack([np.asarray(x, dtype=np.float64) for x in live_tensors], axis=0)
    with tempfile.TemporaryDirectory(prefix="ga_v4_") as td:
        in_p = Path(td) / "in.npz"
        out_p = Path(td) / "out.json"
        np.savez(in_p, home=np.asarray(home_tensor, dtype=np.float64), live=live_arr)
        env = os.environ.copy()
        if v4_dir is not None:
            env["ASTRARIUM_V4_DIR"] = str(v4_dir)
        subprocess.check_call(
            [sys.executable, str(Path(__file__).resolve()), "--decode-npz", str(in_p), "--out-json", str(out_p)],
            env=env,
        )
        return json.loads(out_p.read_text())


def main():
    import json
    ap = argparse.ArgumentParser(description="Guardian-Angel v4 Helic Edition Compliance & Field Decoder")
    ap.add_argument("--self-test", action="store_true", help="Run v4 Helic compliance & decoder self-test")
    ap.add_argument("--decode-npz", type=Path, help="Decode a (home, live) NPZ in a fresh isolated interpreter")
    ap.add_argument("--out-json", type=Path, help="Output JSON path for --decode-npz")
    args = ap.parse_args()
    if args.decode_npz:
        with np.load(args.decode_npz, allow_pickle=False) as z:
            home, live = z["home"], z["live"]
        dec = V4HelicFieldDecoder()
        dec.lock_home(home)
        results = [dec.step_decode(live[i]) for i in range(live.shape[0])]
        # Convert any NaN to None for strict JSON
        def _clean(o):
            if isinstance(o, float) and not math.isfinite(o): return None
            if isinstance(o, list): return [_clean(v) for v in o]
            if isinstance(o, dict): return {k: _clean(v) for k, v in o.items()}
            return o
        payload = json.dumps(_clean(results), allow_nan=False)
        if args.out_json:
            args.out_json.write_text(payload)
        else:
            print(payload)
        return
    if args.self_test or len(sys.argv) == 1:
        sys.exit(run_self_test())


if __name__ == "__main__":
    main()

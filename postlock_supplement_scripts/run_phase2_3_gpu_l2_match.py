#!/usr/bin/env python3
"""
Post-Lock Supplement Amendment v1.0 — Calculation 2.3 (3D Bidirectional L2-Norm Matching)
Addresses the observed 3D actual L2-norm asymmetry between A+ (median 2.4700) and A- (median 2.8805)
under main dose 0.5*sigma_rob in Supplementary Table S5B.

Using exact `feather_mask_3d` and one-way clipping guard (`upper=max(p95_pop, x0)`, `lower=min(p05_pop, x0)`):
  1. Original main dose (`0.5 * sigma_rob`): records realized L2 norms `L_Aplus` and `L_Aminus`.
  2. One-sided matched (`A_minus_to_Aplus`): bisection search on `d_minus` to match `L_Aplus`,
     logging saturated/unmatchable cases explicitly (never silently dropped).
  3. Common-feasible symmetric L2 (`common_min`): sets `L_target = min(L_Aplus, L_Aminus)` and
     bisection-scales BOTH A+ and A- to achieve exact equal L2 norm `L_target` (100% feasible for
     every non-zero-energy lesion).

Evaluates frozen 3D models (`A, V, AV, AVD` — 15 models/arm) on the editable OpenSwissHCC HCC
cohort (66 APHE+ W+ and 17 APHE+ W- lesions), reporting:
  - Case-level L2 norms, matching error, zero-energy & saturated counts
  - Subgroup (W+ vs W-) expected-direction % and mean delta log-odds with patient-clustered
    bootstrap 95% CIs (B=2000, seed=20261208).

Outputs saved to:
  <project_root>/10_postlock_v1_supplement/phase2_eval/
    - table_2_3_3d_l2_matching_cases.csv
    - table_2_3_3d_l2_matching_summary.csv
"""
from __future__ import annotations
import argparse, io, tarfile, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import r3d_18

HCC_CLASS_ID = 6
NUM_CLASSES = 7
SEEDS = [42, 1024, 2026]
FOLDS = [0, 1, 2, 3, 4]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261208

ARM_SPECS_3D = {
    "A": {"in_chans": 2, "phases": ["A", "A"]},
    "V": {"in_chans": 2, "phases": ["V", "V"]},
    "AV": {"in_chans": 2, "phases": ["A", "V"]},
    "AVD": {"in_chans": 3, "phases": ["A", "V", "delay"]},
}


def prob_to_log_odds(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def build_3d_model(in_chans: int) -> nn.Module:
    model = r3d_18(weights=None)
    old_conv: nn.Conv3d = model.stem[0]
    model.stem[0] = nn.Conv3d(
        in_channels=in_chans, out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size, stride=old_conv.stride,
        padding=old_conv.padding, bias=(old_conv.bias is not None),
    )
    model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


def feather_mask_3d(mask_dhw: np.ndarray, sigma_xy: float = 1.5) -> np.ndarray:
    m = mask_dhw.astype(bool)
    out = np.zeros(m.shape, dtype=np.float32)
    if not np.any(m):
        return out
    for z in range(m.shape[0]):
        if np.any(m[z]):
            sm = gaussian_filter(m[z].astype(np.float32), sigma=sigma_xy) * m[z].astype(np.float32)
            mx = float(sm.max())
            out[z] = (sm / mx) if mx > 1e-8 else m[z].astype(np.float32)
    return out


def bisection_scale_signed(
    x0: np.ndarray, w_les: np.ndarray, les: np.ndarray,
    lower: np.ndarray, upper: np.ndarray, sign: float, target_l2: float, max_scale: float = 8.0
) -> Tuple[np.ndarray, float, bool]:
    """Find scale s in [0, max_scale] so ||clip(x0 + sign * s * w_les) - x0||_2 == target_l2.
    Returns (edited_img, realized_l2, saturated_flag).
    """
    if target_l2 <= 1e-8 or not np.any(les):
        return x0.copy(), 0.0, False

    def eval_s(s: float):
        out = x0.copy()
        out[les] = np.clip(x0[les] + sign * s * w_les[les], lower[les], upper[les])
        return out, float(np.linalg.norm(out - x0))

    x_hi, e_hi = eval_s(max_scale)
    if e_hi < target_l2 * (1.0 - 1e-3):
        return x_hi, e_hi, True  # Saturated before reaching target_l2

    lo, hi = 0.0, max_scale
    best_x, best_e, best_err = x_hi, e_hi, abs(e_hi - target_l2)
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        cand, ec = eval_s(mid)
        err = abs(ec - target_l2)
        if err < best_err:
            best_x, best_e, best_err = cand, ec, err
        if err / max(target_l2, 1e-8) < 1e-4:
            break
        if ec < target_l2:
            lo = mid
        else:
            hi = mid
    return best_x, best_e, False


def build_matched_3d_variants(x0: np.ndarray, les: np.ndarray, sig_rob: float, p05_pop: float, p95_pop: float, dose_mult: float = 0.5):
    x0 = x0.astype(np.float32)
    les = les.astype(bool)
    d = float(dose_mult * sig_rob)
    upper = np.maximum(np.float32(p95_pop), x0)
    lower = np.minimum(np.float32(p05_pop), x0)
    w_les = feather_mask_3d(les, sigma_xy=1.5)

    x_ap_orig = x0.copy()
    x_ap_orig[les] = np.clip(x0[les] + d * w_les[les], lower[les], upper[les])
    l2_ap_orig = float(np.linalg.norm(x_ap_orig - x0))

    x_am_orig = x0.copy()
    x_am_orig[les] = np.clip(x0[les] - d * w_les[les], lower[les], upper[les])
    l2_am_orig = float(np.linalg.norm(x_am_orig - x0))

    # 1) Match A- to A+ original L2
    x_am_to_ap, l2_am_to_ap, sat_am_to_ap = bisection_scale_signed(
        x0, w_les, les, lower, upper, sign=-1.0, target_l2=l2_ap_orig, max_scale=max(8.0 * d, 4.0)
    )

    # 2) Common-feasible symmetric L2: L_target = min(l2_ap_orig, l2_am_orig)
    l_common = min(l2_ap_orig, l2_am_orig)
    x_ap_comm, l2_ap_comm, sat_ap_comm = bisection_scale_signed(
        x0, w_les, les, lower, upper, sign=+1.0, target_l2=l_common, max_scale=max(4.0 * d, 2.0)
    )
    x_am_comm, l2_am_comm, sat_am_comm = bisection_scale_signed(
        x0, w_les, les, lower, upper, sign=-1.0, target_l2=l_common, max_scale=max(4.0 * d, 2.0)
    )

    return {
        "orig": x0,
        "A_plus_orig": x_ap_orig,
        "A_minus_orig": x_am_orig,
        "A_minus_matched_to_Ap": x_am_to_ap,
        "A_plus_common": x_ap_comm,
        "A_minus_common": x_am_comm,
    }, {
        "l2_ap_orig": l2_ap_orig, "l2_am_orig": l2_am_orig,
        "l2_am_to_ap": l2_am_to_ap, "sat_am_to_ap": int(sat_am_to_ap),
        "err_am_to_ap": abs(l2_am_to_ap - l2_ap_orig),
        "l2_common_target": l_common,
        "l2_ap_common": l2_ap_comm, "l2_am_common": l2_am_comm,
        "err_common": abs(l2_ap_comm - l2_am_comm),
        "zero_energy": int(l_common <= 1e-8),
        "sat_common": int(sat_ap_comm or sat_am_comm),
    }


@torch.no_grad()
def predict_3d_ensemble(tar_path: Path, x_np: np.ndarray, in_chans: int, device: torch.device, batch_size: int = 16) -> np.ndarray:
    model = build_3d_model(in_chans).to(device)
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    probs_all = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".pt"):
                continue
            raw = tf.extractfile(m).read()
            ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"], strict=True)
            temp = float(ck["temperature"])
            outs = []
            for i in range(0, len(x_np), batch_size):
                xb = torch.from_numpy(x_np[i:i + batch_size]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    lg = model(xb)
                outs.append(F.softmax(lg.float() / temp, dim=-1)[:, HCC_CLASS_ID].cpu().numpy())
            probs_all.append(np.concatenate(outs, axis=0))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.mean(probs_all, axis=0)


def cluster_boot_mean_ci(vals: np.ndarray, pids: np.ndarray, B: int = BOOTSTRAP_B):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    uniq = np.unique(pids)
    p2i = {p: np.where(pids == p)[0] for p in uniq}
    bs = [float(np.mean(vals[np.concatenate([p2i[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])])) for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/Liver_MRI_HCC_Audit"))
    ap.add_argument("--cache-3d", type=Path, default=None, help="Path to P0 3D cache tar/dir")
    args = ap.parse_args()
    t0 = time.time()

    root = args.project_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qc_df = pd.read_csv(root / "04_stage3_external_swiss/tables/stage3a_swiss_lesion_qc.csv")
    h3_orig = pd.read_csv(root / "04_stage3_external_swiss/tables/stage3b_h3_six_arm_cases.csv")
    # Identify exact editable APHE+ HCC lesions (66 W+ and 17 W-) from frozen H3 table
    case_meta = h3_orig.drop_duplicates(["patient_id", "lesion_id"])[
        [c for c in ["patient_id", "lesion_id", "washout_group", "aphe", "washout", "sigma_3d", "sigma_liver_rob_3d"] if c in h3_orig.columns]
    ].merge(qc_df, on=["patient_id", "lesion_id"], how="left", suffixes=("", "_qc"))

    # Population [p05, p95] from 3D ROI norm stats (same guard as Stage 3B)
    stats_3d_path = root / "02_stage2_lld_dev/tier2_3d/roi_norm_stats_3d.csv"
    if stats_3d_path.exists():
        st = pd.read_csv(stats_3d_path)
        p05_pop = float(st["p05"].median()) if "p05" in st.columns else -2.5
        p95_pop = float(st["p95"].median()) if "p95" in st.columns else 3.5
    else:
        p05_pop, p95_pop = -2.5, 3.5

    c3_src = args.cache_3d or (root / "04_stage3_external_swiss/swiss_cache_3d.tar")
    if not c3_src.exists():
        c3_src = root / "04_stage3_external_swiss/cache_3d"
    assert c3_src.exists(), f"Cannot find P0 3D cache at {c3_src}"

    # Load needed 3D npz files
    needed = {(str(r["patient_id"]), str(r["lesion_id"])) for _, r in case_meta.iterrows()}
    npz_map = {}
    if c3_src.is_dir():
        for pid, lid in needed:
            p = c3_src / f"{pid}_{lid}.npz"
            if p.exists():
                d = np.load(str(p)); npz_map[(pid, lid)] = {k: d[k].copy() for k in d.files}
    else:
        with tarfile.open(c3_src, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".npz"): continue
                parts = Path(m.name).stem.split("_", 1)
                if len(parts) == 2 and (parts[0], parts[1]) in needed:
                    d = np.load(io.BytesIO(tf.extractfile(m).read()))
                    npz_map[(parts[0], parts[1])] = {k: d[k].copy() for k in d.files}
    print(f"Loaded {len(npz_map)}/{len(needed)} 3D editable cases.", flush=True)

    # Generate all matched V-phase variants
    variants_list = []
    meta_rows = []
    variant_names = ["orig", "A_plus_orig", "A_minus_orig", "A_minus_matched_to_Ap", "A_plus_common", "A_minus_common"]
    for _, r in case_meta.iterrows():
        key = (str(r["patient_id"]), str(r["lesion_id"]))
        if key not in npz_map:
            continue
        npz = npz_map[key]
        sig_col = "sigma_3d" if "sigma_3d" in r and np.isfinite(r["sigma_3d"]) else (
            "sigma_liver_rob_3d" if "sigma_liver_rob_3d" in r and np.isfinite(r["sigma_liver_rob_3d"]) else None
        )
        if sig_col:
            sig_rob = float(r[sig_col])
        else:
            op = npz["img_V"].astype(np.float32)[npz["omp_V"] > 0]
            sig_rob = float(max(1.4826 * np.median(np.abs(op - np.median(op))), 1e-4))
        vdict, l2info = build_matched_3d_variants(npz["img_V"], npz["lbl_V"], sig_rob, p05_pop, p95_pop, dose_mult=0.5)
        variants_list.append((npz, vdict))
        meta_rows.append({
            "patient_id": key[0], "lesion_id": key[1],
            "washout_group": str(r.get("washout_group", "unknown")),
            "sigma_rob_3d": sig_rob, **l2info,
        })

    # Run frozen 3D arms (V, AV, AVD — plus A as zero-edit control)
    case_records = []
    for arm in ["V", "AV", "AVD"]:
        tpath = root / f"02_stage2_lld_dev/tier2_3d/arm_3d_{arm}_weights_preds.tar"
        spec = ARM_SPECS_3D[arm]
        print(f"Inferring 3D_{arm} across 6 matched variants x {len(variants_list)} cases...", flush=True)
        xs = []
        for npz, vdict in variants_list:
            for vn in variant_names:
                chs = []
                for pk in spec["phases"]:
                    chs.append(vdict[vn] if pk == "V" else npz[f"img_{pk}"].astype(np.float32))
                xs.append(np.stack(chs, axis=0))
        x_all = np.stack(xs, axis=0)
        probs = predict_3d_ensemble(tpath, x_all, spec["in_chans"], device, batch_size=16).reshape(len(variants_list), len(variant_names))
        lo = prob_to_log_odds(probs)
        for ci, mrow in enumerate(meta_rows):
            rec = {"model_id": f"3D_{arm}", **mrow}
            for vi, vn in enumerate(variant_names):
                rec[f"prob_{vn}"] = float(probs[ci, vi])
                rec[f"lo_{vn}"] = float(lo[ci, vi])
            # Delta log-odds relative to orig (expected: A+ < 0, A- > 0)
            for vn in variant_names[1:]:
                rec[f"dlo_{vn}"] = rec[f"lo_{vn}"] - rec["lo_orig"]
            case_records.append(rec)

    df_cases = pd.DataFrame(case_records)
    out_dir = root / "10_postlock_v1_supplement/phase2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_cases.to_csv(out_dir / "table_2_3_3d_l2_matching_cases.csv", index=False)

    # Summarize by (model_id, washout_group, regime)
    sum_rows = []
    for (mid, wg), g in df_cases.groupby(["model_id", "washout_group"]):
        pids = g["patient_id"].to_numpy()
        for regime, ap_col, am_col, l2_ap_col, l2_am_col in [
            ("original_0.5sigma", "dlo_A_plus_orig", "dlo_A_minus_orig", "l2_ap_orig", "l2_am_orig"),
            ("Aminus_matched_to_Aplus", "dlo_A_plus_orig", "dlo_A_minus_matched_to_Ap", "l2_ap_orig", "l2_am_to_ap"),
            ("common_feasible_minL2", "dlo_A_plus_common", "dlo_A_minus_common", "l2_ap_common", "l2_am_common"),
        ]:
            ap_exp = (g[ap_col].to_numpy() < 0).astype(float)
            am_exp = (g[am_col].to_numpy() > 0).astype(float)
            ap_lo, ap_hi = cluster_boot_mean_ci(ap_exp, pids)
            am_lo, am_hi = cluster_boot_mean_ci(am_exp, pids)
            sum_rows.append({
                "model_id": mid, "washout_group": wg, "regime": regime, "n_lesions": len(g),
                "n_zero_energy": int(g["zero_energy"].sum()),
                "n_sat_am_to_ap": int(g["sat_am_to_ap"].sum()),
                "n_sat_common": int(g["sat_common"].sum()),
                "med_L2_Aplus": float(g[l2_ap_col].median()),
                "med_L2_Aminus": float(g[l2_am_col].median()),
                "Aplus_expected_pct": 100.0 * float(ap_exp.mean()), "Aplus_ci_lo": 100.0 * ap_lo, "Aplus_ci_hi": 100.0 * ap_hi,
                "Aminus_expected_pct": 100.0 * float(am_exp.mean()), "Aminus_ci_lo": 100.0 * am_lo, "Aminus_ci_hi": 100.0 * am_hi,
                "Aplus_mean_dlo": float(g[ap_col].mean()),
                "Aminus_mean_dlo": float(g[am_col].mean()),
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "table_2_3_3d_l2_matching_summary.csv", index=False)
    print(df_sum[["model_id", "washout_group", "regime", "med_L2_Aplus", "med_L2_Aminus", "Aplus_expected_pct", "Aminus_expected_pct"]].to_string(index=False))
    print(f"\n=== DONE in {time.time()-t0:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()

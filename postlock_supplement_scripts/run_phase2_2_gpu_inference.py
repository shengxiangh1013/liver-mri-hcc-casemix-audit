#!/usr/bin/env python3
"""
Post-Lock Supplement Amendment v1.0 — Calculations 2.2 (Official Elastix Registration 2x2 Paired
Frozen Inference) + 1.6 (3-Model per-fold vs 15-Model Ensemble Consistency Check on P0 & P1).

Runs on Colab GPU (T4 / L4 / A100) using frozen Stage 2 2.5D & 3D weights directly from
`02_stage2_lld_dev/arm_*_weights_preds.tar` and `02_stage2_lld_dev/tier2_3d/arm_3d_*_weights_preds.tar`.

Evaluates EXACT 2x2 paired design + AV-complete cohort:
  - P0-all (N=140): original unaligned per-phase centering
  - P0-complete (N=103): original centering restricted to all-3-phase-mask-complete lesions
  - P1-all (N=140): official OpenSwissHCC v2 Elastix registration + unified physical center
  - P1-complete (N=103): official Elastix registration restricted to same 103 complete lesions
  - P0-AVcomplete & P1-AVcomplete (N=115: 90 HCC + 25 non-HCC with both A & V masks)

For each model (2.5D: A, V, AV, AVD, LateFusion, Geom-Mask; 3D: A, V, AV, AVD, LateFusion):
  - Saves per-fold (3-seed mean) AND 15-model ensemble predictions on P0 and P1.
  - Computes Calculation 1.6: per-fold 3-model external AUROC, AV-A gain, and Sens/Spec at
    the SAME locked Gate 3 threshold vs 15-model ensemble (isolates ensemble-size effect).
  - Computes Calculation 2.2: 2x2 AUROC, paired P1 - P0 delta AUROC, and AV-A / AV-V / AVD-AV
    gains with strict patient-clustered bootstrap (`cluster_copy_id` isolation, B=2000).

Outputs saved to:
  <project_root>/10_postlock_v1_supplement/phase2_eval/
    - preds_p1_external_full.csv
    - preds_p0_per_fold_3seed.csv
    - preds_p1_per_fold_3seed.csv
    - table_1_6_ensemble_consistency_p0_and_p1.csv
    - table_2_2_registration_2x2_auroc_and_gains.csv
"""
from __future__ import annotations
import argparse, io, json, tarfile, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import timm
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

ARM_SPECS_25D = {
    "A": {"in_chans": 6, "phases": ["A", "A"], "is_geom": False},
    "V": {"in_chans": 6, "phases": ["V", "V"], "is_geom": False},
    "AV": {"in_chans": 6, "phases": ["A", "V"], "is_geom": False},
    "AVD": {"in_chans": 9, "phases": ["A", "V", "delay"], "is_geom": False},
    "Geom-Mask": {"in_chans": 6, "phases": ["mask_A", "mask_V"], "is_geom": True},
}

ARM_SPECS_3D = {
    "A": {"in_chans": 2, "phases": ["A", "A"]},
    "V": {"in_chans": 2, "phases": ["V", "V"]},
    "AV": {"in_chans": 2, "phases": ["A", "V"]},
    "AVD": {"in_chans": 3, "phases": ["A", "V", "delay"]},
}


def build_25d_model(in_chans: int) -> nn.Module:
    return timm.create_model(
        "convnext_tiny.fb_in1k",
        pretrained=False,
        in_chans=in_chans,
        num_classes=NUM_CLASSES,
        drop_path_rate=0.1,
    )


def build_3d_model(in_chans: int) -> nn.Module:
    model = r3d_18(weights=None)
    old_conv: nn.Conv3d = model.stem[0]
    model.stem[0] = nn.Conv3d(
        in_channels=in_chans,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


def exact_mw_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def cluster_bootstrap_ci(y: np.ndarray, s1: np.ndarray, s2: np.ndarray | None, pids: np.ndarray, B: int = BOOTSTRAP_B):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    uniq = np.unique(pids)
    pid_to_idx = {p: np.where(pids == p)[0] for p in uniq}
    vals = []
    for _ in range(B):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in samp])
        yb = y[idx]
        if not (np.any(yb == 1) and np.any(yb == 0)):
            continue
        a1 = exact_mw_auroc(yb, s1[idx])
        if s2 is None:
            vals.append(a1)
        else:
            vals.append(a1 - exact_mw_auroc(yb, s2[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_npz_dict_from_tar_or_dir(src: Path, df: pd.DataFrame) -> Dict[Tuple[str, str], Dict[str, np.ndarray]]:
    """Load all 140 lesion .npz files into RAM from either a .tar archive or directory."""
    needed = {(str(r["patient_id"]), str(r["lesion_id"])) for _, r in df.iterrows()}
    out = {}
    if src.is_dir():
        for pid, lid in needed:
            p = src / f"{pid}_{lid}.npz"
            if p.exists():
                npz = np.load(str(p))
                out[(pid, lid)] = {k: npz[k].copy() for k in npz.files}
    else:
        with tarfile.open(src, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".npz"):
                    continue
                stem = Path(m.name).stem
                # sub-001_L1 -> split on first _
                parts = stem.split("_", 1)
                if len(parts) == 2 and (parts[0], parts[1]) in needed:
                    raw = tf.extractfile(m).read()
                    npz = np.load(io.BytesIO(raw))
                    out[(parts[0], parts[1])] = {k: npz[k].copy() for k in npz.files}
    if len(out) != len(needed):
        print(f"[WARN] Loaded {len(out)}/{len(needed)} npz from {src}", flush=True)
    return out


def build_input_batch_25d(df: pd.DataFrame, npz_map: dict, arm: str) -> np.ndarray:
    spec = ARM_SPECS_25D[arm]
    xs = []
    for _, r in df.iterrows():
        npz = npz_map[(str(r["patient_id"]), str(r["lesion_id"]))]
        if spec["is_geom"]:
            arr = np.concatenate([npz["lbl_A"].astype(np.float32), npz["lbl_V"].astype(np.float32)], axis=0)
        else:
            arr = np.concatenate([npz[f"img_{pk}"].astype(np.float32) for pk in spec["phases"]], axis=0)
        xs.append(arr)
    return np.stack(xs, axis=0)


def build_input_batch_3d(df: pd.DataFrame, npz_map: dict, arm: str) -> np.ndarray:
    spec = ARM_SPECS_3D[arm]
    xs = []
    for _, r in df.iterrows():
        npz = npz_map[(str(r["patient_id"]), str(r["lesion_id"]))]
        arr = np.stack([npz[f"img_{pk}"].astype(np.float32) for pk in spec["phases"]], axis=0)
        xs.append(arr)
    return np.stack(xs, axis=0)


@torch.no_grad()
def run_arm_inference_from_tar(
    tar_path: Path, x_np: np.ndarray, dim: str, arm: str, device: torch.device, batch_size: int = 32
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Run all 15 frozen models (5 folds x 3 seeds) from tar; return (15-model mean prob_hcc, {fold: 3-seed mean prob_hcc})."""
    spec = ARM_SPECS_25D[arm] if dim == "2.5D" else ARM_SPECS_3D[arm]
    model = (build_25d_model(spec["in_chans"]) if dim == "2.5D" else build_3d_model(spec["in_chans"])).to(device)
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    fold_seed_probs: Dict[int, List[np.ndarray]] = {f: [] for f in FOLDS}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".pt"):
                continue
            bn = Path(m.name).name
            matched = None
            for f in FOLDS:
                for s in SEEDS:
                    if bn == f"fold{f}_seed{s}.pt":
                        matched = (f, s); break
                if matched: break
            if not matched:
                continue
            f, s = matched
            raw = tf.extractfile(m).read()
            ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"], strict=True)
            temp = float(ck["temperature"])
            outs = []
            for i in range(0, len(x_np), batch_size):
                xb = torch.from_numpy(x_np[i:i + batch_size]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    lg = model(xb)
                probs = F.softmax(lg.float() / temp, dim=-1)[:, HCC_CLASS_ID].cpu().numpy()
                outs.append(probs)
            fold_seed_probs[f].append(np.concatenate(outs, axis=0))

    fold_means = {}
    for f in FOLDS:
        assert len(fold_seed_probs[f]) == 3, f"Expected 3 seeds for {dim}_{arm} fold {f}, got {len(fold_seed_probs[f])}"
        fold_means[f] = np.mean(fold_seed_probs[f], axis=0)
    ens15 = np.mean([fold_means[f] for f in FOLDS], axis=0)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ens15, fold_means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/Liver_MRI_HCC_Audit"))
    ap.add_argument("--p0-cache-25d", type=Path, default=None, help="Optional path to P0 2.5D cache tar/dir")
    ap.add_argument("--p0-cache-3d", type=Path, default=None, help="Optional path to P0 3D cache tar/dir")
    args = ap.parse_args()
    t0 = time.time()

    root = args.project_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    qc_df = pd.read_csv(root / "04_stage3_external_swiss/tables/stage3a_swiss_lesion_qc.csv")
    p0_preds_orig = pd.read_csv(root / "04_stage3_external_swiss/tables/stage3b_external_predictions.csv")
    manifest = json.loads((root / "03_freeze_manifest/lock_gate3_manifest.json").read_text(encoding="utf-8"))
    lf_w = manifest.get("late_fusion_weights_w_A", {"2.5D": 0.5, "3D": 0.5})
    thr_map = manifest.get("thresholds", {})

    # Locate P1 caches (generated in Phase 2)
    p2_dir = root / "10_postlock_v1_supplement/phase2_preproc"
    p1_25_src = (p2_dir / "P1_cache_25d.tar") if (p2_dir / "P1_cache_25d.tar").exists() else (p2_dir / "P1_cache_25d")
    p1_3d_src = (p2_dir / "P1_cache_3d.tar") if (p2_dir / "P1_cache_3d.tar").exists() else (p2_dir / "P1_cache_3d")

    # Locate P0 caches (for Calculation 1.6 per-fold 3-seed on P0)
    p0_25_src = args.p0_cache_25d or (root / "04_stage3_external_swiss/swiss_cache_25d.tar")
    if not p0_25_src.exists():
        p0_25_src = root / "04_stage3_external_swiss/cache_25d"
    p0_3d_src = args.p0_cache_3d or (root / "04_stage3_external_swiss/swiss_cache_3d.tar")
    if not p0_3d_src.exists():
        p0_3d_src = root / "04_stage3_external_swiss/cache_3d"

    print("Loading P1 caches into RAM...", flush=True)
    p1_25_map = load_npz_dict_from_tar_or_dir(p1_25_src, qc_df)
    p1_3d_map = load_npz_dict_from_tar_or_dir(p1_3d_src, qc_df)

    has_p0_cache = p0_25_src.exists() and p0_3d_src.exists()
    p0_25_map = load_npz_dict_from_tar_or_dir(p0_25_src, qc_df) if has_p0_cache else None
    p0_3d_map = load_npz_dict_from_tar_or_dir(p0_3d_src, qc_df) if has_p0_cache else None
    print(f"P0 cache available for 1.6 per-fold P0 re-inference: {has_p0_cache}", flush=True)

    arm_jobs = [
        ("2.5D", "A", root / "02_stage2_lld_dev/arm_A_weights_preds.tar"),
        ("2.5D", "V", root / "02_stage2_lld_dev/arm_V_weights_preds.tar"),
        ("2.5D", "AV", root / "02_stage2_lld_dev/arm_AV_weights_preds.tar"),
        ("2.5D", "AVD", root / "02_stage2_lld_dev/arm_AVD_weights_preds.tar"),
        ("2.5D", "Geom-Mask", root / "02_stage2_lld_dev/arm_Geom-Mask_weights_preds.tar"),
        ("3D", "A", root / "02_stage2_lld_dev/tier2_3d/arm_3d_A_weights_preds.tar"),
        ("3D", "V", root / "02_stage2_lld_dev/tier2_3d/arm_3d_V_weights_preds.tar"),
        ("3D", "AV", root / "02_stage2_lld_dev/tier2_3d/arm_3d_AV_weights_preds.tar"),
        ("3D", "AVD", root / "02_stage2_lld_dev/tier2_3d/arm_3d_AVD_weights_preds.tar"),
    ]

    p1_ens: Dict[str, np.ndarray] = {}
    p1_folds: Dict[str, Dict[int, np.ndarray]] = {}
    p0_ens: Dict[str, np.ndarray] = {}
    p0_folds: Dict[str, Dict[int, np.ndarray]] = {}

    # Merge P0 15-model predictions from frozen stage3b_external_predictions.csv (guaranteed exact!)
    p0_m = qc_df[["patient_id", "lesion_id", "hcc_label"]].merge(
        p0_preds_orig, on=["patient_id", "lesion_id"], how="left", suffixes=("", "_dup")
    )

    for dim, arm, tpath in arm_jobs:
        mid = f"{dim}_{arm}"
        print(f"Running frozen 15-model inference for {mid}...", flush=True)
        x_p1 = build_input_batch_25d(qc_df, p1_25_map, arm) if dim == "2.5D" else build_input_batch_3d(qc_df, p1_3d_map, arm)
        bs = 64 if dim == "2.5D" else 16
        ens15_p1, folds_p1 = run_arm_inference_from_tar(tpath, x_p1, dim, arm, device, batch_size=bs)
        p1_ens[mid] = ens15_p1
        p1_folds[mid] = folds_p1

        # P0 from frozen CSV (or re-run if P0 cache present for per-fold 1.6)
        p0_col = f"prob_{mid}" if f"prob_{mid}" in p0_m.columns else mid
        if p0_col in p0_m.columns:
            p0_ens[mid] = p0_m[p0_col].to_numpy(dtype=np.float64)
        if has_p0_cache:
            x_p0 = build_input_batch_25d(qc_df, p0_25_map, arm) if dim == "2.5D" else build_input_batch_3d(qc_df, p0_3d_map, arm)
            ens15_p0, folds_p0 = run_arm_inference_from_tar(tpath, x_p0, dim, arm, device, batch_size=bs)
            if mid not in p0_ens:
                p0_ens[mid] = ens15_p0
            p0_folds[mid] = folds_p0

    # Add LateFusion for 2.5D and 3D (supports both scalar and per-fold 5-element list weights)
    for dim in ["2.5D", "3D"]:
        w_raw = lf_w.get(dim, 0.5)
        w_f = [float(w_raw[f]) for f in FOLDS] if isinstance(w_raw, (list, tuple)) else [float(w_raw)] * len(FOLDS)
        w_mean = float(np.mean(w_f))
        mid = f"{dim}_LateFusion"
        p1_folds[mid] = {f: w_f[f] * p1_folds[f"{dim}_A"][f] + (1.0 - w_f[f]) * p1_folds[f"{dim}_V"][f] for f in FOLDS}
        p1_ens[mid] = np.mean([p1_folds[mid][f] for f in FOLDS], axis=0)
        p0_col = f"prob_{mid}"
        if p0_col in p0_m.columns:
            p0_ens[mid] = p0_m[p0_col].to_numpy(dtype=np.float64)
        else:
            p0_ens[mid] = w_mean * p0_ens[f"{dim}_A"] + (1.0 - w_mean) * p0_ens[f"{dim}_V"]
        if has_p0_cache:
            p0_folds[mid] = {f: w_f[f] * p0_folds[f"{dim}_A"][f] + (1.0 - w_f[f]) * p0_folds[f"{dim}_V"][f] for f in FOLDS}

    out_dir = root / "10_postlock_v1_supplement/phase2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save P1 predictions CSV
    df_p1 = qc_df[["patient_id", "lesion_id", "hcc_label"]].copy()
    for mid, arr in p1_ens.items():
        df_p1[f"prob_{mid}"] = arr
    df_p1.to_csv(out_dir / "preds_p1_external_full.csv", index=False)

    # Save per-fold 3-seed predictions
    for tag, fdict in [("p1", p1_folds), ("p0", p0_folds)]:
        if not fdict:
            continue
        df_f = qc_df[["patient_id", "lesion_id", "hcc_label"]].copy()
        for mid, fm in fdict.items():
            for f in FOLDS:
                df_f[f"prob_{mid}_fold{f}"] = fm[f]
        df_f.to_csv(out_dir / f"preds_{tag}_per_fold_3seed.csv", index=False)

    # Build cohort masks for 2x2 paired analysis (Calculation 2.2)
    # Identify mask completeness from qc_df columns (exact same definition as Stage 3A)
    y_all = qc_df["hcc_label"].to_numpy(dtype=int)
    pids_all = qc_df["patient_id"].to_numpy()
    has_a = qc_df["has_mask_A"].astype(bool).to_numpy() if "has_mask_A" in qc_df.columns else np.ones(len(qc_df), dtype=bool)
    has_v = qc_df["has_mask_V"].astype(bool).to_numpy() if "has_mask_V" in qc_df.columns else np.ones(len(qc_df), dtype=bool)
    has_d = qc_df["has_mask_delay"].astype(bool).to_numpy() if "has_mask_delay" in qc_df.columns else (
        qc_df["has_mask_D"].astype(bool).to_numpy() if "has_mask_D" in qc_df.columns else np.ones(len(qc_df), dtype=bool)
    )
    cohorts = {
        "all_140": np.ones(len(qc_df), dtype=bool),
        "complete_AVD_103": has_a & has_v & has_d,
        "complete_AV_115": has_a & has_v,
    }

    # Table 2.2: 2x2 AUROC + paired (P1 - P0) delta + phase gains
    rows_22 = []
    for cname, cmask in cohorts.items():
        yc = y_all[cmask]; pc = pids_all[cmask]
        n_pos, n_neg = int(yc.sum()), int((yc == 0).sum())
        for mid in list(p1_ens.keys()):
            a0 = exact_mw_auroc(yc, p0_ens[mid][cmask])
            a1 = exact_mw_auroc(yc, p1_ens[mid][cmask])
            lo0, hi0 = cluster_bootstrap_ci(yc, p0_ens[mid][cmask], None, pc)
            lo1, hi1 = cluster_bootstrap_ci(yc, p1_ens[mid][cmask], None, pc)
            d_lo, d_hi = cluster_bootstrap_ci(yc, p1_ens[mid][cmask], p0_ens[mid][cmask], pc)
            rows_22.append({
                "cohort": cname, "n_lesions": int(cmask.sum()), "n_hcc": n_pos, "n_ctrl": n_neg,
                "metric_type": "single_model_P1_vs_P0", "comparison": mid,
                "P0_val": a0, "P0_ci_lo": lo0, "P0_ci_hi": hi0,
                "P1_val": a1, "P1_ci_lo": lo1, "P1_ci_hi": hi1,
                "P1_minus_P0": a1 - a0, "diff_ci_lo": d_lo, "diff_ci_hi": d_hi,
            })
        # Phase gains under P0 and P1
        for dim in ["2.5D", "3D"]:
            for m1, m2 in [(f"{dim}_AV", f"{dim}_A"), (f"{dim}_AV", f"{dim}_V"),
                           (f"{dim}_AV", f"{dim}_LateFusion"), (f"{dim}_AVD", f"{dim}_AV"),
                           (f"{dim}_AVD", f"{dim}_A")]:
                g0 = exact_mw_auroc(yc, p0_ens[m1][cmask]) - exact_mw_auroc(yc, p0_ens[m2][cmask])
                g1 = exact_mw_auroc(yc, p1_ens[m1][cmask]) - exact_mw_auroc(yc, p1_ens[m2][cmask])
                lo0, hi0 = cluster_bootstrap_ci(yc, p0_ens[m1][cmask], p0_ens[m2][cmask], pc)
                lo1, hi1 = cluster_bootstrap_ci(yc, p1_ens[m1][cmask], p1_ens[m2][cmask], pc)
                rows_22.append({
                    "cohort": cname, "n_lesions": int(cmask.sum()), "n_hcc": n_pos, "n_ctrl": n_neg,
                    "metric_type": "phase_gain", "comparison": f"{m1}_minus_{m2}",
                    "P0_val": g0, "P0_ci_lo": lo0, "P0_ci_hi": hi0,
                    "P1_val": g1, "P1_ci_lo": lo1, "P1_ci_hi": hi1,
                    "P1_minus_P0": g1 - g0, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan,
                })
    df_22 = pd.DataFrame(rows_22)
    df_22.to_csv(out_dir / "table_2_2_registration_2x2_auroc_and_gains.csv", index=False)

    # Table 1.6: Ensemble Size Consistency (3-seed per fold vs 15-model ensemble at SAME locked threshold)
    rows_16 = []
    for cond, ens_d, fld_d in [("P0_orig", p0_ens, p0_folds), ("P1_registered", p1_ens, p1_folds)]:
        if not fld_d:
            continue
        for mid in list(ens_d.keys()):
            thr_lk = float(thr_map.get(mid, {}).get("thr_spec90", np.nan))
            a15 = exact_mw_auroc(y_all, ens_d[mid])
            s15 = float(np.mean((ens_d[mid] >= thr_lk)[y_all == 1])) if np.isfinite(thr_lk) else np.nan
            sp15 = float(np.mean((ens_d[mid] < thr_lk)[y_all == 0])) if np.isfinite(thr_lk) else np.nan
            f_aucs, f_sens, f_spec = [], [], []
            for f in FOLDS:
                pf = fld_d[mid][f]
                f_aucs.append(exact_mw_auroc(y_all, pf))
                if np.isfinite(thr_lk):
                    f_sens.append(float(np.mean((pf >= thr_lk)[y_all == 1])))
                    f_spec.append(float(np.mean((pf < thr_lk)[y_all == 0])))
            rows_16.append({
                "condition": cond, "model_id": mid, "locked_gate3_thr": thr_lk,
                "ens15_auroc": a15, "fold3_auroc_mean": float(np.mean(f_aucs)), "fold3_auroc_sd": float(np.std(f_aucs, ddof=1)),
                "fold3_aurocs": ";".join(f"{x:.4f}" for x in f_aucs),
                "auroc_diff_15_minus_3mean": a15 - float(np.mean(f_aucs)),
                "ens15_sens_locked": s15, "fold3_sens_mean": float(np.mean(f_sens)) if f_sens else np.nan,
                "ens15_spec_locked": sp15, "fold3_spec_mean": float(np.mean(f_spec)) if f_spec else np.nan,
            })
    df_16 = pd.DataFrame(rows_16)
    df_16.to_csv(out_dir / "table_1_6_ensemble_consistency_p0_and_p1.csv", index=False)

    print("\n=== TABLE 2.2 SUMMARY (all_140 & complete_AVD_103) ===")
    sub = df_22[(df_22["metric_type"] == "single_model_P1_vs_P0") & (df_22["cohort"].isin(["all_140", "complete_AVD_103"]))]
    print(sub[["cohort", "comparison", "P0_val", "P1_val", "P1_minus_P0"]].to_string(index=False))
    print(f"\n=== DONE in {time.time()-t0:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()

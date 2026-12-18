#!/usr/bin/env python3
"""
Post-Lock Supplement Amendment v1.0 — Calculation 1.3 (Cross-Fitted Inner-Val Operating Points)
Reads exact fold-internal inner-val predictions (`va_probs`, `in_va_idx`) and outer test-fold
predictions (`te_probs`, `te_idx`) directly from frozen `arm_*_weights_preds.tar` archives
without modifying any weights or retraining.

For each fold k in 0..4:
  - Averages 3 seeds' calibrated inner-val HCC probabilities (`va_probs[:, 6]`).
  - Determines fold-specific threshold `thr_k` achieving >=90% specificity on fold k's
    inner-val non-HCC cases (exact same quantile/threshold rule as Stage 2 Gate 3).
  - Applies `thr_k` to fold k's outer held-out test patients (`te_probs[:, 6]`) -> strictly
    out-of-fold cross-fitted sensitivity and specificity (eliminates OOF threshold optimism).
  - Also applies each fold's 3-seed `thr_k` reference for comparison with locked Gate 3 OOF threshold.

Outputs saved to:
  <project_root>/10_postlock_v1_supplement/phase1_stats/table_1_3_crossfitted_operating_point.csv
"""
from __future__ import annotations
import argparse, io, json, tarfile, time
from pathlib import Path
import numpy as np
import pandas as pd

HCC_CLASS_ID = 6
SEEDS = [42, 1024, 2026]
FOLDS = [0, 1, 2, 3, 4]
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261208


def choose_spec90_threshold(scores: np.ndarray, y_bin: np.ndarray, target_spec: float = 0.90) -> float:
    """Smallest threshold achieving specificity >= target_spec on non-HCC (y_bin == 0)."""
    neg = np.sort(scores[y_bin == 0])
    if len(neg) == 0:
        return 0.5
    # Exact empirical quantile: fraction of neg < thr >= target_spec
    cands = np.unique(np.concatenate([neg, [1.0 + 1e-6]]))
    for t in cands:
        if float(np.mean(neg < t)) >= target_spec:
            return float(t)
    return float(neg[-1] + 1e-6)


def load_arm_fold_preds_from_tar(tar_path: Path, arm: str, is_3d: bool = False):
    """Extract per-(fold, seed) npz from tar archive in memory."""
    out = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            bn = Path(m.name).name
            # Match fold{f}_seed{s}.npz
            for f in FOLDS:
                for s in SEEDS:
                    if bn == f"fold{f}_seed{s}.npz":
                        raw = tf.extractfile(m).read()
                        npz = np.load(io.BytesIO(raw))
                        out[(f, s)] = {k: npz[k].copy() for k in npz.files}
    return out


def patient_cluster_bootstrap_sens_spec(y_bin: np.ndarray, pred_bin: np.ndarray, pids: np.ndarray, B: int = BOOTSTRAP_B):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    uniq = np.unique(pids)
    pid_to_idx = {p: np.where(pids == p)[0] for p in uniq}
    sens_b, spec_b = [], []
    for _ in range(B):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in samp])
        yb = y_bin[idx]; pb = pred_bin[idx]
        if np.any(yb == 1) and np.any(yb == 0):
            sens_b.append(float(np.mean(pb[yb == 1] == 1)))
            spec_b.append(float(np.mean(pb[yb == 0] == 0)))
    return (
        float(np.percentile(sens_b, 2.5)), float(np.percentile(sens_b, 97.5)),
        float(np.percentile(spec_b, 2.5)), float(np.percentile(spec_b, 97.5)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/Liver_MRI_HCC_Audit"))
    args = ap.parse_args()
    t0 = time.time()

    root = args.project_root
    folds_df = pd.read_csv(root / "01_stage1_audit_and_tier0/folds_5.csv")
    y_all = (folds_df["category_id"].to_numpy() == HCC_CLASS_ID).astype(int)
    pids_all = folds_df["patient_id"].to_numpy()
    manifest = json.loads((root / "03_freeze_manifest/lock_gate3_manifest.json").read_text(encoding="utf-8"))
    lf_w = manifest.get("late_fusion_weights_w_A", {})
    thr_locked_map = manifest.get("thresholds", {})

    arm_tars = [
        ("2.5D", "A", root / "02_stage2_lld_dev/arm_A_weights_preds.tar"),
        ("2.5D", "V", root / "02_stage2_lld_dev/arm_V_weights_preds.tar"),
        ("2.5D", "AV", root / "02_stage2_lld_dev/arm_AV_weights_preds.tar"),
        ("2.5D", "AVD", root / "02_stage2_lld_dev/arm_AVD_weights_preds.tar"),
        ("3D", "A", root / "02_stage2_lld_dev/tier2_3d/arm_3d_A_weights_preds.tar"),
        ("3D", "V", root / "02_stage2_lld_dev/tier2_3d/arm_3d_V_weights_preds.tar"),
        ("3D", "AV", root / "02_stage2_lld_dev/tier2_3d/arm_3d_AV_weights_preds.tar"),
        ("3D", "AVD", root / "02_stage2_lld_dev/tier2_3d/arm_3d_AVD_weights_preds.tar"),
    ]

    cache_va_te = {}
    rows = []
    for dim, arm, tpath in arm_tars:
        if not tpath.exists():
            print(f"[SKIP] Missing {tpath}")
            continue
        mid = f"{dim}_{arm}"
        print(f"Processing {mid} from {tpath.name}...", flush=True)
        d = load_arm_fold_preds_from_tar(tpath, arm, is_3d=(dim == "3D"))
        cache_va_te[(dim, arm)] = d

        oof_scores = np.full(len(folds_df), np.nan, dtype=np.float64)
        oof_pred_cf = np.zeros(len(folds_df), dtype=int)
        fold_thrs = []

        for f in FOLDS:
            va_list, te_list = [], []
            va_idx = te_idx = None
            for s in SEEDS:
                if (f, s) not in d:
                    continue
                rec = d[(f, s)]
                va_idx = rec["in_va_idx"]
                te_idx = rec["te_idx"]
                va_p = rec["va_probs"][:, HCC_CLASS_ID]
                te_p = rec["te_probs"][:, HCC_CLASS_ID]
                va_list.append(va_p); te_list.append(te_p)
            if not va_list:
                continue
            va_mean = np.mean(va_list, axis=0)
            te_mean = np.mean(te_list, axis=0)
            thr_f = choose_spec90_threshold(va_mean, y_all[va_idx], target_spec=0.90)
            fold_thrs.append(thr_f)
            oof_scores[te_idx] = te_mean
            oof_pred_cf[te_idx] = (te_mean >= thr_f).astype(int)

        valid = np.isfinite(oof_scores)
        yb = y_all[valid]; pb = oof_pred_cf[valid]; pids = pids_all[valid]
        sens_cf = float(np.mean(pb[yb == 1] == 1))
        spec_cf = float(np.mean(pb[yb == 0] == 0))
        tp = int(np.sum((pb == 1) & (yb == 1)))
        fn = int(np.sum((pb == 0) & (yb == 1)))
        fp = int(np.sum((pb == 1) & (yb == 0)))
        tn = int(np.sum((pb == 0) & (yb == 0)))
        s_lo, s_hi, sp_lo, sp_hi = patient_cluster_bootstrap_sens_spec(yb, pb, pids)

        # Compare against locked OOF threshold
        thr_lk = float(thr_locked_map.get(mid, {}).get("thr_spec90", np.nan))
        sens_lk = float(np.mean((oof_scores[valid] >= thr_lk)[yb == 1])) if np.isfinite(thr_lk) else np.nan
        spec_lk = float(np.mean((oof_scores[valid] < thr_lk)[yb == 0])) if np.isfinite(thr_lk) else np.nan

        rows.append({
            "model_id": mid,
            "n_patients": int(valid.sum()),
            "locked_oof_thr": thr_lk,
            "locked_oof_sens": sens_lk,
            "locked_oof_spec": spec_lk,
            "crossfit_thr_mean": float(np.mean(fold_thrs)),
            "crossfit_thr_sd": float(np.std(fold_thrs, ddof=1)) if len(fold_thrs) > 1 else 0.0,
            "crossfit_thr_folds": ";".join(f"{x:.4f}" for x in fold_thrs),
            "crossfit_sens": sens_cf,
            "crossfit_sens_ci95_lo": s_lo,
            "crossfit_sens_ci95_hi": s_hi,
            "crossfit_spec": spec_cf,
            "crossfit_spec_ci95_lo": sp_lo,
            "crossfit_spec_ci95_hi": sp_hi,
            "cf_TP": tp, "cf_FN": fn, "cf_FP": fp, "cf_TN": tn,
            "sens_diff_cf_minus_locked": sens_cf - sens_lk if np.isfinite(sens_lk) else np.nan,
            "spec_diff_cf_minus_locked": spec_cf - spec_lk if np.isfinite(spec_lk) else np.nan,
        })

    # Also compute LateFusion cross-fitted for 2.5D and 3D
    for dim in ["2.5D", "3D"]:
        if (dim, "A") not in cache_va_te or (dim, "V") not in cache_va_te:
            continue
        w_raw = lf_w.get(dim, 0.5)
        dA, dV = cache_va_te[(dim, "A")], cache_va_te[(dim, "V")]
        oof_scores = np.full(len(folds_df), np.nan, dtype=np.float64)
        oof_pred_cf = np.zeros(len(folds_df), dtype=int)
        fold_thrs = []
        for f in FOLDS:
            w_a = float(w_raw[f]) if isinstance(w_raw, (list, tuple)) else float(w_raw)
            vaA = np.mean([dA[(f, s)]["va_probs"][:, HCC_CLASS_ID] for s in SEEDS if (f, s) in dA], axis=0)
            vaV = np.mean([dV[(f, s)]["va_probs"][:, HCC_CLASS_ID] for s in SEEDS if (f, s) in dV], axis=0)
            teA = np.mean([dA[(f, s)]["te_probs"][:, HCC_CLASS_ID] for s in SEEDS if (f, s) in dA], axis=0)
            teV = np.mean([dV[(f, s)]["te_probs"][:, HCC_CLASS_ID] for s in SEEDS if (f, s) in dV], axis=0)
            va_idx = dA[(f, SEEDS[0])]["in_va_idx"]
            te_idx = dA[(f, SEEDS[0])]["te_idx"]
            va_lf = w_a * vaA + (1.0 - w_a) * vaV
            te_lf = w_a * teA + (1.0 - w_a) * teV
            thr_f = choose_spec90_threshold(va_lf, y_all[va_idx], target_spec=0.90)
            fold_thrs.append(thr_f)
            oof_scores[te_idx] = te_lf
            oof_pred_cf[te_idx] = (te_lf >= thr_f).astype(int)
        valid = np.isfinite(oof_scores)
        yb = y_all[valid]; pb = oof_pred_cf[valid]; pids = pids_all[valid]
        sens_cf = float(np.mean(pb[yb == 1] == 1))
        spec_cf = float(np.mean(pb[yb == 0] == 0))
        s_lo, s_hi, sp_lo, sp_hi = patient_cluster_bootstrap_sens_spec(yb, pb, pids)
        mid = f"{dim}_LateFusion"
        thr_lk = float(thr_locked_map.get(mid, {}).get("thr_spec90", np.nan))
        sens_lk = float(np.mean((oof_scores[valid] >= thr_lk)[yb == 1])) if np.isfinite(thr_lk) else np.nan
        spec_lk = float(np.mean((oof_scores[valid] < thr_lk)[yb == 0])) if np.isfinite(thr_lk) else np.nan
        rows.append({
            "model_id": mid,
            "n_patients": int(valid.sum()),
            "locked_oof_thr": thr_lk, "locked_oof_sens": sens_lk, "locked_oof_spec": spec_lk,
            "crossfit_thr_mean": float(np.mean(fold_thrs)),
            "crossfit_thr_sd": float(np.std(fold_thrs, ddof=1)),
            "crossfit_thr_folds": ";".join(f"{x:.4f}" for x in fold_thrs),
            "crossfit_sens": sens_cf, "crossfit_sens_ci95_lo": s_lo, "crossfit_sens_ci95_hi": s_hi,
            "crossfit_spec": spec_cf, "crossfit_spec_ci95_lo": sp_lo, "crossfit_spec_ci95_hi": sp_hi,
            "cf_TP": int(np.sum((pb == 1) & (yb == 1))), "cf_FN": int(np.sum((pb == 0) & (yb == 1))),
            "cf_FP": int(np.sum((pb == 1) & (yb == 0))), "cf_TN": int(np.sum((pb == 0) & (yb == 0))),
            "sens_diff_cf_minus_locked": sens_cf - sens_lk if np.isfinite(sens_lk) else np.nan,
            "spec_diff_cf_minus_locked": spec_cf - spec_lk if np.isfinite(spec_lk) else np.nan,
        })

    out_dir = root / "10_postlock_v1_supplement/phase1_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "table_1_3_crossfitted_operating_point.csv"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(df_out[["model_id", "locked_oof_sens", "crossfit_sens", "locked_oof_spec", "crossfit_spec"]].to_string(index=False))
    print(f"\nSaved {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

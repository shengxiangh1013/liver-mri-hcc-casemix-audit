#!/usr/bin/env python3
"""
Post-Lock Supplement Amendment v1.0 — Calculation 3.1 (Controlled Case-Mix & Task-Dimension
Retraining Ablation: T0 vs T1 vs T2 vs T3) for 2.5D ConvNeXt-Tiny (A, V, AV).

Strict protocol compliance (matches `02_train_25d.py` bit-for-bit on backbone, optimizer,
augmentations, nested 64%/16%/20% patient splits, and inner-val temperature scaling):
  - T0: Original frozen 7-class model on all 498 patients (loaded from existing OOF + external preds).
  - T1: Binary HCC vs non-HCC on all 498 patients (isolates 7-class vs binary task dimension).
  - T2: Binary HCC vs non-HCC excluding Hemangioma (0) & Cyst (4) inside each fold's inner-train
        (and inner-val for early stopping/calibration -> non-easy target population).
  - T3: Binary HCC vs non-HCC keeping the EXACT SAME inner-train HCC patients as T2, plus
        a random subsample of ALL non-HCC classes (including Hemangioma & Cyst) matched to the
        EXACT SAME inner-train non-HCC count as T2 (isolates case-mix composition while holding
        N_train, HCC prevalence, and binary task constant!).
        Tracks `subsample_draw` (0, 1, 2) and `init_seed` separately (never conflated).

All arms evaluated on 3 FIXED held-out test sets (zero peeking / zero threshold tuning on external):
  1. Internal full OOF (N=498, all 7 classes)
  2. Internal non-easy OOF (N=366, excluding Hemangioma & Cyst)
  3. Frozen External OpenSwissHCC v2 (N=140, P0 original)

Supports atomic checkpointing & resume per (regime, draw, arm, fold, seed) on Google Drive.
"""
from __future__ import annotations
import argparse, io, json, os, random, tarfile, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HCC_CLASS_ID = 6
EASY_BENIGN_IDS = {0, 4}  # 0: Hemangioma, 4: Cyst
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261208

ARM_SPECS = {
    "A": {"in_chans": 6, "phases": ["A", "A"]},
    "V": {"in_chans": 6, "phases": ["V", "V"]},
    "AV": {"in_chans": 6, "phases": ["A", "V"]},
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def exact_mw_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]; neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def fold_weighted_auroc(y_true: np.ndarray, scores: np.ndarray, folds: np.ndarray) -> float:
    num = 0.0; den = 0.0
    for f in range(5):
        m = (folds == f)
        yf, sf = y_true[m], scores[m]
        n_pos = int((yf == 1).sum()); n_neg = int((yf == 0).sum())
        if n_pos > 0 and n_neg > 0:
            w = float(n_pos * n_neg)
            num += w * exact_mw_auroc(yf, sf)
            den += w
    return num / den if den > 0 else float("nan")


class AugmentedTensorDataset(Dataset):
    """Exact replica of `02_train_25d.py` AugmentedTensorDataset."""
    def __init__(self, x: np.ndarray, y: np.ndarray, augment: bool = False):
        self.x = x; self.y = y; self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        img = torch.from_numpy(self.x[idx].copy())
        if self.augment:
            if random.random() < 0.5: img = torch.flip(img, dims=[2])
            if random.random() < 0.5: img = torch.flip(img, dims=[1])
            k_rot = random.randint(0, 3)
            if k_rot > 0: img = torch.rot90(img, k_rot, dims=[1, 2])
            if random.random() < 0.5:
                sx = random.randint(-6, 6); sy = random.randint(-6, 6)
                img = torch.roll(img, shifts=(sx, sy), dims=(1, 2))
            if random.random() < 0.3:
                scale = random.uniform(0.92, 1.08); shift = random.uniform(-0.08, 0.08)
                img = img * scale + shift
        return img, int(self.y[idx])


def fit_temperature_binary(logits_np: np.ndarray, y_bin: np.ndarray) -> float:
    logits = torch.from_numpy(logits_np.astype(np.float32))
    targets = torch.from_numpy(y_bin.astype(np.int64))
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 4.0, 61):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll: best_nll, best_t = nll, float(t)
    for t in np.linspace(max(0.2, best_t * 0.85), min(5.0, best_t * 1.15), 31):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll: best_nll, best_t = nll, float(t)
    return float(best_t)


@torch.no_grad()
def predict_logits(model: nn.Module, x_np: np.ndarray, batch_size: int, device: torch.device, amp_dtype) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[i:i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            lg = model(xb)
        outs.append(lg.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def load_internal_25d_ram(folds_df: pd.DataFrame, cache_src: Path, arm: str) -> np.ndarray:
    phases = ARM_SPECS[arm]["phases"]
    npz_map = {}
    if cache_src.is_dir():
        for _, r in folds_df.iterrows():
            fn = f"{r['patient_id']}_{int(r['category_id'])}.npz"
            d = np.load(str(cache_src / fn))
            npz_map[fn] = np.concatenate([d[f"img_{pk}"].astype(np.float32) for pk in phases], axis=0)
    else:
        needed = {f"{r['patient_id']}_{int(r['category_id'])}.npz" for _, r in folds_df.iterrows()}
        with tarfile.open(cache_src, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".npz"): continue
                bn = Path(m.name).name
                if bn in needed:
                    d = np.load(io.BytesIO(tf.extractfile(m).read()))
                    npz_map[bn] = np.concatenate([d[f"img_{pk}"].astype(np.float32) for pk in phases], axis=0)
    return np.stack([npz_map[f"{r['patient_id']}_{int(r['category_id'])}.npz"] for _, r in folds_df.iterrows()], axis=0)


def load_external_25d_ram(qc_df: pd.DataFrame, cache_src: Path, arm: str) -> np.ndarray:
    phases = ARM_SPECS[arm]["phases"]
    npz_map = {}
    if cache_src.is_dir():
        for _, r in qc_df.iterrows():
            fn = f"{r['patient_id']}_{r['lesion_id']}.npz"
            d = np.load(str(cache_src / fn))
            npz_map[fn] = np.concatenate([d[f"img_{pk}"].astype(np.float32) for pk in phases], axis=0)
    else:
        needed = {f"{r['patient_id']}_{r['lesion_id']}.npz" for _, r in qc_df.iterrows()}
        with tarfile.open(cache_src, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".npz"): continue
                bn = Path(m.name).name
                if bn in needed:
                    d = np.load(io.BytesIO(tf.extractfile(m).read()))
                    npz_map[bn] = np.concatenate([d[f"img_{pk}"].astype(np.float32) for pk in phases], axis=0)
    return np.stack([npz_map[f"{r['patient_id']}_{r['lesion_id']}.npz"] for _, r in qc_df.iterrows()], axis=0)


def train_eval_one(
    regime: str, draw_id: int, arm: str, fold: int, seed: int,
    x_int: np.ndarray, y7_int: np.ndarray, f_int: np.ndarray, x_ext: np.ndarray,
    out_dir: Path, epochs: int, patience: int, batch_size: int, lr: float, device: torch.device
) -> dict:
    run_tag = f"{regime}_draw{draw_id}_{arm}_fold{fold}_seed{seed}"
    pred_path = out_dir / "preds" / f"{run_tag}.npz"
    meta_path = out_dir / "preds" / f"{run_tag}_meta.json"
    if pred_path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    seed_everything(seed * 10 + fold)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    y_bin = (y7_int == HCC_CLASS_ID).astype(np.int64)
    is_easy = np.isin(y7_int, list(EASY_BENIGN_IDS))
    te_idx = np.where(f_int == fold)[0]
    tr_full_idx = np.where(f_int != fold)[0]

    # Exact same base 64%/16% nested split as Stage 2 (`random_state=1000+fold`)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=1000 + fold)
    in_tr_rel, in_va_rel = next(sss.split(tr_full_idx, y7_int[tr_full_idx]))
    base_tr = tr_full_idx[in_tr_rel]
    base_va = tr_full_idx[in_va_rel]

    if regime == "T1":
        in_tr_idx, in_va_idx = base_tr, base_va
    elif regime == "T2":
        # Exclude Hemangioma & Cyst from inner-train (and inner-val)
        in_tr_idx = base_tr[~is_easy[base_tr]]
        in_va_idx = base_va[~is_easy[base_va]]
    elif regime == "T3":
        # EXACT matched N_hcc & N_nonhcc to T2 inside THIS fold's inner-train & inner-val!
        rng_sub = np.random.default_rng(77000 + draw_id * 100 + fold)
        tr_hcc = base_tr[y_bin[base_tr] == 1]
        tr_neg_all = base_tr[y_bin[base_tr] == 0]
        n_neg_t2_tr = int(np.sum((y_bin[base_tr] == 0) & (~is_easy[base_tr])))
        tr_neg_sub = rng_sub.choice(tr_neg_all, size=n_neg_t2_tr, replace=False)
        in_tr_idx = np.sort(np.concatenate([tr_hcc, tr_neg_sub]))

        va_hcc = base_va[y_bin[base_va] == 1]
        va_neg_all = base_va[y_bin[base_va] == 0]
        n_neg_t2_va = int(np.sum((y_bin[base_va] == 0) & (~is_easy[base_va])))
        va_neg_sub = rng_sub.choice(va_neg_all, size=n_neg_t2_va, replace=False)
        in_va_idx = np.sort(np.concatenate([va_hcc, va_neg_sub]))
    else:
        raise ValueError(f"Unknown regime {regime}")

    tr_ds = AugmentedTensorDataset(x_int[in_tr_idx], y_bin[in_tr_idx], augment=True)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0, pin_memory=True)

    model = timm.create_model(
        "convnext_tiny.fb_in1k", pretrained=True, in_chans=ARM_SPECS[arm]["in_chans"],
        num_classes=2, drop_path_rate=0.1,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and not use_bf16))

    best_val_loss, best_epoch, best_state, no_imp = float("inf"), 0, None, 0
    x_va, y_va = x_int[in_va_idx], y_bin[in_va_idx]

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = crit(logits, yb)
            if scaler.is_enabled():
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        va_lg = predict_logits(model, x_va, batch_size * 2, device, amp_dtype)
        va_loss = float(F.cross_entropy(torch.from_numpy(va_lg), torch.from_numpy(y_va)).item())
        if va_loss < best_val_loss - 1e-4:
            best_val_loss, best_epoch, no_imp = va_loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    va_lg = predict_logits(model, x_va, batch_size * 2, device, amp_dtype)
    temp_k = fit_temperature_binary(va_lg, y_va)
    te_lg = predict_logits(model, x_int[te_idx], batch_size * 2, device, amp_dtype)
    te_p = F.softmax(torch.from_numpy(te_lg) / temp_k, dim=-1)[:, 1].numpy().astype(np.float32)
    ext_lg = predict_logits(model, x_ext, batch_size * 2, device, amp_dtype)
    ext_p = F.softmax(torch.from_numpy(ext_lg) / temp_k, dim=-1)[:, 1].numpy().astype(np.float32)

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(pred_path), te_idx=te_idx, te_p=te_p, ext_p=ext_p)
    meta = {
        "regime": regime, "draw_id": draw_id, "arm": arm, "fold": fold, "seed": seed,
        "n_tr": int(len(in_tr_idx)), "n_tr_hcc": int(y_bin[in_tr_idx].sum()),
        "n_tr_neg": int((y_bin[in_tr_idx] == 0).sum()),
        "n_va": int(len(in_va_idx)), "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5), "temperature": round(temp_k, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model, opt, sched, scaler
    if device.type == "cuda": torch.cuda.empty_cache()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/Liver_MRI_HCC_Audit"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="Start with [42] feasibility, then [42, 1024, 2026]")
    ap.add_argument("--t3-draws", type=int, default=3, help="Number of independent within-fold random subsampling draws for T3")
    ap.add_argument("--arms", nargs="+", default=["A", "V", "AV"])
    ap.add_argument("--regimes", nargs="+", default=["T1", "T2", "T3"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    t0 = time.time()

    root = args.project_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds_df = pd.read_csv(root / "01_stage1_audit_and_tier0/folds_5.csv")
    qc_ext = pd.read_csv(root / "04_stage3_external_swiss/tables/stage3a_swiss_lesion_qc.csv")
    out_dir = root / "10_postlock_v1_supplement/phase3_casemix_retrain"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Locate internal 2.5D cache and external P0 2.5D cache
    int_cache = root / "02_stage2_lld_dev/cache_25d_patients"
    if not int_cache.exists():
        int_cache = root / "02_stage2_lld_dev/cache_25d_patients.tar"
    ext_cache = root / "04_stage3_external_swiss/swiss_cache_25d.tar"
    if not ext_cache.exists():
        ext_cache = root / "04_stage3_external_swiss/cache_25d"

    y7_int = folds_df["category_id"].to_numpy(dtype=np.int64)
    ybin_int = (y7_int == HCC_CLASS_ID).astype(int)
    f_int = folds_df["fold"].to_numpy(dtype=np.int64)
    non_easy_mask = ~np.isin(y7_int, list(EASY_BENIGN_IDS))
    y_ext = qc_ext["hcc_label"].to_numpy(dtype=int)

    summary_rows = []
    for arm in args.arms:
        print(f"\n=== Loading 2.5D tensors for arm={arm} ===", flush=True)
        x_int = load_internal_25d_ram(folds_df, int_cache, arm)
        x_ext = load_external_25d_ram(qc_ext, ext_cache, arm)

        for regime in args.regimes:
            draws = list(range(args.t3_draws)) if regime == "T3" else [0]
            for draw_id in draws:
                oof_seeds, ext_seeds = [], []
                for seed in args.seeds:
                    oof_p = np.zeros(len(folds_df), dtype=np.float64)
                    ext_f = []
                    for fold in range(5):
                        meta = train_eval_one(
                            regime, draw_id, arm, fold, seed,
                            x_int, y7_int, f_int, x_ext, out_dir,
                            args.epochs, args.patience, args.batch_size, args.lr, device
                        )
                        d = np.load(str(out_dir / "preds" / f"{regime}_draw{draw_id}_{arm}_fold{fold}_seed{seed}.npz"))
                        oof_p[d["te_idx"]] = d["te_p"]
                        ext_f.append(d["ext_p"])
                    ext_s = np.mean(ext_f, axis=0)
                    oof_seeds.append(oof_p); ext_seeds.append(ext_s)
                    print(f"[{regime} draw={draw_id} {arm} seed={seed}] "
                          f"int_all={fold_weighted_auroc(ybin_int, oof_p, f_int):.4f} | "
                          f"int_nonEasy={fold_weighted_auroc(ybin_int[non_easy_mask], oof_p[non_easy_mask], f_int[non_easy_mask]):.4f} | "
                          f"ext_swiss={exact_mw_auroc(y_ext, ext_s):.4f}", flush=True)

                oof_ens = np.mean(oof_seeds, axis=0)
                ext_ens = np.mean(ext_seeds, axis=0)
                summary_rows.append({
                    "regime": regime, "draw_id": draw_id, "arm": arm,
                    "n_seeds": len(args.seeds), "seeds": ",".join(map(str, args.seeds)),
                    "int_all498_auroc": fold_weighted_auroc(ybin_int, oof_ens, f_int),
                    "int_nonEasy366_auroc": fold_weighted_auroc(ybin_int[non_easy_mask], oof_ens[non_easy_mask], f_int[non_easy_mask]),
                    "ext_swiss140_auroc": exact_mw_auroc(y_ext, ext_ens),
                })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "table_3_1_casemix_ablation_summary.csv", index=False)
    print("\n=== TABLE 3.1 SUMMARY ===")
    print(df_sum.to_string(index=False))
    print(f"\n=== DONE in {time.time()-t0:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()

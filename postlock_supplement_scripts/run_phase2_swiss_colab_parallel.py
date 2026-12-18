import os, re, sys, gc, json, time, shutil, tarfile, hashlib, tempfile, subprocess, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, label as cc_label, zoom

WORK = Path('/mnt/workspace/OpenSwissHCC_v2')
META_DIR = Path('/mnt/workspace/meta')
OUT_DIR = Path('/mnt/workspace/phase2_out')
TFX_THREADS = 2

TARGET_SPACING = np.array([1.0, 1.0, 3.0], dtype=np.float64)
FOV_SIZE = 192
DEPTH_3D = 32
BOOTSTRAP_SEED = 20261208

PHASE_TO_KEY = {'native': 'pre', 'arterial': 'A', 'venous': 'V', 'delayed': 'delay'}
PHASE_TOKENS = {
    'native': ['native', 'pre', 'unenhanced', 't1w_pre', 'dyn-0'],
    'arterial': ['arterial', 'art', 'ttc'],
    'venous': ['venous', 'portal', 'pv', 'pvp'],
    'delayed': ['delayed', 'delay', 'late', 'equil'],
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def _match_phase_name(name_lower: str, phase: str, arterial_subphase: str = '') -> bool:
    if phase == 'arterial':
        if arterial_subphase and arterial_subphase.lower() in name_lower:
            return True
        return any(tok in name_lower for tok in PHASE_TOKENS['arterial'])
    return any(tok in name_lower for tok in PHASE_TOKENS[phase])

def index_subject_files(swiss_root: Path, pid: str):
    raw_niftis, deriv_niftis = [], []
    cand_raw = [swiss_root / pid]
    for shard in sorted(swiss_root.glob('sub-*-sub-*')):
        if shard.is_dir():
            cand_raw.append(shard / pid)
    for d in cand_raw:
        if d.is_dir():
            raw_niftis.extend(sorted(d.rglob('*.nii.gz')))
    deriv_root = swiss_root / 'derivatives'
    if deriv_root.is_dir():
        for sub in deriv_root.iterdir():
            if sub.is_dir() and 'transformed' not in sub.name.lower():
                pdir = sub / pid
                if pdir.is_dir():
                    deriv_niftis.extend(sorted(pdir.rglob('*.nii.gz')))
    return {'raw': raw_niftis, 'deriv': deriv_niftis}

def find_raw_water_image(raw_files, phase, art_sub=''):
    cands = []
    for p in raw_files:
        nl = p.name.lower()
        if any(k in nl for k in ('mask', 'seg', 'label')): continue
        if _match_phase_name(nl, phase, art_sub):
            sc = 0
            if 'water' in nl or '_w.' in nl or '_w_' in nl: sc += 10
            if phase == 'arterial' and art_sub and art_sub.lower() in nl: sc += 20
            if any(k in nl for k in ('fat', 'inphase', 'outphase')): sc -= 10
            cands.append((sc, p))
    if not cands: return None
    cands.sort(key=lambda x: (-x[0], x[1].name))
    return cands[0][1]

def find_liver_mask(deriv_files, phase, art_sub=''):
    cands = []
    for p in deriv_files:
        fl, nl = str(p).lower(), p.name.lower()
        if 'liver' not in fl or 'lesion' in nl or 'tumor' in nl: continue
        if _match_phase_name(nl, phase, art_sub):
            sc = 10 + (20 if (phase == 'arterial' and art_sub and art_sub.lower() in nl) else 0)
            cands.append((sc, p))
    if not cands: return None
    cands.sort(key=lambda x: (-x[0], x[1].name))
    return cands[0][1]

def find_lesion_masks(deriv_files, phase, lesion_id, art_sub=''):
    lid_low = str(lesion_id).lower()
    lid_num = re.sub(r'[^0-9]', '', lid_low)
    target_re = re.compile(rf'(?:^|[_-])(?:{re.escape(lid_low)}|lesion[_-]?{re.escape(lid_num)})(?:[_.-]|$)')
    target_cands, other_lesions = [], []
    for p in deriv_files:
        fl, nl = str(p).lower(), p.name.lower()
        if 'second_reader' in fl or ('liver' in nl and 'lesion' not in nl): continue
        if not ('lesion' in fl or 'tumor' in fl or 'manual' in fl or re.search(r'[_-]l\d+[_.-]', nl)): continue
        if not _match_phase_name(nl, phase, art_sub): continue
        if target_re.search(nl):
            sc = 10 + (20 if (phase == 'arterial' and art_sub and art_sub.lower() in nl) else 0)
            target_cands.append((sc, p))
        else:
            other_lesions.append(p)
    target_p = None
    if target_cands:
        target_cands.sort(key=lambda x: (-x[0], x[1].name))
        target_p = target_cands[0][1]
    return target_p, other_lesions

def _rewrite_tp(src_txt: Path, dst_txt: Path, init_tp: str, interp_order: int):
    txt = src_txt.read_text(encoding='utf-8', errors='ignore')
    if re.search(r'\(InitialTransformParametersFileName\s+[^)]+\)', txt):
        txt = re.sub(r'\(InitialTransformParametersFileName\s+[^)]+\)', f'(InitialTransformParametersFileName "{init_tp}")', txt)
    else:
        txt += f'\n(InitialTransformParametersFileName "{init_tp}")\n'
    if re.search(r'\(FinalBSplineInterpolationOrder\s+[^)]+\)', txt):
        txt = re.sub(r'\(FinalBSplineInterpolationOrder\s+[^)]+\)', f'(FinalBSplineInterpolationOrder {interp_order})', txt)
    else:
        txt += f'\n(FinalBSplineInterpolationOrder {interp_order})\n'
    if re.search(r'\(ResultImageFormat\s+[^)]+\)', txt):
        txt = re.sub(r'\(ResultImageFormat\s+[^)]+\)', '(ResultImageFormat "nii.gz")', txt)
    else:
        txt += '\n(ResultImageFormat "nii.gz")\n'
    dst_txt.write_text(txt, encoding='utf-8')

def _run_transformix_chain(in_path: Path, tp_list, out_path: Path, interp_order: int):
    with tempfile.TemporaryDirectory(prefix='tfx_') as td:
        td_p = Path(td)
        prev = 'NoInitialTransform'
        last_tp = None
        for i, src_tp in enumerate(tp_list):
            dst_tp = td_p / f'tp_{i}.txt'
            _rewrite_tp(Path(src_tp), dst_tp, prev, interp_order)
            prev = str(dst_tp)
            last_tp = dst_tp
        out_dir = td_p / 'out'
        out_dir.mkdir()
        cmd = ['transformix', '-in', str(in_path), '-out', str(out_dir), '-tp', str(last_tp), '-threads', str(TFX_THREADS)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        res_file = out_dir / 'result.nii.gz'
        if res.returncode != 0 or not res_file.exists():
            raise RuntimeError(f'transformix failed ({res.returncode}): {res.stderr[-300:]}')
        shutil.copy2(res_file, out_path)

def get_phase_chain_and_pos(filename: str, reg_dir: Path):
    pw_files = [f for f in os.listdir(reg_dir) if 'pairwise' in f]
    is_6 = (len(pw_files) == 10)
    nl = filename.lower()
    if is_6:
        n_ph = 6
        if 'native' in nl:
            pos = 0
            chain = ['pairwise_registration_transform_parameters_0_native_to_arterial_TTC_1.txt',
                     'pairwise_registration_transform_parameters_1_native_to_arterial_TTC_1.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_1_to_arterial_TTC_2.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_1_to_arterial_TTC_2.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_3_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_3_to_venous.txt']
        elif 'ttc-1' in nl or 'ttc_1' in nl:
            pos = 1
            chain = ['pairwise_registration_transform_parameters_0_arterial_TTC_1_to_arterial_TTC_2.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_1_to_arterial_TTC_2.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_3_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_3_to_venous.txt']
        elif 'ttc-2' in nl or 'ttc_2' in nl:
            pos = 2
            chain = ['pairwise_registration_transform_parameters_0_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_2_to_arterial_TTC_3.txt',
                     'pairwise_registration_transform_parameters_0_arterial_TTC_3_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_3_to_venous.txt']
        elif 'ttc-3' in nl or 'ttc_3' in nl:
            pos = 3
            chain = ['pairwise_registration_transform_parameters_0_arterial_TTC_3_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_TTC_3_to_venous.txt']
        elif 'venous' in nl:
            pos = 4; chain = []
        elif 'delayed' in nl or 'delay' in nl:
            pos = 5
            chain = ['pairwise_registration_transform_parameters_0_delayed_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_delayed_to_venous.txt']
        else:
            raise ValueError(f'Unrecognized 6-phase file: {filename}')
    else:
        n_ph = 4
        if 'native' in nl:
            pos = 0
            chain = ['pairwise_registration_transform_parameters_0_native_to_arterial.txt',
                     'pairwise_registration_transform_parameters_1_native_to_arterial.txt',
                     'pairwise_registration_transform_parameters_0_arterial_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_to_venous.txt']
        elif 'art' in nl:
            pos = 1
            chain = ['pairwise_registration_transform_parameters_0_arterial_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_arterial_to_venous.txt']
        elif 'venous' in nl:
            pos = 2; chain = []
        elif 'delayed' in nl or 'delay' in nl:
            pos = 3
            chain = ['pairwise_registration_transform_parameters_0_delayed_to_venous.txt',
                     'pairwise_registration_transform_parameters_1_delayed_to_venous.txt']
        else:
            raise ValueError(f'Unrecognized 4-phase file: {filename}')
    return [reg_dir / c for c in chain], pos, n_ph

def batch_apply_official_transforms(items_dict, reg_dir: Path, is_mask: bool):
    """Apply official OpenSwissHCC v2 pairwise + 4D groupwise transforms.
    For masks (is_mask=True, FinalBSplineInterpolationOrder=0 nearest-neighbor),
    bit-packs up to 22 binary masks per phase slot into ONE float32 volume so
    all masks of a patient require only ONE 4D groupwise transformix call
    (100% bit-exact equivalence under nearest-neighbor interpolation).
    """
    # Deduplicate by out_path so identical files (e.g. other_lps) are never warped twice
    pending = {}
    seen_out = set()
    for k, (in_p, out_p) in items_dict.items():
        if in_p is None or out_p is None or out_p.exists():
            continue
        out_str = str(out_p)
        if out_str in seen_out:
            continue
        seen_out.add(out_str)
        pending[k] = (in_p, out_p)
    if not pending:
        return []
    interp = 0 if is_mask else 3
    gw_tp = reg_dir / 'groupwise_registration_transform_parameters_0.txt'
    errs = []

    with tempfile.TemporaryDirectory(prefix='pwbatch_') as td:
        td_p = Path(td)
        if not is_mask:
            # Images: pairwise -> save to disk -> stack 4D -> 1 groupwise call
            slot_meta = {}  # slot -> (key, n_ph, pw_path, out_path)
            n_ph_ref = None
            for key, (in_path, out_path) in pending.items():
                try:
                    chain, pos, n_ph = get_phase_chain_and_pos(in_path.name, reg_dir)
                    n_ph_ref = n_ph
                    if len(chain) > 0:
                        pw_out = td_p / f'pw_{key}.nii.gz'
                        _run_transformix_chain(in_path, chain, pw_out, interp_order=3)
                        slot_meta[pos] = (key, n_ph, pw_out, out_path)
                    else:
                        slot_meta[pos] = (key, n_ph, in_path, out_path)
                except Exception as e:
                    errs.append(f'{key}:{str(e)[:100]}')
            if not slot_meta:
                return errs
            first_path = next(iter(slot_meta.values()))[2]
            ref_img = sitk.Cast(sitk.ReadImage(str(first_path)), sitk.sitkFloat32)
            zero_img = sitk.Image(ref_img.GetSize(), sitk.sitkFloat32)
            zero_img.CopyInformation(ref_img)
            vec = sitk.VectorOfImage()
            for slot in range(n_ph_ref):
                if slot in slot_meta:
                    im = sitk.Cast(sitk.ReadImage(str(slot_meta[slot][2])), sitk.sitkFloat32)
                    if im.GetSize() != ref_img.GetSize():
                        im = sitk.Resample(im, ref_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                    else:
                        im.CopyInformation(ref_img)
                    vec.push_back(im)
                else:
                    vec.push_back(zero_img)
            img4d = sitk.JoinSeries(vec)
            stack_in = td_p / 'stack4d_img.nii.gz'
            stack_out = td_p / 'stack4d_img_reg.nii.gz'
            sitk.WriteImage(img4d, str(stack_in))
            del img4d, vec, zero_img, ref_img
            gc.collect()
            try:
                _run_transformix_chain(stack_in, [gw_tp], stack_out, interp_order=3)
                t4d = sitk.ReadImage(str(stack_out))
                for slot, (key, _, _, out_path) in slot_meta.items():
                    t3d = t4d[:, :, :, slot]
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sitk.WriteImage(t3d, str(out_path))
                del t4d
                gc.collect()
            except Exception as e:
                errs.append(f'gw_img:{str(e)[:100]}')
            return errs

        # is_mask == True: group masks by (phase slot, chain) and bit-pack (up to 22 bits/batch)
        slot_groups = {}  # pos -> list of (key, in_path, out_path, chain, n_ph)
        for key, (in_path, out_path) in pending.items():
            try:
                chain, pos, n_ph = get_phase_chain_and_pos(in_path.name, reg_dir)
                slot_groups.setdefault(pos, []).append((key, in_path, out_path, chain, n_ph))
            except Exception as e:
                errs.append(f'{key}:{str(e)[:100]}')
        if not slot_groups:
            return errs

        MAX_BITS = 22
        max_batches = max((len(v) + MAX_BITS - 1) // MAX_BITS for v in slot_groups.values())
        for bi in range(max_batches):
            slot_pw = {}  # pos -> (n_ph, pw_path, list of (bit_idx, key, out_path))
            n_ph_ref = None
            for pos, items in slot_groups.items():
                chunk = items[bi * MAX_BITS:(bi + 1) * MAX_BITS]
                if not chunk:
                    continue
                chain = chunk[0][3]
                n_ph = chunk[0][4]
                n_ph_ref = n_ph
                # Pack binary masks on their native grid before pairwise transform
                base_img = sitk.ReadImage(str(chunk[0][1]))
                packed_arr = np.zeros(sitk.GetArrayViewFromImage(base_img).shape, dtype=np.uint32)
                bit_meta = []
                for bit_idx, (key, in_path, out_path, _, _) in enumerate(chunk):
                    im = sitk.ReadImage(str(in_path))
                    if im.GetSize() != base_img.GetSize():
                        im = sitk.Resample(im, base_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8)
                    arr = sitk.GetArrayViewFromImage(im) > 0
                    packed_arr[arr] |= (np.uint32(1) << np.uint32(bit_idx))
                    bit_meta.append((bit_idx, key, out_path))
                packed_sitk = sitk.GetImageFromArray(packed_arr.astype(np.float32))
                packed_sitk.CopyInformation(base_img)
                packed_in = td_p / f'maskpack_b{bi}_s{pos}.nii.gz'
                sitk.WriteImage(packed_sitk, str(packed_in))
                del packed_arr, packed_sitk, base_img
                gc.collect()
                try:
                    if len(chain) > 0:
                        pw_out = td_p / f'maskpw_b{bi}_s{pos}.nii.gz'
                        _run_transformix_chain(packed_in, chain, pw_out, interp_order=0)
                        slot_pw[pos] = (n_ph, pw_out, bit_meta)
                    else:
                        slot_pw[pos] = (n_ph, packed_in, bit_meta)
                except Exception as e:
                    errs.append(f'maskpw_b{bi}_s{pos}:{str(e)[:100]}')
            if not slot_pw:
                continue
            first_path = next(iter(slot_pw.values()))[1]
            ref_img = sitk.Cast(sitk.ReadImage(str(first_path)), sitk.sitkFloat32)
            zero_img = sitk.Image(ref_img.GetSize(), sitk.sitkFloat32)
            zero_img.CopyInformation(ref_img)
            vec = sitk.VectorOfImage()
            for slot in range(n_ph_ref):
                if slot in slot_pw:
                    im = sitk.Cast(sitk.ReadImage(str(slot_pw[slot][1])), sitk.sitkFloat32)
                    if im.GetSize() != ref_img.GetSize():
                        im = sitk.Resample(im, ref_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, sitk.sitkFloat32)
                    else:
                        im.CopyInformation(ref_img)
                    vec.push_back(im)
                else:
                    vec.push_back(zero_img)
            img4d = sitk.JoinSeries(vec)
            stack_in = td_p / f'mask4d_b{bi}.nii.gz'
            stack_out = td_p / f'mask4d_b{bi}_reg.nii.gz'
            sitk.WriteImage(img4d, str(stack_in))
            del img4d, vec, zero_img, ref_img
            gc.collect()
            try:
                _run_transformix_chain(stack_in, [gw_tp], stack_out, interp_order=0)
                t4d = sitk.ReadImage(str(stack_out))
                for slot, (_, _, bit_meta) in slot_pw.items():
                    t3d = t4d[:, :, :, slot]
                    arr_u32 = np.rint(np.clip(sitk.GetArrayViewFromImage(t3d), 0, (1 << MAX_BITS) - 1)).astype(np.uint32)
                    for bit_idx, key, out_path in bit_meta:
                        m_arr = ((arr_u32 & (np.uint32(1) << np.uint32(bit_idx))) > 0).astype(np.uint8)
                        m_img = sitk.GetImageFromArray(m_arr)
                        m_img.CopyInformation(t3d)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        sitk.WriteImage(m_img, str(out_path))
                del t4d
                gc.collect()
            except Exception as e:
                errs.append(f'gw_mask_b{bi}:{str(e)[:100]}')
    return errs

def extract_crop_25d(vol_3d, cx, cy, z_star, fov=FOV_SIZE, is_mask=False):
    nx, ny, nz = vol_3d.shape
    half = fov // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + fov, y0 + fov
    dtype = np.uint8 if is_mask else np.float32
    out = np.zeros((3, fov, fov), dtype=dtype)
    valid = np.zeros((3, fov, fov), dtype=bool)
    sx0, sx1 = max(0, x0), min(nx, x1)
    sy0, sy1 = max(0, y0), min(ny, y1)
    dx0, dx1 = sx0 - x0, sx1 - x0
    dy0, dy1 = sy0 - y0, sy1 - y0
    for idx_s, dz in enumerate([-1, 0, 1]):
        z = z_star + dz
        if 0 <= z < nz and sx0 < sx1 and sy0 < sy1:
            out[idx_s, dx0:dx1, dy0:dy1] = vol_3d[sx0:sx1, sy0:sy1, z]
            valid[idx_s, dx0:dx1, dy0:dy1] = True
    return out, valid

def extract_crop_3d(vol_xyz, cx, cy, z_star, fov=FOV_SIZE, depth=DEPTH_3D, is_mask=False):
    nx, ny, nz = vol_xyz.shape
    half_xy, half_z = fov // 2, depth // 2
    x0, y0, z0 = int(round(cx)) - half_xy, int(round(cy)) - half_xy, int(z_star) - half_z
    x1, y1, z1 = x0 + fov, y0 + fov, z0 + depth
    dtype = np.uint8 if is_mask else np.float32
    out = np.zeros((depth, fov, fov), dtype=dtype)
    valid = np.zeros((depth, fov, fov), dtype=bool)
    sx0, sx1 = max(0, x0), min(nx, x1)
    sy0, sy1 = max(0, y0), min(ny, y1)
    sz0, sz1 = max(0, z0), min(nz, z1)
    if sx0 < sx1 and sy0 < sy1 and sz0 < sz1:
        dx0, dx1 = sx0 - x0, sx1 - x0
        dy0, dy1 = sy0 - y0, sy1 - y0
        dz0, dz1 = sz0 - z0, sz1 - z0
        out[dz0:dz1, dx0:dx1, dy0:dy1] = vol_xyz[sx0:sx1, sy0:sy1, sz0:sz1].transpose(2, 0, 1)
        valid[dz0:dz1, dx0:dx1, dy0:dy1] = True
    return out, valid

def build_omega_b(img_raw_crop, liver_crop, lesion_crop, valid_fov, min_comp):
    cand = (~liver_crop) & (~lesion_crop) & valid_fov & (img_raw_crop > 0)
    if not np.any(cand): cand = (~liver_crop) & (~lesion_crop) & valid_fov
    if not np.any(cand): return np.zeros_like(valid_fov, dtype=bool)
    dist_from_lesion = distance_transform_edt(~lesion_crop, sampling=(3.0, 1.0, 1.0))
    lbl_cc, n_cc = cc_label(cand)
    if n_cc <= 1: return cand
    best_id, best_score = 1, -1.0
    for cid in range(1, n_cc + 1):
        comp = (lbl_cc == cid)
        if int(comp.sum()) < min_comp: continue
        sc = float(np.median(dist_from_lesion[comp]))
        if sc > best_score: best_score = sc; best_id = cid
    if best_score < 0:
        sizes = [int((lbl_cc == cid).sum()) for cid in range(1, n_cc + 1)]
        best_id = int(np.argmax(sizes)) + 1
    return lbl_cc == best_id

def compute_dmax_mm(lbl_rs):
    if not np.any(lbl_rs): return 0.0
    z_star = int(np.argmax(lbl_rs.sum(axis=(0, 1))))
    pts = np.argwhere(lbl_rs[:, :, z_star])
    if len(pts) < 2: return 1.0
    if len(pts) > 1500:
        from scipy.spatial import ConvexHull
        try: pts = pts[ConvexHull(pts).vertices]
        except Exception: pts = pts[::max(1, len(pts)//500)]
    diff = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt((diff[:, :, 0]**2 + diff[:, :, 1]**2).max()))

def phys_centroid(lbl_bool, affine):
    if not np.any(lbl_bool): return None, None
    coords = np.argwhere(lbl_bool)
    c_xyz = (affine[:3, :3] @ coords.mean(axis=0)) + affine[:3, 3]
    z_star = int(np.argmax(lbl_bool.sum(axis=(0, 1))))
    return c_xyz, z_star

def dice_iou(m1, m2):
    if m1 is None or m2 is None or m1.shape != m2.shape: return np.nan, np.nan
    s1, s2 = int(m1.sum()), int(m2.sum())
    if s1 == 0 or s2 == 0: return np.nan, np.nan
    inter = int((m1 & m2).sum())
    return 2.0 * inter / (s1 + s2), inter / (s1 + s2 - inter)

def process_one_patient(pid, pat_rows, cache25_dir, cache3d_dir, reg_cache_root):
    reg_dir = WORK / 'derivatives' / 'T1_registration_transforms' / pid / 'dyn'
    idx_files = index_subject_files(WORK, pid)
    art_sub = str(pat_rows[0].get('arterial_selected_subphase', '') or '')

    orig_img_paths, img_items = {}, {}
    for ph in ['arterial', 'venous', 'delayed', 'native']:
        ip = find_raw_water_image(idx_files['raw'], ph, art_sub)
        orig_img_paths[ph] = ip
        if ip is not None and reg_dir.is_dir():
            img_items[f'img_{ph}'] = (ip, Path(reg_cache_root) / pid / 'images' / ip.name)
    t_img0 = time.time()
    reg_errors = batch_apply_official_transforms(img_items, reg_dir, is_mask=False) if reg_dir.is_dir() else ['no_reg_dir']
    t_img = time.time() - t_img0
    reg_img_paths = {ph: (img_items[f'img_{ph}'][1] if f'img_{ph}' in img_items and img_items[f'img_{ph}'][1].exists() else None)
                     for ph in ['arterial', 'venous', 'delayed', 'native']}

    mask_items = {}
    liv_v_orig = find_liver_mask(idx_files['deriv'], 'venous', art_sub)
    liv_v_out = (Path(reg_cache_root) / pid / 'liver' / liv_v_orig.name) if liv_v_orig is not None else None
    if liv_v_orig is not None:
        mask_items['liv_V'] = (liv_v_orig, liv_v_out)

    lesion_mask_lookup = {}
    for rec in pat_rows:
        lid = str(rec['lesion_id'])
        for ph in ['arterial', 'venous', 'delayed', 'native']:
            lp, other_lps = find_lesion_masks(idx_files['deriv'], ph, lid, art_sub)
            rp = (Path(reg_cache_root) / pid / 'lesions' / lp.name) if lp is not None else None
            if lp is not None:
                mask_items[f'lbl_{lid}_{ph}'] = (lp, rp)
            other_rps = []
            if ph == 'venous':
                for oi, olp in enumerate(other_lps):
                    orp = Path(reg_cache_root) / pid / 'lesions' / olp.name
                    mask_items[f'other_{lid}_{oi}_{olp.name}'] = (olp, orp)
                    other_rps.append(orp)
            lesion_mask_lookup[(lid, ph)] = (lp, rp, other_rps)

    t_msk0 = time.time()
    if reg_dir.is_dir():
        reg_errors.extend(batch_apply_official_transforms(mask_items, reg_dir, is_mask=True))
    t_msk = time.time() - t_msk0
    t_crop0 = time.time()

    reg_vols = {}
    for ph in ['arterial', 'venous', 'delayed', 'native']:
        rp = reg_img_paths[ph]
        if rp is not None and rp.exists():
            nii = nib.load(str(rp))
            zooms = np.asarray(nii.header.get_zooms()[:3], dtype=np.float64)
            raw = np.asarray(nii.dataobj, dtype=np.float32)
            factors = zooms / TARGET_SPACING
            reg_vols[ph] = {'img_rs': zoom(raw, factors, order=1).astype(np.float32),
                            'affine': nii.affine, 'zooms': zooms, 'shape': raw.shape, 'factors': factors}

    liv_v_rs = None
    if liv_v_out is not None and liv_v_out.exists() and 'venous' in reg_vols:
        lnii = nib.load(str(liv_v_out))
        lraw = np.asarray(lnii.dataobj) > 0
        if lraw.shape[:3] == reg_vols['venous']['shape'][:3]:
            liv_v_rs = zoom(lraw.astype(np.uint8), reg_vols['venous']['factors'], order=0) > 0

    qc21_rows, qc22_rows = [], []
    for rec in pat_rows:
        idx = int(rec['_row_idx']); lid = str(rec['lesion_id'])
        pre_centroids, pre_lbl_rs = {}, {}
        pre_dmax = 0.0
        for ph in ['arterial', 'venous', 'delayed', 'native']:
            ip = orig_img_paths[ph]
            lp, _, _ = lesion_mask_lookup[(lid, ph)]
            if ip is not None and lp is not None:
                inii = nib.load(str(ip)); lnii = nib.load(str(lp))
                if lnii.shape[:3] == inii.shape[:3]:
                    lraw = np.asarray(lnii.dataobj) > 0
                    if np.any(lraw):
                        c_xyz, _ = phys_centroid(lraw, inii.affine)
                        pre_centroids[ph] = c_xyz
                        fac = np.asarray(inii.header.get_zooms()[:3], dtype=np.float64) / TARGET_SPACING
                        lrs = zoom(lraw.astype(np.uint8), fac, order=0) > 0
                        pre_lbl_rs[ph] = lrs
                        if ph == 'venous' or (ph == 'arterial' and pre_dmax == 0.0):
                            pre_dmax = max(pre_dmax, compute_dmax_mm(lrs))

        def shift_pair(cdict, p1, p2):
            if p1 in cdict and p2 in cdict:
                d = cdict[p1] - cdict[p2]
                return float(np.linalg.norm(d)), float(abs(d[2]))
            return np.nan, np.nan

        sh_av_pre, dz_av_pre = shift_pair(pre_centroids, 'arterial', 'venous')
        sh_vd_pre, dz_vd_pre = shift_pair(pre_centroids, 'venous', 'delayed')
        sh_ad_pre, dz_ad_pre = shift_pair(pre_centroids, 'arterial', 'delayed')

        reg_lbl_rs, reg_other_rs, post_centroids = {}, {}, {}
        for ph in ['arterial', 'venous', 'delayed', 'native']:
            if ph not in reg_vols: continue
            _, rp, other_rps = lesion_mask_lookup[(lid, ph)]
            fac = reg_vols[ph]['factors']; shp = reg_vols[ph]['shape'][:3]
            if rp is not None and rp.exists():
                lnii = nib.load(str(rp))
                lraw = np.asarray(lnii.dataobj) > 0
                if lraw.shape[:3] == shp and np.any(lraw):
                    c_xyz, _ = phys_centroid(lraw, lnii.affine)
                    post_centroids[ph] = c_xyz
                    reg_lbl_rs[ph] = zoom(lraw.astype(np.uint8), fac, order=0) > 0
            if ph == 'venous':
                other_u = np.zeros(shp, dtype=bool)
                for orp in other_rps:
                    if orp.exists():
                        onii = nib.load(str(orp))
                        if onii.shape[:3] == shp: other_u |= (np.asarray(onii.dataobj) > 0)
                reg_other_rs['venous'] = zoom(other_u.astype(np.uint8), fac, order=0) > 0

        sh_av_post, dz_av_post = shift_pair(post_centroids, 'arterial', 'venous')
        sh_vd_post, dz_vd_post = shift_pair(post_centroids, 'venous', 'delayed')
        dice_av_pre, _ = dice_iou(pre_lbl_rs.get('arterial'), pre_lbl_rs.get('venous'))
        dice_av_post, iou_av_post = dice_iou(reg_lbl_rs.get('arterial'), reg_lbl_rs.get('venous'))
        dice_vd_post, _ = dice_iou(reg_lbl_rs.get('venous'), reg_lbl_rs.get('delayed'))

        unified_cx = unified_cy = unified_z = None; unified_anchor = ''
        for ph_a in ['arterial', 'venous', 'delayed', 'native']:
            if ph_a in reg_lbl_rs and np.any(reg_lbl_rs[ph_a]):
                coords = np.argwhere(reg_lbl_rs[ph_a])
                unified_cx, unified_cy = float(coords[:, 0].mean()), float(coords[:, 1].mean())
                unified_z = int(np.argmax(reg_lbl_rs[ph_a].sum(axis=(0, 1))))
                unified_anchor = ph_a
                break
        if unified_cx is None:
            ref_ph = next(iter(reg_vols.keys()), None)
            if ref_ph is not None:
                s = reg_vols[ref_ph]['img_rs'].shape
                unified_cx, unified_cy, unified_z, unified_anchor = s[0]/2.0, s[1]/2.0, s[2]//2, f'{ref_ph}_center_fallback'
            else:
                unified_cx, unified_cy, unified_z, unified_anchor = 96.0, 96.0, 16, 'missing_all'

        hit_25d_V = area_cap_25d_V = vol_cov_3d_V = np.nan
        if 'venous' in reg_lbl_rs and np.any(reg_lbl_rs['venous']):
            lv = reg_lbl_rs['venous']
            z_peak_v = int(np.argmax(lv.sum(axis=(0, 1))))
            hit_25d_V = float(abs(unified_z - z_peak_v) <= 1)
            l25_v, _ = extract_crop_25d(lv.astype(np.uint8), unified_cx, unified_cy, unified_z, FOV_SIZE, is_mask=True)
            peak_area = float(lv[:, :, z_peak_v].sum())
            area_cap_25d_V = float(l25_v[1].sum() / peak_area) if peak_area > 0 else np.nan
            l3_v, _ = extract_crop_3d(lv.astype(np.uint8), unified_cx, unified_cy, unified_z, FOV_SIZE, DEPTH_3D, is_mask=True)
            vol_cov_3d_V = float(l3_v.sum() / lv.sum())

        rng = np.random.default_rng(BOOTSTRAP_SEED + idx * 131)
        j3_dx, j3_dy = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))
        arr_25d, arr_3d = {}, {}
        dmax_post = 0.0; omp_vox_3d_v = 0; omp_px_25d_v = 0; sigma_25d = np.nan; sigma_3d = np.nan

        for ph, pk in PHASE_TO_KEY.items():
            if ph not in reg_vols:
                arr_25d[f'img_{pk}'] = np.zeros((3, FOV_SIZE, FOV_SIZE), dtype=np.float16)
                arr_25d[f'img_{pk}_j3'] = np.zeros((3, FOV_SIZE, FOV_SIZE), dtype=np.float16)
                arr_25d[f'lbl_{pk}'] = np.zeros((3, FOV_SIZE, FOV_SIZE), dtype=np.uint8)
                if pk in ('A', 'V', 'delay'):
                    arr_3d[f'img_{pk}'] = np.zeros((DEPTH_3D, FOV_SIZE, FOV_SIZE), dtype=np.float16)
                continue
            img_rs = reg_vols[ph]['img_rs']
            lbl_rs = reg_lbl_rs.get(ph, np.zeros(img_rs.shape, dtype=bool))
            if np.any(lbl_rs) and (ph == 'venous' or (ph == 'arterial' and dmax_post == 0.0)):
                dmax_post = max(dmax_post, compute_dmax_mm(lbl_rs))

            cx, cy, z_star = unified_cx, unified_cy, unified_z
            c25, vf25 = extract_crop_25d(img_rs, cx, cy, z_star, FOV_SIZE, is_mask=False)
            l25, _ = extract_crop_25d(lbl_rs.astype(np.uint8), cx, cy, z_star, FOV_SIZE, is_mask=True)
            vf_vals = c25[vf25]
            if len(vf_vals) > 0:
                p1, p99 = float(np.percentile(vf_vals, 1.0)), float(np.percentile(vf_vals, 99.0))
                cl = np.clip(vf_vals, p1, p99); mu25, sig25 = float(cl.mean()), float(max(cl.std(), 1e-6))
            else:
                p1, p99, mu25, sig25 = 0.0, 1.0, 0.0, 1.0
            norm25 = np.zeros_like(c25, dtype=np.float32)
            if np.any(vf25): norm25[vf25] = (np.clip(c25[vf25], p1, p99) - mu25) / sig25
            arr_25d[f'img_{pk}'] = norm25.astype(np.float16)
            arr_25d[f'lbl_{pk}'] = l25.astype(np.uint8)

            c25_j3, vf25_j3 = extract_crop_25d(img_rs, cx + j3_dx, cy + j3_dy, z_star, FOV_SIZE, is_mask=False)
            norm25_j3 = np.zeros_like(c25_j3, dtype=np.float32)
            if np.any(vf25_j3): norm25_j3[vf25_j3] = (np.clip(c25_j3[vf25_j3], p1, p99) - mu25) / sig25
            arr_25d[f'img_{pk}_j3'] = norm25_j3.astype(np.float16)

            if pk in ('A', 'V', 'delay'):
                c3, vf3 = extract_crop_3d(img_rs, cx, cy, z_star, FOV_SIZE, DEPTH_3D, is_mask=False)
                vf3_vals = c3[vf3]
                if len(vf3_vals) > 0:
                    p1_3, p99_3 = float(np.percentile(vf3_vals, 1.0)), float(np.percentile(vf3_vals, 99.0))
                    cl3 = np.clip(vf3_vals, p1_3, p99_3); mu3, sig3 = float(cl3.mean()), float(max(cl3.std(), 1e-6))
                else:
                    p1_3, p99_3, mu3, sig3 = 0.0, 1.0, 0.0, 1.0
                norm3 = np.zeros_like(c3, dtype=np.float32)
                if np.any(vf3): norm3[vf3] = (np.clip(c3[vf3], p1_3, p99_3) - mu3) / sig3
                arr_3d[f'img_{pk}'] = norm3.astype(np.float16)

            if pk == 'V':
                liv_rs = liv_v_rs if (liv_v_rs is not None and liv_v_rs.shape == img_rs.shape) else np.zeros(img_rs.shape, dtype=bool)
                other_rs = reg_other_rs.get('venous', np.zeros(img_rs.shape, dtype=bool))
                omega_p_3d = np.zeros_like(lbl_rs, dtype=bool)
                if np.any(lbl_rs) and np.any(liv_rs):
                    lc = np.argwhere(lbl_rs)
                    pad = np.ceil(24.0 / TARGET_SPACING).astype(int)
                    lo = np.maximum(0, lc.min(axis=0) - pad)
                    hi = np.minimum(lbl_rs.shape, lc.max(axis=0) + pad + 1)
                    sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
                    dist_sub = distance_transform_edt(~lbl_rs[sl], sampling=tuple(TARGET_SPACING))
                    ring_sub = (dist_sub >= 5.0) & (dist_sub <= 15.0)
                    excl_o = (distance_transform_edt(~other_rs[sl], sampling=tuple(TARGET_SPACING)) <= 5.0) if np.any(other_rs[sl]) else np.zeros_like(ring_sub, dtype=bool)
                    p5_liv = float(np.percentile(img_rs[liv_rs], 5.0))
                    omega_p_3d[sl] = ring_sub & liv_rs[sl] & (~excl_o) & (img_rs[sl] >= p5_liv)
                omp_vox_3d_v = int(omega_p_3d.sum())
                liv25, _ = extract_crop_25d(liv_rs.astype(np.uint8), cx, cy, z_star, FOV_SIZE, is_mask=True)
                omp25, _ = extract_crop_25d(omega_p_3d.astype(np.uint8), cx, cy, z_star, FOV_SIZE, is_mask=True)
                omb25 = build_omega_b(c25, liv25 > 0, l25 > 0, vf25, min_comp=50)
                omp_px_25d_v = int((omp25 > 0).sum())
                if omp_px_25d_v >= 10:
                    opv = norm25[omp25 > 0]; med = float(np.median(opv))
                    sigma_25d = float(max(1.4826 * np.median(np.abs(opv - med)), 1e-4))
                arr_25d['liv_V'] = liv25.astype(np.uint8); arr_25d['omp_V'] = omp25.astype(np.uint8)
                arr_25d['omb_V'] = omb25.astype(np.uint8); arr_25d['vf_V'] = vf25.astype(np.uint8)

                l3, _ = extract_crop_3d(lbl_rs.astype(np.uint8), cx, cy, z_star, FOV_SIZE, DEPTH_3D, is_mask=True)
                liv3, _ = extract_crop_3d(liv_rs.astype(np.uint8), cx, cy, z_star, FOV_SIZE, DEPTH_3D, is_mask=True)
                omp3, _ = extract_crop_3d(omega_p_3d.astype(np.uint8), cx, cy, z_star, FOV_SIZE, DEPTH_3D, is_mask=True)
                omb3 = build_omega_b(c3, liv3 > 0, l3 > 0, vf3, min_comp=200)
                if int((omp3 > 0).sum()) >= 30:
                    op3 = norm3[omp3 > 0]; med3 = float(np.median(op3))
                    sigma_3d = float(max(1.4826 * np.median(np.abs(op3 - med3)), 1e-4))
                arr_3d['lbl_V'] = l3.astype(np.uint8); arr_3d['omp_V'] = omp3.astype(np.uint8)
                arr_3d['omb_V'] = omb3.astype(np.uint8); arr_3d['vf_V'] = vf3.astype(np.uint8)

        np.savez(str(Path(cache25_dir) / f'{pid}_{lid}.npz'), **arr_25d)
        np.savez(str(Path(cache3d_dir) / f'{pid}_{lid}.npz'), **arr_3d)

        qc21_rows.append({
            'patient_id': pid, 'lesion_id': lid, 'hcc_label': int(rec['hcc_label']),
            'dmax_pre_mm': round(pre_dmax, 2), 'dmax_post_mm': round(dmax_post, 2),
            'shift_AV_pre_mm': sh_av_pre, 'dz_AV_pre_mm': dz_av_pre,
            'shift_AV_pre_over_dmax': (sh_av_pre / pre_dmax) if (np.isfinite(sh_av_pre) and pre_dmax > 0) else np.nan,
            'shift_VD_pre_mm': sh_vd_pre, 'dz_VD_pre_mm': dz_vd_pre,
            'shift_AD_pre_mm': sh_ad_pre, 'dz_AD_pre_mm': dz_ad_pre,
            'shift_AV_post_mm': sh_av_post, 'dz_AV_post_mm': dz_av_post,
            'shift_VD_post_mm': sh_vd_post, 'dz_VD_post_mm': dz_vd_post,
            'dice_AV_pre': dice_av_pre, 'dice_AV_post': dice_av_post,
            'iou_AV_post': iou_av_post, 'dice_VD_post': dice_vd_post,
            'hit_25d_V_unified': hit_25d_V, 'area_cap_25d_V': area_cap_25d_V, 'vol_cov_3d_V': vol_cov_3d_V,
            'unified_anchor': unified_anchor, 'reg_errors': ';'.join(reg_errors)
        })
        qc22_rows.append({
            'patient_id': pid, 'lesion_id': lid, 'hcc_label': int(rec['hcc_label']),
            'unified_anchor': unified_anchor, 'dmax_post_mm': round(dmax_post, 2),
            'omp_vox_3d_V': omp_vox_3d_v, 'omp_px_25d_V': omp_px_25d_v,
            'sigma_25d': sigma_25d, 'sigma_3d': sigma_3d,
            'p1_editable': int(('venous' in reg_lbl_rs) and dmax_post >= 10.0 and omp_vox_3d_v >= 100 and omp_px_25d_v >= 30 and np.isfinite(sigma_25d)),
            'reg_ok': int(len(reg_errors) == 0)
        })
    t_crop = time.time() - t_crop0
    return qc21_rows, qc22_rows, reg_errors, (t_img, t_msk, t_crop)

def _worker_run(args_tuple):
    pid, pat_rows, work_str, cache25_str, cache3d_str, reg_tmp_str, tfx_threads = args_tuple
    global WORK, TFX_THREADS
    WORK = Path(work_str)
    TFX_THREADS = int(tfx_threads)
    tp0 = time.time()
    r21, r22, rerr, (ti, tm, tc) = process_one_patient(
        pid, pat_rows, Path(cache25_str), Path(cache3d_str), Path(reg_tmp_str)
    )
    shutil.rmtree(Path(reg_tmp_str) / pid, ignore_errors=True)
    gc.collect()
    return pid, len(pat_rows), r21, r22, rerr, (ti, tm, tc), time.time() - tp0

def main():
    nproc = os.cpu_count() or 2
    auto_workers = max(1, min(4, nproc // 2))
    ap = argparse.ArgumentParser(description='Phase 2 OpenSwissHCC v2 Auto-Parallel Registration & P1 Cache Builder (Colab)')
    ap.add_argument('--work-dir', default='/content/work/OpenSwissHCC_v2')
    ap.add_argument('--base-dir', default='/content/drive/MyDrive/Liver_MRI_HCC_Audit')
    ap.add_argument('--out-dir', default='/content/drive/MyDrive/Liver_MRI_HCC_Audit/10_postlock_v1_supplement/phase2_preproc')
    ap.add_argument('--workers', type=int, default=auto_workers)
    ap.add_argument('--threads', type=int, default=2, help='transformix -threads per worker (workers*threads <= nproc)')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    global WORK, META_DIR, OUT_DIR, TFX_THREADS
    WORK = Path(args.work_dir)
    META_DIR = Path(args.base_dir)
    OUT_DIR = Path(args.out_dir)
    TFX_THREADS = args.threads
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    inv_path = META_DIR / '01_stage1_audit_and_tier0/tables/swiss_stage1a_inventory_3level.csv'
    qc_path = META_DIR / '04_stage3_external_swiss/tables/stage3a_swiss_lesion_qc.csv'
    if not inv_path.exists() or not qc_path.exists():
        raise FileNotFoundError(f'Missing metadata CSVs in {META_DIR}. Need: swiss_stage1a_inventory_3level.csv & stage3a_swiss_lesion_qc.csv')

    inv = pd.read_csv(inv_path)
    qc_orig = pd.read_csv(qc_path)
    art_map = inv[inv['phase'] == 'arterial'].drop_duplicates(['patient_id', 'lesion_id'])[['patient_id', 'lesion_id', 'arterial_selected_subphase']]
    df = qc_orig[['patient_id', 'lesion_id', 'hcc_label']].merge(art_map, on=['patient_id', 'lesion_id'], how='left')
    df['_row_idx'] = np.arange(len(df))
    if args.smoke:
        df = df[df['patient_id'] == 'sub-002'].copy()
        print('=== SMOKE TEST ON sub-002 ===', flush=True)

    cache25_dir = OUT_DIR / 'P1_cache_25d'
    cache3d_dir = OUT_DIR / 'P1_cache_3d'
    reg_cache_root = Path('/tmp/phase2_reg_tmp')
    for d in (cache25_dir, cache3d_dir, reg_cache_root):
        d.mkdir(parents=True, exist_ok=True)

    ckpt_21 = OUT_DIR / 'checkpoint_2_1.csv'
    ckpt_22 = OUT_DIR / 'checkpoint_2_2.csv'
    done_pids = set()
    all_21, all_22 = [], []
    if (not args.smoke) and ckpt_21.exists() and ckpt_22.exists():
        d1 = pd.read_csv(ckpt_21); d2 = pd.read_csv(ckpt_22)
        all_21 = d1.to_dict(orient='records'); all_22 = d2.to_dict(orient='records')
        for pid_cand, gc_df in df.groupby('patient_id', sort=True):
            if pid_cand in set(d1['patient_id'].unique()):
                ok_npz = all((cache25_dir / f'{pid_cand}_{lid}.npz').exists() and (cache3d_dir / f'{pid_cand}_{lid}.npz').exists()
                             for lid in gc_df['lesion_id'])
                if ok_npz:
                    done_pids.add(pid_cand)
        if len(done_pids) < len(set(d1['patient_id'].unique())):
            all_21 = [r for r in all_21 if r['patient_id'] in done_pids]
            all_22 = [r for r in all_22 if r['patient_id'] in done_pids]
        print(f'Resuming from checkpoint: {len(done_pids)}/63 patients already verified.', flush=True)

    groups = list(df.groupby('patient_id', sort=True))
    tasks = [
        (pid, g.to_dict(orient='records'), str(WORK), str(cache25_dir), str(cache3d_dir), str(reg_cache_root), args.threads)
        for pid, g in groups if pid not in done_pids
    ]
    print(f'Launching {len(tasks)} pending patients with workers={args.workers}, threads_per_worker={args.threads} (nproc={os.cpu_count()})', flush=True)

    done_count = len(done_pids)
    total_pats = len(groups)
    errs = []
    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            pid, nles, r21, r22, rerr, (ti, tm, tc), elapsed = _worker_run(t)
            done_count += 1
            all_21.extend(r21); all_22.extend(r22)
            if rerr: errs.append((pid, rerr))
            print(f'[{done_count}/{total_pats}] {pid} ({nles} lesions) done in {elapsed:.1f}s (img={ti:.1f}s msk={tm:.1f}s crop={tc:.1f}s) | wall={time.time()-t_start:.1f}s | errs={len(rerr)}', flush=True)
            if not args.smoke:
                pd.DataFrame(all_21).to_csv(ckpt_21, index=False)
                pd.DataFrame(all_22).to_csv(ckpt_22, index=False)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_run, t) for t in tasks]
            for fut in as_completed(futs):
                pid, nles, r21, r22, rerr, (ti, tm, tc), elapsed = fut.result()
                done_count += 1
                all_21.extend(r21); all_22.extend(r22)
                if rerr: errs.append((pid, rerr))
                print(f'[{done_count}/{total_pats}] {pid} ({nles} lesions) done in {elapsed:.1f}s (img={ti:.1f}s msk={tm:.1f}s crop={tc:.1f}s) | wall={time.time()-t_start:.1f}s | errs={len(rerr)}', flush=True)
                if not args.smoke:
                    pd.DataFrame(all_21).to_csv(ckpt_21, index=False)
                    pd.DataFrame(all_22).to_csv(ckpt_22, index=False)

    df21 = pd.DataFrame(all_21).sort_values(['patient_id', 'lesion_id'])
    df22 = pd.DataFrame(all_22).sort_values(['patient_id', 'lesion_id'])
    if args.smoke:
        print('SMOKE 2.1:\n', df21[['patient_id','lesion_id','shift_AV_pre_mm','shift_AV_post_mm','dice_AV_pre','dice_AV_post','reg_errors']].to_string(index=False))
        return

    df21.to_csv(OUT_DIR / 'table_2_1_swiss_spatial_qc.csv', index=False)
    df22.to_csv(OUT_DIR / 'table_2_2_p1_lesion_qc.csv', index=False)
    for name, src_dir in [('P1_cache_25d.tar', cache25_dir), ('P1_cache_3d.tar', cache3d_dir)]:
        tar_p = OUT_DIR / name
        with tarfile.open(tar_p, 'w') as tf:
            tf.add(src_dir, arcname=src_dir.name)
        print(f'Packed {name}: {tar_p.stat().st_size/1e6:.1f} MB | sha256={sha256_file(tar_p)[:16]}...', flush=True)
    man = [{'file': fn, 'size_mb': round((OUT_DIR/fn).stat().st_size/1e6, 2), 'sha256': sha256_file(OUT_DIR/fn)}
           for fn in ['table_2_1_swiss_spatial_qc.csv', 'table_2_2_p1_lesion_qc.csv', 'P1_cache_25d.tar', 'P1_cache_3d.tar']]
    pd.DataFrame(man).to_csv(OUT_DIR / 'phase2_swiss_sha256_manifest.csv', index=False)
    print(f'\n=== PHASE 2 SWISS COMPLETE in {time.time()-t_start:.1f}s (total errs={len(errs)}) ===', flush=True)

if __name__ == '__main__':
    main()

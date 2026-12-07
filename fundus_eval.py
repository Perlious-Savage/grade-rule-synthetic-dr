"""Shared helpers for the DR fundus-enhancement project (plan v3).

Splits, degradation, DR-grade metrics (incl. enhancement-induced grade shift) and
object-level lesion metrics (truth analysis vs GT, change analysis vs clean image).
Pure numpy/scipy/sklearn/pandas except degrade()/fundus_crop(), which import the
cloned EyeQ / EyeQ_Enhancement code lazily.

Self-check: python fundus_eval.py
"""
import random
import types
import zlib

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score, roc_auc_score

GRADES = list(range(5))
# Shen et al. codes = (blur, spot, illumination) flags; severity = number of combined factors.
SEVERITY = {'mild': ['001', '010', '100'], 'moderate': ['011', '101', '110'], 'severe': ['111']}
QUALITY = {0: 'Good', 1: 'Usable', 2: 'Reject'}
R_MATCH = 6          # px at 1024: centroid tolerance for MA matching (~70 um); stated in the paper
# FROC thresholds: detectors trained with a positive-class weight are over-confident, so the low-FP end of the curve
# needs thresholds far above 0.95 (S_B on IDRiD: 22 FP/image at 0.95, 8.8 at 0.99).
FROC_T = np.unique(np.r_[np.arange(0.05, 1.0, 0.05), 1 - np.logspace(-2, -5, 13)])
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- splits
def patient_id(name):
    """'10009_left.jpeg' -> '10009' (EyePACS files are <patient>_<eye>)."""
    return str(name).split('_')[0]


def assert_no_patient_overlap(**splits):
    """Raise if any patient appears in more than one named split."""
    owner = {}
    for split, names in splits.items():
        for p in {patient_id(n) for n in names}:
            if owner.setdefault(p, split) != split:
                raise AssertionError(f'patient {p} is in both {owner[p]} and {split}')


def seed_for(*parts):
    """Stable per-item seed; Python's hash() is salted per process."""
    return zlib.crc32('|'.join(map(str, parts)).encode())


def patient_val_split(df, val_frac, seed, col='DR_grade'):
    """Patient-level, grade-stratified train/val split (both eyes stay together)."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=round(1 / val_frac), shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(df, df[col], groups=df['image'].map(patient_id)))
    return df.iloc[tr], df.iloc[va]


def stratified_sample(df, n, seed, col='DR_grade'):
    """n rows with the grade proportions of df (largest-remainder rounding)."""
    raw = df[col].value_counts(normalize=True).sort_index() * n
    k = np.floor(raw).astype(int)
    k[(raw - k).sort_values(ascending=False).index[:n - k.sum()]] += 1
    return pd.concat([df[df[col] == g].sample(int(c), random_state=seed) for g, c in k.items() if c])


def balanced_sample(df, per_grade, seed, col='DR_grade'):
    """Up to per_grade rows of each grade."""
    return pd.concat([g.sample(min(per_grade, len(g)), random_state=seed) for _, g in df.groupby(col)])


# ---------------------------------------------------------------- image prep
def fundus_crop(img, *label_masks):
    """EyeQ crop (HzFu/EyeQ fundus_prep): black out outside the FOV, crop to it, pad square.
    Lesion masks get the identical crop. Returns (img, fov_mask_uint8, *masks). Needs EyeQ_preprocess on sys.path."""
    np.int = int  # ponytail: fundus_prep uses np.int, removed in NumPy 1.24; shim instead of patching their file
    import fundus_prep as prep
    r_img, borders, fov = prep.process_without_gb(img)
    out = []
    for m in label_masks:
        m, _ = prep.remove_back_area(m, border=borders[0])
        m, _ = prep.supplemental_black_area(m, border=borders[1])
        out.append(m)
    return (r_img, fov, *out)


def degrade(img, fov, de_type, seed):
    """Shen et al. degradation (HzFu/EyeQ_Enhancement) of a square RGB uint8 image -> (uint8 image, params).
    Needs degradation_code on sys.path. The original code calls random.randint with float bounds, which
    Python >= 3.12 rejects, so its `random` is swapped for an int-casting shim (same draws, same seed).
    ponytail: blur sigma is absolute (5-15 px), calibrated for 512 px; scale it before degrading at 1024."""
    import degrad_de
    from PIL import Image
    degrad_de.random = types.SimpleNamespace(randint=lambda a, b: random.randint(int(a), int(b)),
                                             uniform=random.uniform, random=random.random)
    random.seed(seed)
    h, w = img.shape[:2]
    mask = (np.asarray(fov, np.float32) > 0).astype(np.float32)[None]
    return degrad_de.DE_process(Image.fromarray(img), mask, h, w, de_type)


# ---------------------------------------------------------------- grade metrics
def per_grade_recall(y_true, y_pred):
    """Sensitivity of each DR grade (exact-grade recall); NaN if a grade is absent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {g: float(np.mean(y_pred[y_true == g] == g)) if np.any(y_true == g) else np.nan for g in GRADES}


def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights='quadratic', labels=GRADES)


def referable_auc(y_true, probs):
    """AUC for referable DR (grade >= 2) using P(grade >= 2)."""
    return roc_auc_score(np.asarray(y_true) >= 2, np.asarray(probs)[:, 2:].sum(1))


def grade_shift(ref, pred):
    """Enhancement-induced grade shift of pred against ref (clean-image prediction or GT label)."""
    ref, pred = np.asarray(ref, int), np.asarray(pred, int)
    d = pred - ref
    m = np.zeros((5, 5), int)
    np.add.at(m, (ref, pred), 1)
    return {'n': len(ref), 'exact': np.mean(d == 0), 'down': np.mean(d < 0), 'up': np.mean(d > 0),
            'mean_abs': np.mean(np.abs(d)),
            'referable_lost': np.mean((ref >= 2) & (pred < 2)),
            'referable_gained': np.mean((ref < 2) & (pred >= 2)),
            'matrix': m}


def bootstrap_ci(fn, *arrays, n_boot=2000, seed=0, alpha=0.05):
    """(estimate, lo, hi) percentile bootstrap over paired rows of the arrays."""
    arrays = [np.asarray(a) for a in arrays]
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = [fn(*[a[idx] for a in arrays]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return fn(*arrays), lo, hi


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar p-value for paired correctness of two methods on the same images."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


# ---------------------------------------------------------------- lesion metrics
def blobs(mask):
    """Centroids (row, col) of the connected components of a binary mask."""
    lab, n = ndimage.label(mask)
    return np.array(ndimage.center_of_mass(mask, lab, range(1, n + 1)), float).reshape(-1, 2)


def match(a, b, r):
    """Optimal one-to-one matching of centroid sets within radius r -> (#matched, len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return 0, len(a), len(b)
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    cost = np.where(d <= r, d, 1e9)
    i, j = linear_sum_assignment(cost)
    return int(np.sum(cost[i, j] <= r)), len(a), len(b)


def froc(prob_maps, gt_centroids, thresholds, r):
    """Rows of (threshold, lesion sensitivity, false positives per image) against GT centroids."""
    rows = []
    n_gt = sum(len(g) for g in gt_centroids)
    for t in thresholds:
        tp = fp = 0
        for p, g in zip(prob_maps, gt_centroids):
            m, n_pred, _ = match(blobs(p >= t), g, r)
            tp, fp = tp + m, fp + n_pred - m
        rows.append((t, tp / max(n_gt, 1), fp / len(prob_maps)))
    return np.array(rows)


def sens_at_fp(curve, fp_points=(0.125, 0.25, 0.5, 1, 2, 4, 8)):
    """Best sensitivity reachable at <= each FP/image point (step FROC); the FROC score is their mean."""
    return {f: float(curve[curve[:, 2] <= f, 1].max(initial=0.0)) for f in fp_points}


def lesion_change(clean_masks, enh_masks, r):
    """Change analysis with one detector on clean vs enhanced images of the same scenes.
    Returns pooled rates plus per-image (n_clean, n_enh, kept) for paired tests."""
    per = np.array([match(blobs(c), blobs(e), r) for c, e in zip(clean_masks, enh_masks)]).reshape(-1, 3)
    kept, n_clean, n_enh = per.sum(0)
    return {'erasure_rate': 1 - kept / max(n_clean, 1),
            'appearance_rate': (n_enh - kept) / max(n_enh, 1),
            'count_change': (n_enh - n_clean) / max(n_clean, 1),
            'per_image': per[:, [1, 2, 0]]}


# ---------------------------------------------------------------- ICDR rule check (synthetic-image audit)
LESIONS = ['MA', 'HE', 'EX', 'SE']


def icdr_evidence(masks, fov):
    """masks: dict lesion -> binary HxW (detector output or a generator's lesion map); fov: binary HxW.
    Lesion counts, haemorrhages per quadrant and the ICDR grade the visible lesions imply (a lower bound):
    0 none, 1 MAs only, 2 any HE/EX/SE, 3 >20 haemorrhages in all 4 quadrants. That is the only severe-NPDR arm a
    4-lesion detector sees; venous beading, IRMA and NV are not detected.
    ponytail: quadrants split at the FOV centre, not the optic disc; locate the disc if reviewers ask."""
    n = {l: len(blobs(masks[l])) for l in LESIONS}
    cy, cx = ndimage.center_of_mass(fov)
    he = blobs(masks['HE'])
    q = np.bincount((he[:, 0] >= cy) * 2 + (he[:, 1] >= cx), minlength=4) if len(he) else np.zeros(4, int)
    grade = 3 if q.min() > 20 else 2 if n['HE'] + n['EX'] + n['SE'] else 1 if n['MA'] else 0
    return {**n, 'HE_quadrants': q.tolist(), 'grade': grade}


def icdr_verdict(target, grade):
    """Target DR grade vs the grade implied by icdr_evidence: 'missing' (too few lesions for the target), 'extra'
    (lesions of a higher grade), 'ok', or 'unchecked' (target 4: NV and vitreous haemorrhage are not detected).
    For target 3, 'ok' only means grade-2 lesions are present (the venous-beading and IRMA arms are not checked)."""
    if target == 4:
        return 'unchecked'
    if grade < min(target, 2):
        return 'missing'
    return 'extra' if target < 3 and grade > target else 'ok'


# ---------------------------------------------------------------- models (torch imported lazily)
def build_grader():
    """DR grader: EfficientNet-B3, ImageNet init, 5 classes, 512 px input."""
    import timm
    return timm.create_model('efficientnet_b3', pretrained=True, num_classes=5)


def build_detector():
    """Lesion detector (S_B for evaluation; S_A uses a different encoder and data): U-Net, 1 channel."""
    import segmentation_models_pytorch as smp
    return smp.Unet('resnet34', encoder_weights='imagenet', classes=1)


def to_tensor(imgs, device='cuda'):
    """RGB uint8 HxWx3 images -> ImageNet-normalised NCHW float tensor."""
    import torch
    x = torch.as_tensor(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255)
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    return x.to(device)


def predict(model, imgs, batch=16, sigmoid=False, device='cuda'):
    """Softmax class probabilities (grader) or sigmoid maps (detector: N x H x W, or N x C x H x W when C > 1)."""
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for i in range(0, len(imgs), batch):
            y = model(to_tensor(imgs[i:i + batch], device)).float()
            p = torch.sigmoid(y) if sigmoid else torch.softmax(y, 1)
            out.append((p[:, 0] if sigmoid and y.shape[1] == 1 else p).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- self-check
if __name__ == '__main__':
    assert patient_id('10009_left.jpeg') == '10009'
    assert_no_patient_overlap(a=['1_left.jpeg', '1_right.jpeg'], b=['2_left.jpeg'])
    try:
        assert_no_patient_overlap(a=['1_left.jpeg'], b=['1_right.jpeg'])
        raise SystemExit('overlap not caught')
    except AssertionError:
        pass

    df = pd.DataFrame({'image': [f'{i // 2}_{"left" if i % 2 else "right"}.jpeg' for i in range(1000)],
                       'DR_grade': np.repeat([0, 0, 0, 0, 0, 1, 2, 2, 3, 4], 100)})
    s = stratified_sample(df, 300, seed=0)
    assert len(s) == 300 and s['DR_grade'].value_counts()[0] == 150
    b = balanced_sample(df, 50, seed=0)
    assert (b['DR_grade'].value_counts() == 50).all()
    tr, va = patient_val_split(df, 0.1, seed=0)
    assert_no_patient_overlap(train=tr['image'], val=va['image'])
    assert 0.05 < len(va) / len(df) < 0.15

    g = grade_shift([1, 1, 2, 0, 3], [0, 1, 1, 0, 4])
    assert g['down'] == 0.4 and g['up'] == 0.2 and g['exact'] == 0.4
    assert g['referable_lost'] == 0.2 and g['referable_gained'] == 0 and g['matrix'].sum() == 5
    assert per_grade_recall([0, 0, 1, 2], [0, 1, 1, 2])[0] == 0.5
    assert abs(qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) - 1) < 1e-9
    probs = np.eye(5)[[0, 1, 2, 3, 4]]
    assert referable_auc([0, 1, 2, 3, 4], probs) == 1.0
    est, lo, hi = bootstrap_ci(lambda y, p: np.mean(y == p), [0, 1, 1, 0, 1] * 20, [0, 1, 0, 0, 1] * 20)
    assert lo <= est <= hi
    assert mcnemar_exact([1] * 20, [0] * 20) < 1e-5 and mcnemar_exact([1, 0], [1, 0]) == 1.0

    gt = np.zeros((64, 64), bool)
    for y, x in [(10, 10), (30, 30), (50, 50)]:
        gt[y - 1:y + 2, x - 1:x + 2] = True
    enh = gt.copy()
    enh[49:52, 49:52] = False       # one lesion erased
    enh[10:13, 40:43] = True        # one lesion invented
    c = lesion_change([gt], [enh], r=3)
    assert abs(c['erasure_rate'] - 1 / 3) < 1e-9 and abs(c['appearance_rate'] - 1 / 3) < 1e-9
    assert c['count_change'] == 0 and c['per_image'].tolist() == [[3, 3, 2]]
    prob = gt * 0.9 + enh * 0.5     # kept 1.4, erased 0.9, invented 0.5
    curve = froc([prob], [blobs(gt)], thresholds=[0.95, 0.6, 0.4], r=3)
    assert abs(curve[0, 1] - 2 / 3) < 1e-9 and curve[1, 1] == 1 and curve[1, 2] == 0 and curve[2, 2] == 1
    assert sens_at_fp(curve)[0.125] == 1.0 and sens_at_fp(curve[:1])[8] == 2 / 3

    fov = np.ones((64, 64), bool)
    empty = {l: np.zeros((64, 64), bool) for l in LESIONS}
    assert icdr_evidence(empty, fov)['grade'] == 0
    assert icdr_evidence({**empty, 'MA': gt}, fov)['grade'] == 1
    assert icdr_evidence({**empty, 'MA': gt, 'EX': gt}, fov)['grade'] == 2
    he = np.zeros((64, 64), bool)
    he[1::3, 1::3] = True                                   # 21 x 21 isolated dots: >20 in every quadrant
    ev = icdr_evidence({**empty, 'HE': he}, fov)
    assert ev['grade'] == 3 and min(ev['HE_quadrants']) > 20
    he[32:] = False                                         # lower half empty: back to grade 2
    assert icdr_evidence({**empty, 'HE': he}, fov)['grade'] == 2
    V = icdr_verdict
    assert [V(0, g) for g in range(4)] == ['ok', 'extra', 'extra', 'extra']
    assert [V(1, g) for g in range(4)] == ['missing', 'ok', 'extra', 'extra']
    assert [V(2, g) for g in range(4)] == ['missing', 'missing', 'ok', 'extra']
    assert [V(3, g) for g in range(4)] == ['missing', 'missing', 'ok', 'ok'] and V(4, 0) == 'unchecked'
    print('fundus_eval self-check passed')

"""Do latent-diffusion image codecs erase microaneurysms?

Lesion-level fidelity of image codecs (resizing, JPEG, diffusion VAEs) on fundus photographs with expert
microaneurysm (MA) masks (IDRiD, DDR). Detector-free: for every expert MA we measure its green-channel contrast
against a local background ring, before and after the codec, at the same pixels.

  contrast c   = median(ring) - mean(MA)          (MAs are dark in the green channel)
  retention    = c_after / c_before               primary: MA counted lost if retention < 0.5
  CNR          = c / (1.4826 * MAD(ring))         secondary: lost if CNR_after < 1 (indistinguishable from background)

Only MAs visible in the original (c_before > 0 and CNR_before >= 1) are scored.

Self-check (CPU, no downloads):   python ma_codec_study.py --selfcheck
Full run (GPU VM, after `kaggle` auth): python ma_codec_study.py --work /content/work --out /content/out
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

RING_IN, RING_OUT, MIN_RING = 2, 7, 20      # px at 1024; ring = dilate(MA, 7) minus dilate(MA, 2)
LOST_RETENTION, LOST_CNR = 0.5, 1.0
RESIZE_SIZES = (224, 256, 384, 512, 768)
# (name, diffusers class, repo, subfolder, working size). Open-weight models only (no Hugging Face login needed).
VAES = [
    ('sd15-vae@512', 'AutoencoderKL', 'stabilityai/sd-vae-ft-mse', None, 512),
    ('sd15-vae@1024', 'AutoencoderKL', 'stabilityai/sd-vae-ft-mse', None, 1024),
    ('sdxl-vae@512', 'AutoencoderKL', 'stabilityai/sdxl-vae', None, 512),
    ('sdxl-vae@1024', 'AutoencoderKL', 'stabilityai/sdxl-vae', None, 1024),
    ('flux-vae@512', 'AutoencoderKL', 'black-forest-labs/FLUX.1-schnell', 'vae', 512),
    ('flux-vae@1024', 'AutoencoderKL', 'black-forest-labs/FLUX.1-schnell', 'vae', 1024),
    ('dcae-f32c32@1024', 'AutoencoderDC', 'mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers', None, 1024),
]


# ---------------------------------------------------------------- metric
def ma_regions(ma_mask, lesion_union, fov):
    """Per expert MA: (pixels of the MA, pixels of its background ring). Ring excludes all lesions and non-FOV."""
    lab, n = ndimage.label(ma_mask)
    allowed = fov & ~lesion_union
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        y0, y1 = max(sl[0].start - RING_OUT - 1, 0), sl[0].stop + RING_OUT + 1
        x0, x1 = max(sl[1].start - RING_OUT - 1, 0), sl[1].stop + RING_OUT + 1
        r = lab[y0:y1, x0:x1] == k
        ring = (ndimage.binary_dilation(r, iterations=RING_OUT) & ~ndimage.binary_dilation(r, iterations=RING_IN)
                & allowed[y0:y1, x0:x1])
        if ring.sum() >= MIN_RING:
            out.append(((y0, y1, x0, x1), r, ring))
    return out


def ma_stats(green, regions):
    """Array (n, 3): contrast, robust noise, CNR for each region on a float green channel."""
    rows = []
    for (y0, y1, x0, x1), r, ring in regions:
        g = green[y0:y1, x0:x1]
        bg = g[ring]
        c = float(np.median(bg) - g[r].mean())
        s = float(1.4826 * np.median(np.abs(bg - np.median(bg)))) + 1e-6
        rows.append((c, s, c / s))
    return np.array(rows, float).reshape(-1, 3)


# ---------------------------------------------------------------- codecs (all map a 1024 RGB uint8 image to 1024)
def up(x):
    return cv2.resize(x, (1024, 1024), interpolation=cv2.INTER_CUBIC)


def down(x, s):
    return cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)


def jpeg(x, q):
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


PIXEL_CODECS = {'identity': lambda x: x, 'jpeg-q95': lambda x: jpeg(x, 95), 'jpeg-q75': lambda x: jpeg(x, 75),
                **{f'resize@{s}': (lambda s: lambda x: up(down(x, s)))(s) for s in RESIZE_SIZES}}


def load_vae(cls, repo, sub):
    import diffusers
    import torch
    kw = {'subfolder': sub} if sub else {}
    return getattr(diffusers, cls).from_pretrained(repo, torch_dtype=torch.float32, **kw).to('cuda').eval()


def vae_roundtrip(vae, imgs, size, batch=2):
    """Encode + decode at `size` px in fp32 (SD VAEs overflow in fp16), back to 1024. Same path as nb11 cell 5."""
    import torch
    imgs = iter(imgs)
    with torch.no_grad():
        while chunk := [im for _, im in zip(range(batch), imgs)]:
            x = np.stack([down(im, size) if size != 1024 else im for im in chunk])
            x = torch.from_numpy(x).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
            enc = vae.encode(x)
            z = enc.latent_dist.mode() if hasattr(enc, 'latent_dist') else enc.latent
            y = vae.decode(z).sample
            y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            yield from (up(im) if size != 1024 else im for im in y)


# ---------------------------------------------------------------- data
def prepare_data(work):
    """Download IDRiD + DDR lesion sets (Kaggle mirrors used in nb02), crop with the EyeQ crop, resize to 1024.
    Returns list of dicts: dataset, split, name, img (1024 RGB), ma, lesions (union), fov."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(work, exist_ok=True)
    if not os.path.isdir(f'{work}/EyeQ'):
        os.system(f'git clone -q --depth 1 https://github.com/HzFu/EyeQ.git {work}/EyeQ')
    sys.path.insert(0, f'{work}/EyeQ/EyeQ_preprocess')
    import fundus_eval as fe
    # Newer Kaggle CLIs unpack the download themselves; older ones leave a zip. Handle both, then check the files.
    for d, slug, keep in [('idrid', 'aaryapatel98/indian-diabetic-retinopathy-image-dataset', "'A*'"),
                          ('ddr', 'samriddhibagchi/ddr-dataset-credits-to-authors', "'DDR-dataset/lesion_segmentation/*'")]:
        os.makedirs(f'{work}/{d}', exist_ok=True)
        if not os.path.isdir(f'{work}/{d}/ok'):
            os.system(f"cd {work}/{d} && kaggle datasets download {slug} -q; "
                      f"for z in *.zip; do [ -f \"$z\" ] && unzip -q -o \"$z\" {keep} && rm -f \"$z\"; done; true")
            os.makedirs(f'{work}/{d}/ok')
    n_idrid = len(glob.glob(f'{work}/idrid/**/*Original Images*/**/*.jpg', recursive=True))
    n_ddr = len(glob.glob(f'{work}/ddr/**/lesion_segmentation/*/image/*', recursive=True))
    print('found images: idrid', n_idrid, '(expected 81), ddr', n_ddr, '(expected 757)', flush=True)
    assert n_idrid >= 81 and n_ddr >= 700, 'dataset download incomplete'

    def first(pattern):
        hits = glob.glob(pattern, recursive=True)
        return hits[0] if hits else None

    les = ['MA', 'HE', 'EX', 'SE']
    rows = []
    for img in glob.glob(f'{work}/idrid/**/*Original Images*/**/*.jpg', recursive=True):
        s = os.path.splitext(os.path.basename(img))[0]
        rows.append(('idrid', 'train' if 'Training' in img else 'test', s, img,
                     {l: first(f'{work}/idrid/**/{s}_{l}.tif') for l in les}))
    for img in glob.glob(f'{work}/ddr/**/lesion_segmentation/*/image/*', recursive=True):
        s = os.path.splitext(os.path.basename(img))[0]
        base, split = img.split('/image/')[0], img.split('lesion_segmentation/')[1].split('/')[0]
        rows.append(('ddr', split, s, img, {l: first(f'{base}/*label/{l}/{s}.*') for l in les}))
    data = []
    for ds, split, s, path, masks in rows:
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        ms = [np.zeros(img.shape[:2], np.uint8) if p is None else (cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0)
              .astype(np.uint8) for p in masks.values()]
        crop, fov, *ms = fe.fundus_crop(img, *ms)
        rs = lambda m: cv2.resize(m.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA) > 0
        m = dict(zip(les, (rs(x) for x in ms)))
        if not m['MA'].any():
            continue
        data.append({'dataset': ds, 'split': split, 'name': s,
                     'img': cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_AREA),
                     'ma': m['MA'], 'lesions': m['MA'] | m['HE'] | m['EX'] | m['SE'],
                     'ma_only': not (m['HE'].any() or m['EX'].any() or m['SE'].any()),
                     'fov': cv2.resize(fov, (1024, 1024), interpolation=cv2.INTER_NEAREST) > 0})
    print(pd.Series([d['dataset'] for d in data]).value_counts().to_dict(), 'images with expert MAs', flush=True)
    return data


# ---------------------------------------------------------------- study
def run(work, out):
    os.makedirs(out, exist_ok=True)
    if os.environ.get('MA_NO_TF32') == '1':     # reproducibility check: exact fp32 convs/matmuls, fixed conv algorithms
        import torch
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        print('TF32 off, cuDNN deterministic', flush=True)
    data = prepare_data(work)
    regions = [ma_regions(d['ma'], d['lesions'], d['fov']) for d in data]
    base = [ma_stats(d['img'][..., 1].astype(np.float32), r) for d, r in zip(data, regions)]
    vis = [(b[:, 0] > 0) & (b[:, 2] >= 1) for b in base]
    for d in data:                      # masks are only needed for the regions: free ~3 MB per image
        del d['ma'], d['lesions'], d['fov']
    print(f'{sum(len(b) for b in base)} expert MAs with a usable ring; {sum(v.sum() for v in vis)} visible', flush=True)

    def score(name, outputs):
        rows, first = [], []            # outputs are streamed one image at a time (12 GB VMs)
        for i, (d, r, b, v, y) in enumerate(zip(data, regions, base, vis, outputs)):
            if i < 6:
                first.append(y)
            a = ma_stats(y[..., 1].astype(np.float32), r)
            for k in np.flatnonzero(v):
                rows.append((name, d['dataset'], d['split'], d['name'], d['ma_only'], int(r[k][1].sum()),
                             b[k, 0], b[k, 2], a[k, 0], a[k, 2]))
        df = pd.DataFrame(rows, columns=['codec', 'dataset', 'split', 'image', 'ma_only', 'area_px',
                                         'c_before', 'cnr_before', 'c_after', 'cnr_after'])
        df['retention'] = df.c_after / df.c_before
        df.to_csv(f'{out}/per_ma.csv', mode='a', index=False, header=not os.path.exists(f'{out}/per_ma.csv'))
        print(f'{name}: median retention {df.retention.median():.3f}, lost {(df.retention < LOST_RETENTION).mean():.3f}',
              flush=True)
        if name in ('identity', 'resize@256', 'sdxl-vae@1024', 'flux-vae@1024', 'dcae-f32c32@1024'):
            save_tiles(name, data, regions, first, out)

    done = set(pd.read_csv(f'{out}/per_ma.csv').codec) if os.path.exists(f'{out}/per_ma.csv') else set()
    for name, fn in PIXEL_CODECS.items():
        if name not in done:
            score(name, (fn(d['img']) for d in data))
    for name, cls, repo, sub, size in VAES:
        if name in done:
            continue
        t = time.time()
        try:
            vae = load_vae(cls, repo, sub)
        except Exception as e:      # gated or unavailable weights: record and move on, never silently
            print(f'{name}: SKIPPED ({type(e).__name__}: {str(e)[:200]})', flush=True)
            open(f'{out}/skipped.txt', 'a').write(f'{name}\t{repr(e)[:300]}\n')
            continue
        score(name, vae_roundtrip(vae, (d['img'] for d in data), size))
        del vae
        import torch
        torch.cuda.empty_cache()
        print(f'{name}: {time.time() - t:.0f}s', flush=True)
    summarise(out)
    open(f'{out}/DONE', 'w').write('ok')


def save_tiles(name, data, regions, outputs, out):
    """Crops (96 px) around the 4 most contrasted MAs of the first images, for the qualitative figure."""
    os.makedirs(f'{out}/tiles', exist_ok=True)
    for i in range(min(6, len(data))):
        if not regions[i]:
            continue
        (y0, y1, x0, x1), _, _ = regions[i][0]
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        cy, cx = int(np.clip(cy, 48, 1024 - 48)), int(np.clip(cx, 48, 1024 - 48))
        tile = outputs[i][cy - 48:cy + 48, cx - 48:cx + 48]
        cv2.imwrite(f'{out}/tiles/{data[i]["name"]}__{name}.png', cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))


def summarise(out):
    """Per codec: median retention and lost rates with image-level (cluster) bootstrap CIs; grade-1 evidence loss."""
    df = pd.read_csv(f'{out}/per_ma.csv')
    rng = np.random.default_rng(0)
    rows = []
    for codec, g in df.groupby('codec', sort=False):
        per_img = g.groupby('image').agg(n=('retention', 'size'), lost=('retention', lambda r: (r < LOST_RETENTION).sum()),
                                         lost_cnr=('cnr_after', lambda c: (c < LOST_CNR).sum()))
        boots = []
        for _ in range(2000):
            s = per_img.iloc[rng.integers(0, len(per_img), len(per_img))]
            boots.append(s.lost.sum() / s.n.sum())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mo = g[g.ma_only].groupby('image').retention.apply(lambda r: bool((r < LOST_RETENTION).all()))
        rows.append({'codec': codec, 'n_ma': len(g), 'n_images': len(per_img),
                     'median_retention': g.retention.median(),
                     'lost_rate': per_img.lost.sum() / per_img.n.sum(), 'lost_ci_lo': lo, 'lost_ci_hi': hi,
                     'lost_rate_cnr': per_img.lost_cnr.sum() / per_img.n.sum(),
                     'ma_only_images': len(mo), 'ma_only_all_lost': float(mo.mean()) if len(mo) else np.nan})
    s = pd.DataFrame(rows)
    s.to_csv(f'{out}/summary.csv', index=False)
    print(s.round(3).to_string(index=False), flush=True)
    return s


# ---------------------------------------------------------------- self-check
def selfcheck():
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 120, np.uint8)
    img[..., 1] = np.clip(120 + rng.normal(0, 2, (1024, 1024)), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[:1024, :1024]
    ma = np.zeros((1024, 1024), bool)
    for cy, cx in [(300, 300), (500, 700), (800, 400)]:
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= 9      # radius-3 MA, 30 grey levels darker
        img[..., 1][disk] -= 30
        ma |= disk
    fov = np.ones_like(ma)
    reg = ma_regions(ma, ma, fov)
    assert len(reg) == 3, len(reg)
    b = ma_stats(img[..., 1].astype(np.float32), reg)
    assert np.allclose(b[:, 0], 30, atol=2), b[:, 0]                  # contrast recovered
    assert (b[:, 2] > 5).all(), b[:, 2]                                # clearly visible
    blank = ma_stats(img[..., 1].astype(np.float32), ma_regions(np.roll(ma, 100, axis=0), ma, fov))
    assert (np.abs(blank[:, 0]) < 2).all(), blank[:, 0]                # no MA there -> ~0 contrast
    ret = lambda y: ma_stats(y[..., 1].astype(np.float32), reg)[:, 0] / b[:, 0]
    assert np.allclose(ret(PIXEL_CODECS['identity'](img)), 1)
    assert (ret(PIXEL_CODECS['jpeg-q95'](img)) > 0.8).all()
    r256 = ret(PIXEL_CODECS['resize@256'](img))
    r768 = ret(PIXEL_CODECS['resize@768'](img))
    assert (r256 < r768).all() and (r256 < 0.8).all(), (r256, r768)   # stronger downsampling erases more
    print('self-check passed: contrast', b[:, 0].round(1), '| retention resize@768', r768.round(2),
          '| resize@256', r256.round(2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--work', default='/content/work')
    ap.add_argument('--out', default='/content/out')
    a = ap.parse_args()
    selfcheck() if a.selfcheck else run(a.work, a.out)

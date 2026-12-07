"""Does SSGAN-ASP's anatomical structure preservation keep microaneurysms?

Clean IDRiD/DDR fundus images (expert MA masks; never seen by SSGAN-ASP, which trains on EyeQ) are resized to the
enhancers' 512 px working size, degraded (Shen et al. degradation, one random type per severity, seeded per image name), then
enhanced by: nothing, CLAHE, SSGAN-ASP full / no_str / no_clr. Each expert MA's green-channel contrast is measured
with ma_codec_study.ma_stats against the clean 512 px image (both upsampled to 1024 so the masks fit), so the
numbers isolate degradation + enhancement, not resizing.

Run on a GPU VM with Drive mounted (G_final.pt of each variant under ROOT/models/ssgan_asp/<v>_seed0/):
  python ssgan_ma_eval.py --work /content/work --out /content/out_enh
"""
import argparse
import os
import random
import sys
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd

import ma_codec_study as mc

ROOT = '/content/drive/MyDrive/fundus_dr'
VARIANTS = ['full', 'no_str', 'no_clr']
SIZE = 512


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


_G = {}


def _score(args):
    """Worker: per-MA retention of one output image against the clean-512 reference."""
    i, name, severity, y = args
    r, b, v = _G['regions'][i], _G['base'][i], _G['vis'][i]
    a = mc.ma_stats(mc.up(y)[..., 1].astype(np.float32), r)
    d = _G['meta'][i]
    return [(name, severity, d[0], d[1], d[2], int(r[k][1].sum()), b[k, 0], a[k, 0], a[k, 0] / b[k, 0], a[k, 2])
            for k in np.flatnonzero(v)]


def main(work, out, seed=0, draw=0):
    import torch
    sys.path.insert(0, f'{work}/EyeQ_Enhancement/degradation_code')
    if not os.path.isdir(f'{work}/EyeQ_Enhancement'):
        os.system(f'git clone -q --depth 1 https://github.com/HzFu/EyeQ_Enhancement.git {work}/EyeQ_Enhancement')
    repo = f'{work}/ssstylegan-asp'
    if not os.path.isdir(repo):
        os.system(f'git clone -q https://github.com/cxxxin/ssstylegan-asp.git {repo} && git -C {repo} checkout -q c26db31')
    sys.path.insert(0, f'{ROOT}/code')
    import fundus_eval as fe
    import ssgan_asp as sa
    os.makedirs(out, exist_ok=True)

    data = mc.prepare_data(work)
    # reference: clean image at the enhancers' working size, brought back to 1024 so the expert masks fit
    clean = [mc.down(d['img'], SIZE) for d in data]
    fov = [(cv2.resize(d['fov'].astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
           for d in data]
    clean = [c * f[..., None] for c, f in zip(clean, fov)]
    regions = [mc.ma_regions(d['ma'], d['lesions'], d['fov']) for d in data]
    base = [mc.ma_stats(mc.up(c)[..., 1].astype(np.float32), r) for c, r in zip(clean, regions)]
    vis = [(b[:, 0] > 0) & (b[:, 2] >= 1) for b in base]
    _G.update(regions=regions, base=base, vis=vis, meta=[(d['dataset'], d['name'], d['ma_only']) for d in data])
    print(f'{sum(v.sum() for v in vis)} visible MAs in {len(data)} images (reference: clean @ {SIZE})', flush=True)
    del data

    enhancers = {'none': lambda ims, ms: ims, 'clahe': lambda ims, ms: [clahe(x) for x in ims]}
    for v in VARIANTS:
        g = f'{ROOT}/models/ssgan_asp/{v}_seed{seed}/G_final.pt'
        if os.path.exists(g):
            enhancers[f'ssgan-asp {v}'] = sa.load_enhancer(repo, g)
        else:
            print(f'missing {g}: skipping {v}', flush=True)
    assert seed == 0 or len(enhancers) == 5, f'seed {seed}: not all variants trained'

    rows = []
    with get_context('fork').Pool(os.cpu_count()) as pool:
        for sev, types in fe.SEVERITY.items():
            # seed keyed by image, not list position: glob order differs between VMs (seed-0 run of 2026-12-06 used i)
            keys = [f'{m[0]}/{m[1]}' + (f'#draw{draw}' if draw else '') for m in _G['meta']]  # draw 0 = main results
            deg = [fe.degrade(c, f, random.Random(fe.seed_for(k, sev)).choice(types), fe.seed_for(k, sev))[0]
                   for k, c, f in zip(keys, clean, fov)]
            for name, enh in enhancers.items():
                ys = enh(deg, fov)
                for part in pool.imap_unordered(_score, [(i, name, sev, y) for i, y in enumerate(ys)], chunksize=8):
                    rows += part
                df = pd.DataFrame([r for r in rows if r[0] == name and r[1] == sev])
                print(f'{sev:8s} {name:20s} lost {(df[8] < mc.LOST_RETENTION).mean():.3f}  median retention '
                      f'{df[8].median():.3f}', flush=True)
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows, columns=['enhancer', 'severity', 'dataset', 'image', 'ma_only', 'area_px',
                                     'c_ref', 'c_after', 'retention', 'cnr_after'])
    df.to_csv(f'{out}/per_ma_enh.csv', index=False)
    s = (df.assign(lost=df.retention < mc.LOST_RETENTION, lost_cnr=df.cnr_after < mc.LOST_CNR)
         .groupby(['severity', 'enhancer'], sort=False)
         .agg(n_ma=('lost', 'size'), lost_rate=('lost', 'mean'), lost_rate_cnr=('lost_cnr', 'mean'),
              median_retention=('retention', 'median')).reset_index())
    s.to_csv(f'{out}/summary_enh.csv', index=False)
    print(s.round(3).to_string(index=False), flush=True)
    open(f'{out}/DONE', 'w').write('ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='/content/work')
    ap.add_argument('--out', default='/content/out_enh')
    ap.add_argument('--seed', type=int, default=0, help='which trained SSGAN-ASP seed to evaluate')
    ap.add_argument('--draw', type=int, default=0, help='degradation draw; 0 = main results, >0 = robustness draws')
    a = ap.parse_args()
    main(a.work, a.out, a.seed, a.draw)

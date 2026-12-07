"""Figure 3: zoomed expert microaneurysms through the codecs and through degradation + enhancement.

Selection rule (fixed before any output is seen; no hand picking): IDRiD test images; MAs visible in both references
(clean 1024 for the codecs, clean 512 for the enhancers); area inside the middle 50% of those MAs' areas; ranked by
SDXL-VAE@512 retention; the MAs at the 20th, 50th and 80th percentile of that ranking are shown.
Left block: original 1024, resize@256, SDXL VAE @512, @1024 (retention vs original).
Right block: clean @512, severe degradation (type 111, same seed as ssgan_ma_eval.py), CLAHE, SSGAN-ASP full
(retention vs clean @512). Crops are 64 px at 1024 scale, shown with nearest-neighbour zoom.

Run on a GPU VM with Drive mounted and the Kaggle token in place:
  python fig3_ma_crops.py --work /content/work --out /content/out_fig3
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

import ma_codec_study as mc
from ssgan_ma_eval import ROOT, SIZE, clahe

CODECS = ['original', 'resize@256', 'SDXL VAE @512', 'SDXL VAE @1024']
ENH = ['clean @512', 'degraded (severe)', 'CLAHE', 'SSGAN-ASP']
W = 64          # crop side at 1024 px
Q = (0.2, 0.5, 0.8)


def main(work, out, seed):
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
    idx = [i for i, d in enumerate(data) if d['dataset'] == 'idrid' and d['split'] == 'test']
    print(len(idx), 'IDRiD test images with MAs', flush=True)
    imgs = [data[i]['img'] for i in idx]
    regions = [mc.ma_regions(data[i]['ma'], data[i]['lesions'], data[i]['fov']) for i in idx]

    vae = mc.load_vae('AutoencoderKL', 'stabilityai/sdxl-vae', None)
    outs = {'original': imgs, 'resize@256': [mc.PIXEL_CODECS['resize@256'](x) for x in imgs],
            'SDXL VAE @512': list(mc.vae_roundtrip(vae, imgs, 512)),
            'SDXL VAE @1024': list(mc.vae_roundtrip(vae, imgs, 1024))}
    del vae

    fov5 = [(cv2.resize(data[i]['fov'].astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0)
            .astype(np.uint8) for i in idx]
    clean5 = [mc.down(x, SIZE) * f[..., None] for x, f in zip(imgs, fov5)]
    deg = [fe.degrade(c, f, '111', fe.seed_for(f"{data[i]['dataset']}/{data[i]['name']}", 'severe'))[0]
           for i, c, f in zip(idx, clean5, fov5)]
    enh = sa.load_enhancer(repo, f'{ROOT}/models/ssgan_asp/full_seed{seed}/G_final.pt')
    outs.update({k: [mc.up(y) for y in v] for k, v in
                 {'clean @512': clean5, 'degraded (severe)': deg, 'CLAHE': [clahe(x) for x in deg],
                  'SSGAN-ASP': enh(deg, fov5)}.items()})

    rows = []
    for j, (i, r) in enumerate(zip(idx, regions)):
        st = {k: mc.ma_stats(v[j][..., 1].astype(np.float32), r) for k, v in outs.items()}
        b1, b5 = st['original'], st['clean @512']
        for k in np.flatnonzero((b1[:, 0] > 0) & (b1[:, 2] >= 1) & (b5[:, 0] > 0) & (b5[:, 2] >= 1)):
            (y0, y1, x0, x1), m, _ = r[k]
            yy, xx = np.nonzero(m)
            rows.append({'j': j, 'image': data[i]['name'], 'k': int(k), 'area_px': int(m.sum()),
                         'cy': y0 + yy.mean(), 'cx': x0 + xx.mean(), 'c_before': b1[k, 0], 'c_ref512': b5[k, 0],
                         **{f'ret {c}': st[c][k, 0] / b1[k, 0] for c in CODECS},
                         **{f'ret {c}': st[c][k, 0] / b5[k, 0] for c in ENH}})
    cand = pd.DataFrame(rows)
    lo, hi = cand.area_px.quantile([0.25, 0.75])
    cand = cand[cand.area_px.between(lo, hi)].sort_values('ret SDXL VAE @512', kind='stable').reset_index(drop=True)
    sel = cand.iloc[[round(q * (len(cand) - 1)) for q in Q]].assign(percentile=Q)
    sel.to_csv(f'{out}/fig3_selected.csv', index=False)
    print(f'{len(cand)} candidates (area {lo:.0f}-{hi:.0f} px)', flush=True)
    print(sel.round(3).to_string(index=False), flush=True)
    plot(sel, outs, out)
    open(f'{out}/DONE', 'w').write('ok')


def plot(sel, outs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = CODECS + [None] + ENH
    fig, ax = plt.subplots(len(sel), len(cols), figsize=(1.55 * len(cols), 1.75 * len(sel)),
                           gridspec_kw={'width_ratios': [1] * 4 + [0.15] + [1] * 4})
    for a_, (_, s) in zip(ax, sel.iterrows()):
        cy, cx = int(round(s.cy)), int(round(s.cx))
        y0, x0 = np.clip([cy - W // 2, cx - W // 2], 0, 1024 - W)
        for a, c in zip(a_, cols):
            a.axis('off')
            if c is None:
                continue
            crop = cv2.resize(outs[c][int(s.j)][y0:y0 + W, x0:x0 + W], (W * 4, W * 4), interpolation=cv2.INTER_NEAREST)
            a.imshow(crop)
            a.add_patch(matplotlib.patches.Circle(((cx - x0) * 4, (cy - y0) * 4), 34, fill=False, lw=0.8, ec='yellow'))
            if c not in ('original', 'clean @512'):
                a.text(0.5, -0.04, f'r = {s[f"ret {c}"]:.2f}', transform=a.transAxes, ha='center', va='top', fontsize=7)
        a_[0].text(-0.06, 0.5, f'{s.image}\n{s.area_px} px', transform=a_[0].transAxes, ha='right', va='center',
                   fontsize=7)
    for a, c in zip(ax[0], cols):
        if c is not None:
            a.set_title(c, fontsize=7.5)
    fig.text(0.31, 0.995, 'Codecs (r vs original 1024 px)', ha='center', va='top', fontsize=8, weight='bold')
    fig.text(0.76, 0.995, 'Degradation + enhancement at 512 px (r vs clean @512)', ha='center', va='top', fontsize=8,
             weight='bold')
    fig.tight_layout(rect=(0.03, 0, 1, 0.96), h_pad=1.2)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}/fig3_ma_crops.{ext}', dpi=300)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='/content/work')
    ap.add_argument('--out', default='/content/out_fig3')
    ap.add_argument('--seed', type=int, default=0, help='SSGAN-ASP seed whose G_final.pt is shown')
    a = ap.parse_args()
    main(a.work, a.out, a.seed)

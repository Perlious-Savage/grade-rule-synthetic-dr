"""Step 4: SSGAN-ASP on degraded DRIVE as a gain over the unenhanced degraded image (paired by image and
degradation), per degradation type and per severity, with image-level bootstrap 95% CIs. Usage: psnr_gain.py [csv ...]"""
import sys, numpy as np, pandas as pd
NAMES = {'001': 'illumination', '010': 'spots', '100': 'blur', '011': 'illum+spots', '101': 'illum+blur',
         '110': 'spots+blur', '111': 'all three'}
SEV = {'001': 'mild', '010': 'mild', '100': 'mild', '011': 'moderate', '101': 'moderate', '110': 'moderate', '111': 'severe'}
rng = np.random.default_rng(0)

def gains(csv):
    d = pd.read_csv(csv, dtype={'type': str}); d = d[d.method != 'clean']
    d['type'] = d['type'].str.zfill(3)
    if 'image' not in d:   # shortcut: means-only file (seed-0 run) -> one pseudo-image, no CI; rerun nb05 for per-image
        d['image'] = 'mean'
    w = d.pivot_table(index=['image', 'type'], columns='method', values=['psnr', 'ssim', 'dice'])
    rows = []
    for m in [c for c in d.method.unique() if c != 'none']:
        for metric in ('psnr', 'ssim', 'dice'):
            g = (w[metric][m] - w[metric]['none']).rename('gain').reset_index()
            for key, sub in [*((t, g[g.type == t]) for t in NAMES), *((s, g[g.type.map(SEV) == s]) for s in ('mild', 'moderate', 'severe')), ('all', g)]:
                per_img = sub.groupby('image').gain.mean().to_numpy()   # images are the independent unit
                boot = per_img[rng.integers(0, len(per_img), (2000, len(per_img)))].mean(1)
                rows.append(dict(model=m, metric=metric, group=NAMES.get(key, key), none=w[metric]['none'].reset_index()
                                 .pipe(lambda x: x[x.type.isin(sub.type.unique())])['none'].mean(),
                                 gain=per_img.mean(), ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
                                 frac_improved=(sub.gain > 0).mean(), n=len(sub)))
    return pd.DataFrame(rows)

for csv in sys.argv[1:] or ['results_ssgan/repro_drive.csv']:
    r = gains(csv)
    out = csv.replace('.csv', '_gain.csv'); r.to_csv(out, index=False)
    assert (r.n > 0).all() and r.query("group == 'all'").n.isin([7, 140]).all(), 'expected 7 types (x 20 images)'
    print(csv, '->', out)
    for metric in ('psnr', 'ssim', 'dice'):
        print(r[r.metric == metric].pivot_table(index='group', columns='model', values='gain', sort=False).round(3).to_string(), '\n')
    print(r[(r.metric == 'psnr') & (r.model == 'full')][['group', 'none', 'gain', 'ci_lo', 'ci_hi', 'frac_improved']].round(2).to_string(index=False))

"""Step 3: mean ± SD over SSGAN-ASP training seeds for the MA test and the DRIVE check.
Inputs (downloaded from Drive results/): MA  results_ssgan/ma_enh_s{K}/summary_enh.csv (seed 0: ma_enh_s0/, name-keyed degradation rerun),
DRIVE results_ssgan/repro_drive_s{K}.csv (seed 0: repro_drive.csv). Missing seeds are reported, never filled in."""
import os, numpy as np, pandas as pd
R = 'results_ssgan'
ma = {0: f'{R}/ma_enh_s0/summary_enh.csv', **{k: f'{R}/ma_enh_s{k}/summary_enh.csv' for k in (1, 2)}}
dr = {0: f'{R}/repro_drive.csv', **{k: f'{R}/repro_drive_s{k}.csv' for k in (1, 2)}}

def stack(files, read):
    have = {k: f for k, f in files.items() if os.path.exists(f)}
    print('seeds found:', sorted(have), '| missing:', sorted(set(files) - set(have)))
    return pd.concat([read(f).assign(seed=k) for k, f in have.items()])

def msd(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]
    out = g.mean().round(4).astype(str) + ' +/- ' + g.std(ddof=1).round(4).astype(str)
    return out.assign(n_seeds=g.size())

m = stack(ma, pd.read_csv)
m = m[m.enhancer.str.startswith('ssgan')]          # none/CLAHE do not depend on the seed
assert m.groupby(['severity', 'enhancer']).size().le(3).all()   # one row per seed
t1 = msd(m, ['severity', 'enhancer'], ['lost_rate', 'lost_rate_cnr', 'median_retention'])
d = stack(dr, lambda f: pd.read_csv(f, dtype={'type': str}))
d = d[~d.method.isin(['clean', 'none'])]
d = d.groupby(['seed', 'method'], sort=False)[['dice', 'psnr', 'ssim']].mean().reset_index()   # 140-image mean per seed
t2 = msd(d, ['method'], ['dice', 'psnr', 'ssim'])
t1.to_csv(f'{R}/seeds_ma_summary.csv'); t2.to_csv(f'{R}/seeds_drive_summary.csv')
print(t1.to_string(), '\n\n', t2.to_string())

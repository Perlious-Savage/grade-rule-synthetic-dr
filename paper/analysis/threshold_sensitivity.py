"""Step 1: does the 'lost' cut-off (retention < 0.5) drive the conclusions? Lost rate at 0.3 / 0.5 / 0.7 with
image-level bootstrap 95% CIs, for the codec study and the SSGAN-ASP enhancement study; plus rank agreement."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
TH = (0.3, 0.5, 0.7)
rng = np.random.default_rng(0)

def table(df, keys):
    rows = []
    for k, g in df.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        imgs = g.groupby('image').retention.apply(np.asarray)
        n = imgs.map(len).to_numpy()
        for t in TH:
            lost = imgs.map(lambda r: (r < t).sum()).to_numpy()
            idx = rng.integers(0, len(n), (1000, len(n)))
            boot = lost[idx].sum(1) / n[idx].sum(1)
            rows.append({**dict(zip(keys, k)), 'threshold': t, 'n_ma': int(n.sum()), 'lost_rate': lost.sum() / n.sum(),
                         'ci_lo': np.percentile(boot, 2.5), 'ci_hi': np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)

def ranks(t, keys):
    p = t.pivot_table(index=keys, columns='threshold', values='lost_rate')
    return {f'spearman_{a}_vs_0.5': spearmanr(p[a], p[0.5])[0] for a in (0.3, 0.7)}

c = table(pd.read_csv('results_ma_codec/per_ma.csv'), ['codec'])
c.to_csv('results_ma_codec/threshold_sensitivity.csv', index=False)
e = table(pd.read_csv('results_ssgan/ma_enh_s0/per_ma_enh.csv'), ['severity', 'enhancer'])
e.to_csv('results_ssgan/threshold_sensitivity_enh.csv', index=False)
print(c.pivot_table(index='codec', columns='threshold', values='lost_rate', sort=False).round(3).to_string())
print(ranks(c, 'codec'))
print(e.pivot_table(index=['severity', 'enhancer'], columns='threshold', values='lost_rate', sort=False).round(3).to_string())
for s, g in e.groupby('severity'): print(s, ranks(g, 'enhancer'))
# self-check: 0.5 column reproduces the published summaries
s = pd.read_csv('results_ma_codec/summary.csv').set_index('codec').lost_rate
assert np.allclose(c[c.threshold == 0.5].set_index('codec').lost_rate.reindex(s.index), s), 'codec 0.5 mismatch'
s2 = pd.read_csv('results_ssgan/ma_enh_s0/summary_enh.csv').set_index(['severity', 'enhancer']).lost_rate
assert np.allclose(e[e.threshold == 0.5].set_index(['severity', 'enhancer']).lost_rate.reindex(s2.index), s2), 'enh mismatch'
print('self-check: 0.5 matches summary.csv and summary_enh.csv')

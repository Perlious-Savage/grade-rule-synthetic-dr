"""Paper figures from summary.csv and lost_by_size.csv (run from results_ma_codec/)."""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'   # validated categorical slots 1-4
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
s = pd.read_csv('summary.csv').set_index('codec')
pct = lambda c: 100 * s.loc[c, ['lost_rate', 'lost_ci_lo', 'lost_ci_hi']].to_numpy()

# Fig 1: MA loss vs working resolution, per pipeline
fig, ax = plt.subplots(figsize=(4.6, 3.0))
series = [('Resize only', BLUE, [(224, 'resize@224'), (256, 'resize@256'), (384, 'resize@384'), (512, 'resize@512'),
                                  (768, 'resize@768'), (1024, 'identity')]),
          ('SD 1.5 VAE', ORANGE, [(512, 'sd15-vae@512'), (1024, 'sd15-vae@1024')]),
          ('SDXL VAE', AQUA, [(512, 'sdxl-vae@512'), (1024, 'sdxl-vae@1024')]),
          ('DC-AE f32', YELLOW, [(1024, 'dcae-f32c32@1024')])]
RES = [224, 256, 384, 512, 768, 1024]            # evenly spaced categories so close sizes do not collide
for name, col, pts in series:
    x = [RES.index(p) for p, _ in pts]; v = [pct(c) for _, c in pts]
    y = [a[0] for a in v]; err = [[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]]
    ax.errorbar(x, y, yerr=err, color=col, lw=2, marker='o', ms=5, capsize=0, elinewidth=1.2,
                mec='white', mew=1, zorder=3)
    k = {'Resize only': 1, 'SD 1.5 VAE': 0, 'SDXL VAE': 0, 'DC-AE f32': 0}[name]
    lx, ly = x[k], y[k]
    off = {'Resize only': (10, 10), 'SD 1.5 VAE': (-8, -6), 'SDXL VAE': (-8, 6), 'DC-AE f32': (9, 0)}[name]
    ax.annotate(name, (lx, ly), xytext=off, textcoords='offset points', color=INK, fontsize=8,
                ha='right' if off[0] < 0 else ('center' if off[0] == 0 else 'left'), va='center')
ax.set_xticks(range(len(RES))); ax.set_xticklabels([str(r) for r in RES]); ax.set_xlim(-0.4, len(RES) - 0.1)
ax.set_xlabel('Working resolution (px)'); ax.set_ylabel('Microaneurysms lost (%)')
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_ylim(-1, 45)
ax.set_title('VAEs erase microaneurysms that resizing alone keeps', fontsize=9.5, color=INK, loc='left')
fig.tight_layout(); fig.savefig('fig1_loss_vs_resolution.png', dpi=300); fig.savefig('fig1_loss_vs_resolution.pdf')

# Fig 2: MA loss vs MA diameter
b = pd.read_csv('lost_by_size.csv').set_index('size')
fig, ax = plt.subplots(figsize=(4.6, 3.0))
xs = range(len(b))
for col_name, col, ls, label in [('sdxl-vae@512', AQUA, '-', 'SDXL VAE @ 512 px'),
                                 ('sdxl-vae@1024', AQUA, '--', 'SDXL VAE @ 1024 px'),
                                 ('resize@256', BLUE, '-', 'Resize to 256 px')]:
    y = 100 * b[col_name].to_numpy()
    ax.plot(xs, y, color=col, ls=ls, lw=2, marker='o', ms=5, mec='white', mew=1)
    k = 3 if '1024' in label else 0          # place the 1024 label where the lines are apart
    ax.annotate(label, (k, y[k]), xytext=(0 if k else 6, 10 if k else 2), textcoords='offset points', fontsize=8,
                color=INK, va='bottom', ha='center' if k else 'left')
ax.set_xticks(list(xs)); ax.set_xticklabels([f'{i}\n(n={n})' for i, n in zip(b.index, b.n_MA)], fontsize=7.5)
ax.set_xlabel('Microaneurysm diameter at 1024 px'); ax.set_ylabel('Microaneurysms lost (%)')
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_ylim(-2, 75)
ax.set_title('Smaller lesions are lost first', fontsize=9.5, color=INK, loc='left')
fig.tight_layout(); fig.savefig('fig2_loss_vs_size.png', dpi=300); fig.savefig('fig2_loss_vs_size.pdf')
print('saved fig1, fig2')

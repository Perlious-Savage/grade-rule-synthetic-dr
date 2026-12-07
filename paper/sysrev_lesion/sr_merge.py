"""Merge blinded screens: validate alignment, kappa, disagreements, keyword safety net over double-excludes."""
import json, re, sys, glob, collections
D = sys.argv[1]
recs = {json.loads(l)['rid']: json.loads(l) for l in open(f'{D}/records.jsonl', encoding='utf-8')}
def load(s):
    out = {}
    for f in sorted(glob.glob(f'{D}/screen{s}/b*.csv')):
        b = f[-7:-4]; rids = re.findall(r'^### (R\d+)', open(f'{D}/batches/{b}.txt', encoding='utf-8').read(), re.M)
        got = [l.strip().split(',') for l in open(f) if l.strip()]
        assert [g[0] for g in got] == rids, f'{s} {b} misaligned'
        assert all(g[1] in ('INCLUDE', 'UNSURE', 'EXCLUDE') for g in got), f'{s} {b} bad decision'
        out.update({g[0]: g for g in got})
    return out
A, B = load('A'), load('B')
assert set(A) == set(B) == set(recs), (len(A), len(B), len(recs))
keep = lambda d: d[1] != 'EXCLUDE'
a = [keep(A[r]) for r in recs]; b = [keep(B[r]) for r in recs]; n = len(a)
po = sum(x == y for x, y in zip(a, b)) / n; pa, pb = sum(a) / n, sum(b) / n
pe = pa * pb + (1 - pa) * (1 - pb); kappa = (po - pe) / (1 - pe)
both = [r for r in recs if keep(A[r]) and keep(B[r])]
dis = [r for r in recs if keep(A[r]) != keep(B[r])]
# safety net: double-excluded records that mention fundus/retinal images + a processing step + DR lesions
P = r'enhanc|restor|denois|dehaz|clahe|histogram equali|super-?resolution|compress|jpeg|codec|autoencoder|\bvae\b|latent|downsampl|resolution'
L = r'microaneurysm|exudate|haemorrhage|hemorrhage|\blesions?\b|diabetic retinopathy'
I = r'fundus|retinal image|retinal photograph|retinal imag|eye fundus'
net = [r for r in recs if r not in both and r not in dis and
       all(re.search(p, (recs[r]['title'] + ' ' + (recs[r]['abstract'] or '')).lower()) for p in (P, L, I))]
json.dump({'n': n, 'kappa': kappa, 'agree': po, 'kept_A': sum(a), 'kept_B': sum(b), 'kept_both': both,
           'disagree': dis, 'safety_net': net}, open(f'{D}/merge.json', 'w'), indent=1)
print(f'n={n} kappa={kappa:.3f} agree={po:.3f} keptA={sum(a)} keptB={sum(b)} both={len(both)} disagree={len(dis)} net={len(net)}')
print('excl codes A', collections.Counter(A[r][2] for r in recs if not keep(A[r])))

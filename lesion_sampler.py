"""Rule-based lesion maps for the synthetic-DR generator: ICDR grade 0-3 is true by construction.

Input is a real eye's condition map (nb11 bit layout: 0 FOV, 1 vessels, 2 MA, 3 HE, 4 EX, 5 SE; 1024 px).
progression() keeps the eye's FOV and vessels, drops its lesions and grows new ones stage by stage, so grade k+1
is grade k plus more lesions (the atlas shows one eye at stages 0-3). The rules are fundus_eval.icdr_evidence's:
1 = MAs only, 2 = any HE/EX/SE but not 3, 3 = >20 haemorrhages in each of the 4 FOV quadrants; every map is
re-checked with icdr_evidence before it is returned.
Lesion shapes and per-grade counts come from expert masks (build_library) so the ControlNet sees the kind of
shapes it was trained on; without a library, circles/ellipses and hand-set counts stand in (self-check only).

Self-check: python lesion_sampler.py
"""
import cv2
import numpy as np
from scipy import ndimage

import fundus_eval as fe

BIT = {l: b + 2 for b, l in enumerate(fe.LESIONS)}
GAP = 6        # px at 1024 kept clear around every lesion, so blobs stay separate after nb11's 512 px downsample
HE3_MAX = 32   # grade-3 haemorrhages: only shapes this small (px) so >20 fit in every quadrant


def build_library(masks_by_image):
    """masks_by_image: iterable of dict lesion -> 1024 px bool expert mask. Returns lesion -> list of bool stamps
    (one per connected component, cropped to its bounding box)."""
    lib = {l: [] for l in fe.LESIONS}
    for masks in masks_by_image:
        for l in fe.LESIONS:
            lab, _ = ndimage.label(masks[l])
            lib[l] += [lab[s] == i + 1 for i, s in enumerate(ndimage.find_objects(lab)) if s is not None]
    return lib


def find_disc(img, fov, ves=None):
    """Optic disc (y, x, r), r = 0.15 FOV radius: where vessel density x brightness peaks (vessels converge on the
    disc, so bright reflections or exudate fields with no vessels lose). Brightness alone when ves is None.
    ponytail: heuristic; swap in a trained disc detector if it misses on real eyes."""
    R = np.sqrt(fov.sum() / np.pi)
    norm = lambda a: a / max(a.max(), 1e-6)
    g = norm(cv2.GaussianBlur(img.astype(np.float32).mean(2), (0, 0), R * 0.05))
    if ves is not None:
        g = g * norm(cv2.GaussianBlur(ves.astype(np.float32), (0, 0), R * 0.08))
    g[~ndimage.binary_erosion(fov, iterations=int(R * 0.1))] = 0
    y, x = np.unravel_index(np.argmax(g), g.shape)
    return int(y), int(x), int(0.15 * R)


def _place(rng, ok, w, n, pick):
    """Stamp up to n lesions from pick() at points where `ok` (free space) holds, sampled with weight w."""
    p = (w * ok).ravel()
    placed = 0
    for _ in range(n * 200):
        if placed == n or p.sum() == 0:
            break
        i = rng.choice(p.size, p=p / p.sum())
        y, x = divmod(i, ok.shape[1])
        s, layer = pick()
        h, wd = s.shape
        y0, x0 = y - h // 2, x - wd // 2
        if y0 - GAP < 0 or x0 - GAP < 0 or not ok[y0 - GAP:y0 + h + GAP, x0 - GAP:x0 + wd + GAP].all() \
                or y0 + h + GAP > ok.shape[0] or x0 + wd + GAP > ok.shape[1]:
            p[i] = 0
            continue
        layer[y0:y0 + h, x0:x0 + wd] |= s
        ok[y0 - GAP:y0 + h + GAP, x0 - GAP:x0 + wd + GAP] = False
        p.reshape(ok.shape)[y0 - GAP:y0 + h + GAP, x0 - GAP:x0 + wd + GAP] = 0
        placed += 1
    return placed


def _stand_in(rng, l, small=False):
    """Circle (MA, EX, SE) or ellipse (HE) stamp, used when no expert library is given."""
    r = {'MA': 3, 'HE': 9 if small else 10, 'EX': 5, 'SE': 18}[l]
    r = int(rng.integers(max(1, r // 2), r + 1))
    s = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    if l == 'HE':
        cv2.ellipse(s, (r, r), (r, max(2, int(r * rng.uniform(0.5, 1)))), rng.uniform(0, 180), 0, 360, 1, -1)
    else:
        cv2.circle(s, (r, r), r, 1, -1)
    return s > 0


def progression(cond, seed, library=None, counts=None, disc=None):
    """Condition maps for grades 0, 1, 2, 3 of one eye (list of 4 uint8 1024x1024 arrays).
    library: build_library() output. counts: grade -> array of rows (n_MA, n_HE, n_EX, n_SE) from expert maps of
    that implied grade (the counts of one random real eye are copied). disc: find_disc() output, kept lesion-free."""
    rng = np.random.default_rng(seed)
    fov, ves = (cond & 1) > 0, (cond >> 1 & 1) > 0
    les = {l: np.zeros(cond.shape, bool) for l in fe.LESIONS}
    ok = ndimage.binary_erosion(fov, iterations=20) & ~ndimage.binary_dilation(ves, iterations=3)
    yy, xx = np.mgrid[:cond.shape[0], :cond.shape[1]]
    if disc:
        ok &= (yy - disc[0]) ** 2 + (xx - disc[1]) ** 2 > (1.3 * disc[2]) ** 2
    cy, cx = ndimage.center_of_mass(fov)
    R = np.sqrt(fov.sum() / np.pi)
    posterior = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (0.45 * R) ** 2))   # MAs/EX cluster centrally
    flat = fov.astype(float)
    small_he = [s for s in library['HE'] if max(s.shape) <= HE3_MAX] if library else None

    def pick(l, small=False):
        if not library:
            return lambda: (_stand_in(rng, l, small), les[l])
        pool = small_he if small else library[l]
        return lambda: (pool[rng.integers(len(pool))], les[l])

    def count(g):
        if counts is None:
            return {1: (int(rng.integers(1, 16)), 0, 0, 0),
                    2: (int(rng.integers(5, 20)), int(rng.integers(1, 16)), int(rng.integers(0, 25)),
                        int(rng.integers(0, 3)))}[g]
        return tuple(int(v) for v in counts[g][rng.integers(len(counts[g]))])

    def pack():
        out = cond & 3
        for l, m in les.items():
            out = out | (m.astype(np.uint8) << BIT[l])
        return out.astype(np.uint8)

    maps = [pack()]                                                          # grade 0
    n_ma = max(1, count(1)[0])
    _place(rng, ok, posterior, n_ma, pick('MA'))                            # grade 1: >= 1 MA, nothing else
    maps.append(pack())
    ma2, he2, ex2, se2 = count(2)                                            # grade 2: one real grade-2 eye's counts
    _place(rng, ok, posterior, max(0, ma2 - n_ma), pick('MA'))
    _place(rng, ok, flat, min(he2, 15), pick('HE'))                          # <= 15 HE, so never 21 in a quadrant
    _place(rng, ok, posterior, ex2, pick('EX'))
    _place(rng, ok, flat, se2, pick('SE'))
    if not any(les[l].any() for l in ('HE', 'EX', 'SE')):
        _place(rng, ok, flat, 1, pick('HE'))
    maps.append(pack())
    quad = (yy >= cy) * 2 + (xx >= cx)                                       # icdr_evidence's quadrants
    for q in range(4):                                                       # grade 3: >20 HE in every quadrant
        n_q = sum(quad[int(b[0]), int(b[1])] == q for b in fe.blobs(les['HE']))
        _place(rng, ok, flat * (quad == q), int(rng.integers(21, 31)) - n_q, pick('HE', small=True))
    maps.append(pack())
    for g, m in enumerate(maps):
        got = fe.icdr_evidence(*unpack(m))['grade']
        if got != g:
            raise ValueError(f'seed {seed}: grade-{g} map implies grade {got}')
    return maps


def unpack(cond):
    return {l: (cond >> BIT[l] & 1) > 0 for l in fe.LESIONS}, (cond & 1) > 0


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    fake = []                                                                # stand-in "expert masks"
    for _ in range(3):
        m = {l: np.zeros((1024, 1024), np.uint8) for l in fe.LESIONS}
        for l, r in [('MA', 3), ('HE', 14), ('EX', 6), ('SE', 20)]:
            for _ in range(15):
                cv2.circle(m[l], tuple(int(v) for v in rng.integers(50, 974, 2)), int(rng.integers(1, r)), 1, -1)
        fake.append({l: v > 0 for l, v in m.items()})
    lib = build_library(fake)
    assert all(len(lib[l]) > 0 for l in fe.LESIONS) and any(max(s.shape) <= HE3_MAX for s in lib['HE'])
    counts = {1: np.array([[3, 0, 0, 0], [9, 0, 0, 0]]), 2: np.array([[12, 5, 8, 1], [2, 0, 4, 0]])}
    img = np.full((1024, 1024, 3), 60, np.uint8)
    cv2.circle(img, (700, 500), 70, (200, 200, 200), -1)                     # disc at (500, 700)
    cv2.circle(img, (330, 760), 90, (250, 250, 250), -1)                     # brighter reflection, no vessels
    for seed in range(12):
        base = np.zeros((1024, 1024), np.uint8)
        cv2.circle(base, (512, 512), 480, 1, -1)
        r = np.random.default_rng(100 + seed)
        for a in r.uniform(0, 2 * np.pi, 12):                                # stand-in vessels leave the disc
            cv2.line(base, (700, 500), (int(700 + 420 * np.cos(a)), int(500 + 420 * np.sin(a))), 3, 8)
        base[np.random.default_rng(seed).random(base.shape) < 1e-4] |= 1 << BIT['HE']   # lesions to be dropped
        fov_ = (base & 1) > 0
        assert abs(find_disc(img, fov_)[0] - 760) < 30, 'brightness alone picks the reflection'
        disc = find_disc(img, fov_, (base >> 1 & 1) > 0)
        assert np.hypot(disc[0] - 500, disc[1] - 700) < 40, disc             # inside the 70 px disc
        kw = dict(library=lib, counts=counts, disc=disc) if seed % 2 else {}
        maps = progression(base, seed, **kw)
        for g, m in enumerate(maps):
            assert (m & 3 == base & 3).all(), 'FOV/vessels must be kept'
            les, fov = unpack(m)
            assert fe.icdr_evidence(les, fov)['grade'] == g, (seed, g, fe.icdr_evidence(les, fov))
            l512 = {l: cv2.resize(v.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) > 0
                    for l, v in les.items()}
            f512 = cv2.resize(fov.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            assert fe.icdr_evidence(l512, f512)['grade'] == g, ('512', seed, g)
            if g:
                assert (maps[g - 1] & ~m).sum() == 0, 'each grade must contain the previous one'
            assert not (les['MA'] & ((base >> 1 & 1) > 0)).any(), 'MAs off vessels'
            if kw:
                yy, xx = np.ogrid[:1024, :1024]
                near = (yy - disc[0]) ** 2 + (xx - disc[1]) ** 2 <= disc[2] ** 2
                assert not any((v & near).any() for v in les.values()), 'no lesions on the disc'
    print('lesion_sampler self-check passed')

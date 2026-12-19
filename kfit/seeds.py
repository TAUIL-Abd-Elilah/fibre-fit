"""Automatic start points: random places in the fit window, each moved to the nearest strong horizontal fibre of the
team's published fibre predictions. No hand trace is read.

python -m kfit.seeds SCROLL N UMBILICUS.json OUT.json [--cache DIR]
OUT.json: list of {seed: [x, y, z] level-0, dir: [dx, dy, dz]} (heading along the fibre, pointing one way round the scroll)."""
import argparse
import json
import os

import numpy as np

from .config import scroll
from .fibrepred import Dir


def umbilicus_l2(path):
    """(n, 3) z, y, x of the umbilicus control points in level-2 voxels, sorted by z."""
    return np.array(sorted([(p['z'], p['y'], p['x']) for p in json.load(open(path))['control_points']]), float) / 4


def make_seeds(sc, n, umb, cache, rng_seed=20261230):
    cfg = scroll(sc)
    W = cfg['seed_window_l2']
    U = umbilicus_l2(umb)
    g = np.random.default_rng(rng_seed)
    D = Dir(cfg['fibre_predictions'], cache, 32)
    S, tried = [], 0
    while len(S) < n:
        B = []
        while len(B) < 64:  # random places, uniform over the disc of radius W[2] around the umbilicus
            z = g.uniform(W[0] + 80, W[1] - 80)
            r = W[2] * np.sqrt(g.random())
            a = g.uniform(0, 2 * np.pi)
            B.append((z, np.interp(z, U[:, 0], U[:, 1]) + r * np.sin(a), np.interp(z, U[:, 0], U[:, 2]) + r * np.cos(a)))
        B = np.array(B)
        k = np.floor(B / 2 / 64).astype(int)  # level-3 chunk of each place
        D.chunks([tuple(int(v) for v in q) for q in np.unique(k, axis=0)])
        for p, q in zip(B, k):
            tried += 1
            A = D.c[tuple(int(v) for v in q)]
            pr = A[2]
            if (pr > 0).mean() < .02:  # chunk nearly empty of fibres
                continue
            c = p / 2 - q * 64
            lo = np.maximum(np.floor(c).astype(int) - 16, 2)
            hi = np.minimum(np.floor(c).astype(int) + 17, 62)
            I = np.argwhere(pr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] >= 215)  # strong fibre voxels within 16 L3 voxels
            if not len(I):
                continue
            I = I + lo
            nx, ny = [(A[i][I[:, 0], I[:, 1], I[:, 2]].astype(float) - 128) / 127 for i in (0, 1)]
            nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1))
            X = (I + q * 64) * 2 + .5
            d = X[:, 1:] - np.array([np.interp(p[0], U[:, 0], U[:, 1]), np.interp(p[0], U[:, 0], U[:, 2])])
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            circ = np.abs(-d[:, 1] * ny + d[:, 0] * nx)
            ok = (nz < .4) & (circ > .75)  # horizontal and running round the scroll
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[np.argmin(((I[ok] - c) ** 2).sum(1))]
            v = np.array([nz[j], ny[j], nx[j]])
            x = X[j]
            s = 1 if (-d[j, 1] * v[1] + d[j, 0] * v[2]) > 0 else -1
            S.append(dict(f=None, x=0., d=1, seed=[round(float(t * 4), 1) for t in x[::-1]], dir=[round(float(t), 4) for t in (v * s)[::-1]]))
            if len(S) >= n:
                break
        D.c.clear()
    return S, tried


def pairs(seeds, n):
    """the first n start points, each traced both ways: entries 2k and 2k+1 belong to start point k."""
    return [{**q, 'd': 1, 'dir': [round(g * v, 4) for v in q['dir']]} for q in seeds[:n] for g in (1, -1)]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll'); a.add_argument('n', type=int); a.add_argument('umbilicus'); a.add_argument('out')
    a.add_argument('--cache', default='cache/fibrepred')
    o = a.parse_args(argv)
    S, tried = make_seeds(o.scroll, o.n, o.umbilicus, os.path.join(o.cache, o.scroll))
    json.dump(S, open(o.out, 'w'))
    print(o.scroll, len(S), 'start points from', tried, 'random places')


if __name__ == '__main__':
    main()

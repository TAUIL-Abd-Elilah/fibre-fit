"""The team's winding surface model v3 as input for the spiral fit: sheet crossings along rays, an outer shell, and the sheet spacing.

python -m kfit.winding SCROLL WORKDIR --data DATADIR --villa-wsm VILLA [--ckpt winding_surface_model_v3.pt] [--gpu-frac .35] [--step all]

Follows the S4 recipe of LynnHenry/rekoj4715 (third_party/s4_rays, MIT): their sampling grid, crossing rule and shell rule are used
unchanged. Steps, each skipped when its output exists (the model step continues after the last finished block of 100 cubes):
  shell   outer shell from the scan mask                                        -> WORKDIR/shell (tifxyz)
  rays    one ray per 58.5-voxel grid point, along the Lasagna sheet normal     -> WORKDIR/rays, cubes.npy
  model   winding model v3 on every 192^3 cube the rays pass (GPU, CT streamed)  -> WORKDIR/samples
  cross   samples to sheet crossings, rule S4                                   -> WORKDIR/crossings
  pitch   number of windings at the outer shell, counted at a fixed angle       -> WORKDIR/pitch.json (used by kfit.fit)
DATADIR is the output of kfit.data (umbilicus and Lasagna normals). VILLA must contain the v3 model code (tested at 4aedfb2, villa #3050).
Coordinates inside are level 2 of the 2.4 um volumes (9.6 um)."""
import argparse
import glob
import hashlib
import json
import os
import queue
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

from .config import HERE, scroll

sys.path.insert(0, os.path.join(HERE, 'third_party', 's4_rays'))
import konverter as K  # noqa: E402
import v3_strahlen as V  # noqa: E402

B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
CH, NS, CORE, SPACING, MID = 128, 384, 230., 58.5, 192  # CT chunk, samples per ray, core left out (voxels), ray grid, centre sample
SHA = 'f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9'  # winding_surface_model_v3.pt
HF = 'https://huggingface.co/scrollprize/winding_surface_model_v3/resolve/{rev}/winding_surface_model_v3.pt'


def get(u):
    for i in range(7):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'python'}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + 2 * i)
        except Exception:
            time.sleep(1 + 2 * i)
    raise RuntimeError(u)


class CT:
    """One level of a raw uint8 zarr v2 volume in the public bucket, with a cache of `cap` chunks."""

    def __init__(self, sc, level, cap):
        self.u = B + scroll(sc)['ct_zarr'].split('open-data/')[1] + f'/{level}'
        m = json.loads(get(self.u + '/.zarray'))
        assert m['compressor'] is None and m['chunks'] == [CH] * 3 and m['dimension_separator'] == '/', m
        self.shape, self.cap, self.c, self.ex = m['shape'], cap, OrderedDict(), ThreadPoolExecutor(32)

    def one(self, k):
        b = get(f'{self.u}/{k[0]}/{k[1]}/{k[2]}')
        return None if b is None else np.frombuffer(b, np.uint8).reshape(CH, CH, CH)

    def ask(self, k):
        if k in self.c:
            self.c.move_to_end(k)
        else:
            self.c[k] = self.ex.submit(self.one, k)
        return self.c[k]

    def trim(self):
        while len(self.c) > self.cap:
            self.c.popitem(last=False)

    def keys(self, lo, hi):
        r = [range(max(l, 0) // CH, (min(h, n) - 1) // CH + 1) for l, h, n in zip(lo, hi, self.shape)]
        return [(a, b, c) for a in r[0] for b in r[1] for c in r[2]]

    def box(self, lo, hi):
        o = np.zeros([h - l for l, h in zip(lo, hi)], np.uint8)
        ks = self.keys(lo, hi)
        for k, f in zip(ks, [self.ask(k) for k in ks]):
            a = f.result()
            if a is None:
                continue
            q = [(max(l, i * CH), min(h, i * CH + CH)) for l, h, i in zip(lo, hi, k)]
            o[tuple(slice(x - l, y - l) for (x, y), l in zip(q, lo))] = a[tuple(slice(x - i * CH, y - i * CH) for (x, y), i in zip(q, k))]
        return o


def umbilicus(data):
    return np.array(sorted((c['z'] / 4, c['y'] / 4, c['x'] / 4) for c in json.load(open(os.path.join(data, 'umbilicus.json')))['control_points']))


def centre(P, z):
    return np.stack([np.interp(z, P[:, 0], P[:, 1]), np.interp(z, P[:, 0], P[:, 2])], -1)


def scan_mask(sc, a, b):
    """level 5 slices [a, b): closed, holes filled, largest part."""
    r = CT(sc, 5, 10**6); v = r.box((a, 0, 0), (b, r.shape[1], r.shape[2])); o = np.zeros(v.shape, bool)
    for i in range(len(v)):
        m = ndimage.binary_fill_holes(ndimage.binary_closing(v[i] > 0, iterations=2)); l, n = ndimage.label(m)
        if n:
            o[i] = l == 1 + np.argmax(ndimage.sum(m, l, range(1, n + 1)))
    return o


def shell(sc, W, data):
    from PIL import Image
    f = scroll(sc)['fit']; zz = np.arange(f['z_begin'] - 160, f['z_end'] + 161, 20); a = int(zz[0] // 8)
    M = scan_mask(sc, a, int(zz[-1] // 8) + 1); c = centre(umbilicus(data), zz.astype(float))
    w = np.arange(720) * 2 * np.pi / 720; rad = np.full((len(zz), 720), np.nan)
    for i, z in enumerate(zz):
        m = M[int(z // 8) - a]; my, mx = (c[i] + .5) / 8 - .5; r = np.arange(0, np.hypot(*m.shape), .5)
        h = ndimage.map_coordinates(m.astype(np.uint8), [my + r[None] * np.sin(w)[:, None], mx + r[None] * np.cos(w)[:, None]], order=0, mode='constant', cval=0) > 0
        rad[i] = np.where(h.any(1), r[h.shape[1] - 1 - h[:, ::-1].argmax(1)] + .5, np.nan) * 8
    ok = np.isfinite(rad); O = os.path.join(W, 'shell'); os.makedirs(O, exist_ok=True)
    for n, v in (('x', c[:, 1:] + rad * np.cos(w)), ('y', c[:, :1] + rad * np.sin(w)), ('z', np.repeat(zz[:, None].astype(float), 720, 1))):
        Image.fromarray(np.where(ok, v * 4, -1.).astype(np.float32)).save(os.path.join(O, n + '.tif'))  # level-0 voxels, like the fibre stores
    json.dump(dict(format='tifxyz', type='seg', uuid=f'{sc}_outer_shell_from_mask', scale=[1 / 80, 1 / 80], source='scan mask'), open(os.path.join(O, 'meta.json'), 'w'), indent=1)
    print('shell', sc, rad.shape, f'set {ok.mean():.3f}', 'median radius', np.nanmedian(rad).round(), flush=True)


def lasagna(data, ch, a, b):
    from numcodecs import Blosc
    d = glob.glob(os.path.join(data, 'lasagna', f'*_{ch}.ome.zarr', '4'))[0]; m = json.load(open(os.path.join(d, '.zarray')))
    q = m['chunks'][0]; bl = Blosc(cname='lz4'); o = np.zeros((b - a, *m['shape'][1:]), np.uint8); n = 0
    for i in range(a // q, (b - 1) // q + 1):
        for f in glob.glob(os.path.join(d, str(i), '*', '*')):
            j, k = (int(x) for x in f.replace(os.sep, '/').split('/')[-2:]); v = np.frombuffer(bl.decode(open(f, 'rb').read()), np.uint8).reshape(q, q, q)
            x0, x1 = max(a, i * q), min(b, i * q + q); t = o[x0 - a:x1 - a, j * q:j * q + q, k * q:k * q + q]
            t[:] = v[x0 - i * q:x1 - i * q, :t.shape[1], :t.shape[2]]; n += 1
    assert n, f'no Lasagna chunks in {d}'
    return o


def rays(sc, W, data):
    f = scroll(sc)['fit']; z0, z1 = f['z_begin'], f['z_end']; shape = CT(sc, 2, 1).shape
    a4, b4, a5, b5 = z0 // 4, z1 // 4 + 1, z0 // 8, z1 // 8 + 1
    NX, NY, M = lasagna(data, 'nx', a4, b4), lasagna(data, 'ny', a4, b4), scan_mask(sc, a5, b5)
    g = [np.arange(l + SPACING / 2, h, SPACING) for l, h in ((z0, z1), (0, shape[1]), (0, shape[2]))]
    C = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)

    def at(lev, A, a):
        return A[tuple(np.clip(np.round(C[:, i] / lev).astype(int) - (a if i == 0 else 0), 0, A.shape[i] - 1) for i in range(3))]
    nx, ny = at(4, NX, a4).astype(float), at(4, NY, a4).astype(float); d = C[:, 1:] - centre(umbilicus(data), C[:, 0])
    ok = ((nx != 0) | (ny != 0)) & at(8, M, a5) & (np.hypot(*d.T) >= CORE)
    C, nx, ny, d = C[ok], (nx[ok] - 128) / 127, (ny[ok] - 128) / 127, d[ok]
    n = np.stack([np.sqrt(np.clip(1 - nx**2 - ny**2, 0, None)), ny, nx], 1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[(n[:, 1:] * d).sum(1) < 0] *= -1  # outward
    org = C - MID * n; end = org + (NS - 1) * n; k = ((org >= 0) & (end >= 0) & (org < shape) & (end < shape)).all(1); org, n = org[k], n[k]; N = len(org)
    K.speichere(os.path.join(W, 'rays'), dict(ray_origin_zyx=org.astype(np.float32), ray_step_zyx=n.astype(np.float32), crossing_offsets=np.zeros(N + 1, np.int64),
                crossing_t=np.zeros(0, np.float32), crossing_level=np.zeros(0, np.int16), seed_winding=np.zeros(N, np.int16)),
                dict(producer='kfit.winding', anchor_sample=MID, sample_step_voxels=1., volume_scale=1., core_filter_radius=CORE, coordinate_note='level 2, 9.6 um'))
    w = set()
    for i in range(0, N, 20000):
        p = (org[i:i + 20000, None] + np.arange(NS)[None, :, None] * n[i:i + 20000, None]).reshape(-1, 3)
        w |= set(map(tuple, np.unique(np.floor(p / V.G).astype(int), axis=0).tolist()))
    np.save(os.path.join(W, 'cubes.npy'), np.array(sorted(w), np.int64)); print('rays', sc, N, 'cubes', len(w), flush=True)


def checkpoint(path, rev='c465422'):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); print('downloading the winding surface model v3 to', path, flush=True)
        urllib.request.urlretrieve(HF.format(rev=rev), path + '.part'); os.replace(path + '.part', path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    if h.hexdigest() != SHA:
        raise SystemExit(f'{path} is not the tested v3 checkpoint (sha256 {h.hexdigest()})')
    return path


def model(sc, W, villa, ckpt, frac, most=None):
    src = os.path.join(os.path.abspath(villa), 'vesuvius', 'src'); os.environ['VILLA_ATLAS'] = os.path.abspath(villa); os.environ['ATLAS_CKPT'] = checkpoint(ckpt)
    sys.path.insert(0, src)
    import torch
    torch.cuda.set_per_process_memory_fraction(frac)
    for n in ('vesuvius', 'vesuvius.neural_tracing'):  # the package __init__ files pull in unrelated modules
        m = types.ModuleType(n); m.__path__ = [os.path.join(src, *n.split('.'))]; sys.modules[n] = m
    import start_atlas as SA
    from vesuvius.neural_tracing.winding_models.atlas_surface import model as MO
    norm = MO.normalize_ct
    MO.normalize_ct = lambda ct, mode=MO.DEFAULT_CT_NORM, **k: norm(ct.cpu(), mode=mode, **k).to(ct.device)  # vc_reader builds without CUDA transforms; same result
    dev = torch.device('cuda'); net, _ = SA.load_safe(ckpt, dev)
    O = os.path.join(W, 'samples'); os.makedirs(O, exist_ok=True); a = V.lade_store(os.path.join(W, 'rays'))[1]
    o, st = a['ray_origin_zyx'].astype(float), a['ray_step_zyx'].astype(float); e = o + (NS - 1) * st; lo, hi = np.minimum(o, e), np.maximum(o, e)
    CU = np.load(os.path.join(W, 'cubes.npy')); N = min(len(CU), most or len(CU)); part = lambda b: os.path.join(O, f'teil_{b // 100:05d}.npy')
    todo = [b for b in range(0, N, 100) if not os.path.exists(part(b))]; R = CT(sc, 2, 1200); q = queue.Queue(6); err = []

    def feed():
        try:
            for b in todo:
                ids = list(range(b, min(b + 100, N)))
                for j, i in enumerate(ids):
                    for x in ids[j:j + 8]:  # ask for the next cubes early
                        for k in R.keys(CU[x] * V.G - V.R, CU[x] * V.G - V.R + V.S):
                            R.ask(k)
                    og = CU[i] * V.G - V.R; ct = R.box(og, og + V.S); R.trim(); q.put((b, i, og, ct))
                q.put((b, -1, None, None))
        except Exception as x:
            err.append(x)
        q.put(None)
    threading.Thread(target=feed, daemon=True).start(); recs, t0, n = [], time.time(), 0
    while (it := q.get()) is not None:
        b, i, og, ct = it
        if i < 0:
            r = np.concatenate(recs) if recs else np.zeros(0, [('strahl', 'i4'), ('t', 'i2'), ('wuerfel', 'i4'), ('band', 'f2'), ('phase', 'f4'), ('innen', '?')])
            recs = []; np.save(os.path.join(O, '.t.npy'), r); os.replace(os.path.join(O, '.t.npy'), part(b))
            print(time.strftime('%H:%M:%S'), f'{b // 100 + 1}/{(N + 99) // 100}', f'{(time.time() - t0) / max(n, 1):.2f} s/cube', flush=True)
            continue
        n += 1
        if not ct.any():
            continue
        r = SA.IV.predict_tile_batch(net, ct[None], dev, use_bf16=True, q_half_res=True, emit_tifxyz=False)
        band, phi = r['band_u8'][0].astype(np.float32) / 255, r['phi_96'][0]
        c = np.nonzero(((hi >= og) & (lo <= og + V.S - 1)).all(1))[0]; L = o[c, None] + np.arange(NS)[None, :, None] * st[c, None] - og
        ri, ti = np.nonzero(((L >= 0) & (L <= V.S - 1)).all(2)); u = L[ri, ti]
        if len(ri):  # field names as konverter.py expects them: ray, sample, cube, band, phase, inside the inner box
            recs.append(np.rec.fromarrays([c[ri].astype(np.int32), ti.astype(np.int16), np.full(len(ri), i, np.int32),
                                           ndimage.map_coordinates(band, u.T, order=1, mode='nearest').astype(np.float16),
                                           ndimage.map_coordinates(phi, ((u - .5) / 2).T, order=1, mode='nearest').astype(np.float32),
                                           ((u >= V.R) & (u < V.R + V.G)).all(1)], names='strahl,t,wuerfel,band,phase,innen'))
    if err:
        raise err[0]
    print('model', sc, n, 'cubes', f'{time.time() - t0:.0f} s', flush=True)


def _part(x):
    W, data, lo, hi, IX = x; K.KERN_R = CORE; a = V.lade_store(os.path.join(W, 'rays'))[1]; P = umbilicus(data); out, Z = [], {}
    r = np.concatenate([(q := np.load(f))[(q['strahl'] >= lo) & (q['strahl'] < hi)] for f, l, h in IX if h >= lo and l < hi])
    r = r[np.argsort(r['strahl'], kind='stable')]; s = np.ascontiguousarray(r['strahl'])
    for i in range(lo, hi):
        q = r[np.searchsorted(s, i):np.searchsorted(s, i, side='right')]
        if not len(q):
            continue
        p, z = K.strahl(q, lambda zl: centre(P, zl), a['ray_origin_zyx'][i].astype(float), a['ray_step_zyx'][i].astype(float), s4=True)
        out += [(i, y) for y in p]
        for k, v in z.items():
            Z[k] = Z.get(k, 0) + v
    return out, Z


def cross(sc, W, data, jobs=4):
    from multiprocessing import Pool
    F = sorted(glob.glob(os.path.join(W, 'samples', 'teil_*.npy'))); n = (len(np.load(os.path.join(W, 'cubes.npy'))) + 99) // 100
    if len(F) != n:
        raise SystemExit(f'model step not complete: {len(F)} of {n} blocks')
    IX = []
    for f in F:
        q = np.load(f)['strahl']
        if len(q):
            IX.append((f, int(q.min()), int(q.max())))
    a = V.lade_store(os.path.join(W, 'rays'))[1]; N = len(a['ray_origin_zyx']); e = np.linspace(0, N, max(4, N // 8000) + 1).astype(int); out, Z = [], {}
    with Pool(jobs) as p:
        for o, z in p.imap(_part, [(W, data, int(x), int(y), IX) for x, y in zip(e[:-1], e[1:])]):
            out += o
            for k, v in z.items():
                Z[k] = Z.get(k, 0) + v
    i = np.array([x for x, _ in out]); L = [len(p) for _, p in out]
    m = K.speichere(os.path.join(W, 'crossings'), dict(ray_origin_zyx=a['ray_origin_zyx'][i], ray_step_zyx=a['ray_step_zyx'][i], crossing_offsets=np.concatenate([[0], np.cumsum(L)]).astype(np.int64),
                    crossing_t=np.array([t for _, p in out for t, _ in p], np.float32), crossing_level=np.array([l for _, p in out for _, l in p], np.int16), seed_winding=np.zeros(len(i), np.int16)),
                    dict(producer='kfit.winding, rule S4 of LynnHenry konverter.py', anchor_sample=MID, sample_step_voxels=1., volume=B + scroll(sc)['ct_zarr'].split('open-data/')[1] + '/2',
                         volume_scale=1., core_filter_radius=CORE, v3_checkpoint_sha256=SHA, counters=Z))
    print('cross', sc, 'ray pieces', len(i), 'crossings', m['num_crossings'], flush=True)


def pitch(sc, W, data, A=24, step=100):
    """winding number of the outer shell, counted along the radius at a fixed angle, as the spiral model counts it: windings per voxel of radius
    from all crossings, in cells of 24 angles x 100 voxels, summed from the umbilicus to the shell; median over the angles. (The distance between
    sheets along their normal is smaller where crushed sheets cross the radius at a slant; using it gives far too many windings.)"""
    import tifffile
    a = V.lade_store(os.path.join(W, 'crossings'))[1]; o, s, off, t, l = (a[k] for k in ('ray_origin_zyx', 'ray_step_zyx', 'crossing_offsets', 'crossing_t', 'crossing_level'))
    r = np.repeat(np.arange(len(o)), np.diff(off)); p = o[r] + t[:, None] * s[r]; d = p[:, 1:] - centre(umbilicus(data), p[:, 0]); R = np.hypot(*d.T); th = np.arctan2(d[:, 0], d[:, 1])
    q = r[1:] == r[:-1]; dl, dt, dR = np.diff(l)[q], np.abs(np.diff(t)[q]), np.diff(R)[q]; Rm = ((R[1:] + R[:-1]) / 2)[q]
    sector = lambda x: np.floor((x + np.pi) / (2 * np.pi) * A).astype(int).clip(0, A - 1)
    i = sector(th[1:][q]); b = (Rm // step).astype(int); n = b.max() + 1; cell = i * n + b
    num, den = (np.bincount(cell, w, A * n).reshape(A, n) for w in (dl * dR / dt, dt))
    g = np.where(den > 2000, num / np.maximum(den, 1), np.nan); mean = num.sum(0) / np.maximum(den.sum(0), 1)
    f = np.flatnonzero(den.sum(0) > 2000)[0]; mean[:f] = mean[f]; g = np.where(np.isnan(g), mean[None], g)  # the core has no rays: next cell outwards
    x, y, z = (tifffile.imread(os.path.join(W, 'shell', f'{c}.tif')).astype(float) / 4 for c in 'xyz'); ok = x > 0
    zr = np.where(ok.any(1), np.where(ok, z, -1).max(1), 0.); c = centre(umbilicus(data), zr); dy, dx = y - c[:, :1], x - c[:, 1:]
    S, k = np.hypot(dx, dy)[ok], sector(np.arctan2(dy, dx))[ok]; C = np.concatenate([np.zeros((A, 1)), np.cumsum(g, 1) * step], 1)
    K = np.array([np.interp(S[k == i], np.arange(n + 1) * step, C[i]).mean() for i in range(A)]); w = float(np.median(K))
    d = dict(windings=int(round(w)), dr=round(S.mean() / w, 1), windings_p10_p90=[round(float(v), 1) for v in np.percentile(K, (10, 90))])
    json.dump(d, open(os.path.join(W, 'pitch.json'), 'w')); print('windings at the outer shell', sc, d, flush=True)


def run(sc, W, data, villa, ckpt, frac=.35, step='all'):
    W, data = os.path.abspath(W), os.path.abspath(data); os.makedirs(W, exist_ok=True); done = lambda f: os.path.exists(os.path.join(W, f))
    for name, have, go in (('shell', done('shell/meta.json'), lambda: shell(sc, W, data)), ('rays', done('cubes.npy'), lambda: rays(sc, W, data)),
                           ('model', done('crossings/manifest.json'), lambda: model(sc, W, villa, ckpt, frac)), ('cross', done('crossings/manifest.json'), lambda: cross(sc, W, data)),
                           ('pitch', done('pitch.json'), lambda: pitch(sc, W, data))):
        if step == name or step == 'all' and not have:
            go()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll'); a.add_argument('work'); a.add_argument('--data', required=True); a.add_argument('--villa-wsm')
    a.add_argument('--ckpt', default='winding_surface_model_v3.pt', help='downloaded here if the file does not exist')
    a.add_argument('--gpu-frac', type=float, default=.35); a.add_argument('--step', default='all', choices=['all', 'shell', 'rays', 'model', 'cross', 'pitch'])
    o = a.parse_args(argv); run(o.scroll, o.work, o.data, o.villa_wsm, o.ckpt, o.gpu_frac, o.step)


if __name__ == '__main__':
    main()

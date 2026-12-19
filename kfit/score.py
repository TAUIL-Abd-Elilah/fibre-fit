"""Score a finished fit on hand-traced fibres it never used (LEN): the share of fibre length the fit keeps within .25 winding
of the fibre's median winding. A fibre lies on one sheet, so a perfect fit keeps all of it on one winding.

python -m kfit.fitenv /abs/path/kfit/score.py CHECKPOINT UMBILICUS.json HAND_STORE.vcobj [HELD_OUT_NAMES.json]
(pipeline.py does this for you). HAND_STORE = a VC3D object store holding hand-traced fibres (opened read-only);
HELD_OUT_NAMES = list of fibre names to score (all fibres if left out). Writes CHECKPOINT_score.json."""
import json
import os
import sqlite3
import sys

import numpy as np
import torch

import find_inconsistent_windings as fw
import fit_spiral as fs
from sample_spiral import get_theta_and_radii, unwrap_shifted_radii


def hand_fibres(db):
    """name -> (n, 3) line points (x, y, z level 0) of the live fibre objects of a VC3D object store."""
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)

    def chunk(h):
        r = c.execute('select data from geometry_chunks where hash=?', (bytes.fromhex(h),)).fetchone()
        return r[0] if r else None

    out = {}
    for name, man in c.execute("select o.name, o.geometry_manifest from objects o join fibers f on f.object_id=o.id where o.kind='fiber' and o.state=0"):
        if not man:
            continue
        a = json.loads(man)['arrays'].get('line_points')
        if not a:
            continue
        bs = [chunk(h) for h in a['chunks']]
        if any(x is None for x in bs):
            continue
        out[name] = np.frombuffer(b''.join(bs), dtype=a['dtype']).reshape(a['shape']).astype(np.float32)
    return out


def main():
    ck, umb, db = sys.argv[1:4]
    held = set(json.load(open(sys.argv[4]))) if len(sys.argv) > 4 else None
    C = torch.load(ck, map_location='cpu', weights_only=False)
    cfg = fs.Config().as_dict(); cfg.update({k: v for k, v in C['cfg'].items() if k in cfg})
    z0, z1 = int(C['z_begin']), int(C['z_end']); lev = 2 ** int(cfg['fit_volume_level'])
    U = np.array(sorted([(p['z'], p['y'], p['x']) for p in json.load(open(umb))['control_points']]), float) / lev

    class Ctx:  # the two facts build_transform needs
        spiral_outward_sense = C.get('spiral_outward_sense')
        def umbilicus_z_to_yx(self): return lambda z: np.stack([np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])], -1)

    T, dr = fw.build_transform(C, cfg, Ctx(), z0, z1)

    def polar(x):  # (n, 3) zyx fit voxels -> angle, radius / dr, shifted radius / dr
        o = []
        with torch.no_grad():
            for i in range(0, len(x), 200000):
                s = T(torch.from_numpy(x[i:i + 200000].astype(np.float32)).to(dr.device))
                t, r, sh = get_theta_and_radii(s[..., 1:], dr)
                o.append(torch.stack([t, r / dr, sh / dr], -1).double().cpu().numpy())
        return np.concatenate(o)

    w = []
    names = []
    for f, p in hand_fibres(db).items():
        if held is not None and f.replace('.json', '') not in held and f not in held:
            continue
        p = np.asarray(p, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = np.r_[True, np.diff(s) > 0]
        u = np.arange(0, s[-1], 32.)  # a sample every 32 level-0 voxels (77 um)
        x = np.stack([np.interp(u, s[q], p[q, i]) for i in (2, 1, 0)], 1) / lev
        x = x[(x[:, 0] > z0 + 20) & (x[:, 0] < z1 - 20)]
        if len(x) < 20:
            continue
        P = polar(x)
        v = unwrap_shifted_radii(torch.from_numpy(P[:, 0])[None], torch.from_numpy(P[:, 2])[None], torch.tensor(1., dtype=torch.float64))[0].numpy()
        w.append((len(x), np.mean(np.abs(v - np.median(v)) < .25))); names.append(f)
    w = np.array(w)
    out = dict(ck=ck, z=[z0, z1], LEN=dict(fibres=len(w), mm=float(w[:, 0].sum() * 32 * .0024), within25=float((w[:, 0] * w[:, 1]).sum() / w[:, 0].sum())),
               per_fibre={n: dict(samples=int(a), kept=float(b)) for n, (a, b) in zip(names, w)})
    json.dump(out, open(os.path.splitext(ck)[0] + '_score.json', 'w'), indent=1)
    print(json.dumps(out['LEN']))


if __name__ == '__main__':
    main()

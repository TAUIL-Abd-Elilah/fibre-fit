"""Traces -> VC3D fibre files (written with the team's own make_fiber_json) -> an object store (.vcobj) for the spiral fit.

python -m kfit.store SCROLL TRACES.jsonl OUT.vcobj --ingest PATH/vc_object_ingest(.exe) [--pairs] [--min-mm 1.5] [--shell DIR]
--pairs: runs 2k and 2k+1 are the two ways from start point k and are joined into one fibre.
Every fibre is tagged horizontal (H). Fibres shorter than --min-mm are dropped.
--shell: also store the outer shell made by kfit.winding (needed when the fit uses the winding model)."""
import argparse
import collections
import json
import os
import shutil
import sqlite3
import subprocess
import uuid

import numpy as np

from .config import scroll


def fibres(traces, pairs):
    P = {r['i']: np.array(r['base'], float) for r in map(json.loads, open(traces))}
    if not pairs:
        return P
    F = {}
    for k in sorted({i // 2 for i in P}):
        f, b = P.get(2 * k), P.get(2 * k + 1)
        F[k] = np.concatenate([b[::-1][:-1], f]) if f is not None and b is not None and len(b) > 1 else f if f is not None else b[::-1]
    return F


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll'); a.add_argument('traces'); a.add_argument('out')
    a.add_argument('--ingest', required=True, help="villa's vc_object_ingest executable")
    a.add_argument('--pairs', action='store_true'); a.add_argument('--min-mm', type=float, default=1.5)
    a.add_argument('--dll-path', default='', help='extra folder put in front of PATH for the ingest tool (Windows DLLs)')
    a.add_argument('--shell')
    o = a.parse_args(argv)
    from vesuvius.neural_tracing.tracers.fibers.tracing.inference import make_fiber_json

    cfg = scroll(o.scroll)
    out = os.path.abspath(o.out).replace(os.sep, '/')
    D = out[:-6] + '_json'
    shutil.rmtree(D, ignore_errors=True); os.makedirs(D)
    n, L = 0, []
    for k, p in fibres(o.traces, o.pairs).items():
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > .5]]
        l = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * .0024 if len(p) > 1 else 0.  # mm (2.4 um voxels)
        if l < o.min_mm:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = np.arange(0, s[-1], 12.)  # resample every 12 level-0 voxels
        p = np.stack([np.interp(u, s, p[:, j]) for j in range(3)], 1)
        j = make_fiber_json(p, 420., dict(coordinate_base_shape_zyx=cfg['base_shape_zyx']))
        j['hv_classification'] = dict(automatic_class='horizontal', automatic_tag='H', tag='H')
        json.dump(j, open(f'{D}/auto_{k:05d}.json', 'w'))
        n += 1; L.append(l)
    for x in (out, out + '-wal', out + '-shm', out + '-owner'):
        if os.path.exists(x):
            os.remove(x)
    env = dict(os.environ)
    if o.dll_path:
        env['PATH'] = o.dll_path + os.pathsep + env['PATH']
    for what in ([['--tag', 'spiral-outer-shell', '--surface', os.path.abspath(o.shell)]] if o.shell else []) + [['--fiber', D]]:
        r = subprocess.run([o.ingest, '--db', out, '--author', 'kfit', '--derive-uuids', str(uuid.uuid5(uuid.NAMESPACE_URL, out)),
                            '--volume-uuid', cfg['volume_uuid'], '--scale-factor', '1', *what, '--no-progress'],
                           env=env, capture_output=True, text=True, errors='replace')
        if r.returncode:
            break
    print(o.scroll, os.path.basename(out), 'fibres', n, f'total {sum(L) / 1000:.2f} m, median {np.median(L):.1f} mm', '| ingest exit', r.returncode)
    if r.returncode:
        raise SystemExit((r.stdout + r.stderr)[-2000:])
    c = sqlite3.connect(f'file:{out}?mode=ro', uri=True)
    print('in the store:', c.execute('select count(*) from objects').fetchone()[0], 'objects; family',
          dict(collections.Counter(x for x, in c.execute('select family from fibers'))))


if __name__ == '__main__':
    main()

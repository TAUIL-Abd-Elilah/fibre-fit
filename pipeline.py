"""One command: automatic start points -> team fibre follower -> VC3D object store -> villa spiral fit [-> LEN score on hand fibres].

  python pipeline.py 1451 --villa D:/src/villa --work runs/1451 [--conf 0.1] [--starts 300] [--seeds 1 2 3]
                     [--winding-model CKPT.pt --villa-wsm D:/src/villa_3050] [--compare] [--hand-store PHerc1451_fibres.vcobj --held-out held_out.json]
                     [--ingest .../vc_object_ingest.exe] [--site .../built-packages]

Steps (each skips work already done in --work, so a stopped run can be restarted with the same command):
  1 data   umbilicus + Lasagna normals / sheet density for the fit window (public bucket)        -> work/data/
  2 seeds  random places in the window moved onto strong horizontal fibres of the public fibre
           predictions; each start point is traced both ways                                         -> work/pairs.json
  3 trace  villa's fibre follower (fiber_tracer_large) at --conf, 25 mm per way                    -> work/traces/
  -        (only with --winding-model) crossings of the winding surface model v3, outer shell, sheet
           spacing (kfit/winding.py); the fits then use them, with and without traces alike         -> work/winding/
  4 store  traces -> VC3D fibre files -> object store                                               -> work/traces.vcobj
  5 fit    villa spiral fit constrained by the traces (and with --compare the same fit without them) -> work/fits/
  6 score  (only with --hand-store) LEN on hand-traced fibres                                       -> printed + *_score.json
Run it in the Python environment where villa's vesuvius package and the spiral-fitting modules work (see README)."""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kfit import data, fit, seeds, winding  # noqa: E402
from kfit.config import scroll  # noqa: E402


def sub(mod, args, villa, log=None):
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([HERE, os.path.join(villa, 'vesuvius', 'src'), os.environ.get('PYTHONPATH', '')]), 'PYTHONIOENCODING': 'utf-8'}
    print('>', mod, *args, flush=True)
    r = subprocess.run([sys.executable, '-u', '-m', mod, *map(str, args)], env=env, cwd=HERE, stdout=open(log, 'a') if log else None, stderr=subprocess.STDOUT if log else None)
    if r.returncode:
        raise SystemExit(f'{mod} failed (exit {r.returncode})' + (f', see {log}' if log else ''))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll', help='a key of scrolls.json, e.g. 0139 or 1451')
    a.add_argument('--villa', required=True, help='villa checkout (tested at 3f7e0de5, see README)')
    a.add_argument('--work', required=True, help='output folder')
    a.add_argument('--conf', type=float, default=.1, help='follower confidence (default .1, best in our tests; the follower\'s own default is .5)')
    a.add_argument('--starts', type=int, default=300, help='automatic start points (each traced both ways)')
    a.add_argument('--seeds', type=int, nargs='+', default=[1], help='fit seeds')
    a.add_argument('--steps', type=int, help='fit steps (default from scrolls.json)')
    a.add_argument('--compare', action='store_true', help='also fit without traces, same seeds')
    a.add_argument('--winding-model', help='winding_surface_model_v3.pt (downloaded there if missing): use the winding model as fit input too')
    a.add_argument('--villa-wsm', help='villa checkout with the v3 model code (tested at 4aedfb2); default --villa')
    a.add_argument('--spacing', default='counted', help='counted at a fixed angle (default), published (18.5 voxels, reproduces the tables in the README) or a pitch.json')
    a.add_argument('--hand-store', help='VC3D object store with hand-traced fibres, for the LEN score')
    a.add_argument('--held-out', help='json list of fibre names to score (default: all fibres in --hand-store)')
    a.add_argument('--ingest', help="villa's vc_object_ingest executable (default: on PATH)", default='vc_object_ingest')
    a.add_argument('--dll-path', default='', help='Windows: folder with the DLLs vc_object_ingest needs')
    a.add_argument('--site', help='folder with built vc_object_store / vc_spiral / vc_reader packages, if not installed')
    a.add_argument('--trace-gpu-frac', type=float, default=.4); a.add_argument('--fit-gpu-frac', default='.35')
    o = a.parse_args()
    sc = o.scroll; scroll(sc); W = os.path.abspath(o.work); os.makedirs(W, exist_ok=True); villa = os.path.abspath(o.villa)

    umb, inputs = data.fetch(sc, os.path.join(W, 'data'))                                                         # 1

    P = os.path.join(W, 'pairs.json')                                                                              # 2
    if not os.path.exists(P):
        S, tried = seeds.make_seeds(sc, o.starts, umb, os.path.join(W, 'cache', 'fibrepred'))
        json.dump(S, open(os.path.join(W, 'seeds.json'), 'w')); json.dump(seeds.pairs(S, o.starts), open(P, 'w'))
        print(sc, len(S), 'start points from', tried, 'random places')
    n = len(json.load(open(P)))

    T = os.path.join(W, 'traces', f'team{int(round(o.conf * 10))}_{sc}.jsonl')                                     # 3
    done = sum(1 for _ in open(T)) if os.path.exists(T) else 0
    if done < n:
        sub('kfit.trace', [sc, P, os.path.join(W, 'traces'), '--conf', o.conf, '--gpu-frac', o.trace_gpu_frac, '--ct-cache', os.path.join(W, 'cache', 'ct')], villa, os.path.join(W, 'trace.log'))

    wd, cr, spacing = os.path.join(W, 'winding'), None, o.spacing
    if o.winding_model:
        if not os.path.exists(os.path.join(wd, 'pitch.json')):
            sub('kfit.winding', [sc, wd, '--data', os.path.join(W, 'data'), '--villa-wsm', o.villa_wsm or villa, '--ckpt', os.path.abspath(o.winding_model),
                                 '--gpu-frac', o.trace_gpu_frac], villa, os.path.join(W, 'winding.log'))
        cr = os.path.join(wd, 'crossings')
        if spacing == 'counted':
            spacing = os.path.join(wd, 'pitch.json')
    store = os.path.join(W, 'traces_shell.vcobj' if cr else 'traces.vcobj')                                                                        # 4
    if not os.path.exists(store):
        sub('kfit.store', [sc, T, store, '--pairs', '--ingest', o.ingest] + (['--dll-path', o.dll_path] if o.dll_path else []) + (['--shell', os.path.join(wd, 'shell')] if cr else []), villa)

    runs = [(True, s) for s in o.seeds] + ([(False, s) for s in o.seeds] if o.compare else [])                      # 5
    cks = {}
    for fib, s in runs:
        steps = o.steps or scroll(sc)['fit']['steps']; tag = f'{sc}_{"wm_" if cr else ""}{"" if o.spacing == "counted" else "pub_" if o.spacing == "published" else "own_"}{"traces" if fib else "none"}_s{s}_{steps}'
        have = glob.glob(os.path.join(W, 'fits', 'out', f'*_{tag}', 'checkpoint_fitted.ckpt'))
        cks[tag] = sorted(have)[-1] if have else fit.run(sc, store, inputs, os.path.join(W, 'fits'), villa, s, steps, fib, tag=tag, site=o.site, cap=o.fit_gpu_frac,
                                                          spacing=spacing, crossings=cr)
        print(tag, cks[tag], flush=True)

    if o.hand_store:                                                                                                # 6
        env = {**os.environ, 'KFIT_VILLA': villa, 'FIT_CAP': '.2', 'PYTHONPATH': HERE, 'PYTHONIOENCODING': 'utf-8', **({'KFIT_SITE': o.site} if o.site else {})}
        for tag, ck in cks.items():
            r = subprocess.run([sys.executable, '-m', 'kfit.fitenv', os.path.join(HERE, 'kfit', 'score.py'), ck, umb, os.path.abspath(o.hand_store)]
                               + ([os.path.abspath(o.held_out)] if o.held_out else []), env=env, cwd=HERE, capture_output=True, text=True)
            print(tag, 'LEN', r.stdout.strip().splitlines()[-1] if r.returncode == 0 else 'FAILED ' + r.stderr[-500:], flush=True)
    print('PIPELINE DONE', sc, W)


if __name__ == '__main__':
    main()

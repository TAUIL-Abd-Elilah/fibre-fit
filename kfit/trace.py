"""Trace fibres from the start points with the team's follower (villa neural_tracing, fiber_tracer_large), both ways,
at one or more confidence settings in one pass over the CT. Resumable: start points already in the output are skipped.

python -m kfit.trace SCROLL PAIRS.json OUTDIR --conf 0.3 [--conf 0.5] [--max-len 1300] [--gpu-frac .4]
-> OUTDIR/team<10*conf>_<SCROLL>.jsonl, one line per run: {i, why (stop reason), base: [[x, y, z], ...] level-0}.
Needs villa's vesuvius package importable (pipeline.py puts <villa>/vesuvius/src on the path)."""
import argparse
import json
import os
import threading
import time

import numpy as np

from .config import scroll

# the follower and frame model used for every number in README.md (Hugging Face revisions pinned)
TRACER = ('scrollprize/fiber_tracer_large', 'e1d05c5e5335c88d4e33afbf684fc5f1691f5752', 'ckpt_030000.pt')
HEADING = ('scrollprize/fiber_single_small', '451182558cb3270cfc2ddf967acbd4f36b9b816b', 'heading_model.pt')


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll'); a.add_argument('pairs'); a.add_argument('outdir')
    a.add_argument('--conf', type=float, action='append', required=True, help='follower confidence; .5 is its default, .1 gave the largest fit gain in our tests')
    a.add_argument('--max-len', type=float, default=1300., help='longest run per way in grid voxels (1300 = 25 mm)')
    a.add_argument('--gpu-frac', type=float, default=.4, help='cap on the share of GPU memory')
    a.add_argument('--ct-cache', default='cache/ct', help='disk cache for CT chunks')
    a.add_argument('--ram-cache-gb', type=int, default=4)
    o = a.parse_args(argv)

    import torch
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    from huggingface_hub import hf_hub_download
    from vesuvius.neural_tracing.tracers.fibers.tracing import inference as I
    from vesuvius.neural_tracing.tracers.shared.crop_sampling.normalization import prepare_normalization

    sc = o.scroll
    cfg = scroll(sc)
    CK = hf_hub_download(TRACER[0], TRACER[2], revision=TRACER[1])
    HM = hf_hub_download(HEADING[0], HEADING[2], revision=HEADING[1])
    S = json.load(open(o.pairs))
    cache = os.path.join(o.ct_cache, sc)
    os.makedirs(cache, exist_ok=True)
    os.makedirs(o.outdir, exist_ok=True)
    args = argparse.Namespace(ct=cfg['ct_zarr'], ct_level=2, ct_grid_scale=4., grid_scale=8., cache_dir=cache, frame_checkpoint=HM)
    lock = threading.Lock()
    model, crop, nh, spec, ck = I.load_checkpoint(CK, 'cuda')
    I.configure_volume(args, spec, model.cfg, CK)
    prepare_normalization(os.path.join(o.outdir, 'norm'), [spec], known=ck['ct_normalization'])
    ct = I.open_zarr(spec.ct_zarr, level=spec.ct_level, cache_dir=cache, cache_max_bytes=1 << 30, memory_cache=o.ram_cache_gb << 30)
    g = spec.grid_scale

    def params(c):
        return I.TraceParams.from_policy(I.checkpoint_policy(ck, model.cfg, confidence=c, n_commit=None, gate=None),
                                         max_len=o.max_len, seed=0, precision='bf16', refit_retry=False)

    class Locked(I.FiberTracer):  # one model shared by the confidence settings
        def forward(self, *x):
            with lock:
                return super().forward(*x)

    C = o.conf
    T = {c: Locked(model, ct, spec, crop, nh, params(c), device='cuda') for c in C}
    F = {c: os.path.join(o.outdir, f'team{int(round(c * 10))}_{sc}.jsonl') for c in C}
    done = set.intersection(*[{json.loads(l)['i'] for l in open(F[c])} if os.path.exists(F[c]) else set() for c in C])

    def put(f, rows):
        with open(f, 'a') as w:
            for x in rows:
                w.write(json.dumps(x) + '\n')
            w.flush(); os.fsync(w.fileno())

    todo = sorted([i for i in range(len(S)) if i not in done], key=lambda i: S[i]['seed'][2])
    print('confidence', C, 'max_len', o.max_len, 'runs to do', len(todo), flush=True)
    t0, n = time.time(), 0
    while todo:
        G, todo = todo[:12], todo[12:]
        P, A, I0, none = [], [], [], []
        for i in G:
            p = np.array(S[i]['seed'], float) / g
            try:
                h = np.asarray(I.ct_seed_heading(ct, spec, p, 'H'), float)
                h = h if h @ np.array(S[i]['dir']) > 0 else -h
                P.append(p); A.append(h); I0.append(i)
            except I.SeedHeadingError as e:
                none.append((i, p, e))
        R, err = {}, []

        def run(c):
            try:
                R[c] = T[c].trace(P, A, families=['H'] * len(P)) if P else ([], [])
            except Exception as e:
                err.append((c, repr(e)))

        Q = [threading.Thread(target=run, args=(c,)) for c in C]
        [q.start() for q in Q]; [q.join() for q in Q]
        if err:
            raise SystemExit(f'ERROR {err}')
        for c in C:
            put(F[c], [dict(i=i, why=str(w), base=np.round(np.asarray(p) * g, 2).tolist()) for i, p, w in zip(I0, *R[c])]
                + [dict(i=i, why=f'no heading: {e}', base=[(p * g).round(2).tolist()]) for i, p, e in none])
        n += len(G)
        print(time.strftime('%d %b %H:%M:%S'), n, 'done,', len(todo), 'left', flush=True)
    print('TRACE DONE', sc, flush=True)


if __name__ == '__main__':
    main()

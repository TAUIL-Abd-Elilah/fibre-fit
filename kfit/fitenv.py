"""Run a script of villa's spiral-fitting with optional built modules in front: python -m kfit.fitenv SCRIPT args...
Environment: KFIT_VILLA = villa checkout (required); KFIT_SITE = folder holding the built vc_object_store / vc_spiral / vc_reader
packages (optional, when they are not installed in the environment); FIT_CAP = share of GPU memory the fit may use (default .6);
FIT_GC = 1 (default) collects Python garbage every 5th backward pass, which keeps the fitter's GPU memory flat on torch 2.13 and changes
no number (root-cause fix proposed in villa PR #2927)."""
import os
import runpy
import sys


def main():
    villa = os.environ['KFIT_VILLA']
    D = os.path.join(villa, 'spiral-fitting')
    if os.environ.get('KFIT_SITE'):
        sys.path.insert(0, os.environ['KFIT_SITE'])  # built packages first: the source folder holds empty vc_spiral/ stubs
    os.environ.setdefault('PYTHONUTF8', '1')
    s = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(1, D)
    sys.argv[0] = s if os.path.isabs(s) else os.path.join(D, s)
    if os.environ.get('FIT_SPIRAL_DEVICE') != 'cpu':
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FIT_CAP', '.6')))
    if os.environ.get('FIT_GC', '1') == '1' and 'fit_spiral' in sys.argv[0]:
        import gc
        import torch
        bw, n = torch.autograd.backward, [0]

        def backward(*a, **k):
            r = bw(*a, **k)
            n[0] += 1
            if n[0] == 1:
                gc.collect(); gc.freeze()
            elif n[0] % 5 == 0:
                gc.collect()
            return r
        torch.autograd.backward = backward
    import vc_object_store, vc_spiral  # noqa: F401  fail early if the built modules are missing
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()

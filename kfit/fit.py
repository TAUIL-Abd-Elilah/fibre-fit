"""One villa spiral fit of a scroll window, constrained by the fibres in an object store.

python -m kfit.fit SCROLL STORE.vcobj INPUTS.json OUTDIR --villa VILLA [--seed 1] [--steps N] [--no-fibres]
                    [--spacing counted|published|PITCH.json] [--crossings DIR] [--tracks] [key=json ...]

Settings = the team's PHerc0332 benchmark run in the same 9.6 um frame, changed only where the inputs differ: these scrolls have
no verified patches, tracks, outer shell or winding rays, so the sheet-density (grad_mag) spacing loss gets its default weight back;
--no-fibres runs the same fit without the fibres in the store.
--spacing: sheet spacing and winding count, "counted" at a fixed angle with the winding model (default), "published" (18.5 voxels, reproduces the
tables in the README) or a pitch.json written by kfit.winding. --crossings: sheet crossings of the winding surface model (kfit.winding); the store must then
hold the outer shell (kfit.store --shell). --tracks: also use the surface tracks in the store (villa's extract_surface_tracks.py). The winding-model settings are those of the S4 recipe (third_party/s4_rays/SOURCE.md).
Output: OUTDIR/out/<date>_<tag>/checkpoint_fitted.ckpt, log OUTDIR/logs/<tag>.log, config OUTDIR/logs/<tag>.config.json."""
import argparse
import json
import os
import subprocess
import sys
import time

from .config import HERE, scroll


def config(sc, steps, seed, fibres=True, extra=(), spacing='counted', crossings=None, tracks=False):
    f = scroll(sc)['fit']
    sp = f['spacing'][spacing] if spacing in f['spacing'] else json.load(open(spacing))
    W = dict(z_begin=f['z_begin'], z_end=f['z_end'], model_flow_bounds_radius=f['model_flow_bounds_radius'],
             shell_outer_winding_idx=sp['windings'], model_gap_expander_num_windings=sp['windings'], model_gap_expander_capacity_windings=sp['windings'] + 8)
    C = dict(W, fit_volume_level=2, input_use_verified_patches=False, input_use_tracks=False, input_use_fibers=True, input_use_outer_shell=False,
             input_use_winding_inference=False, input_use_fiber_directions=False, input_use_patch_overlaps=False, input_use_normals=True,
             input_use_gradient_magnitude=True, dense_spacing_mode='grad_mag', loss_weight_dense_spacing=12.0, loss_weight_dense_spacing_density=0.0,
             loss_weight_shell_outer=0.0, model_initial_dr_per_winding=sp['dr'], optimizer_num_training_steps=steps, optimizer_random_seed=seed,
             optimizer_flow_grad_smoothing=True, model_flow_field_low_res_lr_scale=3.0, model_flow_field_type='bspline_cylindrical',
             model_flow_voxel_resolution=20, loss_start_patch_dt=min(2000, steps // 5), pcl_use_fiber_links=True, pcl_stratified_pcl_sampling=False,
             output_first_winding=1, pcl_link_distance_tolerance=10.0)
    if crossings:
        C.update(input_use_outer_shell=True, input_use_winding_inference=True, dense_spacing_mode='winding_model', loss_weight_dense_spacing=36.0,
                 input_use_gradient_magnitude=False, shell_min_confidence=0.0)
    if tracks:  # as in the S4 recipe
        C.update(input_use_tracks=True, loss_start_track_dt=2000, loss_weight_track_radius=20.0, track_max_track_crossing_per_step=0)
    if not fibres:
        C['input_use_fibers'] = False
    for a in extra:
        k, v = a.split('=', 1); C[k] = json.loads(v)
    if not C['input_use_fibers']:
        C['fit_volume_uuid'] = scroll(sc)['volume_uuid']  # without fibres no object names the CT volume
    return C


def msvc_env(vcvars):
    """Triton compiles its launcher with MSVC on Windows: take PATH/INCLUDE/LIB from vcvars64.bat."""
    x = subprocess.run(f'cmd.exe /s /c ""{vcvars}" >nul && set"', capture_output=True, text=True).stdout
    keep = ('PATH', 'INCLUDE', 'LIB', 'LIBPATH', 'VCTOOLSINSTALLDIR', 'WINDOWSSDKDIR', 'WINDOWSSDKVERSION', 'UCRTVERSION', 'UNIVERSALCRTSDKDIR',
            'VCINSTALLDIR', 'VSINSTALLDIR', 'VCTOOLSVERSION', 'VSCMD_ARG_TGT_ARCH', 'VSCMD_ARG_HOST_ARCH')
    E = dict(l.split('=', 1) for l in x.splitlines() if '=' in l and l.split('=', 1)[0].upper() in keep)
    try:
        import triton
        lib = os.path.join(os.path.dirname(triton.__file__), 'backends', 'nvidia', 'lib', 'x64')  # cuda.lib for the launcher
        if os.path.isdir(lib):
            E['LIB'] = E.get('LIB', '') + ';' + lib
    except ImportError:
        pass
    return E


def run(sc, store, inputs, outdir, villa, seed=1, steps=None, fibres=True, extra=(), tag=None, site=None, cap='.6', vcvars=None, spacing='counted', crossings=None, tracks=False):
    steps = steps or scroll(sc)['fit']['steps']
    C = config(sc, steps, seed, fibres, extra, spacing, crossings, tracks)
    tag = tag or f'{sc}_{"fib" if fibres else "none"}_s{seed}_{steps}'
    outdir = os.path.abspath(outdir)
    os.makedirs(os.path.join(outdir, 'logs'), exist_ok=True)
    E = {**os.environ, 'FIT_SPIRAL_OUT_DIR': os.path.join(outdir, 'out'), 'FIT_SPIRAL_RUN_TAG': tag, 'FIT_SPIRAL_CONFIG_OVERRIDES': json.dumps(C),
         'FIT_SPIRAL_METRICS_HISTORY': os.path.join(outdir, 'logs', tag + '.metrics.jsonl'), 'WANDB_MODE': 'disabled', 'PYTHONDONTWRITEBYTECODE': '1',
         'PYTHONIOENCODING': 'utf-8', 'FIT_CAP': str(cap), 'KFIT_VILLA': villa, 'PYTHONPATH': HERE + os.pathsep + os.environ.get('PYTHONPATH', '')}
    if site:
        E['KFIT_SITE'] = site
    if os.name == 'nt':
        vcvars = vcvars or r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
        if os.path.exists(vcvars):
            E.update(msvc_env(vcvars))
    json.dump(C, open(os.path.join(outdir, 'logs', tag + '.config.json'), 'w'), indent=1)
    if crossings:
        I = json.load(open(inputs)); I['winding_inference'] = os.path.abspath(crossings).replace(os.sep, '/')
        inputs = os.path.join(outdir, 'logs', tag + '.inputs.json'); json.dump(I, open(inputs, 'w'), indent=1)
    t = time.time()
    r = subprocess.run([sys.executable, '-u', '-m', 'kfit.fitenv', 'fit_spiral.py', '--inputs', inputs, '--object-store', store,
                        '--object-store-author', 'kfit', '--cache', os.path.join(outdir, 'cache')], cwd=outdir, env=E,
                       stdout=open(os.path.join(outdir, 'logs', tag + '.log'), 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print('FIT', tag, 'exit', r.returncode, f'{time.time() - t:.0f} s', flush=True)
    if r.returncode:
        raise SystemExit(f'fit failed, see {outdir}/logs/{tag}.log')
    import glob
    return sorted(glob.glob(os.path.join(outdir, 'out', f'*_{tag}', 'checkpoint_fitted.ckpt')))[-1]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('scroll'); a.add_argument('store'); a.add_argument('inputs'); a.add_argument('outdir')
    a.add_argument('--villa', required=True); a.add_argument('--site'); a.add_argument('--seed', type=int, default=1)
    a.add_argument('--steps', type=int); a.add_argument('--no-fibres', action='store_true'); a.add_argument('--tag')
    a.add_argument('--spacing', default='counted'); a.add_argument('--crossings'); a.add_argument('--tracks', action='store_true')
    a.add_argument('--gpu-frac', default='.6'); a.add_argument('--vcvars'); a.add_argument('extra', nargs='*', help='key=json config overrides')
    o = a.parse_args(argv)
    print(run(o.scroll, o.store, o.inputs, o.outdir, o.villa, o.seed, o.steps, not o.no_fibres, o.extra, o.tag, o.site, o.gpu_frac, o.vcvars, o.spacing, o.crossings, o.tracks))


if __name__ == '__main__':
    main()

"""Download the public inputs the fit needs: the umbilicus and the Lasagna rows (nx, ny, grad_mag at level 4) of the fit window.

python -m kfit.data SCROLL OUTDIR   -> OUTDIR/umbilicus.json, OUTDIR/lasagna/<name>.lasagna.json + zarrs, OUTDIR/inputs.json"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .config import scroll

B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'


def get(k, n=6):
    for i in range(n):
        try:
            return urllib.request.urlopen(B + urllib.parse.quote(k), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + i)
        except Exception:
            time.sleep(1 + i)
    raise RuntimeError(k)


def listing(prefix):
    out, tok = [], ''
    while True:
        q = f'?list-type=2&max-keys=1000&prefix={urllib.parse.quote(prefix)}' + (f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')
        for i in range(6):
            try:
                x = urllib.request.urlopen(B + q, timeout=60).read().decode(); break
            except Exception:
                time.sleep(1 + i)
        else:
            raise RuntimeError(q)
        out += re.findall(r'<Key>([^<]+)</Key>', x)
        m = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not m:
            return out
        tok = m[1]


def manifest(P, O):
    """the Lasagna manifest and, when it names one, its provenance record: villa refuses a dataset without it (PHercParis4, PHercMANB)"""
    m = get(P + '.lasagna.json'); open(O + P.split('/')[-1] + '.lasagna.json', 'wb').write(m); r = json.loads(m).get('provenance')
    if isinstance(r, str) and r.strip():
        d = get(P.rsplit('/', 1)[0] + '/' + r)
        if d is None:
            raise SystemExit(f'{r}, the record named by {P}.lasagna.json, is not in the public bucket')
        open(O + r, 'wb').write(d)


def fetch(sc, outdir, margin_l2=200):
    cfg = scroll(sc)
    os.makedirs(outdir, exist_ok=True)
    umb = os.path.join(outdir, 'umbilicus.json')
    if not os.path.exists(umb):
        open(umb, 'wb').write(get(cfg['umbilicus']))
    P = cfg['lasagna']; b = P.split('/')[-1]; O = os.path.join(outdir, 'lasagna') + '/'
    os.makedirs(O, exist_ok=True)
    z0, z1, M = cfg['fit']['z_begin'], cfg['fit']['z_end'], margin_l2 // 4
    manifest(P, O)
    K = []
    for ch in ('nx', 'ny', 'grad_mag'):
        r = f'{P}_{ch}.ome.zarr/'
        for f in ('.zattrs', '.zgroup', '4/.zarray', '4/.zattrs'):
            d = get(r + f)
            if d is not None:
                q = O + f'{b}_{ch}.ome.zarr/' + f
                os.makedirs(os.path.dirname(q), exist_ok=True); open(q, 'wb').write(d)
        cz = json.loads(get(r + '4/.zarray'))['chunks'][0]
        with cf.ThreadPoolExecutor(12) as ex:
            K += [k for l in ex.map(lambda i: listing(r + f'4/{i}/'), range(max(0, (z0 // 4 - M) // cz), (z1 // 4 + M) // cz + 1)) for k in l]

    def one(k):
        if not k.split('/')[-5].endswith('.zarr'):
            return 0
        q = O + k.split('/')[-5] + '/' + '/'.join(k.split('/')[-4:])
        if os.path.exists(q):
            return 0
        d = get(k); os.makedirs(os.path.dirname(q), exist_ok=True)
        open(q + '.part', 'wb').write(d); os.replace(q + '.part', q)
        return len(d)

    with cf.ThreadPoolExecutor(48) as ex:
        n = sum(ex.map(one, K))
    if not cfg.get('direction'):
        raise SystemExit(f"scrolls.json does not say which way {cfg['name']} is wound: add direction. A fit in the wrong direction is a mirror image and loses windings.")
    inputs = dict(schema_version=1, volume_uuid=cfg['volume_uuid'],
                  scroll=dict(name=cfg['name'], voxel_size_um=cfg.get('voxel_size_um', 2.399), base_shape_zyx=cfg['base_shape_zyx'], left_handed_coordinates=False, **cfg['direction']),
                  umbilicus=dict(path=os.path.abspath(umb).replace(os.sep, '/'), coordinate_scale=1),
                  lasagna=dict(manifest=os.path.abspath(O + b + '.lasagna.json').replace(os.sep, '/')))
    json.dump(inputs, open(os.path.join(outdir, 'inputs.json'), 'w'), indent=1)
    print('DATA DONE', sc, len(K), 'Lasagna files listed,', round(n / 1e6), 'MB new')
    return umb, os.path.join(outdir, 'inputs.json')


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__); a.add_argument('scroll'); a.add_argument('outdir')
    o = a.parse_args(argv); fetch(o.scroll, o.outdir)


if __name__ == '__main__':
    main()

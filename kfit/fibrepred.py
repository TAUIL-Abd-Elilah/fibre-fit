"""The team's published fibre predictions (presence + in-plane direction nx/ny, level 3 = 19.2 um), read chunk by chunk
from the public bucket and cached on disk. The predictions used here are the run of 1 Aug 2026, whose checkpoint was
trained on fibres of PHercParis4 only, so PHerc0139 and PHerc1451 are unseen by it."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import urllib3

BUCKET = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
ENC = numcodecs.Blosc('zstd', 3, 1)


class Dir:
    """c[(kz, ky, kx)] -> uint8 array (3, 64, 64, 64): nx, ny, presence of one level-3 chunk."""

    def __init__(self, prefix, cache_dir, threads=24):
        self.prefix, self.cd = prefix, cache_dir
        self.c = {}
        self.ex = ThreadPoolExecutor(threads)
        self.pool = urllib3.PoolManager(maxsize=threads, timeout=urllib3.Timeout(connect=15, read=60), retries=3)
        self.dec = numcodecs.Blosc()
        os.makedirs(cache_dir, exist_ok=True)

    def _get(self, k):
        f = os.path.join(self.cd, '_'.join(map(str, k)))
        if os.path.exists(f + '.npy'):
            return np.load(f + '.npy')
        if os.path.exists(f + '.bl'):
            return np.frombuffer(self.dec.decode(open(f + '.bl', 'rb').read()), np.uint8).reshape(3, 64, 64, 64)
        o = np.zeros((3, 64, 64, 64), np.uint8)
        for i, ch in enumerate(('nx', 'ny', 'presence')):
            for a in range(40):  # survive a network break of a few minutes
                try:
                    r = self.pool.request('GET', BUCKET + self.prefix + f'_{ch}.ome.zarr/3/%d/%d/%d' % k)
                    if r.status == 200:
                        o[i] = np.frombuffer(self.dec.decode(r.data), np.uint8).reshape(64, 64, 64)
                        break
                    if r.status in (403, 404):  # empty chunk
                        break
                except Exception:
                    pass
                time.sleep(min(30, 1 + a * 2))
            else:
                raise RuntimeError(f'chunk {k} {ch} failed for minutes')
        tmp = f + f'_{threading.get_ident()}.tmp'
        open(tmp, 'wb').write(ENC.encode(o))
        os.replace(tmp, f + '.bl')
        return o

    def chunks(self, keys):
        need = [k for k in keys if k not in self.c]
        for k, a in zip(need, self.ex.map(self._get, need)):
            self.c[k] = a

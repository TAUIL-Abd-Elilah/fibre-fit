"""Evaluate WSM v3 (atlas_surface v14, HF scrollprize/winding_surface_model_v3, weights_only) along the
windcon rays of PHerc0332. Own code (MIT). Villa code used only via start_atlas (model + predict_tile_batch).
Cubes of 192^3 on a 144 grid (inner box [k*144, (k+1)*144), margin 24), level 2 (9.596 um), CT read directly from the open S3 bucket.
For every selected ray (center = sample 192 with z in [Z_LO, Z_HI)) all samples t = 0..383 are stored in EVERY cube
whose 192^3 extent contains them: ray, t, cube, band (0-1, full resolution), phase (half resolution, trilinear), inner (bool).
Output OUT/teil_XXXXX.npy per 100 cubes (resumable), OUT/plan.json.
  python v3_strahlen.py plan STORE OUT [--zlo 1500 --zhi 4800 --versatz 0,0,0]
  python v3_strahlen.py lauf OUT [--max-wuerfel N] [--cpu]"""
import argparse, json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
import numpy as np
from scipy import ndimage

VOL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2"
G, R, S, NS, CH = 144, 24, 192, 384, 128
SHAPE = (8398, 3941, 3941)


def lade_store(store):
    d = Path(store); m = json.loads((d / "manifest.json").read_text()); a = {}
    for sh in m["shards"]:
        for k in ("ray_origin_zyx", "ray_step_zyx", "crossing_offsets", "crossing_t", "crossing_level", "seed_winding"):
            a.setdefault(k, []).append(np.load(d / sh["name"] / f"{k}.npy"))
    if len(m["shards"]) > 1:
        raise SystemExit("nur ein Shard erwartet")
    return m, {k: v[0] for k, v in a.items()}


def plan(store, out, zlo, zhi, versatz):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    m, a = lade_store(store); o, st = a["ray_origin_zyx"].astype(np.float64), a["ray_step_zyx"].astype(np.float64)
    mitte = o + 192 * st; sel = np.nonzero((mitte[:, 0] >= zlo) & (mitte[:, 0] < zhi))[0]
    v = np.array(versatz, np.int64); wuerfel = set()
    for i0 in range(0, len(sel), 20000):
        s = sel[i0:i0 + 20000]; p = o[s, None, :] + np.arange(NS)[None, :, None] * st[s, None, :]
        k = np.floor((p.reshape(-1, 3) - v) / G).astype(np.int64); wuerfel |= set(map(tuple, np.unique(k, axis=0).tolist()))
    w = np.array(sorted(wuerfel), np.int64)
    np.save(out / "strahlen.npy", sel.astype(np.int64)); np.save(out / "wuerfel.npy", w)
    p = dict(store=str(store), store_fingerprint=m.get("fingerprint"), zlo=zlo, zhi=zhi, versatz=versatz, strahlen=int(len(sel)), wuerfel=int(len(w)),
             gitter=G, rand=R, seite=S, volumen=VOL)
    (out / "plan.json").write_text(json.dumps(p, indent=1)); print(p)


_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


def holen(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "vesuvius-research/1.0"}), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:  # noqa: BLE001
            pass
        time.sleep(min(2 ** i, 30))
    raise RuntimeError(f"Laden fehlgeschlagen {url}")


def chunk(c):
    if c in _cache:
        _cache.move_to_end(c); return _cache[c]
    b = holen(f"{VOL}/{c[0]}/{c[1]}/{c[2]}")
    a = np.zeros((CH,) * 3, np.uint8) if b is None else np.frombuffer(b, np.uint8).reshape(CH, CH, CH)
    _cache[c] = a
    while len(_cache) > 600:  # ~1.2 GB
        _cache.popitem(last=False)
    return a


def box(o):
    out = np.zeros((S,) * 3, np.uint8); lo = [max(o[a], 0) for a in range(3)]; hi = [min(o[a] + S, SHAPE[a]) for a in range(3)]
    if any(hi[a] <= lo[a] for a in range(3)):
        return out
    ks = [(z, y, x) for z in range(lo[0] // CH, (hi[0] - 1) // CH + 1) for y in range(lo[1] // CH, (hi[1] - 1) // CH + 1) for x in range(lo[2] // CH, (hi[2] - 1) // CH + 1)]
    with ThreadPoolExecutor(16) as ex:
        cs = list(ex.map(chunk, ks))
    for (cz, cy, cx), c in zip(ks, cs):
        s0 = [cz * CH, cy * CH, cx * CH]; a0 = [max(lo[a], s0[a]) for a in range(3)]; a1 = [min(hi[a], s0[a] + CH) for a in range(3)]
        out[a0[0] - o[0]:a1[0] - o[0], a0[1] - o[1]:a1[1] - o[1], a0[2] - o[2]:a1[2] - o[2]] = \
            c[a0[0] - s0[0]:a1[0] - s0[0], a0[1] - s0[1]:a1[1] - s0[1], a0[2] - s0[2]:a1[2] - s0[2]]
    return out


def lauf(out, max_wuerfel, cpu):
    import torch
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import os
    assert "ATLAS_CKPT" in os.environ, "set ATLAS_CKPT"
    import start_atlas as SA
    out = Path(out); p = json.loads((out / "plan.json").read_text()); m, a = lade_store(p["store"])
    sel = np.load(out / "strahlen.npy"); W = np.load(out / "wuerfel.npy"); v = np.array(p["versatz"], np.int64)
    o, st = a["ray_origin_zyx"][sel].astype(np.float64), a["ray_step_zyx"][sel].astype(np.float64)
    dev = torch.device("cpu" if cpu else "cuda"); model, info = SA.load_safe(os.environ["ATLAS_CKPT"], dev)
    # samples per cube: index over the 192^3 extent (a sample belongs to up to 2 cubes per axis)
    P = (o[:, None, :] + np.arange(NS)[None, :, None] * st[:, None, :]).astype(np.float32)  # [Nr, 384, 3]
    widx = {tuple(k): i for i, k in enumerate(W.tolist())}
    teil, n_teil = [], 0; t0 = time.time(); fertig = {int(f.stem.split("_")[1]) for f in out.glob("teil_*.npy")}
    ziel = len(W) if max_wuerfel is None else min(len(W), max_wuerfel)
    bbmin, bbmax = P.min(axis=1), P.max(axis=1)  # bounding box per ray for pre-selection
    for b0 in range(0, ziel, 100):
        if b0 // 100 in fertig:
            continue
        recs = []
        for wi in range(b0, min(b0 + 100, ziel)):
            k = W[wi]; org = k * G + v - R; ct = box(org.tolist())
            if not (ct > 0).any():
                continue
            r = SA.IV.predict_tile_batch(model, ct[None], dev, use_bf16=not cpu, q_half_res=True, emit_tifxyz=False)
            band = r["band_u8"][0].astype(np.float32) / 255.0; phi = r["phi_96"][0]
            # samples inside the extent [org, org+192)
            kand = np.nonzero(np.all((bbmax >= org) & (bbmin <= org + S - 1), axis=1))[0]
            lo = P[kand] - org; m_ = np.all((lo >= 0) & (lo <= S - 1), axis=2); ri, ti = np.nonzero(m_); q = lo[ri, ti]; ri = kand[ri]
            if len(ri) == 0:
                continue
            bq = ndimage.map_coordinates(band, q.T, order=1, mode="nearest")
            ph = ndimage.map_coordinates(phi, ((q - 0.5) / 2.0).T, order=1, mode="nearest")
            innen = np.all((q >= R) & (q < R + G), axis=1)
            recs.append(np.rec.fromarrays([sel[ri].astype(np.int32), ti.astype(np.int16), np.full(len(ri), wi, np.int32), bq.astype(np.float16), ph.astype(np.float32), innen],
                                          names="strahl,t,wuerfel,band,phase,innen"))
        r_ = np.concatenate(recs) if recs else np.zeros(0, dtype=[("strahl", "i4"), ("t", "i2"), ("wuerfel", "i4"), ("band", "f2"), ("phase", "f4"), ("innen", "?")])
        np.save(out / f".teil_{b0 // 100:05d}.npy", r_); (out / f".teil_{b0 // 100:05d}.npy").rename(out / f"teil_{b0 // 100:05d}.npy")
        el = time.time() - t0; print(f"Würfel {min(b0 + 100, ziel)}/{ziel}  {el:.0f}s  Einträge {len(r_)}", flush=True)
    print("ENDE rc=0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("modus"); ap.add_argument("a"); ap.add_argument("b", nargs="?")
    ap.add_argument("--zlo", type=float, default=1500); ap.add_argument("--zhi", type=float, default=4800)
    ap.add_argument("--versatz", default="0,0,0"); ap.add_argument("--max-wuerfel", type=int); ap.add_argument("--cpu", action="store_true")
    x = ap.parse_args()
    if x.modus == "plan":
        plan(x.a, x.b, x.zlo, x.zhi, [int(t) for t in x.versatz.split(",")])
    else:
        lauf(x.a, x.max_wuerfel, x.cpu)

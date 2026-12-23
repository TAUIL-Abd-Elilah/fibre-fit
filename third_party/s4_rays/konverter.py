"""v3 ray samples -> store `winding_inference_crossings` v1. Own code (MIT); format follows villa
export_spiral_supervision.py (read, not copied). Rules fixed in advance:
  Crossing = local maximum of band (sample in its home cube = inner box) >= 0.5, distance >= 4 samples to a stronger kept
  maximum, parabolic sub-sample refinement. Winding step = |round(phase(b) - phase(a))|, both taken in the cube whose inner box
  contains the pair midpoint (phase linear between samples); step 0 -> drop the second crossing; no cube containing both -> split
  the ray. Winding = sum of the steps.
  Ray pieces with < 2 crossings dropped; crossings < 230 voxels (yx) from the umbilicus dropped.
Mode "s1": only v3 rays in the band, all other rays unchanged from windcon. Mode "s2": windcon unchanged + v3 band rays
as additional rays (same geometry). Mode "s4": like s1, additionally drops uncertain spots. Mode "s3": like s1, step only if a
majority of 3 of 4 grid offsets agree, otherwise split; three further sample folders as extra arguments.
  python konverter.py MODE SAMPLE_DIR STORE_WINDCON UMBILICUS_JSON OUT"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

NS, KERN_R = 384, 230.0


def digest_datei(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def canon(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def maxima(b):
    """Local maxima >= 0.5, greedy by strength, distance >= 4 to stronger kept ones; parabolic refinement. b: 1D (NaN = no sample)."""
    n = len(b); c = []
    for i in range(1, n - 1):
        if np.isfinite(b[i]) and b[i] >= 0.5 and np.isfinite(b[i - 1]) and np.isfinite(b[i + 1]) and b[i] >= b[i - 1] and b[i] > b[i + 1]:
            c.append(i)
    c.sort(key=lambda i: -b[i]); keep = []
    for i in c:
        if all(abs(i - j) >= 4 for j in keep):
            keep.append(i)
    keep.sort(); pos = []
    for i in keep:
        y0, y1, y2 = b[i - 1], b[i], b[i + 1]; d = y0 - 2 * y1 + y2
        pos.append(i + (0.5 * (y0 - y2) / d if d != 0 else 0.0))
    return np.array(pos, np.float64), np.array([b[i] for i in keep], np.float64)


def lauf_struktur(rec):
    """Home cube per sample (inner box) and phases per cube for one inference run of a ray."""
    inn = rec[rec["innen"]]; heim = np.full(NS, -1, np.int64); heim[inn["t"]] = inn["wuerfel"]; by_w = {}
    for w in np.unique(rec["wuerfel"]):
        r_ = rec[rec["wuerfel"] == w]; o_ = np.argsort(r_["t"]); by_w[int(w)] = (r_["t"][o_].astype(np.float64), r_["phase"][o_].astype(np.float64))
    return heim, by_w


def stufe_in(struk, ta, t):
    heim, by_w = struk; mid = int(round((ta + t) / 2)); w = heim[min(max(mid, 0), NS - 1)]
    if w < 0 or w not in by_w:
        return None
    tt, ph = by_w[w]
    if not (tt[0] <= ta and tt[-1] >= t and np.all(np.diff(tt) == 1)):
        return None
    return abs(int(np.round(np.interp(t, tt, ph) - np.interp(ta, tt, ph))))


def strahl(rec, um_yx, origin, step, s4=False, weitere=None):
    """rec: samples of one ray (all cubes). -> list of pieces [(t, level)], counters."""
    z = dict(stufe0=0, stufe1=0, stufe2p=0, getrennt=0, kern_weg=0, s4_band=0, s4_phase=0)
    inn = rec[rec["innen"]]; b = np.full(NS, np.nan)
    b[inn["t"]] = inn["band"].astype(np.float64)
    heim = np.full(NS, -1, np.int64); heim[inn["t"]] = inn["wuerfel"]
    pos, peak = maxima(b)
    if s4:
        k = peak >= 0.7; z["s4_band"] = int((~k).sum()); pos = pos[k]
    # Core: drop crossings < 230 voxels (yx) from the umbilicus
    if len(pos):
        p = origin[None, :] + pos[:, None] * step[None, :]
        um = um_yx(p[:, 0]); r = np.hypot(p[:, 1] - um[:, 0], p[:, 2] - um[:, 1]); k = r >= KERN_R; z["kern_weg"] = int((~k).sum()); pos = pos[k]
    by_w = {}
    for w in np.unique(rec["wuerfel"]):
        r_ = rec[rec["wuerfel"] == w]; o_ = np.argsort(r_["t"]); by_w[int(w)] = (r_["t"][o_].astype(np.float64), r_["phase"][o_].astype(np.float64))
    stuecke, cur = [], []
    for j, t in enumerate(pos):
        if not cur:
            cur = [(t, 0)]; continue
        ta = cur[-1][0]
        if weitere is not None:  # S3: step in all 4 grid offsets; counts if >= 3 values agree, otherwise split
            st4 = [stufe_in(lauf_struktur(rec), ta, t)] + [stufe_in(w_, ta, t) for w_ in weitere]
            werte = [s_ for s_ in st4 if s_ is not None]; best = max(set(werte), key=werte.count) if werte else None
            if best is None or werte.count(best) < 3:
                z["s3_getrennt"] = z.get("s3_getrennt", 0) + 1; stuecke.append(cur); cur = [(t, 0)]; continue
            if best == 0:
                z["stufe0"] += 1; continue
            z["stufe1" if best == 1 else "stufe2p"] += 1; cur.append((t, cur[-1][1] + best)); continue
        mid = int(round((ta + t) / 2)); w = heim[min(max(mid, 0), NS - 1)]
        ok = w >= 0 and w in by_w
        if ok:
            tt, ph = by_w[w]; ok = tt[0] <= ta and tt[-1] >= t and np.all(np.diff(tt) == 1)
        if not ok:
            z["getrennt"] += 1; stuecke.append(cur); cur = [(t, 0)]; continue
        pa, pb = np.interp(ta, tt, ph), np.interp(t, tt, ph)
        if s4:
            seg = (tt >= ta) & (tt <= t); x, y = tt[seg], ph[seg]
            lin = pa + (pb - pa) * (x - ta) / max(t - ta, 1e-9); d = np.diff(y)
            if len(y) > 2 and (not (np.all(d >= 0) or np.all(d <= 0)) or np.max(np.abs(y - lin)) > 0.15):
                z["s4_phase"] += 1; stuecke.append(cur); cur = [(t, 0)]; continue
        s = abs(int(np.round(pb - pa)))
        if s == 0:
            z["stufe0"] += 1; continue
        z["stufe1" if s == 1 else "stufe2p"] += 1; cur.append((t, cur[-1][1] + s))
    if cur:
        stuecke.append(cur)
    return [s for s in stuecke if len(s) >= 2], z


def speichere(out, arrays, kopf):
    out = Path(out); sh = out / "shard_00000"; sh.mkdir(parents=True, exist_ok=True); beschr = {}
    for k, v in arrays.items():
        np.save(sh / f"{k}.npy", np.ascontiguousarray(v), allow_pickle=False); f = sh / f"{k}.npy"
        beschr[k] = dict(file=f.name, shape=list(v.shape), dtype=np.dtype(v.dtype).str, bytes=f.stat().st_size, sha256=digest_datei(f))
    n = len(arrays["ray_origin_zyx"]); L = np.diff(arrays["crossing_offsets"])
    shard = dict(name="shard_00000", num_retained_rays=int(n), num_crossings=int(len(arrays["crossing_t"])), arrays=beschr,
                 crossings_per_ray=dict(min=int(L.min()), median=float(np.median(L)), max=int(L.max())))
    m = dict(kopf, artifact_type="winding_inference_crossings", format_version=1, coordinate_order="zyx", coordinate_space="reference zarr scale-0 voxels",
             num_rays=int(n), num_crossings=int(len(arrays["crossing_t"])), shards=[shard])
    m["fingerprint"] = canon({k: v for k, v in m.items() if k not in ("fingerprint", "elapsed_seconds", "export_workers", "rays_per_task")})
    (out / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n"); return m


def main(modus, proben, store_wc, umb, out, *weitere_ordner):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import v3_strahlen as V
    mw, a = V.lade_store(store_wc); sel = np.load(Path(proben) / "strahlen.npy")
    U = json.load(open(umb))  # 0332: control_points {x,y,z} already in the L2 fit frame (metadata.vc_note "scaled 1/4 ... L2")
    if "control_points" in U:
        pts = np.array([[c["z"], c["y"], c["x"]] for c in U["control_points"]], np.float64)
    else:  # test format: points (z, y, x) at full resolution, coordinate_scale
        pts = np.array(U["points"], np.float64) / float(U.get("coordinate_scale", 1))
    pts = pts[np.argsort(pts[:, 0])]
    def um_yx(zl):  # umbilicus (y, x) in level-2 voxels, linear in z
        return np.stack([np.interp(zl, pts[:, 0], pts[:, 1]), np.interp(zl, pts[:, 0], pts[:, 2])], 1)
    rec = np.concatenate([np.load(f) for f in sorted(Path(proben).glob("teil_*.npy"))]); rec = rec[np.argsort(rec["strahl"], kind="stable")]
    rs = np.ascontiguousarray(rec["strahl"]); grenzen = np.searchsorted(rs, sel); rechts = np.searchsorted(rs, sel, side="right")  # once instead of per ray (a field view would be a copy on every call)
    neu_o, neu_s, neu_off, neu_t, neu_l, neu_seed = [], [], [0], [], [], []; Z = {}
    W2 = []
    for d_ in weitere_ordner:  # S3: further grid offsets, same rays
        r2 = np.concatenate([np.load(f) for f in sorted(Path(d_).glob("teil_*.npy"))]); r2 = r2[np.argsort(r2["strahl"], kind="stable")]; r2s = np.ascontiguousarray(r2["strahl"])
        W2.append((r2, np.searchsorted(r2s, sel), np.searchsorted(r2s, sel, side="right")))
    if modus == "s3" and len(W2) != 3:
        raise SystemExit("S3 braucht 3 weitere Probenordner")
    for i, sid in enumerate(sel):
        r = rec[grenzen[i]:rechts[i]]
        if len(r) == 0:
            continue
        wt_ = [lauf_struktur(r2[l2[i]:h2[i]]) for r2, l2, h2 in W2] if modus == "s3" else None
        st, z = strahl(r, um_yx, a["ray_origin_zyx"][sid].astype(np.float64), a["ray_step_zyx"][sid].astype(np.float64), s4=(modus == "s4"), weitere=wt_)
        for k, v in z.items():
            Z[k] = Z.get(k, 0) + v
        for s in st:
            neu_o.append(a["ray_origin_zyx"][sid]); neu_s.append(a["ray_step_zyx"][sid]); neu_seed.append(a["seed_winding"][sid])
            neu_t.extend(t for t, _ in s); neu_l.extend(l for _, l in s); neu_off.append(neu_off[-1] + len(s))
    # windcon rays: s1/s4 without the band rays, s2 all of them
    weg = np.zeros(len(a["ray_origin_zyx"]), bool)
    if modus in ("s1", "s3", "s4"):
        weg[sel] = True
    keep = np.nonzero(~weg)[0]; off = a["crossing_offsets"]
    wt = np.concatenate([np.zeros(0, np.float32)] + [a["crossing_t"][off[i]:off[i + 1]] for i in keep]); wl = np.concatenate([np.zeros(0, np.int16)] + [a["crossing_level"][off[i]:off[i + 1]] for i in keep])
    woff = np.concatenate([[0], np.cumsum(off[keep + 1] - off[keep])])
    arrays = dict(ray_origin_zyx=np.concatenate([a["ray_origin_zyx"][keep], np.array(neu_o, np.float32).reshape(-1, 3)]).astype(np.float32),
                  ray_step_zyx=np.concatenate([a["ray_step_zyx"][keep], np.array(neu_s, np.float32).reshape(-1, 3)]).astype(np.float32),
                  crossing_offsets=np.concatenate([woff, woff[-1] + np.array(neu_off[1:], np.int64)]).astype(np.int64),
                  crossing_t=np.concatenate([wt, np.array(neu_t, np.float32)]).astype(np.float32),
                  crossing_level=np.concatenate([wl, np.array(neu_l, np.int64)]).astype(np.int16),
                  seed_winding=np.concatenate([a["seed_winding"][keep], np.array(neu_seed, np.int16)]).astype(np.int16))
    kopf = {k: mw[k] for k in ("anchor_sample", "sample_step_voxels", "edge_margin", "edge_trim", "volume", "volume_scale", "core_filter_radius") if k in mw}
    kopf.update(producer=f"P neu konverter.py Modus {modus} (eigener Code, MIT): v3-Kreuzungen auf windcon-Strahlen", v3_zaehler=Z,
                v3_band_strahlen=int(len(sel)), v3_stuecke=int(len(neu_o)), windcon_strahlen_behalten=int(len(keep)), windcon_fingerprint=mw.get("fingerprint"),
                v3_checkpoint_sha256="f4a8747c12cf499ead3cb25ece58ee812b20f88eb102768046b8b601c720e0d9")
    m = speichere(out, arrays, kopf); print({k: m[k] for k in ("num_rays", "num_crossings")}, Z); print("ENDE rc=0")


if __name__ == "__main__":
    main(*sys.argv[1:])

# fibre-fit: automatic fibre traces as constraints for the villa spiral fit

This repo runs one pipeline. It places start points automatically, traces fibres from them with the team's fibre
follower, writes the traces to a VC3D object store, and fits villa's spiral model of the scroll with those traces as
constraints. It then measures what the traces change on **hand-traced fibres the fit never saw**.

Main result, on two scrolls with rules written down before the fits: the team's fibre follower run at confidence **.1**
(more and longer traces than its default .5) improves the fit on both scrolls, on every seed. The share of held-out fibre
length the fit keeps on one winding goes from .103 to .170 on PHerc1451 and from .096 to .129 on PHerc0139. At the default
confidence .5 the traces help on 1451 (+.019) but **hurt** on 0139 (-.040). So the setting matters more than the traces themselves.

**Already have hand traces? Add the automatic ones too.** Hand and automatic .1 traces together beat hand traces alone on both
scrolls, on every seed: .151 to .193 on PHerc1451 and .138 to .151 on PHerc0139 (registered before the fits).

Fitting with the hand-traced fibres themselves gives .151 (1451) and .138 (0139). On 1451 the .1 traces scored above the
hand traces on all seeds; that comparison was not registered, so it is exploratory. The absolute level is still low: in
the crushed core every fit fails, even the one fitted to hand traces (see the images).

![Summary: LEN per seed for every arm on both scrolls](images/summary.png)

## What is measured

- **LEN** = share of the length of held-out hand-traced fibres that the fit keeps within 0.25 winding of the
  fibre's median winding. A fibre lies on one sheet, so a perfect fit keeps all of it on one winding.
- The held-out fibres (**scoring fibres S**, lists in `results/`) are 30 % of the hand-traced fibres inside the fit window,
  picked at random with a fixed seed before any fit was scored. No fit reads them. Fibres used to tune the follower are excluded.
- Each setting is fitted with 3 seeds. An arm counts as better than another only if all 3 of its seeds score above all 3
  seeds of the other (chance 1 in 20). The rules and arms were written down before the fits were scored.

| PHerc1451, 10,000 steps, LEN on 85 held-out fibres | seed 1 | seed 2 | seed 3 | gain over no traces | traces |
|---|---|---|---|---|---|
| T0  no traces                                         | .104 | .103 | .102 | — | — |
| T1  automatic traces, follower at default confidence .5 | .125 | .119 | .123 | +.019 | 2.9 m |
| T1b automatic traces, confidence .3                   | .133 | .138 | .136 | +.032 | 5.2 m |
| T1c automatic traces, confidence .1                   | .172 | .177 | .161 | **+.067** | 10.1 m |
| T2  automatic traces, our own follower                | .128 | .127 | .125 | +.024 | — |
| REF hand-traced fibres (not held out) as constraints  | .150 | .153 | .151 | +.048 | — |
| RT1c hand traces + automatic .1 traces                | .196 | .193 | .191 | **+.090** | — |
| T1d automatic traces, confidence .1, up to 50 mm per direction | .160 | .161 | .158 | +.057 | — |

| PHerc0139, 20,000 steps, LEN on 101 held-out fibres | seed 1 | seed 2 | seed 3 | gain over no traces | traces |
|---|---|---|---|---|---|
| T0  no traces                                         | .098 | .095 | .096 | — | — |
| T1  automatic traces, follower at default confidence .5 | .059 | .056 | .056 | **-.040** | 3.2 m |
| T1b automatic traces, confidence .3                   | .077 | .081 | .077 | -.018 | 6.3 m |
| T1c automatic traces, confidence .1                   | .131 | .127 | .130 | **+.033** | 12.4 m |
| T2  automatic traces, our own follower                | .061 | .062 | .055 | -.037 | 3.5 m |
| REF hand-traced fibres (not held out) as constraints  | .136 | .141 | .137 | +.040 | — |
| RT1c hand traces + automatic .1 traces                | .148 | .155 | .151 | **+.055** | — |

Registered results (each "all 3 seeds above all 3"):
- T1c beats no traces on both scrolls, and beats T1b on both scrolls ("longer traces raise the gain").
- RT1c beats REF on both scrolls: automatic traces add to hand traces.
- T1d (50 mm per direction instead of 25) is undecided against T1c on 1451, with a lower mean. It was not fitted on 0139.
- On 0139, T1, T1b and T2 do **not** beat no traces; they score below it on every seed. T1b beats T1 (registered on 0139).
- On 1451, T1, T1b and T2 beat no traces. T1b against T1 on 1451 and T1c against REF are exploratory.
- Our own follower (T2) does not beat the team's (T1) on either scroll, so we do not claim it.

Why short, high-confidence traces hurt on 0139 is not known. On 1451 every setting gave about the same gain per
metre of trace (+.0065/m); on 0139 the gain per metre went from -.012 (.5) to -.003 (.3) to +.003 (.1).
A follow-up check (`results/diag_traces.txt`) scored each trace set as if it were hand fibres on the no-traces and
hand-trace fits. No set looks off-sheet: every set agrees with those fits at least as well as the held-out hand fibres
do. For pieces of the same length (20 mm or more), the three settings agree alike, so the .5 traces are not worse piece by piece.
0139 traces agree less with the hand-trace fit than 1451 traces at every setting. One untested idea: many short traces
(210 of 265 at .5 are under 20 mm) tie only local pieces, while long traces link distant parts of a sheet.

### Practical finding: run the follower at confidence .1, not .5

On practice start points (on hand-traced fibres, not the scoring fibres), measured 10 mm from the start:

| follower confidence | right, PHerc0139 | right, PHerc1451 | wrong sheet, 0139 / 1451 |
|---|---|---|---|
| .5 (default) | .28 | .32 | .01 / .01 |
| .3           | .57 | .53 | .04 / .04 |
| .1           | .79 | .77 | .16 / .11 |

At .1 the follower goes far more often to 10 mm, at the cost of more wrong-sheet runs. In the fits, the extra length was
worth the extra errors on both scrolls. `pipeline.py` uses .1 by default.

### Corrected (26 Dec 2026): `kfit.data` gave PHerc1451 the wrong direction

Until 26 December `kfit.data` wrote `z_direction_is_top_to_bottom: true` for every scroll. That is right for PHerc0139 and wrong for PHerc1451, whose windings run the other way.
**A fit of PHerc1451 with inputs from this repository is a mirror image and loses windings: if you made one, please download again and refit.** `scrolls.json` now says the direction
of each scroll, and a scroll without it is refused. The results on this page are not affected: those fits were made with `spiral_outward_sense: CW`.

### Withdrawn (23 Dec 2026): our spacing "correction" of 22 Dec was itself wrong

On 22 Dec this page said that the fits above had too few windings. That was our mistake, and the tables above stand as they are.

We had measured the distance between neighbouring sheets along the sheet normal (12.8 level-2 voxels on PHerc1451). The spiral
model counts windings along the radius, at a fixed angle around the umbilicus. Crushed sheets cross the radius at a slant, so
that spacing is larger. Counted at a fixed angle with the team's winding surface model v3, the outer shell sits at winding 75 on
PHerc1451 (18.8 voxels per winding) and at 111 on PHerc0139 (19.5). The fits above start from 18.5 voxels, close to both.
**If you set the winding count of a spiral fit, count at a fixed angle, not along the normal.**

The six extra PHerc1451 fits published on 22 Dec used 119 windings, about 60 % too many. Please do not use them. For the
record, automatic traces scored above no traces there too, on every seed (.125 / .122 / .124 against .078 / .079 / .078).

## Images

One CT slice of each scroll with the fitted sheets of every arm (seed 1). Green points are held-out hand-fibre samples the
fit keeps on one winding, red ones it loses. The share in each panel title is for this one slice only, not the score; the
slice was picked before the .1 traces existed.

![PHerc0139 cross-section, all arms](images/xsec_0139.png)

The PHerc1451 slice lies in the crushed core, where every arm, hand traces included, loses the fibre:

![PHerc1451 cross-section, all arms](images/xsec_1451.png)

Two PHerc0139 regions, picked by rule before viewing: where the .3 traces help most against no traces, and where they hurt
most. Top: CT slice with fitted sheets. Bottom: the fitted sheet through the anchor fibre, flattened. These were made for
the .3 arm, before the .1 arm existed.

![PHerc0139, region where traces help](images/0139_help.png)

![PHerc0139, region where traces hurt](images/0139_hurt.png)

## Use it in your own fit

You do not need the whole pipeline to use the finding.

- **You already trace fibres with villa's follower:** change one number, confidence **0.1** instead of the default 0.5:
  `I.TraceParams.from_policy(I.checkpoint_policy(ckpt, model.cfg, confidence=0.1, n_commit=None, gate=None), ...)`
  (`vesuvius.neural_tracing.tracers.fibers.tracing.inference`, see `kfit/trace.py`). We tested 25 mm per direction
  (1300 grid voxels).
- **You have traces as point lists:** put them in a VC3D object store:
  `python -m kfit.store SCROLL traces.jsonl traces.vcobj --pairs --ingest PATH/vc_object_ingest`
  where each line of `traces.jsonl` is one run, `{"i": k, "base": [[x, y, z], ...]}` in level-0 voxels; with `--pairs`,
  runs 2k and 2k+1 are the two directions from one start point and are joined into one fibre.
- **Fit with them:** give the store to villa's fitter (`fit_spiral.py --object-store traces.vcobj`, fibres on), or use
  `python -m kfit.fit SCROLL traces.vcobj inputs.json OUTDIR --villa PATH/villa --seed 1` for the exact settings used here.
- **Check on your scroll first.** The default .5 made PHerc0139 worse. If you have hand-traced fibres, score a fit with
  and without traces (`pipeline.py ... --compare --hand-store ...`) before trusting the gain.

## Run it

```
python pipeline.py 1451 --villa D:/src/villa --work runs/1451 --conf 0.1 --compare --spacing published \
    --hand-store PHerc1451_fibres.vcobj --held-out results/1451_S.json \
    --ingest D:/src/villa/build/bin/vc_object_ingest.exe
```

The steps are: data (umbilicus + Lasagna normals and sheet density, public bucket), then seeds, trace, store, fit, and
an optional score. Each step skips work already in `--work`, so a stopped run restarts with the same command. Each step
also runs on its own (`python -m kfit.seeds|trace|store|fit|data|winding --help`). Add a scroll by copying an entry in `scrolls.json`.

`--spacing published` reproduces the tables above (18.5 voxels per winding). Leave it out for a new fit: it then starts from the
winding count at a fixed angle.

**With the winding surface model (added 23 Dec).** Add `--winding-model winding_surface_model_v3.pt --villa-wsm PATH/villa` and every fit
also gets the crossings of the team's winding surface model v3 along rays, an outer shell and a winding count measured on your scroll.
The rays and the crossing rule are those of LynnHenry's S4 recipe (`third_party/s4_rays`, MIT), carried over to PHerc1451 and PHerc0139.
`kfit/winding.py` gives exactly the shell, rays and crossings of our own runs on PHerc1451 (1,468,112 crossings, 75 windings at 18.8 voxels).
None of the tables above use it.

**Setup**
- Python with CUDA torch >= 2.12 (tested with torch 2.13 + CUDA 12.6 on one RTX 3090, Windows 11), plus `numpy numcodecs
  urllib3 huggingface_hub`.
- villa at commit `3f7e0de5` (16 Dec 2026). On Windows, apply `patches/villa-3f7e0de5-windows-build.patch`, which changes
  2 lines so the build compiles with MSVC. Build the spiral-fitting native modules (`vc_object_store`, `vc_spiral`, `vc_reader`)
  and the `vc_object_ingest` tool as villa's spiral-fitting README describes. If they are not installed into the environment,
  pass their folder as `--site`.
- Downloads happen when needed: the follower `scrollprize/fiber_tracer_large` (ckpt_030000) and frame model
  `scrollprize/fiber_single_small` from Hugging Face at pinned revisions, plus CT chunks, fibre predictions, Lasagna rows
  and the umbilicus from the public bucket.
- To score, get the hosted store of hand-traced fibres for the scroll (dl.ash2txt.org/other/annotators/fibers_db/).
- Times on one RTX 3090: the follower takes about 22 s per run (one start point, one way, two confidence settings at once); a fit takes 16-45 min (1451, 10k steps) or about 51 min alone, about 3 h with three fits sharing the GPU
  (0139, 20k steps). GPU memory is capped per job (`--trace-gpu-frac`, `--fit-gpu-frac`). The fit runs with a garbage-collection
  stopgap that keeps its memory at a 2-5 GB peak and changes no number (root-cause fix proposed in villa PR #2927).

**Fit settings.** These are the team's PHerc0332 benchmark settings in the same 9.6 um frame. They change only where these
scrolls lack inputs: there are no verified patches, tracks, outer shell or winding rays, so the sheet-density spacing loss
gets its default weight back. The pitch starts at 18.5 level-2 voxels per winding in every arm, close to the count at a fixed
angle (18.8 and 19.5, see the note of 23 Dec above). Patch losses
start at min(2000, steps/5). Without an outer shell the fitter cannot use the winding model, so no arm uses it.

**Checks.** The code here is a cleaned copy of the scripts that produced the results. Before release it reproduced the
0139 start points exactly, the 1451 T1b store (277 fibres, 5.14 m), the fit configurations of the logged runs, and the
seed-1 LEN scores of 1451 T0 / T1b / REF from the original checkpoints.

## Limits

- Absolute levels are low. Even fitted to hand traces, the fit keeps only about 15 % of held-out fibre length on one winding.
  In PHerc1451's crushed core the fitted sheets run 2-3x wider apart than the papyrus.
- The fits allow 82 (PHerc1451) and 122 (PHerc0139) windings; counted at a fixed angle the outer shell sits at 75 and 111.
- Two scrolls and one window each. The fits use no outer shell, no winding model and no patches.
- Our own fibre follower (fibre predictions only, with a stop rule) lost to the team's on practice starts and did not beat
  it in the fits, so it is a negative result. It is not part of the pipeline.
- The best setting (.1) was the third one tried. It was registered before its traces existed, but other scrolls may prefer
  another setting: check on hand fibres first (`--hand-store`).
- 9 (0139) and 11 (1451) of the fibres used for an earlier, unused follower test overlap the scoring fibres. No number here
  uses that test.

## Related work

- villa PR #1932 (closed, unmerged): fibre constraints for the fit, no measured gain reported.
- Qual's Automated Fiber Volume (AFV) catalogue, which can be loaded as fibre input to the fit. hja fitted Paris 4 on
  "fibers + lasagna only" (Nov 2026, Discord) but reported no measured gain.
- villa #3050 (Dec 2026): the winding surface model v3 is trained with automatic horizontal fibre traces. That uses
  automatic traces in training. This repo uses them as fit constraints and measures the gain on held-out hand fibres.
- LynnHenry/rekoj4715, [s4-spiral-fit-PHerc0125](https://huggingface.co/LynnHenry/s4-spiral-fit-PHerc0125) (Dec 2026): crossings from the
  winding surface model v3 as fit input, with an outer shell made from the scan mask. They report more satisfied ATLAS patch area on
  PHerc0125 (about 52-56 % to 66-68 %) and slightly worse fibre agreement. We have not yet tested fibre traces together with that input.
- villa #1815 (FiberMapKollesis): kollesis tags on hand-traced fibres. Janko (2016): how the sheets of a papyrus roll are joined. These are the background of the larger kollesis question this work started from.

## Licence and disclosure

MIT (see LICENSE). Generated with help of [Claude Code](https://claude.com/claude-code) under my direction.

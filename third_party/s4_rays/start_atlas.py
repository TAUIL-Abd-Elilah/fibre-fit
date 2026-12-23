"""atlas test: own launcher script for villa atlas_surface/infer_volume (villa 4aedfb258, #3050, only read/executed).
Like wsm/start_wsm_norm.py: replaces infer_volume.load_atlas_checkpoint with a version using torch.load(weights_only=True), otherwise
the same logic as the villa version (cfg: vit_attention_mode, pooled_phasor_*, decoder_96_only, ct_norm; EMA preferred; strict=True).
The model normalises by itself (ct_norm from cfg, raw data in) -> no WSM_RAW any more. Checkpoint from ATLAS_CKPT (required).
python start_atlas.py --volume Z --out O [further infer_volume arguments]"""
import os, sys
from pathlib import Path

V = Path(__import__("os").environ["VILLA_ATLAS"])
CKPT = os.environ["ATLAS_CKPT"]
sys.path.insert(0, str(V / "dinovol"))
import importlib.util  # noqa: E402
import vesuvius.neural_tracing  # noqa: E402,F401
_WM = V / "vesuvius/src/vesuvius/neural_tracing/winding_models"
_spec = importlib.util.spec_from_file_location("vesuvius.neural_tracing.winding_models", _WM / "__init__.py", submodule_search_locations=[str(_WM)])
_mod = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = _mod; _spec.loader.exec_module(_mod)
import torch  # noqa: E402
from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as IV  # noqa: E402
import dinovol_2  # noqa: E402

assert Path(IV.__file__).is_relative_to(V), IV.__file__
assert Path(dinovol_2.__file__).is_relative_to(V), dinovol_2.__file__


def load_safe(ckpt_path, device, *, use_ema=True, compile_model=False, vit_attention_mode_override=None, ct_norm_override=None):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    cfg = dict(ck.get("cfg", {}))
    attn = str(vit_attention_mode_override) if vit_attention_mode_override is not None else str(cfg.get("vit_attention_mode", "full"))
    ct_norm = str(ct_norm_override) if ct_norm_override is not None else str(cfg.get("ct_norm", "zscore"))
    model = IV.AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
                            pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)), vit_attention_mode=attn,
                            decoder_96_only=bool(cfg.get("decoder_96_only", False)), ct_norm=ct_norm).to(device)
    raw = ck.get("ema_model") if (use_ema and ck.get("ema_model")) else ck.get("model", ck)
    model.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw.items()}, strict=True)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    model.eval()
    if compile_model and device.type == "cuda":
        model = torch.compile(model)
    print(f"ATLAS ckpt {ckpt_path} step {ck.get('step', -1)} ct_norm {ct_norm} attn {attn} (weights_only=True)", flush=True)
    return model, {"step": int(ck.get("step", -1)), "vit_attention_mode": attn, "pooled_phasor_grid": int(cfg.get("pooled_phasor_grid", 0)),
                   "side": int(cfg.get("side", 192)), "ct_norm": ct_norm}


IV.load_atlas_checkpoint = load_safe

if __name__ == "__main__":
    sys.exit(IV.main(["--ckpt", CKPT] + sys.argv[1:]))

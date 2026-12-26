import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scroll(sc, path=None):
    """settings of one scroll from scrolls.json (or the file named by KFIT_SCROLLS)."""
    path = path or os.environ.get('KFIT_SCROLLS') or os.path.join(HERE, 'scrolls.json')
    cfg = json.load(open(path))
    sc = next((k for k, v in cfg.items() if isinstance(v, dict) and v.get('name') == sc), sc)  # 'PHerc1451' is the same as '1451'
    if sc not in cfg:
        raise SystemExit(f'scroll {sc!r} is not in {path}; add an entry like the ones there')
    return cfg[sc]

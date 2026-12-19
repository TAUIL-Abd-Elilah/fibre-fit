import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scroll(sc, path=None):
    """settings of one scroll from scrolls.json (or the file named by KFIT_SCROLLS)."""
    path = path or os.environ.get('KFIT_SCROLLS') or os.path.join(HERE, 'scrolls.json')
    cfg = json.load(open(path))
    if sc not in cfg:
        raise SystemExit(f'scroll {sc!r} is not in {path}; add an entry like the ones there')
    return cfg[sc]

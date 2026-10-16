"""Rerun a past test script without touching deployed configs: any Path.write_text into models/ is redirected to
output/rerun_models/. Does not import ero.config first (scripts set ERO_TRUTH under __main__ before importing it).
    python -m scripts.rerun_guarded <module> [args...]      e.g.  python -m scripts.rerun_guarded scripts.impact_gate
"""
import pathlib
import runpy
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS, ALT = ROOT / "models", ROOT / "output" / "rerun_models"
_write_text = pathlib.Path.write_text


def _guarded(self, *a, **k):
    p = pathlib.Path(self).resolve()
    if MODELS in p.parents:
        ALT.mkdir(parents=True, exist_ok=True)
        print(f"[rerun guard] {p.name} -> {ALT / p.name}", flush=True)
        return _write_text(ALT / p.name, *a, **k)
    return _write_text(self, *a, **k)


if __name__ == "__main__":
    pathlib.Path.write_text = _guarded
    mod, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)

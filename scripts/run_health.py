"""Run health and the approved-release manifest (2026-10-24, audit follow-up).

Manifest: models/MANIFEST.json lists every file of the approved static bundle (all of models/ plus
cloud_state.STATIC_FILES) with its sha256. It is written deliberately at deployment (`write`), never at run time.
`check()` compares the files present now with it: missing, changed and unexpected files are problems. In the cloud
(env ERO_ENFORCE_MANIFEST=1) any problem makes the run INVALID before anything is produced; elsewhere it only warns.

Health: live_archive records each component as ok / failed and collects the v2.0 input warnings; status COMPLETE (all
ok, no warnings), DEGRADED (an optional component failed or a fallback / input warning), INVALID (manifest problem or a
required component failed - the first guess would be missing or wrong). Written to the archive's meta.json ("health")
and to output/live/run_health.json (the latest attempt, also for runs that produced no archive).
    python -m scripts.run_health write     (at deployment, after checking the bundle)
    python -m scripts.run_health check
"""
import datetime as dt
import hashlib
import json
import os
import sys

from ero import config as C

MANIFEST = C.MODELS / "MANIFEST.json"
LATEST = C.OUTPUT / "live" / "run_health.json"
# The Day 1-3 first guess needs these (v1.0 itself is produced before any component; if it fails nothing is archived).
# v1.2 and Days 4-5 only feed the Days 4-5 first guess -> optional: a failure makes the run DEGRADED, not INVALID.
REQUIRED = ("v2.0", "Model B (v2.0 base)")
EXCLUDE = {"MANIFEST.json"}


def _files():
    from scripts.cloud_state import STATIC_FILES
    out = [p for p in C.MODELS.rglob("*") if p.is_file() and p.name not in EXCLUDE and "__pycache__" not in p.parts]
    out += [C.ROOT / f for f in STATIC_FILES if (C.ROOT / f).is_file()]
    return {p.relative_to(C.ROOT).as_posix(): p for p in out}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(note=""):
    files = {k: _sha(p) for k, p in sorted(_files().items())}
    MANIFEST.write_text(json.dumps({"written_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "note": note,
                                    "files": files}, indent=1), encoding="utf-8")
    return len(files)


def check():
    """List of problems (empty = the files match the approved manifest)."""
    if not MANIFEST.exists():
        return ["no models/MANIFEST.json (approved release manifest missing)"]
    want = json.loads(MANIFEST.read_text())["files"]
    have = _files()
    probs = [f"missing: {k}" for k in want if k not in have]
    probs += [f"changed: {k}" for k in want if k in have and _sha(have[k]) != want[k]]
    probs += [f"unexpected: {k}" for k in have if k not in want]
    return probs


def enforce():
    return os.environ.get("ERO_ENFORCE_MANIFEST") == "1"


def status(components, warnings, manifest_problems=()):
    """Required components must be explicitly "ok" (missing or skipped -> INVALID); any other non-ok component, a
    warning or a (non-enforced) manifest problem -> DEGRADED."""
    if manifest_problems and enforce():
        return "INVALID"
    if any(components.get(c) != "ok" for c in REQUIRED):
        return "INVALID"
    if any(v != "ok" and not str(v).startswith("skipped") for v in components.values()) or warnings or manifest_problems:
        return "DEGRADED"
    return "COMPLETE"


def save_latest(init, health):
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(json.dumps({"init": f"{init:%Y%m%d}", "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                  **health}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "write":
        print(f"manifest written: {write(' '.join(sys.argv[2:]))} files")
    else:
        p = check()
        print("manifest OK" if not p else "\n".join(p))

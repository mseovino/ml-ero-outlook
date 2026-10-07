"""Background watchdog for long downloads: exits (which wakes the operator) as soon as something looks wrong.

Checks every INTERVAL seconds:
  * each tracked file set is still growing (stall = no new files for STALL_MIN minutes while incomplete)
  * FAILED lines in the logs are not piling up
  * free disk stays above MIN_FREE_GB
  * the expected download processes are still alive
Exits 0 with "ALL DONE" when every set reaches its target, or 1 with a reason on the first problem.

    python -m scripts.watchdog
"""
import glob
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERVAL = 300
STALL_MIN = 20
MIN_FREE_GB = 160
FAIL_SPIKE = 40  # new FAILED lines within one interval

SETS = {  # name: (glob, target count, command-line marker of the process that fills it)
    "gefs_2026": ("data/gefs/gefs_2026*.npz", 279, "download-gefs"),
    "extras_2026": ("data/gefs/gefsx_2026*.npz", 279, "download-extras"),
    "v3_operational": ("data/gefs/gefs3_202*.npz", 2104, "--source operational"),
    "v3_reforecast": ("data/gefs/gefs3_20[01]*.npz", 3287, "--source reforecast"),
    "stage4": ("data/processed/stage4/st4_*.npz", 8800, "download-stage4"),
}


PROFILES = {
    "ext": {
        "v2_ext": ("data/gefs/gefsextx_202*.npz", 2105, "download-ext"),
        "v3ops_ext": ("data/gefs/gefs3ext_202*.npz", 2104, "--source operational"),
        "v3ref_ext": ("data/gefs/gefs3ext_20[01]*.npz", 3286, "--source reforecast"),
    },
}
if len(sys.argv) > 1:
    SETS = PROFILES[sys.argv[1]]


def count(pattern):
    return len(glob.glob(str(ROOT / pattern)))


def failed_lines():
    n = 0
    for log in glob.glob(str(ROOT / "data" / "*.log")):
        try:
            n += Path(log).read_text(errors="ignore").count("FAILED")
        except OSError:
            pass
    return n


def running_cmdlines():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | % CommandLine"],
                         capture_output=True, text=True).stdout
    return out


def main():
    last = {k: (count(g), time.time()) for k, (g, _, _) in SETS.items()}
    fails = failed_lines()
    while True:
        time.sleep(INTERVAL)
        now = time.time()
        procs = running_cmdlines()
        status, problems, done = [], [], True
        for k, (g, target, marker) in SETS.items():
            n = count(g)
            prev, t = last[k]
            if n > prev:
                last[k] = (n, now)
            complete = n >= target * 0.98
            alive = marker in procs
            done &= complete or not alive
            status.append(f"{k} {n}/{target}{'' if alive else ' (no process)'}")
            if not complete and alive and now - last[k][1] > STALL_MIN * 60:
                problems.append(f"{k} stalled at {n} for {STALL_MIN}+ min")
            if not complete and not alive and n < target * 0.9:
                problems.append(f"{k} process gone at {n}/{target}")
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < MIN_FREE_GB:
            problems.append(f"disk free {free:.0f} GB < {MIN_FREE_GB}")
        f = failed_lines()
        if f - fails > FAIL_SPIKE:
            problems.append(f"{f - fails} new FAILED lines in {INTERVAL // 60} min")
        fails = f
        line = time.strftime("%H:%M ") + " | ".join(status) + f" | free {free:.0f} GB"
        print(line, flush=True)
        if problems:
            print("PROBLEM: " + "; ".join(problems), flush=True)
            sys.exit(1)
        if done:
            print("ALL DONE", flush=True)
            sys.exit(0)


if __name__ == "__main__":
    main()

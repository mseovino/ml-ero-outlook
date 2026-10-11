"""Background watchdog for long downloads: exits (which wakes the operator) as soon as something looks wrong.

Checks every INTERVAL seconds:
  * each tracked file set is still growing (stall = no new files for STALL_MIN minutes while incomplete)
  * FAILED lines in the logs are not piling up, and are not appearing while no new files arrive
  * free disk stays above MIN_FREE_GB
  * the expected download processes are still alive
Exits 0 with "ALL DONE" when every set reaches its target, or 1 with a reason on the first problem.

    python -m scripts.watchdog [profile]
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
FAIL_NO_PROGRESS = 5  # new FAILED lines within one interval while no tracked set grew

SETS = {  # name: (glob, target count, command-line marker of the process that fills it)
    "gefs_2026": ("data/gefs/gefs_2026*.npz", 279, "download-gefs"),
    "extras_2026": ("data/gefs/gefsx_2026*.npz", 279, "download-extras"),
    "v3_operational": ("data/gefs/gefs3_202*.npz", 2104, "--source operational"),
    "v3_reforecast": ("data/gefs/gefs3_20[01]*.npz", 3287, "--source reforecast"),
    "stage4": ("data/processed/stage4/st4_*.npz", 8800, "download-stage4"),
}


PROFILES = {
    "ai": {
        "aigefs": ("data/ai/aigefs_*.npz", 490, "--model aigefs"),
        "aifsens_ep": ("data/ai/aifsens_ep_*.npz", 460, "--model aifsens_ep"),
        "ifsens_ep": ("data/ai/ifsens_ep_*.npz", 1360, "--model ifsens_ep"),
    },
    "12z": {
        "gefs_12z": ("data/gefs/gefs_20[0-9][0-9][0-9][0-9][0-9][0-9]12.npz", 645, "download_12z"),
        "gefs3_12z": ("data/gefs/gefs3_20[0-9][0-9][0-9][0-9][0-9][0-9]12.npz", 645, "download_12z"),
    },
    "ptype": {
        "ptype": ("data/processed/ptype/ptype_20[0-9][0-9][0-9][0-9][0-9][0-9].npz", 2105, "ptype_run"),
    },
    "v2data": {
        "hrrr": ("data/processed/hrrr/hrrr_d1_20[0-9][0-9][0-9][0-9][0-9][0-9].npz", 1851, "hrrr_pull"),
        "aifs_single": ("data/processed/aifs_single/aifs_20[0-9][0-9][0-9][0-9][0-9][0-9].npz", 918, "aifs_pull"),
        "ffg": ("data/processed/ffg/ffg_20[0-9][0-9][0-9][0-9][0-9][0-9].npz", 730, "ffg_download"),
    },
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


def _text(b):
    # PowerShell's *> redirection writes UTF-16; read as UTF-8, "FAILED" would never match
    if b[:2] in (bytes([255, 254]), bytes([254, 255])) or b[1:2] == bytes([0]):
        return b.decode("utf-16", errors="ignore")
    return b.decode("utf-8", errors="ignore")


def failed_lines():
    n = 0
    for log in glob.glob(str(ROOT / "data" / "*.log")):
        try:
            n += _text(Path(log).read_bytes()).count("FAILED")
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
    started = {k: v[0] for k, v in last.items()}  # sets that haven't begun (sequential jobs) aren't "gone"
    fails = failed_lines()
    while True:
        time.sleep(INTERVAL)
        now = time.time()
        procs = running_cmdlines()
        status, problems, done, grew = [], [], True, False
        for k, (g, target, marker) in SETS.items():
            n = count(g)
            prev, t = last[k]
            if n > prev:
                last[k] = (n, now)
                grew = True
            complete = n >= target * 0.98
            alive = marker in procs
            done &= not alive  # done only once the filling process has exited (98% of target is not "done")
            status.append(f"{k} {n}/{target}{'' if alive else ' (no process)'}")
            if not complete and alive and now - last[k][1] > STALL_MIN * 60:
                problems.append(f"{k} stalled at {n} for {STALL_MIN}+ min")
            if not complete and not alive and n < target * 0.9 and n > started[k]:
                problems.append(f"{k} process gone at {n}/{target}")
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < MIN_FREE_GB:
            problems.append(f"disk free {free:.0f} GB < {MIN_FREE_GB}")
        f = failed_lines()
        if f - fails > FAIL_SPIKE:
            problems.append(f"{f - fails} new FAILED lines in {INTERVAL // 60} min")
        elif f - fails >= FAIL_NO_PROGRESS and not grew:
            problems.append(f"{f - fails} new FAILED lines in {INTERVAL // 60} min and no new files")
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

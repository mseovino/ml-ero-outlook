"""Upload a file from the laptop to a release of this (public) repo using git only (the laptop cannot install the
GitHub CLI). Pushes branch upload/<release>-<stamp> = master + the file split into < 100 MB chunks; the workflow
.github/workflows/upload.yml reassembles it, checks the SHA-256, uploads it and deletes the branch.

    python -m scripts.cloud_upload RELEASE FILE        e.g.  static  /path/static.tar.gz
                                                              state   /path/state-20261019T0300Z.tar.gz
    python -m scripts.cloud_upload --delete RELEASE ASSET_NAME   delete one asset from the release
"""
import datetime as dt
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ero import config as C

CHUNK = 90 * 1024 * 1024


def git(*args, cwd=C.ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def delete(release, name):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    branch = f"upload/{release}-delete-{stamp}"
    tmp = Path(tempfile.mkdtemp(prefix="eroup_", dir=Path.home()))
    wt = tmp / "wt"
    git("fetch", "-q", "origin", "master")
    git("worktree", "add", "-q", "--detach", str(wt), "origin/master")
    try:
        (wt / "RELEASE").write_text(release)
        (wt / "NAME").write_text(name)
        (wt / "DELETE").write_text("1")
        git("add", "-f", "RELEASE", "NAME", "DELETE", cwd=wt)
        git("commit", "-q", "-m", f"delete asset {name} from release {release}", cwd=wt)
        git("push", "-q", "origin", f"HEAD:refs/heads/{branch}", cwd=wt)
        print(f"pushed delete request {name} from {release} -> {branch}")
    finally:
        git("worktree", "remove", "--force", str(wt))
        shutil.rmtree(tmp, ignore_errors=True)


def main(release, src):
    src = Path(src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    branch = f"upload/{release}-{stamp}"
    tmp = Path(tempfile.mkdtemp(prefix="eroup_", dir=Path.home()))  # short path (Windows path limit)
    wt = tmp / "wt"
    git("fetch", "-q", "origin", "master")
    git("worktree", "add", "-q", "--detach", str(wt), "origin/master")
    try:
        (wt / "RELEASE").write_text(release)
        (wt / "NAME").write_text(src.name)
        (wt / "SHA256").write_text(sha)
        with open(src, "rb") as f:
            k = 0
            while chunk := f.read(CHUNK):
                (wt / f"part-{k:03d}").write_bytes(chunk)
                k += 1
        git("add", "-f", "RELEASE", "NAME", "SHA256", *[f"part-{i:03d}" for i in range(k)], cwd=wt)
        git("commit", "-q", "-m", f"upload {src.name} to release {release}", cwd=wt)
        git("push", "-q", "origin", f"HEAD:refs/heads/{branch}", cwd=wt)
        print(f"pushed {src.name} ({src.stat().st_size / 1e6:.1f} MB, {k} chunks, sha256 {sha[:12]}) -> {branch}")
    finally:
        git("worktree", "remove", "--force", str(wt))
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1] == "--delete":
        delete(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2])

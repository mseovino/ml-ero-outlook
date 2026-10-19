# Linux wheels of eccodes (eccodeslib) and pyproj bundle clashing native libraries: importing eccodes before pyproj
# segfaults or corrupts memory at exit (GitHub runner, 2026-10-19). Loading pyproj first avoids it. No effect on Windows.
import sys as _sys

if _sys.platform.startswith("linux"):
    import pyproj  # noqa: F401

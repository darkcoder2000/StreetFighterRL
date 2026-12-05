"""Sanity-check a Windows stable-retro wheel.

Checks that every emulator core (DLL + JSON) and the _retro extension are
present, and that no binary depends on MinGW runtime DLLs (needs objdump on PATH).

Usage: python check_wheel.py <wheel>
"""

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

EXPECTED_CORES = [
    "snes9x",
    "genesis_plus_gx",
    "fceumm",
    "stella",
    "gambatte",
    "mgba",
    "mednafen_pce_fast",
    "picodrive",
    "mednafen_saturn",
    "melonds",
    "fbneo",
    "parallel_n64",
]

# DLLs from the MinGW toolchain that would not exist on a user's machine.
FORBIDDEN_DLL = re.compile(r"^(lib(stdc\+\+|gcc_s|winpthread|gomp|ssp|bz2|zip|lzma)[-\w]*|zlib1)\.dll$", re.I)


def main(wheel: str) -> int:
    errors = []
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        binaries = [n for n in names if n.endswith((".dll", ".pyd"))]
        if not any(re.match(r"stable_retro/_retro.*\.pyd$", n) for n in names):
            errors.append("missing stable_retro/_retro*.pyd")
        for core in EXPECTED_CORES:
            for suffix in ("_libretro.dll",):
                if f"stable_retro/cores/{core}{suffix}" not in names:
                    errors.append(f"missing core {core}{suffix}")
            if f"stable_retro/cores/{core}.json" not in names:
                errors.append(f"missing core info {core}.json")
        n_data = sum(1 for n in names if n.startswith("stable_retro/data/"))
        print(f"{len(binaries)} binaries, {n_data} data files")

        objdump = shutil.which("objdump")
        if not objdump:
            errors.append("objdump not found on PATH; cannot check DLL imports")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                for name in sorted(binaries):
                    path = Path(tmp) / Path(name).name
                    path.write_bytes(zf.read(name))
                    out = subprocess.run([objdump, "-p", str(path)], capture_output=True, text=True).stdout
                    deps = re.findall(r"DLL Name:\s*(\S+)", out)
                    bad = [d for d in deps if FORBIDDEN_DLL.match(d)]
                    print(f"  {name}: {', '.join(deps)}")
                    if bad:
                        errors.append(f"{name} depends on MinGW runtime: {', '.join(bad)}")

    for e in errors:
        print("ERROR:", e)
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

#!/usr/bin/env bash
# Build a native Windows wheel of stable-retro with all emulator cores.
#
# Run from an MSYS2 UCRT64 shell (with the Windows PATH inherited so `uv` is found):
#   MSYS2_PATH_TYPE=inherit C:/msys64/usr/bin/bash.exe -lc tools/windows-wheel/build.sh
# Required MSYS2 packages:
#   pacman -S --needed make git patch mingw-w64-ucrt-x86_64-{gcc,cmake,zlib,pkgconf,binutils}
#
# Environment:
#   PYVER   Python version to build for (default 3.12). Uses the uv-managed CPython.
#   JOBS    Parallel make jobs (default: number of CPUs).
#   CLEAN=1 Start from a fresh upstream checkout.
set -euo pipefail

PYVER="${PYVER:-3.12}"
TAG="v1.0.2"
JOBS="${JOBS:-$(nproc)}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/build/stable-retro"
VENV="$ROOT/build/venv-$PYVER"
DIST="$ROOT/dist"
PATCH="$HERE/stable-retro-${TAG#v}-windows.patch"

if [[ "${MSYSTEM:-}" != "UCRT64" ]]; then
  echo "error: run this from an MSYS2 UCRT64 shell (MSYSTEM=UCRT64)" >&2
  exit 1
fi

# 1. Upstream source + Windows patch
if [[ "${CLEAN:-0}" == "1" ]]; then
  rm -rf "$SRC"
fi
if [[ ! -d "$SRC/.git" ]]; then
  # Keep upstream's exact line endings so the patch applies regardless of the
  # user's core.autocrlf setting.
  git clone -c core.autocrlf=false --depth 1 --branch "$TAG" \
    https://github.com/Farama-Foundation/stable-retro.git "$SRC"
fi
if git -C "$SRC" apply --check "$PATCH" 2>/dev/null; then
  git -C "$SRC" apply "$PATCH"
elif git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied"
else
  echo "error: $PATCH does not apply to $SRC (try CLEAN=1)" >&2
  exit 1
fi

# 2. Build environment on the Windows CPython
PYTHON_EXE="$(uv python find "$PYVER")"
if [[ ! -x "$VENV/Scripts/python.exe" ]]; then
  uv venv --python "$PYTHON_EXE" "$(cygpath -w "$VENV")"
fi
PY="$VENV/Scripts/python.exe"
uv pip install --python "$(cygpath -w "$PY")" setuptools wheel build

# 3. Build. BUILD_MANYLINUX prefers static libs and skips the bundled capnproto,
#    like upstream's MinGW Docker recipe. CMake 4 needs the policy floor for
#    third-party projects that still declare cmake_minimum_required < 3.5.
export CMAKE_ARGS="-DBUILD_MANYLINUX=ON -DBUILD_TESTS=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
export MAKEFLAGS="-j$JOBS"
cd "$SRC"
"$PY" setup.py build_ext -j "$JOBS" bdist_wheel --dist-dir "$(cygpath -w "$DIST")"

# 4. Verify the wheel
WHEEL="$(ls -t "$DIST"/stable_retro-*-cp${PYVER/./}-*win_amd64.whl | head -1)"
echo "built: $WHEEL"
"$PY" "$HERE/check_wheel.py" "$(cygpath -w "$WHEEL")"

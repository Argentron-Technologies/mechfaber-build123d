#!/usr/bin/env bash
# Installs what it is given, with the solidcore adapter of the MechFaber.CadKernel release that kernel.txt names, and the
# test tools. The adapter has to come as a finished wheel: a platform without one is an error, not a build.
# The adapter of CadKernel 0.3.9 is version 2.3.9: 2 is the interface's version, and the rest is CadKernel's.
set -euo pipefail
cd "$(dirname "$0")/.."

tag=$(tr -d '[:space:]' < kernel.txt)
uv pip install "$@" "mechfaber-cad-solidcore==2.${tag#v0.}" pytest pytest-xdist \
  --only-binary mechfaber-cad-solidcore \
  --find-links "https://github.com/Argentron-Technologies/MechFaber.CadKernel/releases/expanded_assets/$tag"

#!/usr/bin/env bash
# Every test that needs a kernel, on the packages that are installed.
set -euo pipefail
cd "$(dirname "$0")/.."

python=(uv run --no-project python)
"${python[@]}" .github/readme_example.py
"${python[@]}" -m pytest interface/tests -q
"${python[@]}" -m pytest tests/solidcore -q
"${python[@]}" -m pytest build123d/backend_tests -q

# build123d's own tests read their files relative to its folder. Some are known to fail on solidcore: only a failure
# that is not on the list counts.
(cd build123d && "${python[@]}" -m pytest tests -q -n auto --junitxml=../suite.xml) || true
"${python[@]}" .github/known_failures.py suite.xml

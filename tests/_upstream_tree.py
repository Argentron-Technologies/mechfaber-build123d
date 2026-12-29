"""Where upstream build123d's examples/ and docs/ are (backend fork helper).

Upstream's example tests read ``examples`` and ``docs`` next to ``tests``.
The fork vendors only ``src`` and ``tests``, so they are looked for, in order:

1. next to ``tests`` (as upstream);
2. in ``$BUILD123D_UPSTREAM`` (a folder holding build123d 0.14.0's
   ``examples`` and ``docs``, e.g. a checkout or an extracted archive);
3. the 0.14.0 trees of the ``third_party/build123d`` git checkout of this
   repository (found in any folder above ``tests``, or through git's common
   directory when ``tests`` sits in a worktree elsewhere): the tag
   ``v0.14.0``'s ``examples`` and ``docs`` are extracted once into a cache
   folder (``$BUILD123D_UPSTREAM_CACHE``, else the system temp folder), so
   the tests run against exactly the examples the vendored release shipped,
   whatever the checkout's working tree holds;
4. that checkout's working tree as it is.
"""

import io
import os
import subprocess
import tarfile
import tempfile
from functools import lru_cache
from pathlib import Path

_HERE = Path(os.path.abspath(os.path.dirname(__file__))).parent
_TAG = "v0.14.0"


def _git(repo: Path, *args: str, binary: bool = False):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=600, check=False)
    if p.returncode != 0:
        return None
    return p.stdout if binary else p.stdout.decode().strip()


def _checkouts() -> list:
    """third_party/build123d checkouts above tests, then the one of the main checkout of this repository"""
    out = [p / "third_party" / "build123d" for p in _HERE.parents]
    common = _git(_HERE, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if common:
        out.append(Path(common).parent / "third_party" / "build123d")
    seen, uniq = set(), []
    for p in out:
        if p.is_dir() and p.resolve() not in seen:
            seen.add(p.resolve())
            uniq.append(p)
    return uniq


@lru_cache(maxsize=None)
def _release_trees(repo: Path):
    """A folder with the tag's examples and docs, extracted from the checkout's git (None without the tag)"""
    sha = _git(repo, "rev-parse", "--verify", "--quiet", f"{_TAG}^{{commit}}")
    if not sha:
        return None
    base = Path(os.environ.get("BUILD123D_UPSTREAM_CACHE") or tempfile.gettempdir())
    dest = base / f"build123d-upstream-{_TAG}-{sha[:12]}"
    if (dest / ".complete").exists():
        return dest
    data = _git(repo, "archive", "--format=tar", sha, "examples", "docs", binary=True)
    if not data:
        return None
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=dest.name + ".", dir=base))
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(tmp, filter="data")
    (tmp / ".complete").write_text(sha + "\n")
    try:
        os.replace(tmp, dest)
    except OSError:  # another process got there first
        if not (dest / ".complete").exists():
            return tmp
    return dest


def upstream_root(name: str) -> Path:
    """The folder holding upstream's ``name`` (examples or docs)"""
    candidates = [_HERE]
    if os.environ.get("BUILD123D_UPSTREAM"):
        candidates.append(Path(os.environ["BUILD123D_UPSTREAM"]))
    for root in candidates:
        if (root / name).is_dir():
            return root
    repos = _checkouts()
    for repo in repos:
        trees = _release_trees(repo)
        if trees is not None and (trees / name).is_dir():
            return trees
    for repo in repos:
        if (repo / name).is_dir():
            return repo
    return _HERE

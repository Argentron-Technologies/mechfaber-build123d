"""Compares a run of build123d's own tests (pytest --junitxml) with the list of those known to fail on solidcore.

    python .github/known_failures.py suite.xml            fails on a failure that is not listed
    python .github/known_failures.py suite.xml --write    writes the list again
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

LIST = Path(__file__).with_name("known_failures.txt")


def name(case):
    # "build123d.tests.test_x.TestY" and "tests.test_x.TestY" are the same test, run from two folders
    parts = f"{case.get('classname')}.{case.get('name')}".strip(".").split(".")
    return ".".join(parts[parts.index("tests") + 1:])


cases = list(ET.parse(sys.argv[1]).getroot().iter("testcase"))
ran = {name(c) for c in cases}
failed = {name(c) for c in cases if c.find("failure") is not None or c.find("error") is not None}
if len(ran) < 3000:
    sys.exit(f"Only {len(ran)} tests ran: the run did not finish.")
if "--write" in sys.argv:
    LIST.write_text("\n".join(sorted(failed)) + "\n", encoding="utf-8", newline="\n")
known = set(LIST.read_text(encoding="utf-8").split("\n")) - {""}
print(f"{len(ran)} tests ran, {len(failed)} failed, {len(known)} are known to fail.")
for test in sorted((known & ran) - failed):
    print("passes now, take it off the list:", test)
new = sorted(failed - known)
for test in new:
    print("NEW FAILURE:", test)
sys.exit(1 if new else 0)

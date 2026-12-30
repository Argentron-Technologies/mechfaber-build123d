"""Runs the README's Python example as it is printed there, and checks the part against the volume worked out by hand."""
import math
import os
import re
import tempfile
from pathlib import Path

readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
code = re.search(r"^```python\n(.*?)^```", readme, re.S | re.M)[1].replace("mm³", "mm3")
os.chdir(tempfile.mkdtemp())
example = {}
exec(compile(code, "README.md", "exec"), example)

pi = math.pi
by_hand = (
    80 * 50 * 8 + 80 * 10 * 52                      # base and wall
    + (1 - pi / 4) * 6**2 * 80                      # the fillet between them
    - 2 * (1 - pi / 4) * 24**2 * 10                 # the wall's two round corners
    - 4 * (pi * 2.75**2 * 5 + pi * 5**2 * 3)        # four counterbored holes
    - pi * 11**2 * 10                               # the bearing's bore
)
part = example["part"]
assert part.is_valid
assert math.isclose(part.volume, by_hand, rel_tol=1e-9), (part.volume, by_hand)
back = example["import_step"]("bracket.step")
assert math.isclose(back.volume, by_hand, rel_tol=1e-9), (back.volume, by_hand)
assert Path("bracket.glb").stat().st_size > 0
print("The README's example is right, and its STEP file reads back the same.")

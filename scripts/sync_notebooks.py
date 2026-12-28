"""Refresh embedded Kaggle code while preserving run settings."""
import argparse
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
sources = {p.name: p.read_text() for p in sorted((root / "src/pxp").iterdir())
           if p.suffix in {".py", ".txt", ".yaml"}}
for path in sorted((root / "notebooks").glob("*.ipynb")):
    nb = json.loads(path.read_text())
    cells = nb["cells"]
    before = [c["source"] for c in cells]
    lines = "".join(cells[2]["source"]).splitlines(True)
    index, = [i for i, line in enumerate(lines) if line.startswith("sources = ")]
    if ast.literal_eval(lines[index].split("=", 1)[1].strip()) != sources:
        lines[index] = f"sources = {sources!r}\n"
        cells[2]["source"] = lines
    if path.name == "03_predict.ipynb":
        cells[3]["source"] = ((root / "src/refine.py").read_text() + "\ninstall()\n").splitlines(True)
    for cell in cells[1:]:
        compile("".join(cell["source"]), str(path), "exec")
    if before != [c["source"] for c in cells]:
        if args.check:
            raise SystemExit(f"Outdated notebook: {path.name}")
        path.write_text(json.dumps(nb, indent=1))
    print(path.name)

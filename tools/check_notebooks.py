"""Static checks for the research notebooks (run in CI, no kernel required).

For every ``*.ipynb`` under the given folder:
1. The file is valid nbformat-4 JSON and every cell has a unique ``id``.
2. Outputs are cleared (keeps diffs reviewable and avoids leaking local paths).
3. Every code cell parses as Python once IPython magics (``%pip``, ``!cmd``)
   are blanked out, so syntax errors are caught before anyone opens Colab.
4. The mandatory scientific structure is present in the markdown:
   Question -> Data -> Method -> Evidence -> Uncertainty -> Interpretation -> Limitations.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REQUIRED_SECTIONS = ("question", "method", "evidence", "uncertainty", "interpretation", "limitation")
_MAGIC = re.compile(r"^(\s*)([%!].*)$")


def _strip_magics(src: str) -> str:
    return "\n".join(_MAGIC.sub(r"\1pass  # magic", line) for line in src.splitlines())


def check_notebook(path: Path) -> list[str]:
    problems: list[str] = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{path.name}: invalid JSON ({exc})"]
    if nb.get("nbformat") != 4:
        problems.append(f"{path.name}: nbformat must be 4")

    ids: set[str] = set()
    markdown_text: list[str] = []
    for i, cell in enumerate(nb.get("cells", [])):
        cid = cell.get("id")
        if not cid or cid in ids:
            problems.append(f"{path.name}[{i}]: missing or duplicate cell id {cid!r}")
        ids.add(str(cid))
        src = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            markdown_text.append(src.lower())
        elif cell.get("cell_type") == "code":
            if cell.get("outputs"):
                problems.append(f"{path.name}[{i}]: outputs must be cleared before committing")
            try:
                ast.parse(_strip_magics(src))
            except SyntaxError as exc:
                problems.append(f"{path.name}[{i}]: syntax error line {exc.lineno}: {exc.msg}")

    joined = "\n".join(markdown_text)
    missing = [s for s in REQUIRED_SECTIONS if s not in joined]
    if missing:
        problems.append(f"{path.name}: missing scientific-structure sections {missing}")
    return problems


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else Path("notebooks")
    notebooks = sorted(folder.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found under {folder}")
        return 1
    problems = [p for nb in notebooks for p in check_notebook(nb)]
    for p in problems:
        print(f"ERROR: {p}")
    print(f"Checked {len(notebooks)} notebooks: {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

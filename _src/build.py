"""Generate the notebooks (exercises + solutions) from the files in themes/.

Usage (from the _src folder):
    python build.py verify [theme ...]   # run all solutions, report errors/warnings
    python build.py build  [theme ...]   # write the .ipynb files (without outputs)
    python build.py reset  [theme ...]   # reset ONLY the exercises notebooks (solutions untouched)
"""
import importlib
import sys
import textwrap
import traceback
import warnings
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

THEMES = ["t00_warmup", "t01_basics", "t02_selection", "t03_transform", "t04_cleaning", "t05_groupby", "t06_merge",
          "t07_reshape", "t08_timeseries", "t09_multiindex", "t10_quant", "t11_perf", "t12_mock"]
STARS = {1: "⭐", 2: "⭐⭐", 3: "⭐⭐⭐", 4: "🔥"}
LEVELS = {1: "Warm-up", 2: "Standard", 3: "Advanced", 4: "Hard interview level"}


def ex(level, title, q, a, note=None):
    return dict(level=level, title=title, q=textwrap.dedent(q).strip(), a=textwrap.dedent(a).strip("\n"),
                note=textwrap.dedent(note).strip() if note else None)


def load(name):
    return importlib.import_module(f"themes.{name}")


def verify(names):
    bad = 0
    for name in names:
        m = load(name)
        ns = {}
        try:
            exec(m.SETUP, ns)
        except Exception:
            print(f"[{name}] SETUP FAILED"); traceback.print_exc(); bad += 1; continue
        for i, e in enumerate(m.EX, 1):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    code = compile(e["a"], f"{name}-ex{i}", "exec")
                    import contextlib, io
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(code, ns)
                except Exception as err:
                    bad += 1
                    print(f"[{name}] Ex {i} '{e['title']}' FAILED: {type(err).__name__}: {err}")
                    tb = traceback.extract_tb(sys.exc_info()[2])
                    for fr in tb:
                        if fr.filename.startswith(name):
                            print(f"    line {fr.lineno}: {fr.line}")
                for x in w:
                    print(f"[{name}] Ex {i} WARN {x.category.__name__}: {str(x.message)[:140]}")
        print(f"[{name}] {len(m.EX)} exercises verified")
    print("ERRORS:", bad)
    return bad


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def header(m, solutions):
    kind = "SOLUTIONS" if solutions else "EXERCISES"
    n = len(m.EX)
    cnt = {l: sum(1 for e in m.EX if e["level"] == l) for l in sorted({e["level"] for e in m.EX})}
    legend = " · ".join(f"{STARS[l]} {LEVELS[l]} ({c})" for l, c in cnt.items())
    cells = [md(f"# {m.TITLE} — {kind}\n\n{n} exercises · {legend}\n\n{m.INTRO.strip()}")]
    if not solutions:
        cells[0].source += ("\n\n> 💡 Rules of the game: try **without looking** at the solution, and time yourself "
                            "(⭐ ≈ 1-2 min, ⭐⭐ ≈ 3-5 min, ⭐⭐⭐ ≈ 5-8 min, 🔥 ≈ 10 min). "
                            "Solutions are in the `..._solutions.ipynb` notebook with the same number.")
    cells.append(code(m.SETUP.strip()))
    return cells


def make(m, solutions):
    cells = header(m, solutions)
    lvl = None
    for i, e in enumerate(m.EX, 1):
        if e["level"] != lvl:
            lvl = e["level"]
            cells.append(md(f"---\n## {STARS[lvl]} {LEVELS[lvl]}"))
        cells.append(md(f"### Ex {i} — {STARS[e['level']]} {e['title']}\n\n{e['q']}"))
        if solutions:
            cells.append(code(e["a"]))
            if e["note"]:
                cells.append(md(f"> 📝 **Key takeaway** — {e['note']}"))
        else:
            cells.append(code("# your code here\n"))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def build(names):
    for name in names:
        m = load(name)
        for sol in (False, True):
            suffix = "solutions" if sol else "exercises"
            path = ROOT / f"{m.FILE}_{suffix}.ipynb"
            nbf.write(make(m, sol), path)
        print("written", m.FILE)


def reset(names):
    for name in names:
        m = load(name)
        nbf.write(make(m, False), ROOT / f"{m.FILE}_exercises.ipynb")
        print("reset", m.FILE)


if __name__ == "__main__":
    cmd = sys.argv[1]
    names = sys.argv[2:] or THEMES
    names = [n for t in names for n in THEMES if n.startswith(t)] if sys.argv[2:] else names
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    elif cmd == "build":
        build(names)
    elif cmd == "reset":
        reset(names)

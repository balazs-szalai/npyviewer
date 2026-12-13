"""Using NPY Viewer from a Python script (see Help -> Using NPY Viewer from Python scripts).

Run with the viewer's Python:
    uv run --project C:\\tools\\npyviewer python script_example.py
"""

import numpy as np

import npyviewer as nv

if __name__ == "__main__":  # needed: the helper processes start this script again
    # 1. files: a folder, a glob, a list - loaded in parallel, same-shaped arrays stacked
    s = nv.open(r"D:/data/run*", recursive=True, progress=True)
    print(s)

    # 2. variables, exactly like the plot setup ("file: ..." = an item of the files)
    s.define(f="file: f", r="file: r", T="file: meta / T", run="folder")
    s.define("peak", "f[argmax(abs(r))]")            # per file
    s.define("Z", "fstack(abs(r), by=run)")           # one 2-D map per run

    # 3. results as NumPy
    peaks = s["peak"]                  # one number per file -> array
    maps = s.groups("Z", "run")        # {run: 2-D array}
    print({run: m.shape for run, m in maps.items()})
    print("mean peak:", np.mean(peaks))

    # 4. a figure like in the viewer - then plain matplotlib
    s.set("f", role="x")
    s.set("Z", role="y", subplot="a", heat_y="T")
    s.define("peak_line", "peak", role="y", subplot="a", style="vlines")
    fig = s.figure(layout={"grid": "a", "repeat": {"__all__": {"by": "run", "arrange": "grid"}},
                           "subplots": {"a": {"lines": "y = 1.5 [w:]"}}},
                   size_cm=(25, 15), cmap="magma")
    fig.suptitle("Resonances per run")
    fig.savefig("resonances.png", dpi=200)

    # or a figure saved in the viewer:  fig = s.figure("My saved figure")

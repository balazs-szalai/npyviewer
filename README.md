# NPY Viewer

Double-click a `.npy` / `.npz` file to see what is inside: a tree of nested
dicts, lists and arrays on the left, and Info / Table / Quick plot tabs on the
right for whatever is selected. A Figure tab builds custom multi-subplot,
multi-file plots and heatmaps.

## Setup (once)

```
cd C:\tools\npyviewer
uv sync
```

Ways to start the viewer:

| File | Use |
|---|---|
| `npyviewer-launcher.exe` | **The normal way**: double-click it, use it for the `.npy` association, drop files on it. It has the icon, never shows a console, and runs `launcher\launch.ps1`. That script finds uv (or offers to install it into `.uv\`), runs `uv sync` and starts the viewer. A small startup window shows progress when that takes a while, and closes when the viewer is open. |
| `npyviewer.vbs` | The same without the exe (double-click, shortcut). Windows doesn't accept it in "Open with". |
| `npyviewer-debug.bat` | Runs with a console window, so you can see error messages. |

**`.npy` association:** right-click a `.npy` file → Open with → Choose another app
→ Choose an app on your PC → `npyviewer-launcher.exe` → *Always*. Repeat for
`.npz`. If Windows keeps asking which program to use, double-click
`launcher\fix-npy-association.reg` first. It removes a stale entry shared by all
programs named `npyviewer.exe`, such as `.venv\Scripts\npyviewer.exe`. Never
associate files with something inside `.venv`, because uv may rebuild that folder.

The launcher's source is `launcher\npyviewer-launcher.c` (icon and version info in
`npyviewer-launcher.rc`); the build commands are at the top of the `.c` file.

The Python version is pinned in `.python-version` (3.14). uv installs exactly
that version for the viewer, independent of other Pythons on the computer.
`pyproject.toml` sets `python-preference = "only-managed"`, so uv never picks
up a Python that's already installed. A conda/miniforge Python, for example,
clashes with the PySide6 DLLs.
Edit the file to change it; the next start rebuilds `.venv`.

Press **F1** in the viewer for the built-in user guide.

## Updates on several computers

The program lives in a GitHub repository (named in `launcher/update.json`).
No git is needed:

- **Getting it on a new computer**: on the repository page click
  *Code -> Download ZIP*, unpack it (e.g. to `C:\tools\npyviewer`) and
  double-click `npyviewer-launcher.exe` once (then associate `.npy` with it).
- **Updates**: every start, after the viewer window is open, the launcher asks
  GitHub whether there is a newer version (a few hundred bytes; skipped
  silently when offline). A newer version is downloaded in the background and
  installed at the next start - the status bar then says so. Only changed files
  are replaced; `.venv`, settings and saved figures stay. A file you edited on
  that computer is copied to `launcher/backup/` before it is replaced. Turn it
  off with the environment variable `NPYVIEWER_NO_UPDATE=1`.
- **Publishing a change**: double-click `publish.bat`. It lists what differs
  from GitHub, asks for a short description and uploads the changed files as a
  new version. The first time it asks for a GitHub access token
  (github.com -> Settings -> Developer settings -> Fine-grained tokens; only this
  repository; permission *Contents: Read and write*), stored encrypted for your
  Windows user in `%APPDATA%\npyviewer\github-token.txt`.

## Project layout

```
npyviewer-launcher.exe  launcher with icon, no console (runs launcher/launch.ps1)
npyviewer.vbs           the same as a script
launcher/launch.ps1     finds/installs uv, uv sync, startup window, starts the viewer
launcher/github.ps1     update check / install from GitHub (used by launch and publish)
launcher/publish.ps1    uploads the program files to GitHub (started by publish.bat)
launcher/update.json    which GitHub repository and branch
launcher/npyviewer-launcher.c, .rc   source of the launcher exe
launcher/fix-npy-association.reg     removes a stale "Open with" entry
src/npyviewer/
  app.py              entry point (QApplication, error dialog hook)
  main_window.py      window, toolbar, file loading, drag & drop
  loader.py           np.load wrapper (pickle / mmap / npz handling)
  datapath.py         addressing items in the file by key path
  plotspec.py         plot variables, evaluation, save/restore
  evaluation.py       cached, parallel, batched computation of the variables
  figures.py          saved figures (named snapshots, export/import)
  datasets.py         open files, folder listing
  help/               the user guide (topics in __init__.py, screenshots in images/)
  resources/          icon (npyviewer.ico, icon.png)
  render.py           draws the custom figure (pure matplotlib)
  heatmap_core.py     heatmap drawing, shared with (and copied into) exported scripts
  export.py           writes the figure as a standalone Python script
  expressions.py      expression evaluation + helper functions
  introspect.py       describing arbitrary objects (type, shape, preview, stats)
  settings.py         persistent settings (QSettings)
  settings_dialog.py  settings dialog
  widgets/
    data_tree.py      lazy tree of nested containers
    detail_panel.py   Info / Table / Plot tabs
    array_table.py    table view with slice pickers for N-D arrays
    plot_view.py      quick plot of the selected item
    plot_setup.py     the Plot setup panel
    expression_dialog.py
    figure_view.py    Figure tab: options bar + canvas
    flow_layout.py    layout that wraps the options onto more lines
    help_window.py    the searchable Help window (F1)
    figures_dialog.py "Manage saved figures" window
```

## Opening several files

*Open…* (Ctrl+O) replaces the open files. *Add files…* (Ctrl+Shift+A) and
drag & drop add to them. *Open folder…* (Ctrl+Shift+O) replaces the open
files with every .npy / .npz file in a folder (native dialog). *Add folders…*
(Ctrl+Shift+F) adds the files of one or more folders. Ctrl/Shift-click in its
dialog to choose several. Files are sorted naturally (`run_2` before `run_10`).

If subfolders contain NumPy files too, the viewer asks once for all chosen
folders whether to include them ("only these folders" or "include subfolders"). Hidden folders such as
`.venv` or `.git` are skipped. Dropping a folder onto the window works the
same way. If file names repeat in different folders, all labels show the
path relative to the common folder (e.g. `A/run_0`, `B/run_0`).

Every file is a top-level item in the tree. Its checkbox decides whether the
file is included in the figure. The right-click menu has *Show only this
file*, *Show all files* and *Close file*.

## Custom figures

The **Plot setup** panel under the tree holds a list of variables. Each one is
either an item from the file or a computed expression. Variables refer to key
paths, so they are evaluated for **every included file**. One setup gives
one line per file, or one heatmap row per file.

Roles:

- **X**: the x axis of a column. Each column can have its own X. A column
  without one uses the first X.
- **Y**: drawn in subplot (**Row**, **Col**). Subplots in the same column
  share x. **Style** is *Lines* or *Heatmap*. **Share all x** / **Share all y**
  in the Figure tab give every subplot the same x and/or y range, so zooming
  one zooms all.
- **File value**: a single number per file, e.g. `meta / B_T`. It is used as
  the heatmap's y axis, and lines are coloured by it when a colormap is used.
- **—**: not drawn, but usable in expressions.

**One line from all files:** the Style can also be *Mean of files*, *Mean ±
std of files* (shaded band), *Median of files*, *Min–max of files* (shaded band),
*Sum of files*, or *Mean per file value*. The last one draws one averaged line per
File value, e.g. per temperature.

**Files with different x** (shifted, other ranges or lengths): *Average on* in
the Figure tab chooses one of these:

- *x of first file*: everything is interpolated onto the first file's x.
- *each x grid separately*: files with identical x are averaged together, one
  line per distinct grid.
- *common x (full range)*: a common x as fine as the finest file, over all
  ranges.
- *common x (overlap)*: the same, only where all files have data.
- *x bins*: no interpolation; all points averaged in x bins.

Heatmap: each file is one row (a 2-D array contributes all its rows), x comes
from the column's X, and colour shows the value. Files with different x grids
are fine. The **Style** dropdown chooses the heatmap's y axis:

- *Heatmap (auto)*: the File value variable if there is one, else file names.
- *Heatmap: <variable>*: rows are placed at that variable's value, e.g. a
  temperature stored in the file or an expression like `1/d['meta']['T_K']`.
  The variable must be one number per file. To appear in the list, it must
  have the role File value or —. Right-click it in the tree and choose *Add as
  variable*.
- *Heatmap: file names* / *file #*.

With a value axis, **Heatmap rows** (Figure tab) chooses between *Fill gaps*
(rows stretch to meet their neighbours) and *Equal height* (all rows equally
thick, with empty space where nothing was measured: 1, 2, 10, 11 shows two
pairs with a gap). **log y** gives a logarithmic value axis.

**Same y** decides what happens when several files have the same y value:
*Split row* (default: the strip is shared, so every file stays visible),
*Average* / *Median* (combined into one row; other x grids are interpolated
onto the first file's x), or *First file* / *Last file* (tree order).

The figure options are remembered between sessions.

Adding things:

- In the tree: right-click an item, or select it and press **X** (use as X),
  **P** (new subplot below) or **C** (new column). The menu can also put an
  item into an existing subplot or mark it as the file value.
- *+ Expression…* adds a computed variable, e.g. `r = sqrt(x**2 + y**2)`.
  An expression can use variables above it, top-level keys of the file, `d`
  (the whole file) and every NumPy function. Double-click an expression to
  edit it. Double-click a name to rename it.
- *All in one*, *Stack* and *Side by side* regroup the Y variables quickly.

Figure options: grid, legend, log axes, line style, complex mode, colormap
(+ reverse), robust colour limits (2nd–98th percentile), log colour scale, and
file colours (Auto = colour cycle up to 10 files, colormap above that).

By default the setup is remembered between sessions (Settings). To add your
own functions for expressions, put them in `HELPERS` in
`src/npyviewer/expressions.py`.

## Saved figures

The **Figures** menu, or the *Saved figures* button in the Plot setup header,
saves the current figure under a name: the plot setup *and* the figure
options. *Save figure as…* is Ctrl+Shift+S. Click a name to load it back. If
the current figure isn't saved, loading another one asks first. *Manage saved
figures…* can load, rename and delete figures, and export or import them as
`.npyfig.json` files to keep next to the data or share. Saved figures are
stored with the settings, so they survive restarts.

## Exporting a figure as a Python script

*Export script…* in the Figure tab (or File → Export figure as Python script,
Ctrl+E) saves a standalone `.py` file that redraws the current figure. It does
not need NPY Viewer:

1. `FILES`: the files included in the figure (absolute paths).
2. `compute(d)`: your variables and expressions as plain Python, one line each.
3. The figure: explicit matplotlib calls per subplot (`ax_r1c1`, …),
   written for your current setup: layout, shared x, colours per file,
   heatmaps (with a small `heatmap()` helper), log axes, legends, and the
   figure size you see in the viewer.

It is meant as a starting point for fine-tuning and for data processing that
is specific to one dataset.

## Settings

- **Allow pickle** (also in the toolbar): needed for files holding dicts or
  other Python objects. If it is off, the viewer asks when a file needs it.
- **Memory-map**: open huge plain arrays without reading them all into RAM.
- **Pickle encoding**: use `latin1` for files pickled with Python 2.
- **Max items per tree node** and **float precision**.
- **Parallel computing**: threads computing the plot variables (default: all
  cores). Computed values are cached per file. Changing roles, layout, styles
  or options recomputes nothing, and editing an expression recomputes only it
  and what uses it. Averages over files are also computed in the background,
  split over the threads, and cached. Long computations show a progress bar
  and Cancel in the status bar, and afterwards how many threads were busy on
  average. With many small files, same-shaped arrays are stacked at load
  (one row per file) and element-wise expressions (arithmetic, ufuncs such as
  sqrt/arctan2, where, clip, ...) and functions along the rows (fft, rfft,
  diff, unwrap, sort, cumsum, mean/std/max of a row, y[::n], ...) are computed
  once for all files on the stacked rows; other expressions run per file as
  before.
- **Parallel file loading**: how many files are read at the same time
  (default 8). It's much faster for many small files on network or ssh-mounted
  folders; try 16–32 there.

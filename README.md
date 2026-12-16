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

## Expressions: over all files, your own functions, packages

- **Over all files**: `fmean(y)`, `fmean(y, x)` (common x grid, each file sees
  the result at its own x), `fmean(y, by=T)` (within groups of files with the
  same value), `fstd`, `fmedian`, `fminimum`, `fmaximum`, `fsum`, `fcount`, and
  `fstack(y)` (the files x points array itself) can be used in any expression,
  e.g. `y - fmean(y)`. Results that are the same for all files stay shared when
  chained (`r - 5`) and are drawn once; groups are drawn once per group.
- **Drawing**: long lines are drawn as their per-pixel outline (re-made on
  zoom), many files' lines as one object, thousands of lines by drawing helper
  processes (`rasterize.py`); the figure is built in the
  background with Cancel. Heatmaps on one x grid are drawn as images; big
  heatmaps (or dozens of them) by the drawing helpers in strips.
  The subplot layout is kept after the first draw (zoom / pan redraws skip it),
  view zoom shows the old picture stretched until the new one is drawn, and
  saving redraws the heatmap images at the file's resolution.
  *Heatmap + projections* adds the mean along x above and per row to the right.
- **Free layouts** (Figure -> Layout...): the subplots as a text grid
  (`A A B / C C B`, spans, nested `C = c1 c2`), row heights / column widths,
  per subplot title, labels, ranges, log scales, equal aspect, a second y axis
  and sharing groups. Variables then get a *Subplot* and a *Y axis* instead of
  Row/Col. Stored with the figure options, saved figures and exports.
- **Grouped results**: after `fmean(..., by=...)` later expressions are computed
  once per group (e.g. a fit per group), not per file.
- **Working with groups**: `fstack(y, by=T)` (a group's files stacked),
  `where=` on every f-function (only some files count), `fgroup(T)` (group
  number 0, 1, ...), `fvalues(T)` (sorted distinct values) and
  `gparam("p0", T, default=...)` - a value per group edited in
  Tools -> Group parameters (Ctrl+G), e.g. fit start values. In the plot setup
  the *Files* column splits a Y's subplot into one panel per group or draws it
  only for files where a variable is true.
- **Repeated per group** (Layout... -> Repeat per group): the whole layout - or
  a split subplot (`G = psd fit / resid resid`) - is drawn once for every group
  of files with the same value of a variable (e.g. `run = folder`), side by
  side, below each other or in a grid: the groups outside, the subplots inside;
  each copy shows only its group's files ("subsubplots").
- **Your own functions**: Tools -> User functions edits
  `%APPDATA%\npyviewer\user_functions.py`; its functions, imports (e.g.
  `import scipy.signal as sig`) and constants can be used in every expression.
  `@elementwise` / `@rowwise` (from `npyviewer.user`) let them run for all files
  at once. Exported scripts include it.
- **Packages**: Tools -> Install Python packages installs e.g. scipy into the
  viewer's `.venv` with uv; remembered in `%APPDATA%\npyviewer\packages.txt`
  and reinstalled by the launcher when `.venv` is rebuilt (`uv sync --inexact`
  keeps them).
- **Size, text, overlaps** (Figure tab): *Size* shows the figure at a page size
  (1 / 2 columns, A4 width, slide, poster, custom cm) - what you see is what is
  saved and exported; *Text* (base pt), *Spacing*; a status button measures all
  texts after every drawing and outlines overlaps in red; *Avoid overlaps*
  shortens numbers, thins / rotates crowded ticks, moves 10^n factors into the
  label, shrinks or drops legends that cover the plot, and shrinks text if
  subplots still collide (`textfit.py`). Per subplot: X/Y ticks, X rotation.
  *Size: Auto* grows the figure until the texts fit. *View* - / + (Ctrl+wheel)
  zooms the view of the figure, with scroll bars; matplotlib's own zoom / pan
  stay as they are. Slow redraws (zoom, pan) happen in a background thread.
- **Helper processes** (Settings -> Computing on N cores, default cores - 1;
  the same number of threads and helper processes):
  per-file Python work (fits, loops, plain user functions, once-per-group
  expressions) and loading of many files run in separate processes
  (`procpool.py`, `procload.py`). Data is shared, not copied: stacks and
  results live in shared memory (`shm.py`), helpers read and write them in place.
- **Where the time goes**: hover over the status bar after a computation - it
  lists the parallel CPU time, the single-threaded bookkeeping and how each
  variable was computed (all files at once, along rows, over files, per file).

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
  stacks.py           which values are rows of one stacked array (for batching)
  shm.py              arrays in shared memory (stacks, results) for the helper processes
  procpool.py         helper processes: per-file Python work without the GIL
  procload.py         loading many files in the helper processes, straight into shared stacks
  fileagg.py          fmean & co.: functions over all files
  drawing.py          fast drawing: line outlines, collections, LinesLayer
  rasterize.py        drawing very many lines and big heatmaps in helper processes
  overlays.py         lines over subplots (Layout... -> Lines, styles Vertical / Horizontal lines)
  figserver.py        the figure process (drawing away from the window; events forwarded)
  widgets/remote_canvas.py  the window's side: canvas, toolbar, events to the figure process
  figurework.py       building / drawing a figure (shared by the window and the figure process)
  api.py              using it from Python scripts (npyviewer.open, Session, load_files, ...)
  scriptgen.py        File -> Export as NPY Viewer script (the window's state as an api script)
  layout.py           free subplot layouts (text grid)
  textfit.py          finding and fixing overlapping texts in a drawn figure
  widgets/layout_dialog.py  Figure -> Layout... editor
  widgets/group_params.py   Tools -> Group parameters (gparam values per group)
  userscript.py, user.py   your user_functions.py and its decorators
  widgets/user_dialogs.py  Tools menu: user functions editor, package installer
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
one line per file; a 2-D value (e.g. `fstack(y)`) is drawn as a heatmap.

Roles:

- **X**: the x axis of a column. Each column can have its own X. A column
  without one uses the first X. With a free layout several variables can be X,
  each for one subplot, a set of subplots (*Several subplots…*) or all others.
- **Y**: drawn in subplot (**Row**, **Col**). Subplots in the same column
  share x. **Style**: *Lines / heatmap* (automatic: a heatmap for one 2-D
  array), *Lines* (always; a 2-D array = a line per row), *Heatmap* (always; the
  files' 1-D arrays stacked as rows), with projections, or vertical / horizontal
  lines. **Layer**: drawing order in the subplot (higher on top, e.g. lines
  over a heatmap or the other way round). **Share all x** / **Share all y**
  in the Figure tab give every subplot the same x and/or y range, so zooming
  one zooms all.
- **File value**: a single number per file, e.g. `meta / B_T`. Lines are
  coloured by it when a colormap is used.
- **—**: not drawn, but usable in expressions.

**One line from all files:** averages are expressions - `fmean(y, x)`,
`fmedian`, `fstd`, `fminimum` / `fmaximum`, `fsum`, `fmean(y, x, by=T)` (one
line per value); drawn once. Different x per file: `grid="union"` / `"overlap"`.
(Setups with the former "... of files" styles are converted to these.)

**Where a file is:** every expression can use `file_path`, `folder` (its
folder's name, e.g. one folder per run), `file_name` and `path_parts` - e.g.
`fmean(y, by=folder)`, `folder == "run_3"`, or a layout repeated per group
of `run = folder`.

Heatmap: drawn for one 2-D array, e.g. `fstack(y)` (all files stacked, one row
per file) or any other 2-D result. x comes from the subplot's X (one value per
column); the Style *Heatmap, y = <variable>* places the rows at that variable
(a number per file, or a 1-D array). If the X or y variable is an array per file
that differs between files (or a 2-D array of the map's shape), every point is
drawn at its own x and y - e.g. a frequency sweep with a drifting temperature,
shown over the real frequency and temperature. Large per-point maps are drawn
as block means.

With a value axis, **Heatmap rows** (Figure tab) chooses between *Fill gaps*
(rows stretch to meet their neighbours) and *Equal height* (all rows equally
thick, with empty space where nothing was measured: 1, 2, 10, 11 shows two
pairs with a gap). **log y** gives a logarithmic value axis.

**Same y** decides what happens when several files have the same y value:
*Split row* (default: the strip is shared, so every row stays visible),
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

**Lines over a subplot** (Layout... -> *Lines*): `x = 5; y = 0 [k:];
line(0, 0, 1, 2); slope(0, 1, -2); seg(...); xspan(4, 6)`, with an optional
style `[r--]` and label `"text"`. Values may use variables - one value for the
subplot's files (a gparam, `fmean(f0, by=run)`) gives that value, in each copy
of a repeated layout its group's. The Style *Vertical / Horizontal lines* of a
variable draws a line at each of its values.

**Memory** (Settings): only what the figure uses is computed for all files
(other variables: for the selected file, in the Result column), and
intermediate results are dropped as soon as nothing needs them - only what is
drawn stays in memory. *Keep intermediate results in memory* trades memory for
faster editing. Scripts compute only what is asked for and keep results only
while you hold them.

**Memory limit** (Settings): beyond it, large arrays (loaded data, results)
are files in a spill folder on an SSD, memory-mapped - datasets larger than
the RAM work, without Windows swapping. **File -> Quick look** opens every
n-th file only, for a first look before processing everything. Helper
processes end with the viewer (also when it crashes).

**Figure process:** matplotlib builds and draws the figure in a process of
its own (Settings; default on) - the window never waits, matplotlib's zoom /
pan / keys are forwarded. A layout repeated per group can be drawn as
**separate figures**, in parallel processes (Layout -> Separate figures).
Processes with matplotlib (a few hundred MB each) start only when needed and
end when idle; Settings -> *Figure processes* (default 4) caps them: separate
figures drawn at once and drawing helpers.
**Legends:** Plot setup -> *Legend* (text with {values}, e.g.
`mean, f1 = {f1:g}`; `-` hides), Layout -> *Legend* per subplot (auto / on /
off / outside); Layout -> *Title of the whole block* (with {group}, {n} and
values).

## Using it from Python

The loading, stacking, expressions and figures work without the window:

```python
import npyviewer as nv

if __name__ == "__main__":          # the helper processes start the script again
    s = nv.open(r"D:/data/run*", recursive=True)
    s.define(r="file: resonance / r", T="file: meta / T", g="folder")
    s.define("Z", "fstack(r, by=g)")
    r = s["r"]                      # (files, points), stacked
    maps = s.groups("Z", "g")       # {folder: 2-D array}
    fig = s.figure("Resonances")    # a saved figure, as a matplotlib Figure
    fig.savefig("resonances.pdf")
```

**File -> Export as NPY Viewer script** (Ctrl+Shift+E) writes the window's
state as such a script: the files as they were opened (a folder stays a
folder, recursive if subfolders were included; unticked / closed files become
`s.drop([...])`), the plot setup and the figure - to extend with your own code.
Progress bars in scripts: Settings, `nv.set_progress(False)` or `progress=False`.

**VS Code / Jupyter:** Tools -> *Use in Python scripts & notebooks* shows the
viewer's Python (for *Python: Select Interpreter*) and sets up a Jupyter kernel
*NPY Viewer* with one click - no `sys.path` changes. In another uv project:
`uv add --editable C:\tools\npyviewer`.

Also `s.per_file`, `s.errors`, `s.table` (for pandas), `s.use_figure`, `s.drop`,
`s.export_script`, and the building blocks `nv.find_files`, `nv.load_files`,
`nv.compute`, `nv.draw_figure`, `nv.saved_figures`. Run scripts with the
viewer's Python (`uv run --project C:\tools\npyviewer python script.py`) or
`pip install -e` it elsewhere. Details: Help -> *Using NPY Viewer from Python
scripts*.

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
  cores). Every variable has one result for all loaded files (a stacked array
  where possible); only the current setup is kept. Changing roles, layout,
  styles, options or ticked files recomputes nothing; editing an expression
  recomputes only it and what uses it; added files are computed alone and
  appended. Element-wise expressions and functions along rows (fft, diff,
  mean of a row, ...) run on the stacked arrays in cache-sized blocks over the
  threads, everything else per file. Per expression: *Computation*
  (automatic / per file / all files at once) and *Remember earlier results*.
  Long computations show a progress bar and Cancel; hover over the status bar
  for where the time went.
- **Parallel file loading**: how many files are read at the same time
  (default 8). It's much faster for many small files on network or ssh-mounted
  folders; try 16–32 there.

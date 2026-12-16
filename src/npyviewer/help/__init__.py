"""The built-in user guide: topics shown in the Help window (F1).

Each topic has an id (for links like <a href="topic:heatmaps">), a title,
extra search keywords and an HTML body. Images live in help/images/.
"""

from pathlib import Path

IMAGES = Path(__file__).parent / "images"


def _t(id, title, keywords, html):
    return {"id": id, "title": title, "keywords": keywords, "html": html}


TOPICS = [
_t("start", "Getting started", "overview introduction quick start window layout", """
<h1>Getting started</h1>
<p>NPY Viewer shows what is inside NumPy <code>.npy</code> / <code>.npz</code> files
&ndash; including Python dicts saved with <code>np.save</code> &ndash; and lets you build
figures from one or many files without writing code.</p>
<p><img src="overview.png"></p>
<table class="legend">
<tr><td class="n">1</td><td><b>Toolbar</b> &ndash; open files and folders, reload, allow pickle, settings, help.
  See <a href="topic:open">Opening files</a>.</td></tr>
<tr><td class="n">2</td><td><b>Tree</b> &ndash; every open file and everything inside it. Tick a file to include it
  in the figure; right-click an item to plot it. See <a href="topic:tree">The tree</a>.</td></tr>
<tr><td class="n">3</td><td><b>Plot setup</b> &ndash; the variables of your figure: data from the files and
  computed expressions, each with a role and a place. See <a href="topic:setup">Plot setup</a>.</td></tr>
<tr><td class="n">4</td><td><b>Tabs</b> &ndash; Info / Table / Quick plot show the item selected in the tree;
  <b>Figure</b> shows your custom figure. See <a href="topic:inspect">Inspecting data</a>.</td></tr>
<tr><td class="n">5</td><td><b>Figure options</b> &ndash; grid, legend, log axes, shared axes, colormap, heatmap
  options, export. See <a href="topic:options">Figure options</a>.</td></tr>
</table>
<h2>A typical first session</h2>
<ol>
<li>Double-click a <code>.npy</code> file (or <b>Open&hellip;</b>). If it contains a dict, confirm loading
    it (<a href="topic:pickle">why?</a>).</li>
<li>Expand the file in the tree and click around &ndash; the <b>Info</b> tab describes the selected item.</li>
<li>Select the item for the x axis and press <b>X</b>; select a measured quantity and press <b>P</b>.
    The <b>Figure</b> tab shows the plot.</li>
<li>Need something that is not in the file, like <code>r = sqrt(x**2 + y**2)</code>? Click
    <b>+ Expression&hellip;</b> (<a href="topic:expressions">Expressions</a>).</li>
<li>Open more files of the same kind (<b>Add files&hellip;</b>, <b>Add folders&hellip;</b>) &ndash; the same figure
    is drawn for all of them (<a href="topic:multi">Several files</a>, <a href="topic:heatmaps">Heatmaps</a>).</li>
<li>Happy with it? <b>Export script&hellip;</b> gives you a Python script that draws the same figure
    (<a href="topic:export">Exporting</a>).</li>
</ol>
<p class="tip">The plot setup, settings and figure options are remembered: the next time you open a file
with the same structure, the same figure appears.</p>
"""),

_t("open", "Opening files and folders", "open add folder folders recursive subfolder drag drop reload close natural sort", """
<h1>Opening files and folders</h1>
<table>
<tr><th>Button</th><th>Shortcut</th><th>What it does</th></tr>
<tr><td><b>Open&hellip;</b></td><td>Ctrl+O</td><td>Open one or more files, <i>replacing</i> the open ones.</td></tr>
<tr><td><b>Add files&hellip;</b></td><td>Ctrl+Shift+A</td><td>Add files to the open ones.</td></tr>
<tr><td><b>Open folder&hellip;</b></td><td>Ctrl+Shift+O</td><td>Open all .npy / .npz files of a folder, replacing the open files.</td></tr>
<tr><td><b>Add folders&hellip;</b></td><td>Ctrl+Shift+F</td><td>Add the files of one or more folders
  (Ctrl/Shift-click in the dialog to choose several).</td></tr>
<tr><td><b>Reload</b></td><td>F5</td><td>Read all open files from disk again.</td></tr>
</table>
<p>You can also <b>drag &amp; drop</b> files or folders onto the window (they are added), or start the viewer
with files: double-click a <code>.npy</code> file once the <a href="topic:launch">file association</a> is set up.</p>
<h2>Subfolders</h2>
<p>When a chosen folder has subfolders that contain NumPy files too, you are asked once:</p>
<p><img src="subfolders.png"></p>
<p><b>Only this folder</b> loads just the files directly inside; <b>Include subfolders</b> loads everything
below it. Hidden folders such as <code>.venv</code> or <code>.git</code> are always skipped, and files that are
already open are not loaded twice.</p>
<h2>Speed</h2>
<p>Several files are read at the same time (8 by default), which makes a big difference for many small files on
network or ssh-mounted folders. The number is in <a href="topic:settings">Settings</a> &rarr; <i>Parallel file
loading</i>; the status bar shows how long loading took. The order of the files is not affected.</p>
<p>Folders are listed in the background, with a progress window (<i>Listing files&hellip; 4210 found</i>) that can be
cancelled &ndash; on sshfs or rclone mounts listing alone can take a while, and the window stays usable meanwhile.
Every folder is read only once. With many files (64 or more) the files themselves are loaded by the
<a href="topic:speed">helper processes</a>.</p>
<p class="tip">When <b>Allow pickle</b> is off, files with Python objects are found in a first quick pass and
loaded after you confirm; with <i>Always allow</i> everything is loaded in one pass.</p>
<h2>Order and names</h2>
<p>Files are sorted naturally (<code>run_2</code> before <code>run_10</code>). If the same file name appears in
different folders, every label shows the path relative to the common folder (<code>A/run_0</code>,
<code>B/run_0</code>) &ndash; in the tree, legends and exported scripts.</p>
<h2>Closing</h2>
<p>Right-click a file in the tree &rarr; <b>Close file</b>, or File &rarr; <b>Close all</b>.</p>
"""),

_t("pickle", "Pickle and Python objects", "allow pickle dict security unpickle trust load encoding latin1 python 2", """
<h1>Pickle and Python objects</h1>
<p>Plain arrays are stored in <code>.npy</code> files directly. Anything else &ndash; a <b>dict</b>, a list,
other Python objects &ndash; is stored with Python's <i>pickle</i> format. Loading pickled data can run code
that is embedded in the file, so NumPy refuses it unless <code>allow_pickle=True</code>.</p>
<p>When a file needs pickle, the viewer asks:</p>
<p><img src="pickle.png"></p>
<ul>
<li><b>Load</b> &ndash; load it this time (when opening several files, the answer applies to all of them).</li>
<li><b>Always allow</b> &ndash; switches on <b>Allow pickle</b> in the toolbar permanently.</li>
<li><b>Cancel</b> &ndash; the file is not loaded.</li>
</ul>
<p>You can toggle <b>Allow pickle</b> in the toolbar at any time (the files are reloaded). Only use it for files
you trust &ndash; e.g. your own measurements.</p>
<p class="tip">Files pickled with Python 2 may need <b>Pickle encoding: latin1</b> in
<a href="topic:settings">Settings</a>.</p>
"""),

_t("tree", "The tree", "tree browse columns right click context menu keyboard X P C file value checkbox include", """
<h1>The tree</h1>
<p>Each open file is a top-level item. Expand it to see what is inside: dict keys, list items, the fields of
structured arrays, and object arrays. Columns: <b>Name</b>, <b>Type</b>, <b>Shape</b>, <b>dtype</b> and a
<b>Preview</b> of the values. Large containers are loaded only when you expand them (the limit per node is in
<a href="topic:settings">Settings</a>).</p>
<h2>Including files in the figure</h2>
<p>The checkbox in front of each file decides whether it is drawn in the <b>Figure</b>. Right-click a file for
<b>Show only this file</b>, <b>Show all files</b> and <b>Close file</b>.</p>
<h2>Plotting from the tree</h2>
<p>Right-click any item:</p>
<p><img src="tree_menu.png"></p>
<table>
<tr><th>Menu entry</th><th>Key</th><th>Effect</th></tr>
<tr><td>Use as X axis</td><td><b>X</b></td><td>The item becomes the x axis (of a column, when you have several).</td></tr>
<tr><td>Plot in new subplot below</td><td><b>P</b></td><td>A new subplot under the last one.</td></tr>
<tr><td>Plot in new column</td><td><b>C</b></td><td>A new subplot to the right.</td></tr>
<tr><td>Plot in subplot &rsaquo;</td><td></td><td>Into an existing subplot.</td></tr>
<tr><td>Use as file value</td><td></td><td>A single number per file (e.g. the temperature) &ndash; colours the
  lines by it, see <a href="topic:multi">Several files</a>.</td></tr>
<tr><td>Add as variable</td><td></td><td>Not plotted, but usable in <a href="topic:expressions">expressions</a>.</td></tr>
</table>
<p>The item is referred to by its <i>path of keys</i> (e.g. <code>meta / T_K</code>), so the same variable is
taken from every open file.</p>
"""),

_t("inspect", "Inspecting data: Info, Table, Quick plot", "info table quick plot statistics slice array view nan", """
<h1>Inspecting data</h1>
<p>The first three tabs show the item selected in the tree:</p>
<ul>
<li><b>Info</b> &ndash; type, shape, dtype, size, statistics (min, max, mean, std, number of NaN / Inf) and the
    printed content.</li>
<li><b>Table</b> &ndash; the values as a spreadsheet. For arrays with more than two dimensions, spin boxes choose
    the indices of the leading axes (<code>arr[i, j, :, :]</code>).</li>
<li><b>Quick plot</b> &ndash; a plot against the index: 1-D as a line, 2-D as lines or an image
    (<i>Mode</i>). For anything more, use the <a href="topic:setup">Plot setup</a> and the <b>Figure</b> tab.</li>
</ul>
<p>The <b>Figure</b> tab stays as it is while you click around in the tree.</p>
"""),

_t("setup", "Plot setup: variables and roles", "plot setup variables role x y file value row col style result table rename order legend label name text entry", """
<h1>Plot setup: variables and roles</h1>
<p>The Plot setup panel lists the <b>variables</b> of your figure. A variable is either an item from the files
(<i>file: meta / T_K</i>) or a computed <a href="topic:expressions">expression</a>.</p>
<p><img src="plot_setup.png"></p>
<table>
<tr><th>Column</th><th>Meaning</th></tr>
<tr><td>Name</td><td>Used in expressions and labels. Double-click to rename; expressions that use it are updated.</td></tr>
<tr><td>Definition</td><td>Where it comes from. Double-click an expression to edit it.</td></tr>
<tr><td>Role</td><td><b>X</b> &ndash; x axis of a column &bull; <b>Y</b> &ndash; drawn &bull;
  <b>File value</b> &ndash; one number per file &bull; <b>&mdash;</b> &ndash; only for expressions.</td></tr>
<tr><td>Row, Col</td><td>Which subplot a Y goes to (<a href="topic:layout">Layout</a>); Col also for X.</td></tr>
<tr><td>Style</td><td><b>Lines / heatmap</b> (automatic): one line per file (averages over files are expressions
  like <code>fmean(y, x)</code>, see <a href="topic:multi">Several files</a>), and a <b>heatmap</b> for one 2-D value
  (e.g. <code>fstack(y)</code>). <b>Lines</b>: always lines &ndash; a 2-D array as one line per row.
  <b>Heatmap</b>: always a heatmap &ndash; a 2-D array, or the files' 1-D arrays stacked as its rows; its y
  positions are chosen here too (<i>Heatmap, y = &hellip;</i>, <a href="topic:heatmaps">Heatmaps</a>).
  Also vertical / horizontal lines at values.</td></tr>
<tr><td>Layer</td><td>Drawing order of a Y within its subplot: higher layers on top &ndash; e.g. lines over a heatmap
  (the default anyway) or a heatmap over lines, a fitted curve over the data. <i>auto</i> (all 0): heatmaps below
  lines below vertical / horizontal lines. Only within one y axis: a second y axis (right) is drawn over the
  left one.</td></tr>
<tr><td>Legend</td><td>What a Y's lines are called in the legend (double-click). Empty: automatic
  (for <code>fmean(psd, by=f1)</code>: <i>m, f1 = 145000 (20 files)</i>). A text with <b>{values}</b>: any variable
  with one value for the line's files &ndash; for a line per file that file's values, for a group line the group's:
  <code>mean of psd, f1 = {f1:g} Hz</code>, <code>T = {T:.2f} K</code>, <code>{file}</code>,
  <code>{name} ({n} files)</code>, <code>{auto}</code> (the automatic text). Formats after a colon as in Python
  (<code>:g</code>, <code>:.3f</code>, <code>:.2e</code>). Lines with the same text share one legend entry;
  <code>-</code> leaves the variable out of the legend. On / off / outside per subplot: Layout&hellip; &rarr;
  Legend.</td></tr>
<tr><td>Result</td><td>Shape and dtype for the file selected in the tree, or the error. With several files,
  <i>&#9888; 3/40 files</i> means it failed in 3 files &ndash; hover for details.</td></tr>
</table>
<h2>Buttons</h2>
<ul>
<li><b>+ Selected</b> &ndash; plot the item selected in the tree below the last subplot.</li>
<li><b>+ Expression&hellip;</b> &ndash; add a computed variable.</li>
<li><b>Remove</b>, <b>&#9650;</b> / <b>&#9660;</b> &ndash; remove or reorder (expressions can only use variables
    above them).</li>
<li><b>All in one</b>, <b>Stack</b>, <b>Side by side</b> &ndash; quick layouts for all Y variables.</li>
<li><b>Clear</b> &ndash; start over.</li>
<li><b>Saved figures</b> (header) &ndash; save the current figure under a name or load one
    (<a href="topic:saved">Saved figures</a>).</li>
</ul>
<p class="tip">The plot setup is remembered between sessions (can be switched off in
<a href="topic:settings">Settings</a>).</p>
"""),

_t("expressions", "Expressions (computed variables)", "expression compute formula sqrt numpy function helper movavg db normalize deg d meta derived aggregate fmean scipy user file path folder file_name path_parts run", """
<h1>Expressions</h1>
<p>Click <b>+ Expression&hellip;</b> to compute a variable that is not in the file:</p>
<p><img src="expression.png"></p>
<p>The <b>Result</b> line shows the shape of the result (or the error) while you type. An expression can use:</p>
<ul>
<li><b>variables above it</b> in the Plot setup, by name;</li>
<li><b>top-level keys</b> of the file directly (<code>x</code>, <code>time</code>, &hellip;) if they are valid Python names;</li>
<li><b><code>d</code></b> &ndash; the whole file, e.g. <code>d['meta']['T_K']</code>;</li>
<li><b>where the file is</b>: <code>file_path</code> (the full path), <code>folder</code> (the name of its folder
    &ndash; e.g. one folder per run), <code>file_name</code> (without extension) and <code>path_parts</code> (all
    parts of the path: <code>path_parts[-3]</code> is the folder above the folder). A key of the file with the same
    name wins;</li>
<li><b>every NumPy function</b> without prefix: <code>sqrt, abs, arctan2, unwrap, angle, mean, gradient,
    cumsum, fft.fft, &hellip;</code> and <code>np.&hellip;</code>, <code>pi</code>, <code>e</code>, <code>j</code> (=1j);</li>
<li><b>helpers</b>: <code>movavg(a, n)</code> moving average, <code>db(a)</code> = 20&middot;log10|a|,
    <code>normalize(a)</code> to 0..1, <code>deg(a)</code>, <code>rad(a)</code>;</li>
<li><b>functions over all files</b>: <code>fmean(y)</code>, <code>fmean(y, x)</code>, <code>fstd</code>, &hellip;
    (<a href="topic:overfiles">over all files</a>);</li>
<li><b>your own functions and imports</b> such as scipy (<a href="topic:user">User functions</a>).</li>
</ul>
<h2>Examples</h2>
<table>
<tr><td><code>sqrt(x**2 + y**2)</code></td><td>magnitude of two quadratures</td></tr>
<tr><td><code>deg(unwrap(arctan2(y, x)))</code></td><td>continuous phase in degrees</td></tr>
<tr><td><code>time * 1e3</code></td><td>x axis in ms</td></tr>
<tr><td><code>signal - mean(signal)</code></td><td>remove the offset</td></tr>
<tr><td><code>movavg(r, 50)</code></td><td>smoothed curve</td></tr>
<tr><td><code>d['meta']['T_mK'] * 1e-3</code></td><td>a number from the metadata (e.g. the y positions of a <a href="topic:heatmaps">heatmap</a>)</td></tr>
<tr><td><code>max(abs(fft.rfft(signal)))</code></td><td>one number per file derived from the data</td></tr>
<tr><td><code>signal - fmean(signal)</code></td><td>every file minus the average of all files</td></tr>
<tr><td><code>fmean(signal, by=folder)</code></td><td>the average of every run (folder)</td></tr>
<tr><td><code>folder == "run_3"</code></td><td>true for the files of one run &ndash; for <code>where=</code></td></tr>
<tr><td><code>np.shape(signal) == (10000,)</code></td><td>true for complete files &ndash; leaves out a half-written last
file (<code>where=</code>)</td></tr>
</table>
<p>Expressions are evaluated for every file (many at once where possible, see <a href="topic:speed">Speed</a>).
Your own functions go into <b>Tools &rarr; User functions</b> (<a href="topic:user">User functions</a>).</p>
"""),

_t("layout", "Subplot layout and shared axes", "layout subplot grid row column sharex sharey share all axes zoom same range stack side by side", """
<h1>Subplot layout and shared axes</h1>
<p>Every Y variable has a <b>Row</b> and a <b>Col</b>. Variables with the same row and column share a subplot;
the subplots form a grid.</p>
<p><img src="layout.png"></p>
<ul>
<li>Subplots in the <b>same column share their x axis</b>: zooming in one zooms the others below and above it.</li>
<li>Each column can have <b>its own X</b> (e.g. time traces left, spectra against frequency right). Choose
    <i>Use as X axis for column &rsaquo;</i> in the tree, or set the Col of the X variable. A column without
    its own X uses the first X.</li>
<li><b>P</b> adds a subplot below (in the column you added to last), <b>C</b> starts a new column.</li>
<li><b>All in one</b> / <b>Stack</b> / <b>Side by side</b> rearrange all Y variables at once.</li>
</ul>
<h2>Sharing all axes</h2>
<p>In the Figure tab, <b>Share all x</b> gives every subplot the same x range, and <b>Share all y</b> the same
y range &ndash; zooming or panning in one subplot then moves all of them. Useful when all subplots show the
same kind of quantity; off by default.</p>
<p class="tip">For spans, nested grids, per-subplot titles, ranges and log scales, a second y axis or sharing
groups, use <a href="topic:freelayout">Figure &rarr; Layout&hellip;</a>.</p>
"""),

_t("freelayout", "Free subplot layouts (Layout…)", "layout mosaic grid span nested subplot legend outside block title suptitle separate figures parallel lines overlay vertical horizontal axvline axhline reference line band span several x variables different x axis per subplot title label limits range log aspect equal second y axis twin right axis share sharing group subplots arrangement repeat per group copies subsubplots block template", """
<h1>Free subplot layouts</h1>
<p>Beyond rows and columns: <b>Figure &rarr; Layout&hellip;</b> describes the arrangement as a small text grid.
Every name is one subplot; repeating a name makes it span cells; <code>.</code> leaves a cell empty:</p>
<pre>A A B
A A C
D D D</pre>
<p>A subplot can be split into its own grid with a line <code>name = rows separated by /</code>:</p>
<pre>A B
C C
C = c1 c2 / c3 c3</pre>
<p><b>Row heights</b> and <b>Column widths</b> (e.g. <code>2 1</code>) set the relative sizes of the top grid.
The preview shows the boxes while you type (click one to edit its settings). <b>From Row/Col</b> starts from the
current arrangement; <b>Use Row/Col</b> (an empty grid) goes back to it.</p>
<h2>Variables</h2>
<p>With a free layout the Plot setup shows <b>Subplot</b> and <b>Y axis</b> instead of Row and Col: every Y is put
into a subplot by name, on the <b>left</b> y axis or on a <b>right</b> one with its own scale. <b>Several
variables can be X</b>, each for its own subplots: an X belongs to one subplot, to <i>Several subplots&hellip;</i>
(tick the ones it is for, e.g. A and B with time, C and D with frequency), or to <i>all subplots</i> that have no
X of their own. Making a second variable X keeps the first one (the new X gets the first subplot without an X);
a subplot given to one X is taken away from the others.</p>
<h2>Per subplot</h2>
<table>
<tr><td>Title, X label, Y label</td><td>empty: automatic (the variables' names)</td></tr>
<tr><td>X / Y min and max</td><td>the axis range; empty: automatic</td></tr>
<tr><td>log x, log y, equal</td><td>logarithmic axes; equal scale on x and y</td></tr>
<tr><td>share x, share y</td><td>a group name: subplots with the same name share that axis' range (zooming one zooms
all); <i>Share all x/y</i> in the figure options still shares everything</td></tr>
<tr><td>Right label, min, max, log</td><td>the second y axis</td></tr>
<tr><td>X ticks, Y ticks, X rot</td><td>about how many tick labels; rotation of the x tick labels (see
<a href="topic:options">Figure options</a> &rarr; overlapping labels)</td></tr>
<tr><td>Lines</td><td>lines drawn over the subplot, see below</td></tr>
</table>
<h2>Lines over a subplot</h2>
<p>The <b>Lines</b> column draws reference lines, separated by <code>;</code>:</p>
<table>
<tr><td><code>x = 5</code></td><td>a vertical line; also several: <code>x = [1, 2.5]</code></td></tr>
<tr><td><code>y = 0</code></td><td>a horizontal line</td></tr>
<tr><td><code>line(x0, y0, x1, y1)</code></td><td>an endless straight line through two points</td></tr>
<tr><td><code>slope(x0, y0, m)</code></td><td>an endless line through a point with slope m</td></tr>
<tr><td><code>seg(x0, y0, x1, y1)</code></td><td>a segment between two points</td></tr>
<tr><td><code>xspan(x0, x1)</code>, <code>yspan(y0, y1)</code></td><td>a shaded band</td></tr>
</table>
<p>After an entry, a <b>style</b> in brackets (matplotlib's short format: <code>[r--]</code>, <code>[C2:]</code>,
<code>[k]</code>; default: grey dashed) and a <b>legend label</b> in quotes:
<code>x = f0 [C3--] "resonance"; y = 0 [k:]</code>.</p>
<p>Values can be <b>expressions</b>: numbers, <code>pi</code>, <code>sqrt(2)</code>, &hellip; and the plot
<b>variables</b>. A variable with one value for the subplot's files (a <code>gparam</code>, <code>fmean(f0,
by=run)</code>, a constant) gives that value &ndash; in a layout repeated per group, <i>each copy its own group's
value</i>. A number per file gives a line at every distinct value.</p>
<p class="tip">Data-driven lines can also be a variable of their own: in the Plot setup, Style <b>Vertical
lines</b> / <b>Horizontal lines</b> draws a line across the subplot at each of the variable's values (one per file,
coloured like the file's lines, or one line when all files have the same value).</p>
<h2>Legend per subplot</h2>
<p>The <b>Legend</b> column: <i>auto</i> (as the figure's Legend option: shown when it helps and is not too long),
<i>on</i> (always), <i>off</i>, or <i>outside</i> (right of the plot). What the entries say: Plot setup &rarr;
Legend.</p>
<h2>A title over a whole block</h2>
<p>In the table below the grid, <b>Title of the whole block</b> puts a title over a split subplot
(<code>G = a b / c c</code>) &ndash; over every copy of it if it is repeated &ndash; or, in the
<i>(whole layout)</i> row, over the whole figure (or over every copy of the layout repeated per group). Values work
as in legends: <code>{group}</code> (the copy's group, e.g. <i>f1 = 145000</i>), <code>{n}</code> (its number of
files) and any variable with one value for the copy's files: <code>resonance at {f1/1e3:.1f} kHz ({n} sweeps)</code>.
A copy with a title of its own no longer repeats the group in its subplots' titles.</p>
<h2>Separate figures per group (in parallel)</h2>
<p>For the whole layout repeated per group, <b>Separate figures</b> draws every copy as a figure of its own, side by
side in the window: they are built and drawn in parallel by several figure processes (Settings &rarr; <i>Figure processes</i>, default 4) &ndash; with dozens of copies much faster than one big figure, whose layout gets slow with many subplots. Each
figure has its own zoom and pan; the toolbar's home / back / forward / pan / zoom act on all of them. Not shared
between the copies then: axis ranges and the colour bar (each figure has its own). Saving as PNG / JPEG puts them
together into one picture; PDF / SVG save one file per copy. (Needs Settings &rarr; Draw figures in a separate
process.)</p>
<h2>Repeating the layout for every group of files</h2>
<p>The <b>whole layout</b> can be drawn once <b>per group of files</b>: the groups are the outer structure, and
inside every copy the subplots are arranged as in the grid. In <b>Repeat per group</b> below the grid, choose for
<i>(whole layout)</i> the variable with the group value &ndash; e.g. <code>run = folder</code> for one copy per
measurement folder, or a frequency &ndash; and whether the copies go side by side, below each other or in a
grid. Every copy shows only its group's files, and the top subplots of a copy get the group in their title.</p>
<p>To show only some groups, let the group variable be <code>None</code> for the others, e.g.
<code>run = folder if folder in ("run_1", "run_4") else None</code> (see
<a href="topic:groups">Working with groups</a>).</p>
<p class="tip">Expressions are computed over all ticked files, so for averages or stacks <i>per copy</i> use the
same grouping in them: <code>fmean(y, x, by=run)</code>, <code>fstack(y, by=run)</code> &ndash; then every copy
shows its own group's mean and map.</p>
<p>Only a part of the layout can be repeated too: a split subplot &ndash; a small arrangement of subplots,
copied for every frequency, temperature, &hellip; next to subplots that are not repeated. Example:</p>
<pre>
G
S
G = psd fit / resid resid
</pre>
<p>In <b>Repeat per group</b>, choose for <code>G</code> the variable with the group value (e.g.
<code>freq1_Hz</code>) and how the copies are arranged: <i>side by side</i>, <i>below each other</i> or <i>in a
grid</i> (with a number of columns, 0 = automatic). In the Plot setup put variables into <code>psd</code>,
<code>fit</code> and <code>resid</code> as usual; <code>S</code> (not repeated) shows all files, e.g. a summary.
The top subplots of every copy get the group in their title. The per-subplot settings apply to every copy; sharing
groups work within a copy. Whether the same subplot shares its x / y range across the copies is the figure option
<i>Panels share x / y</i> (heatmaps never share their y this way: their y is a position, and each group usually
covers its own range). Grouped values such as <code>fmean(y, by=freq1_Hz)</code> or a fit per group fit right
in (see <a href="topic:groups">Working with groups of files</a>).</p>
<p>The layout is stored with the figure options: it is remembered, saved with <a href="topic:saved">saved figures</a>,
and exported scripts reproduce it.</p>
"""),

_t("multi", "Several files: per file or averaged", "multiple files overlay compare colours colors colormap legend file colours cycle average mean median std sum min max aggregate combine per file value", """
<h1>Several files</h1>
<p>Variables are defined by key paths and expressions, so they are evaluated for <b>every ticked file</b>. A
setup with <code>time</code> as X and <code>r</code> as Y draws one line of <code>r</code> per file.</p>
<ul>
<li><b>File colours</b> (Figure tab): <i>Cycle</i> uses the standard colours and a legend; <i>Colormap</i>
    colours the files along the chosen colormap and adds a colorbar; <i>Auto</i> uses the cycle up to 10 files
    and the colormap above that.</li>
<li>With a <b>File value</b> (e.g. temperature), the colormap follows that value instead
    of the file number.</li>
<li>When a subplot holds several variables, they get different line styles; colours still mean files.</li>
<li>Untick files in the tree to hide them, or right-click &rarr; <b>Show only this file</b>.</li>
</ul>
<h2>One line from all files: averaging</h2>
<p>With many files, hundreds of lines are hard to read. Averages over files are <b>expressions</b>
(<a href="topic:overfiles">Functions over all files</a>): add e.g. <code>r_mean = fmean(r, x)</code> and plot it
&ndash; it is drawn once, labelled &ldquo;(all files)&rdquo;. Likewise <code>fmedian</code>, <code>fstd</code>,
<code>fminimum</code>/<code>fmaximum</code> (e.g. <code>fmean(r, x) + fstd(r, x)</code> and <code>-</code> for a
&plusmn; std envelope), <code>fsum</code>, and one averaged line per temperature with
<code>fmean(r, x, by=T)</code> (drawn once per group). Files with different x: <code>fmean(r, x, grid="union")</code>
(evenly spaced over all ranges) or <code>grid="overlap"</code> (only where all files have data).</p>
<p class="tip">Setups saved with the former &ldquo;Mean of files&rdquo; &amp; co. styles are converted on loading: the
variable stays (not drawn) and expressions such as <code>r_mean = fmean(r, x)</code> take its place.</p>
<p class="tip">If a variable fails in some files (e.g. a key is missing), the rest is still drawn; the Result
column says <i>&#9888; k/n files</i> and the subplot lists the errors.</p>
"""),

_t("heatmaps", "Heatmaps", "heatmap colormap image rows fstack stack 2d array temperature y axis positions mesh pcolormesh per point coordinates equal height fill gaps same y duplicates average median split robust log colour projections projection tomography marginal", """
<h1>Heatmaps</h1>
<p>A heatmap is drawn for <b>one 2-D array</b>: give a Y variable a 2-D value and the Style <b>Lines / heatmap</b>
(automatic) shows it as a heatmap. The usual source is <code>fstack(y)</code>: all ticked files stacked, one row per
file (<a href="topic:overfiles">Functions over all files</a>). Any other 2-D result works too, and so does the 2-D
array of a single file.</p>
<p>Explicitly: the Style <b>Heatmap</b> always draws a heatmap &ndash; also of a 1-D array per file (e.g.
<code>psd</code> itself): the files are stacked as its rows, as with <code>fstack</code>; for a value per group
(<code>fmean(psd, by=T)</code>) one row per group, at the group's y. The Style <b>Lines</b> always draws lines
&ndash; a 2-D array as one line per row (rows along the X), e.g. <code>fstack(psd)</code> as all the files'
curves, coloured by file.</p>
<h2>Lines over a heatmap</h2>
<p>Put a heatmap and line variables in the same subplot: the lines are drawn over it (e.g. the files' curves, a fit, or a
ridge you computed, in the heatmap's coordinates). The
<b>Layer</b> column of the Plot setup sets what is on top: higher layers over lower ones &ndash; e.g. layer 1 for
the heatmap puts it over the lines. Lines in the same coordinates as the heatmap's x and y land at the right
place. Fixed lines (<code>x = 5</code>, <code>line(...)</code>) are also possible with Layout&hellip; &rarr; Lines.</p>
<p><img src="heatmap.png"></p>
<h2>Where the points go: x and y</h2>
<ul>
<li><b>x</b> comes from the subplot's <b>X</b>, as for lines: one value per column (e.g. the frequency axis every
file shares). Without an X: column numbers.</li>
<li><b>y</b>: Style <b>Heatmap, y = <i>variable</i></b>. A number per file (e.g. the temperature of each file)
gives one y per row; a 1-D array (e.g. <code>fstack(T)</code>) likewise. Without one: row numbers.</li>
<li><b>Every point at its own position</b>: when the X or the y variable is an <b>array per file</b> that differs
between the files (or a 2-D array of the heatmap's shape, e.g. <code>fstack(T_points)</code>), every point is
placed at its own x and y. Example: a resonator measured while sweeping the frequency <i>and</i> drifting in
temperature &ndash; with <code>Z = fstack(response)</code>, X = the frequency of every point, y = the temperature
of every point, the map shows the response over the real frequency and temperature, not over row numbers.
Files with different frequency grids are fine this way.</li>
<li>Very large maps with per-point positions are drawn as block means of at most about 1500 &times; 2000 cells
(more cannot be seen anyway); zoom works as usual.</li>
<li>Groups: <code>fstack(y, by=T)</code> gives one array per group &ndash; repeat the subplot per group
(<a href="topic:groups">Working with groups</a>) to see each.</li>
</ul>
<h2>Heatmap + projections</h2>
<p>The Style <b>Heatmap + projections</b> adds two small plots: above, the mean over the rows along x; to the right,
the mean of every row at its y &ndash; like a tomography image with its projections. (Exported scripts draw the
heatmap without the projections.)</p>
<h2>Rows on a value axis (one y per row)</h2>
<p><img src="heatmap_rows.png"></p>
<ul>
<li><b>Heatmap rows: Fill gaps</b> &ndash; every row stretches to meet its neighbours (left).</li>
<li><b>Heatmap rows: Equal height</b> &ndash; all rows equally thick; gaps where nothing was measured stay
    empty, so values 1, 2, 10, 11 look like what they are (right).</li>
<li><b>log y</b> makes the value axis logarithmic.</li>
</ul>
<h2>Rows with the same y</h2>
<p><b>Same y</b> decides what happens when several rows (files) have the same y value &ndash; e.g. averaging
repeated measurements at one temperature:</p>
<p><img src="same_y.png"></p>
<ul>
<li><b>Split row</b> (default) &ndash; the strip is shared, every file stays visible.</li>
<li><b>Average</b> / <b>Median</b> &ndash; combined into one row (other x grids are interpolated onto the first
    file's x; only files with data at an x count there).</li>
<li><b>First file</b> / <b>Last file</b> &ndash; only that one, in tree order.</li>
</ul>
<h2>Colours</h2>
<p><b>Colormap</b> (any matplotlib colormap, <i>reverse</i> flips it), <b>robust limits</b> (colour range from the
2nd&ndash;98th percentile, ignoring outliers), <b>log colour</b> (logarithmic colour scale). Complex data is
shown according to the complex mode (Abs for <i>Re &amp; Im</i>).</p>
"""),

_t("saved", "Saved figures", "save load figure preset setup snapshot restore keep reuse export import share json manage rename delete", """
<h1>Saved figures</h1>
<p>A saved figure is a named snapshot of everything that defines the figure: the <b>plot setup</b>
(variables, expressions, roles, rows and columns, heatmap choices) and the <b>figure options</b>
(colormap, shared axes, log axes, &hellip;). Save a complicated figure, build something else, and load it back
later with one click.</p>
<p>Use the <b>Figures</b> menu, or the <b>Saved figures</b> button in the Plot setup header:</p>
<p><img src="saved_menu.png"></p>
<ul>
<li><b>Save figure as&hellip;</b> (Ctrl+Shift+S) &ndash; give the current figure a name. Saving a loaded figure again
    suggests its name, so changes are easy to keep.</li>
<li>Click a <b>name</b> to load that figure. The tick shows which saved figure is on screen right now.</li>
<li>If the current figure is not saved, loading another one asks first &ndash; <i>Save it first</i>,
    <i>Load without saving</i> or <i>Cancel</i>.</li>
</ul>
<h2>Managing them</h2>
<p><b>Manage saved figures&hellip;</b> lists all of them with what they show and when they were saved:</p>
<p><img src="saved_dialog.png"></p>
<p><b>Load</b> (or double-click), <b>Rename</b>, <b>Delete</b>, and <b>Export</b> / <b>Import</b>: a figure can be
saved as a small <code>.npyfig.json</code> file &ndash; to keep it next to the data, or to give it to a colleague,
who imports it in their viewer.</p>
<p class="tip">A figure refers to the data by key paths (<code>meta / T_K</code>) and expressions, so it works
for every file with the same structure. Saved figures are stored with the other settings and survive
restarts. To make a figure into a Python script instead, use <a href="topic:export">Export script</a>.</p>
"""),

_t("options", "Figure options", "figure options grid legend log style markers complex colormap toolbar zoom pan save navigation size page cm column slide text font size spacing overlap overlapping labels ticks crowded rotate", """
<h1>Figure options</h1>
<table>
<tr><th>Option</th><th>Effect</th></tr>
<tr><td>Toolbar icons</td><td>matplotlib navigation: home, back/forward, <b>pan</b>, <b>zoom</b> (drag a rectangle),
  subplot spacing, axis settings, <b>save as image</b> (PNG, PDF, SVG, &hellip;).</td></tr>
<tr><td>Grid, Legend</td><td>Grid lines; legends (shown when a subplot has 2&ndash;12 entries).</td></tr>
<tr><td>log x, log y</td><td>Logarithmic axes (log y on a heatmap makes its value axis logarithmic).</td></tr>
<tr><td>Share all x / y</td><td>Same range in every subplot (<a href="topic:layout">Layout</a>).</td></tr>
<tr><td>Lines / Markers</td><td>Line style.</td></tr>
<tr><td>Complex mode</td><td>Complex data as Re &amp; Im (dashed), Abs, Phase, Re or Im.</td></tr>
<tr><td>Colormap, reverse, robust limits, log colour, Heatmap rows, Same y</td><td>See <a href="topic:heatmaps">Heatmaps</a>.</td></tr>
<tr><td>File colours</td><td>See <a href="topic:multi">Several files</a>.</td></tr>
<tr><td>Export script&hellip;</td><td>See <a href="topic:export">Exporting</a>.</td></tr>
<tr><td>Size, Text, Spacing, Avoid overlaps</td><td>See below.</td></tr>
</table>
<p>All options are remembered between sessions.</p>
<h2>Size, text and overlapping labels</h2>
<p>Whether tick labels, titles and colour bars collide depends on the figure's final size &ndash; and the window is
rarely the size the figure is saved at. So:</p>
<ul>
<li><b>Size</b>: <i>Window</i> (as large as the window), <i>Auto (as large as needed)</i> (the size the subplots
naturally want &ndash; about 3.4 &times; 2.8 inches each, at least 6.4 &times; 4.8 for one plot &ndash; grown further
until no text is squeezed, collides or is cut off, without a size limit; shown at that size, 100 px per inch, with
scroll bars, the view zoom shows more of it at once; with separate figures per group each one gets its own size), a page size (1 column 8.6 cm, 2 columns 17.8 cm, A4 width,
slide 16:9, poster panel) or <i>Custom</i> (width &times; height in cm). With a page size the window shows exactly
that page, scaled to fit: text, ticks and spacing look as in the saved image (toolbar &rarr; save) and in the
exported script, which gets the same size.</li>
<li><b>Text</b>: the base text size in pt (tick labels and axis labels; titles and legends scale with it).
<i>auto</i>: matplotlib's 10 pt.</li>
<li><b>Spacing</b>: room between the subplots: Tight, Normal, Loose, Very loose.</li>
<li>The button next to them shows <b>&#10003; texts clear</b> or <b>&#9888; 3 overlaps</b>: after every drawing (and
after zooming) all texts are measured. Overlapping ones are outlined in red (switch that off in the button's menu),
and the menu lists what collides with what &ndash; e.g. <i>title of B / x tick labels of A</i>, tick labels crowding
each other, texts running into another subplot or cut off at the edge, a plot squeezed by its texts, a legend
covering its plot.</li>
<li><b>Avoid overlaps</b> (on by default) fixes the usual cases while drawing (with Size <i>Auto</i> the figure
grows instead of the text getting smaller): crowded tick labels get a shorter
number format (&times;10<sup>n</sup>) and fewer ticks, or are rotated; a &times;10<sup>n</sup> factor that collides
moves into the axis label; a legend that covers its plot gets smaller or is left out; if texts of different subplots
still collide, all text gets a little smaller. The button's menu lists what was done. What is left is shown in red.</li>
<li><b>View</b> &minus; / % / +: zoom the view of the figure (also <b>Ctrl + mouse wheel</b>, around the mouse; click
the % to go back to 100 %); <b>&harr;</b> zooms so that the figure's width fills the window, <b>&varr;</b> its height,
<b>&#x2922;</b> the whole figure &ndash; handy for long or tall figures (Size <i>Auto</i>, separate figures); the
scroll bars and the mouse wheel move around in a large figure, a click on the % goes back to 100 % (fit). The figure
itself keeps its size &ndash; only the view gets closer. matplotlib's own zoom and pan in the toolbar still move the
data inside the plots.</li>
<li>Per subplot (<a href="topic:freelayout">Layout&hellip;</a>): <b>X ticks</b> / <b>Y ticks</b> (about how many tick
labels) and <b>X rot</b> (rotate the x tick labels, e.g. 30). Subplots with these settings are left alone by
<i>Avoid overlaps</i>.</li>
</ul>
"""),

_t("export", "Exporting a figure as a Python script", "export script python reproducible matplotlib code fine tuning savefig standalone user functions fmean", """
<h1>Exporting a figure as a Python script</h1>
<p><b>Export script&hellip;</b> in the Figure tab (or File &rarr; Export figure as Python script, Ctrl+E) saves a
<code>.py</code> file that draws the current figure. It does <b>not</b> need NPY Viewer &ndash; only numpy and
matplotlib &ndash; and is meant as the starting point for fine-tuning and dataset-specific processing.</p>
<p>The script has three parts:</p>
<pre>FILES = [                                  <span class="c"># 1. which files</span>
    r"C:\\data\\run_0.npy",
    ...
]

def compute(d):                            <span class="c"># 2. your variables, one line each</span>
    time = d['time']  # X
    r = sqrt(x**2 + y**2)  # Y
    ...

fig = plt.figure(figsize=(9.6, 6.1), layout="constrained")   <span class="c"># 3. the figure</span>
ax_r1c1 = fig.add_subplot(gs[0, 0])
for i, v in enumerate(data):
    ax_r1c1.plot(v['time'], v['r'], color=colors[i], label=labels[i])
...</pre>
<p>It reproduces the layout and shared axes, colours per file, colormaps and colorbars, heatmaps (with the
viewer's own <code>heatmap()</code> function copied in), log axes, legends and the figure size you see.
Axis names are readable: <code>ax_r2c1</code> is row 2, column 1.</p>
<p>Your <a href="topic:user">user functions</a> are copied into the script when an expression uses them, and
<a href="topic:overfiles">fmean &amp; co.</a> work there as well (the script then runs <code>compute()</code> over all
files a few times: first to collect the values, then with the averages).</p>
"""),

_t("speed", "Speed and large datasets", "performance speed fast slow memory out of memory limit spill swap ssd quick look every nth lazy intermediate cache caching parallel threads cores progress cancel large big gigabyte compute recompute many small files batch stacked element-wise processes multiprocessing helper shared memory gil", """
<h1>Speed and large datasets</h1>
<h2>One result per variable, only what changed is computed</h2>
<p>Every variable has <b>one result for all loaded files</b>: a stacked array with one row per file where the files
allow it (otherwise one value per file). Only the <b>current</b> setup is kept &ndash; with large data, keeping old
versions would soon fill the memory. What is computed after a change:</p>
<table>
<tr><th>You change</th><th>Computed</th></tr>
<tr><td>a role, row/column, style, figure option, the selected file</td><td>nothing</td></tr>
<tr><td>an expression</td><td>that expression and the expressions that use it (the old results are freed)</td></tr>
<tr><td>a variable's name</td><td>nothing (expressions that use it are renamed too)</td></tr>
<tr><td>which files are ticked</td><td>nothing &ndash; all loaded files are computed, ticking only selects them
(only <a href="topic:overfiles">fmean &amp; co.</a> are recomputed: they depend on the ticked files)</td></tr>
<tr><td>Add files / Add folders</td><td>only the new files, appended to the results</td></tr>
<tr><td>Reload (F5), Open, closing files</td><td>everything (the data may have changed)</td></tr>
</table>
<h2>Per expression: how it is computed, and remembering</h2>
<p>In the expression dialog (<b>+ Expression&hellip;</b>, or double-click an expression):</p>
<ul>
<li><b>Computation: Automatic</b> (default) &ndash; element-wise expressions and functions along rows run for all
files at once, everything else per file (always correct). <b>Per file</b> forces the latter.
<b>All files at once (as written)</b> evaluates the expression once on the stacked data: every file is a row,
per-file numbers are a column of shape (files, 1), and the result must keep one row per file &ndash; e.g.
<code>y - y.mean(axis=-1, keepdims=True)</code>. Useful for functions the viewer does not recognise but that work
along the last axis.</li>
<li><b>Remember earlier results</b> &ndash; for expensive expressions: their results for earlier versions are kept,
so changing a parameter back is instant. Costs memory (at most 24 earlier results are kept).</li>
</ul>
<h2>Many cores</h2>
<p>Files &ndash; and, within a file, expressions that do not depend on each other &ndash; are computed at the same
time by a pool of threads (<a href="topic:settings">Settings</a> &rarr; <i>Computing on</i> N cores, default
<i>auto</i>: all cores but one). Threads share the data without copying it, and NumPy works outside Python's interpreter lock during
heavy operations, so large arrays really use the cores. Very cheap operations on small arrays gain less.</p>
<h2>Helper processes: Python work on all cores</h2>
<p>Work that is Python rather than NumPy &ndash; an expression computed file by file (a fit per file, a loop, a
comprehension, a user function without <code>@elementwise</code>/<code>@rowwise</code>), or once per group &ndash;
holds Python's interpreter lock, so threads can only take turns. For that NPY Viewer starts <b>helper
processes</b>, each with its own Python &ndash; as many as threads (the same setting, <i>Computing on</i> N cores;
1 core: no helper processes). They start in the background when the viewer opens.</p>
<ul>
<li>The data is not copied to them: the stacked file data and the results of batched expressions live in
<b>shared memory</b>, and a helper reads its rows in place. Results of the same shape are written by the helpers
straight into one shared result array.</li>
<li>The viewer first computes one file itself to see what it costs; cheap expressions stay in threads (sending them
would cost more than it saves). Files go in chunks to whichever helper is free; when all are busy, the threads
compute chunks themselves.</li>
<li><b>Loading</b> many files (64 or more) also happens in the helpers: each reads a share of the files, and their
same-shaped arrays are copied straight into the shared stacks &ndash; unpickling thousands of dict files no longer
waits for one core.</li>
<li>Hover over the status bar after a computation: <i>per file, in helper processes</i> shows where it ran, and the
CPU time includes the helpers. If a helper fails (e.g. a crash in your own code), its chunk is computed in the
viewer itself and a new helper is started.</li>
<li>Your <a href="topic:user">user functions</a> are loaded in the helpers too (and again when you change them).</li>
</ul>
<h2>Many small files</h2>
<p>With thousands of small files, each single computation takes only microseconds, and Python's own per-file
work would dominate (no number of threads helps with that). So:</p>
<ul>
<li><b>When loading</b>, arrays found under the same key with the same shape and type in several files are stored
together, one row per file. Every file still sees its own array; nothing about the data changes, and it uses no
extra memory. (Not done for memory-mapped files.)</li>
<li><b>Element-wise expressions</b> are computed <b>once for all files</b> on those stacked rows, split over
the threads: arithmetic (<code>+ - * / ** //</code>), comparisons, <code>&amp; | ~</code>,
<code>.real</code>/<code>.imag</code> and NumPy functions that work point by point &ndash; <code>sqrt</code>,
<code>exp</code>, <code>log</code>, <code>sin</code>, <code>arctan2</code>, <code>abs</code>, <code>where</code>,
<code>clip</code>, <code>angle</code>, <code>round</code>, <code>db</code>, <code>deg</code>, &hellip;
For example <code>sqrt(x**2 + y**2)</code> or <code>where(T &gt; 1, r, nan) * gain</code>.
Single numbers from the files (e.g. a temperature) can take part.</li>
<li><b>Functions along a row</b> are computed for all files at once too, if every file has a 1-D array (of the
same length) there: <code>fft.fft</code>, <code>fft.rfft</code>, <code>fft.irfft</code>, <code>fft.fftshift</code>,
<code>diff</code>, <code>unwrap</code>, <code>sort</code>, <code>cumsum</code>, <code>roll</code>, <code>flip</code>,
<code>normalize</code>, one number per file such as <code>mean(y)</code>, <code>std(y, ddof=1)</code>,
<code>y.max()</code>, <code>argmax(y)</code>, <code>median(y)</code>, and picking points: <code>y[::10]</code>,
<code>y[-1]</code>. Example: <code>abs(fft.rfft(y - mean(y)))**2</code>. These are cut only between files, never
inside one.</li>
<li>The work is cut into small blocks of about half a million values (at least about four per thread), handed to
whichever thread is free and written into one result array. Small blocks keep intermediate results in the
processor's cache, and a single very large file is split along its points, so it uses all threads too.</li>
<li>The viewer remembers which values are rows of one stacked array, so a chain of batched expressions goes from
stacked array to stacked array without looking at every file in between.</li>
<li>Your own functions can take part: mark them <code>@elementwise</code> or <code>@rowwise</code>
(<a href="topic:user">User functions</a>).</li>
<li>Everything else (<code>movavg</code>, <code>convolve</code>, indexing with a variable, <code>d['a']</code>,
arrays of different lengths, &hellip;) is computed file by file, exactly as before. The results are the
same either way.</li>
</ul>
<h2>Progress</h2>
<p>Computations that take longer than a moment run in the background: the window stays usable and the status
bar shows <i>Computing 37 / 120</i> with a <b>Cancel</b> button (the figure then keeps its previous state).
Afterwards the status bar says how long it took and <b>how many threads were busy on average</b> &ndash; close
to 1 means the work could not be spread (e.g. one long chain of expressions, or Python-level work that holds
the interpreter lock). <b>Hover over the status bar</b> for the details of the last computation: the parallel
CPU time, the single-threaded bookkeeping, and for every variable <i>how</i> it was computed (all files at once
element-wise, along rows, over all files, or per file) &ndash; the place to look when something is slower than
expected. If you
change something meanwhile, the outdated computation stops and the new one starts &ndash; values that were already
finished are kept and not computed again.</p>
<h2>Drawing in a process of its own</h2>
<p>By default (Settings &rarr; <i>Draw figures in a separate process</i>) matplotlib builds and draws the figure in
a <b>figure process</b>: the window never waits for it, not even for a figure that takes minutes &ndash; the plot
setup, the Layout window and everything else keep reacting. The window only shows the picture the process sends
(zooming the view stretches the last one until the new one arrives) and passes on the mouse and keyboard, so
matplotlib's zoom, pan, home, back, forward and keys (h, p, o, c, v, g, l, &hellip;) work as before. The data is not
copied to it: the stacked arrays are in shared memory. A layout repeated per group can also be drawn as
<b>separate figures</b>, in several such processes at once (Layout&hellip; &rarr; Separate figures). The toolbar's
<i>Configure subplots</i> and <i>Edit axes</i> dialogs of matplotlib are not available this way (Layout&hellip; and
the figure options do that); switching the setting off brings them back (after a restart).</p>
<h2>Figure processes and memory</h2>
<p>Every process with matplotlib &ndash; a figure process, or a helper drawing images of heatmaps and very many
lines &ndash; needs a few hundred MB of memory, even with little data. So they start <b>only when needed</b> (the
first figure process at the first plot, the drawing helpers at the first figure that needs them; that first figure
takes a moment longer), and end again when unused: drawing helpers after two idle minutes, the extra figure
processes of separate figures two minutes after going back to a single figure. How many there are at most is
one setting, <a href="topic:settings">Settings</a> &rarr; <i>Figure processes</i> (default 4): it is the number of
separate figures drawn at the same time, and the number of drawing helpers. Many plots (dozens of separate
figures): more; few plots of big data: fewer, which leaves the memory to the data. It is independent of
<i>Computing on</i> N cores (computing the variables).</p>
<h2>Memory: only what the figure needs</h2>
<p>With many files every variable is a big array, so by default (Settings &rarr; Memory):</p>
<ul>
<li><b>Only what the figure uses is computed</b> for all files: X, Y, the file value, heatmap y, split / only,
the Repeat-per-group variable, names in Lines &ndash; and whatever these use. Other variables are computed for the
selected file only; their Result shows that value (or <i>(not used by the figure)</i> for ones that take all
files, like <code>fmean</code>).</li>
<li><b>Intermediate results are not kept</b>: <code>a = y*2</code> used only by <code>b = a - fmean(a)</code> is
dropped as soon as <code>b</code> is computed (also <code>fmean</code>'s inputs). Only what is drawn stays in
memory; the peak is lower too, since each intermediate is freed as soon as the next steps have it. Changing
<code>b</code> computes <code>a</code> again &ndash; with all cores that is usually quicker than running out of
memory. Turn on <i>Keep intermediate results in memory</i> when you edit a long chain and have the memory.</li>
<li>The file data itself (items of the files) is always kept &ndash; it is the loaded data.</li>
</ul>
<h2>Memory limit: datasets larger than the RAM</h2>
<p><b>Settings &rarr; Memory limit</b> (default: no limit). When the viewer's large arrays &ndash; the loaded
data's stacks and the results &ndash; reach the limit, further ones are made as files in the <b>spill folder</b>
(choose a fast SSD; default: the system's temporary folder) and mapped into memory. Everything works as before,
also in the helper processes; the operating system keeps the parts in use in RAM and the rest in the file. That is
much faster than Windows swapping (which writes everything, also what is used again soon), and a dataset larger
than the RAM can be opened and computed. The status bar shows how much is in the spill folder. The files are
deleted when no longer needed (or, after a crash, at the next start). Choose the limit below the RAM you can give
the viewer, e.g. 20 GB of 32 GB: the rest is needed for the program, the figure and temporary values.</p>
<p>With many files, loading in the helper processes (the default with many cores) puts every file straight into
those arrays, so even loading stays within the limit.</p>
<h2>Quick look: every n-th file</h2>
<p><b>File &rarr; Quick look</b> opens only every 2nd, 5th, 10th, &hellip; file of what you open &ndash; folders and
file lists &ndash; for a first look at a big dataset: set up the figure on a tenth of the files, then switch back
to <i>All files</i> (the same folders are opened again, completely). The title and status bar say when a quick look
is on, and an exported NPY Viewer script keeps it (<code>every=10</code>; remove it for all files).</p>
<h2>Closing</h2>
<p>When the viewer closes, its helper processes are ended at once &ndash; also busy ones; if the viewer itself is
killed or crashes, they notice within half a second and end themselves.</p>
<p>In scripts, a <code>Session</code> computes only what you ask for and keeps results only while you hold them:
<code>r = s["r"]</code> stays (and is used again by later steps); results nobody holds are freed and computed
again when needed (<code>nv.open(..., keep_intermediates=True)</code> keeps everything).</p>
<h2>Drawing the figure</h2>
<ul>
<li><b>Long lines</b> are drawn as their outline per pixel column (from the lowest to the highest point in it):
on screen that looks exactly like the full line, but is many times faster. Zooming in shows more detail, down to
the real points.</li>
<li><b>Many files' lines</b> of a variable are drawn as one object; with very many (thousands of lines), they are
drawn by <b>drawing helper processes</b> (<i>Drawing 13000 lines in 4 processes&hellip; Cancel</i>;
how many: Settings &rarr; <i>Figure processes</i>) and shown as
one image in the live figure, drawn again after zooming, panning or resizing. The window stays usable meanwhile.</li>
<li><b>Heatmaps</b> whose rows share one x grid are drawn as an image (fast at any size). Big heatmaps
(and many of them, e.g. one per group) are drawn by these <b>drawing helpers</b>, each split into strips,
only at the resolution the plot has on screen (<i>Drawing heatmaps in 4 processes&hellip;</i>), and drawn
again after zooming or panning. Saving with the toolbar draws them again at the saved file's resolution.</li>
<li><b>The subplots' places are kept</b> after the figure is laid out: redraws after zooming, panning or new
images skip matplotlib's layout, often the slowest part with dozens of subplots. Changing the figure's size
lays it out again. Colour bars of heatmaps are placed beside their plot (not part of the layout).</li>
<li><b>Zooming the view</b> (Ctrl+wheel, &minus; / +) or resizing a slow figure shows the previous picture
stretched at once, until the real drawing at the new size is done.</li>
<li>The figure is built and drawn <b>in the background</b>: until it is ready the previous picture stays, and slow
figures show <i>Drawing the figure&hellip; Cancel</i>.</li>
</ul>
"""),

_t("overfiles", "Functions over all files: fmean, fstd, ...", "fmean fstd fmedian fminimum fmaximum fsum fcount fstack by group groupby stacked array average mean over files subtract background reference variable aggregate expression", """
<h1>Functions over all files</h1>
<p>Averages over files can also be <b>variables</b>, usable in other expressions and plotted like any other:</p>
<table>
<tr><th>Expression</th><th>Gives</th></tr>
<tr><td><code>fmean(y)</code></td><td>the mean of <code>y</code> over all files in the figure, point by point (the files
must have the same length) &ndash; the same array for every file</td></tr>
<tr><td><code>y - fmean(y)</code></td><td>every file minus the average curve</td></tr>
<tr><td><code>fmean(y, x)</code></td><td>with x: the files are put on a common x grid, averaged there, and every
file sees the result at its own x (NaN outside the grid)</td></tr>
<tr><td><code>fmean(y, x, grid="union")</code></td><td>grid: <code>"first"</code> (x of the first file, the default),
<code>"union"</code> (evenly spaced over all files' ranges) or <code>"overlap"</code> (only where all files have data)</td></tr>
<tr><td><code>fstd</code>, <code>fmedian</code>, <code>fminimum</code>, <code>fmaximum</code>, <code>fsum</code>,
<code>fcount</code></td><td>likewise: standard deviation (population, ddof=0), median, minimum, maximum, sum, and how
many files have a value at each point</td></tr>
<tr><td><code>fmean(abs(fft.rfft(y)))</code></td><td>the argument can be any expression</td></tr>
<tr><td><code>y / fmaximum(abs(y))</code></td><td>normalise every file by the largest value of all files</td></tr>
</table>
<h2>Groups of files: by=</h2>
<table>
<tr><td><code>fmean(y, by=T)</code></td><td>the mean within groups of files with the same <code>T</code> (any expression
per file: a number, a string, a whole array) &ndash; every file sees its group's result</td></tr>
<tr><td><code>fmean(y, by=x)</code></td><td>groups of files with exactly the same x values</td></tr>
<tr><td><code>fmean(y, x, by=T)</code></td><td>with x: within each group on a common grid</td></tr>
</table>
<p>A grouped variable is drawn once per group (&ldquo;group 1 (12 files)&rdquo;, &hellip;); as a heatmap, one row per
group.</p>
<h2>The stacked array itself: fstack</h2>
<p><code>fstack(y)</code> is the array of all files' values, one row per file (files &times; points) &ndash; for your
own calculations over files: <code>fstack(y).std(axis=0)</code>, <code>np.linalg.svd(fstack(y))</code>, &hellip;
As a heatmap it is drawn as it is. <code>fstack(y, by=T)</code> gives every file the stack of just its own group.</p>
<p>All these functions also take <code>where=</code>: only files where it is true count, e.g.
<code>fmean(y, where=T &lt; 4)</code>. More tools for groups &ndash; group numbers, panels per group, per-group
parameters &ndash; in <a href="topic:groups">Working with groups of files</a>.</p>
<h2>Chaining</h2>
<p>An expression whose inputs are all the same for every file (like <code>r = fmean(...)</code>) is computed
<b>once</b> and is itself the same for all files: <code>r - 5</code>, <code>r * fstd(y)</code> or <code>r.max()</code>
stay one curve or one number. Likewise, after <code>m = fmean(y, by=T)</code> an expression using <code>m</code> is
computed <b>once per group</b>: e.g. a fit <code>m - lorentz(f, *opt.curve_fit(lorentz, f, m, p0=[...])[0])</code>
runs once for each group, not once for each file. Other per-file inputs of such an expression (like a frequency
axis every file has its own copy of) are compared by their values.</p>
<p>Missing values (NaN, or outside a file's x range) do not count. Only the files ticked for the figure take part;
ticking or unticking files recomputes these values. A variable that is the same for all files (like
<code>fmean(y)</code>) is drawn <b>once</b>, labelled &ldquo;(all files)&rdquo;, not once per file.</p>
<p class="tip"><code>fminimum</code>/<code>fmaximum</code> are not called fmin/fmax because NumPy's own
<code>fmin(a, b)</code>/<code>fmax(a, b)</code> (element-wise minimum/maximum of two arrays) keep working.</p>
<p>The expression preview (+ Expression&hellip;) uses all ticked files for these. Exported scripts compute them too
(<a href="topic:export">Export</a>).</p>
"""),

_t("groups", "Working with groups of files", "group groups groupby split panels facet subplot per group only filter where select subset fgroup fvalues gparam parameter p0 fit start values table frequency", """
<h1>Working with groups of files</h1>
<p>Files often come in groups &ndash; e.g. measurements at a few frequencies. A <b>group</b> is all files with the
same value of something per file (a number, a string, even a whole array). These tools work with groups
explicitly; all of them only count the files ticked for the figure.</p>
<h2>In expressions</h2>
<table>
<tr><th>Expression</th><th>Gives every file</th></tr>
<tr><td><code>fmean(y, by=freq)</code></td><td>the mean of its group (any f-function, see
<a href="topic:overfiles">Functions over all files</a>)</td></tr>
<tr><td><code>fstack(y, by=freq)</code></td><td>its group's files stacked: one row per file of the group &ndash; work
on a whole group at once, e.g. <code>fstack(y, by=freq).std(axis=0)</code></td></tr>
<tr><td><code>fmean(y, where=freq &lt; 150000)</code></td><td>the mean over only the files where the condition holds
(<code>where=</code> works with every f-function and together with <code>by=</code>)</td></tr>
<tr><td><code>fgroup(freq)</code></td><td>the number of its group: 0, 1, 2, &hellip; in order of the values &ndash;
e.g. <code>[0.5, 1, 2][fgroup(freq)]</code> picks a value per group</td></tr>
<tr><td><code>fvalues(freq)</code></td><td>the sorted distinct values (the same array for every file)</td></tr>
<tr><td><code>fmean(y, by=folder)</code></td><td>groups by the folder the files are in (e.g. one folder per run;
<code>folder</code>, <code>file_path</code>, <code>path_parts</code> are available in every expression)</td></tr>
<tr><td><code>gparam("p0", freq, default=[145000, 120, 1000])</code></td><td>a value you set per group in a table (below)
</td></tr>
</table>
<p>Anything computed from grouped values is computed <b>once per group</b>, not once per file (see
<i>Chaining</i> in <a href="topic:overfiles">Functions over all files</a>).</p>
<h2>Per-group parameters: gparam and Tools &rarr; Group parameters</h2>
<p>For values you want to tune by hand for each group &ndash; typically the start values of a fit:</p>
<pre>
f_FS        = ...
m           = fmean(FS_psd, by=freq1_Hz)
p0          = gparam("p0", freq1_Hz, default=[145000, 120, 1000])
residual    = m - lorentz(f_FS, *opt.curve_fit(lorentz, f_FS, m, p0=p0)[0])
</pre>
<p><b>Tools &rarr; Group parameters</b> (Ctrl+G) lists every group of every <code>gparam</code> with a value cell.
Type a Python expression (e.g. <code>[146000, 90, 800]</code>); an empty cell uses the default. Every change
recomputes what depends on it, and the figure updates. The values are stored in the variable that uses
<code>gparam</code>, so they are saved with the plot setup, in saved figures and in exported scripts. Groups whose
files are not ticked keep their values (shown grey).</p>
<h2>In the figure: one subplot or figure per group</h2>
<p>To see the groups side by side, repeat a subplot or the whole layout for every group (Layout&hellip; &rarr;
<i>Repeat</i>, see below), or draw <code>fmean(y, by=freq)</code> &amp; co. in one subplot (one line per group). To draw
only some files, select them in the expression: <code>fmean(y, where=freq == 145000)</code>,
<code>where(freq == 145000, y, nan)</code>. (Setups saved with the former <i>Files</i> column &ndash; split into
panels / only some files &ndash; still draw as before; right-click the variable in the Plot setup to remove that
setting.)</p>
<h2>Choosing which groups are shown</h2>
<p>Panels and repeated copies are made for every value of the group variable among the ticked files. Files whose
value is <code>None</code> are left out, so the group variable itself chooses the groups:</p>
<pre>
run = folder if folder in ("run_1", "run_4") else None
run = freq1_Hz if freq1_Hz &lt; 150000 else None
</pre>
<p>(<code>where=</code> in <code>fstack</code>/<code>fmean</code> only decides which files go into that result; the
other files still have their group.) Unticking files in the tree leaves them out as well.</p>
<h2>Several subplots per group</h2>
<p>To get a whole arrangement of subplots for every group (e.g. spectrum + fit, heatmap and residual, copied for each
run or frequency), repeat the layout per group in <a href="topic:freelayout">Layout&hellip;</a> &rarr; <i>Repeat per
group</i> &rarr; <i>(whole layout)</i>: the groups outside, your subplots inside each.</p>
"""),

_t("python", "Using NPY Viewer from Python scripts", "python script api import package session jupyter notebook vscode vs code kernel interpreter ipykernel progress bar export npyviewer script folder drop load files parallel compute expressions figure savefig automate batch npyviewer.open", """
<h1>Using NPY Viewer from Python scripts</h1>
<p>Everything the viewer does with files &ndash; parallel loading (helper processes, shared memory), stacking
same-shaped arrays, the expressions with <code>fmean</code> / <code>fstack</code> / <code>gparam</code> &amp; co.,
your user functions, and drawing figures &ndash; can be used from your own Python code:</p>
<pre>import npyviewer as nv

if __name__ == "__main__":      # needed: the helper processes start the script again
    s = nv.open(r"D:/data/run*", recursive=True)        # folders, globs, files
    s.define(r="file: resonance / r", T="file: meta / T", g="folder")
    s.define("Z", "fstack(r, by=g)")

    r = s["r"]                  # all files stacked: shape (files, points)
    maps = s.groups("Z", "g")   # {folder: 2-D array}
    T = s.per_file("T")         # one value per file
    cols = s.table("T")         # {"file": ..., "T": ...} -> pandas.DataFrame(cols)

    fig = s.figure("Resonances")    # a figure saved in the viewer, drawn for these files
    fig.axes[0].axvline(5)          # ... a normal matplotlib Figure
    fig.savefig("resonances.pdf")
</pre>
<h2>The session</h2>
<table>
<tr><td><code>nv.open(files, recursive=False, allow_pickle=None, processes=None, threads=None, progress=None,
every=1, memory_limit=None, spill_folder=None)</code></td>
<td>loads the files; options left at None use the viewer's settings. <code>every=10</code>: only every 10th file (a
quick look); <code>memory_limit=20</code>: GB, beyond that large arrays go to files in the spill folder (see
Speed &rarr; Memory limit; also <code>nv.set_memory_limit(gb, folder)</code>)</td></tr>
<tr><td><code>s.add(more)</code></td><td>loads more files</td></tr>
<tr><td><code>s.define(name, definition, role=..., subplot=..., style=...)</code>, <code>s.define(a=..., b=...)</code></td>
<td>a variable: an expression, or <code>"file: a / b / [0]"</code> for an item of the files (as the Plot setup shows it).
Options as in the Plot setup: role (<code>"x"</code>, <code>"y"</code>, <code>"file value"</code>), subplot (a layout
name; for an X also a list), axis, style (<code>"lines"</code> = automatic, <code>"line"</code> = always lines,
<code>"heatmap"</code> = always a heatmap, <code>"heatmap_proj"</code>, <code>"vlines"</code>, <code>"hlines"</code>),
heat_y, label, layer (drawing order: higher on top)</td></tr>
<tr><td><code>s[name]</code></td><td>the result: the value itself when it is the same for all files (fmean, fstack, constants);
else all files' values stacked (row k = file k), or a list. Raises <code>VariableError</code> if it failed for a file</td></tr>
<tr><td><code>s.per_file(name)</code>, <code>s.errors(name)</code></td><td>one value per file (Exceptions where it failed); the failures</td></tr>
<tr><td><code>s.groups(name, by)</code></td><td><code>{group value: result}</code> &ndash; a per-group result once, else the group's files stacked</td></tr>
<tr><td><code>s.files</code>, <code>s.paths</code>, <code>s.labels</code>, <code>s.data(i)</code></td><td>the loaded files and their contents</td></tr>
<tr><td><code>s.drop(...)</code></td><td>leaves files out: paths, labels or path endings like <code>"run3/f12.npy"</code></td></tr>
<tr><td><code>s.use_figure(name)</code></td><td>takes a saved figure's variables and options (or a <code>.npyfig.json</code> file)</td></tr>
<tr><td><code>s.figure(saved=None, layout=..., size_cm=(16, 10), **options)</code></td><td>a matplotlib Figure drawn like the
viewer (with Avoid overlaps); options as in the Figure tab: <code>logy=True</code>, <code>cmap="magma"</code>,
<code>text_size=8</code>, <code>spacing="Loose"</code>, &hellip;; <code>fig=plt.figure()</code> draws into a pyplot figure</td></tr>
<tr><td><code>s.export_script(path)</code></td><td>the standalone script, like Export script&hellip;</td></tr>
<tr><td><code>s.close()</code> / <code>with nv.open(...) as s:</code></td><td>stops the helper processes (also at exit)</td></tr>
</table>
<p>Results are computed when you ask for them &ndash; only what that needs &ndash; on all cores. They stay in memory
as long as you hold them (<code>r = s["r"]</code>; later steps then use <code>r</code> instead of computing it
again); results nobody holds are freed (<code>keep_intermediates=True</code> keeps everything, as does the
setting). Arrays of many files live in shared memory &ndash; they stay valid as long as you keep them.</p>
<h2>Starting from the window: Export as NPY Viewer script</h2>
<p><b>File &rarr; Export as NPY Viewer script&hellip;</b> (Ctrl+Shift+E, also under <i>Export script</i> in the
Figure tab) writes the current state as such a script: the files <b>as you opened them</b> &ndash; an opened
folder stays a folder (with its subfolders if you included them), so new measurements in it are picked up next
time; only files chosen one by one are listed; unticked or closed files become <code>s.drop([...])</code> &ndash;
then every variable of the plot setup with its role, subplot and style, and the figure with its options and
layout. Set things up in the window, export, and add your own steps to the script.</p>
<p>(<i>Standalone script</i> is the other export: plain numpy and matplotlib, no NPY Viewer needed, every file
listed.)</p>
<h2>Progress bars</h2>
<p>Loading, arranging the stacks, computing and drawing show a progress bar in the terminal or notebook when
they take a moment. Switch them off in <b>Settings &rarr; Progress bars in Python scripts</b>, for one script
with <code>nv.set_progress(False)</code>, or for one session with <code>nv.open(..., progress=False)</code>.</p>
<h2>Building blocks</h2>
<p>Each usable on its own: <code>nv.find_files(where, recursive)</code>, <code>nv.load_files(paths, ...)</code>
(&rarr; Dataset objects with <code>.path</code>, <code>.data</code>), <code>nv.compute(&#123;name: definition&#125;,
files)</code> (&rarr; a Job: <code>job.values(file)</code>), <code>nv.draw_figure(variables, results, ...)</code>,
<code>nv.saved_figures()</code>, <code>nv.start_helpers(n)</code> / <code>nv.stop_helpers()</code>,
<code>nv.use_user_functions(path)</code>.</p>
<h2>Running scripts, VS Code and notebooks</h2>
<p><b>Tools &rarr; Use in Python scripts &amp; notebooks</b> shows the path of the viewer's own Python (with a
Copy button) for VS Code's <i>Python: Select Interpreter &rarr; Enter interpreter path</i>, and sets up notebooks
with one click: it installs <code>ipykernel</code> and adds a Jupyter kernel <i>NPY Viewer</i>, which you then
pick in VS Code's kernel picker (<i>Select Another Kernel &rarr; Jupyter Kernel</i>) or in Jupyter, from any
folder. No <code>sys.path</code> changes: the viewer's Python has npyviewer installed. From a terminal:</p>
<pre>uv run --project C:\\tools\\npyviewer python my_script.py
C:\\tools\\npyviewer\\.venv\\Scripts\\python.exe my_script.py</pre>
<p>In a project with its own environment: <code>uv add --editable C:\\tools\\npyviewer</code> (or
<code>pip install -e C:\\tools\\npyviewer</code>) &ndash; editable, so it follows updates of the viewer.</p>
<p class="tip">On Windows the helper processes start your script again, so put its work under
<code>if __name__ == "__main__":</code> (in Jupyter this is not needed). Without them: <code>processes=0</code>.</p>
"""),

_t("user", "User functions and Python packages (scipy, ...)", "user functions own python script import scipy package install pip uv module def decorator elementwise rowwise reduces custom library", """
<h1>User functions and Python packages</h1>
<h2>Your own functions</h2>
<p><b>Tools &rarr; User functions</b> (Ctrl+U) opens a Python file of your own. Everything it defines without a
leading underscore can be used in every expression: functions, imported modules, constants.</p>
<pre>import numpy as np
import scipy.signal as sig
from npyviewer.user import elementwise, rowwise

def lowpass(y, cutoff, order=4):
    b, a = sig.butter(order, cutoff)
    return sig.filtfilt(b, a, y)</pre>
<p>Then e.g. <code>lowpass(y, 0.05)</code> or <code>sig.detrend(y)</code> in an expression. <b>Save and use</b>
(Ctrl+S) checks the code first; with an error nothing changes and the message is shown. Expressions using these
names are recomputed when the file changes.</p>
<p>The file is stored in your user profile (Windows: <code>%APPDATA%\\npyviewer\\user_functions.py</code>), so
program updates never touch it; each computer has its own. Exported scripts include it.</p>
<h2>Fast for many files: @elementwise and @rowwise</h2>
<p>A plain function is called once per file &ndash; always correct. A decorator lets the viewer call it once for
all files on their stacked data instead (<a href="topic:speed">Speed</a>):</p>
<table>
<tr><th>Decorator</th><th>Promise</th><th>Example</th></tr>
<tr><td><code>@elementwise</code></td><td>works point by point</td><td><code>limit * np.tanh(x / limit)</code></td></tr>
<tr><td><code>@rowwise</code></td><td>works along the last axis: a 2-D array (one row per file) gives one row per
file; also works for one 1-D array</td><td><code>sig.savgol_filter(y, 11, 3, axis=-1)</code>,
<code>sig.filtfilt(b, a, y, axis=-1)</code></td></tr>
<tr><td><code>@rowwise(reduces=True)</code></td><td>like @rowwise, but one number per row</td><td><code>np.max(abs(y), axis=-1)</code></td></tr>
</table>
<p>Write such functions with <code>axis=-1</code>. If a promise turns out wrong the viewer notices most mistakes and
falls back to per file.</p>
<h2>Installing packages</h2>
<p><b>Tools &rarr; Install Python packages</b>: type e.g. <code>scipy</code> and press Install. They go into the
viewer's own Python (the <code>.venv</code> folder, via uv) and can be imported at once, no restart needed. The list
is remembered for this computer and installed again automatically when the environment is rebuilt (e.g. after an
update that changes the Python version).</p>
"""),

_t("settings", "Settings", "settings preferences pickle ask mmap memory map large files encoding max items precision remember lazy intermediate keep progress", """
<h1>Settings</h1>
<table>
<tr><th>Setting</th><th>Meaning</th></tr>
<tr><td>Allow loading pickled Python objects</td><td>Same as <b>Allow pickle</b> in the toolbar (<a href="topic:pickle">Pickle</a>).</td></tr>
<tr><td>Ask me when a file needs pickle</td><td>Otherwise such files are simply not loaded.</td></tr>
<tr><td>Memory-map plain arrays</td><td>Very large plain arrays are read from disk on demand instead of all at once.</td></tr>
<tr><td>Pickle encoding</td><td><code>latin1</code> for files pickled with Python 2.</td></tr>
<tr><td>Max items per tree node</td><td>Containers with more items show &ldquo;&hellip; N more&rdquo;.</td></tr>
<tr><td>Float precision</td><td>Digits in the Table and Info tabs.</td></tr>
<tr><td>Computing on</td><td>How many cores compute the plot variables and load many files: as many threads and
  helper processes (for what threads cannot share: expressions file by file, fits, loops). Default <i>auto</i>: all
  cores but one; 1 = threads only. See <a href="topic:speed">Speed and large datasets</a>.</td></tr>
<tr><td>Figure processes</td><td>How many processes with matplotlib there may be (each a few hundred MB, started
  only when needed): separate figures drawn at the same time, and helpers drawing big heatmaps / very many lines.
  Default 4. See <a href="topic:speed">Speed</a> &rarr; Figure processes and memory.</td></tr>
<tr><td>Parallel file loading</td><td>How many files are read at the same time (default 8; 1 = one after another).
  Much faster for many files on network or ssh-mounted folders, where every file costs a few round trips &ndash;
  try 16&ndash;32 there.</td></tr>
<tr><td>Memory: Compute only what the figure uses</td><td>On (default): variables that are not drawn &ndash; and
  not needed by what is drawn &ndash; are computed only for the selected file (Result column), not for all files.
  See <a href="topic:speed">Speed and large datasets</a> &rarr; Memory.</td></tr>
<tr><td>Memory: Keep intermediate results in memory</td><td>Off (default): results only used to compute other
  variables are dropped as soon as they are no longer needed, and computed again when needed. On: faster editing
  further down, more memory.</td></tr>
<tr><td>Remember the plot setup</td><td>Restore variables and figure on the next start.</td></tr>
<tr><td>Memory limit, Spill folder</td><td>Large arrays beyond the limit are kept in files in the spill folder
  (a fast SSD) instead of in memory &ndash; see <a href="topic:speed">Speed and large datasets</a> &rarr; Memory
  limit. Default: no limit.</td></tr>
<tr><td>Draw figures in a separate process</td><td>On (default): matplotlib works in a process of its own, the window
  never waits for it; needed for separate figures per group. See <a href="topic:speed">Speed</a>. Takes effect after a
  restart.</td></tr>
<tr><td>Progress bars in Python scripts</td><td>See <a href="topic:python">Using NPY Viewer from Python
  scripts</a>.</td></tr>
</table>
<p>Window size and panel sizes are remembered as well.</p>
"""),

_t("keys", "Keyboard shortcuts", "keyboard shortcuts keys hotkeys", """
<h1>Keyboard shortcuts</h1>
<table>
<tr><th>Key</th><th>Action</th></tr>
<tr><td>F1</td><td>This guide</td></tr>
<tr><td>Ctrl+O</td><td>Open files</td></tr>
<tr><td>Ctrl+Shift+A</td><td>Add files</td></tr>
<tr><td>Ctrl+Shift+O</td><td>Open folder</td></tr>
<tr><td>Ctrl+Shift+F</td><td>Add folders</td></tr>
<tr><td>F5</td><td>Reload all files</td></tr>
<tr><td>Ctrl+E</td><td>Export the figure as a Python script</td></tr>
<tr><td>Ctrl+Shift+S</td><td>Save the figure (plot setup and options) under a name</td></tr>
<tr><td>Ctrl+U</td><td>User functions</td></tr>
<tr><td>Ctrl+G</td><td>Group parameters (values of gparam per group)</td></tr>
<tr><td>Ctrl+Q</td><td>Quit</td></tr>
<tr><th colspan="2">In the tree</th></tr>
<tr><td>X</td><td>Use the selected item as X axis</td></tr>
<tr><td>P</td><td>Plot it in a new subplot below</td></tr>
<tr><td>C</td><td>Plot it in a new column</td></tr>
<tr><td>&larr; &rarr; &uarr; &darr;</td><td>Navigate / expand / collapse</td></tr>
<tr><th colspan="2">In the Plot setup</th></tr>
<tr><td>F2 or double-click</td><td>Rename a variable</td></tr>
<tr><th colspan="2">In the figure (click into it first)</th></tr>
<tr><td>p / o</td><td>Pan / zoom mode</td></tr>
<tr><td>h, Backspace</td><td>Home view, back</td></tr>
<tr><td>Ctrl+S</td><td>Save the figure as an image</td></tr>
</table>
"""),

_t("launch", "Starting the viewer, uv and the icon", "start launch double click association open with exe vbs bat silent console debug uv sync install splash startup window icon ico shortcut launcher keeps asking choose program", """
<h1>Starting the viewer</h1>
<table>
<tr><th>File</th><th>Use</th></tr>
<tr><td><code>npyviewer-launcher.exe</code></td><td><b>The normal way</b>: double-click it, use it for the
  <code>.npy</code> association (below), drop files onto it or pin a shortcut. It has the NPY Viewer icon and
  never opens a console window.</td></tr>
<tr><td><code>npyviewer.vbs</code></td><td>The same without the exe (double-click, shortcut). Cannot be chosen in
  &ldquo;Open with&rdquo; &ndash; Windows only accepts programs (.exe) there.</td></tr>
<tr><td><code>npyviewer-debug.bat</code></td><td>Runs with a console window that shows error messages &ndash; use it
  when something does not start.</td></tr>
</table>
<h2>Opening .npy files with a double-click</h2>
<ol>
<li>Right-click a <code>.npy</code> file &rarr; <i>Open with</i> &rarr; <i>Choose another app</i>.</li>
<li><i>Choose an app on your PC</i> (or <i>More apps</i> &rarr; <i>Look for another app on this PC</i>) and select
    <code>npyviewer-launcher.exe</code> in the NPY Viewer folder.</li>
<li>Tick <i>Always</i>. Repeat for <code>.npz</code>. The files then show the NPY Viewer icon.</li>
</ol>
<p class="tip">If Windows keeps asking which program to use: double-click
<code>launcher\\fix-npy-association.reg</code> (it removes a stale entry left by programs called
<code>npyviewer.exe</code>, e.g. <code>.venv\\Scripts\\npyviewer.exe</code>), then repeat the steps above.
Never associate files with a program inside <code>.venv</code> &ndash; uv may rebuild that folder.</p>
<h2>What happens at start</h2>
<p>The launcher runs <code>launcher\\launch.ps1</code> (PowerShell, hidden), which</p>
<ol>
<li><b>finds uv</b> &ndash; on the PATH, in the usual install folders, or in <code>.uv\\</code> of the project.
    If there is none, it <b>offers to install it</b> into <code>.uv\\</code> with the official installer
    from astral.sh (no admin rights, PATH is not changed; deleting the folder removes it);</li>
<li>runs <b><code>uv sync</code></b>, which sets up Python and the packages the first time and keeps them up
    to date later (fast when nothing changed);</li>
<li><b>starts the viewer</b> with the files you opened.</li>
</ol>
<p>The Python version is fixed in the file <code>.python-version</code> (3.14); uv installs exactly that
version for the viewer, independent of any other Python on the computer &ndash; <code>pyproject.toml</code> tells
uv to use only Pythons it installs itself, never e.g. a conda/miniforge Python (whose DLLs clash with PySide6). To change it, edit the file &ndash; the
next start rebuilds the environment.</p>
<p>When this takes more than a moment &ndash; downloading packages, the first start &ndash; a small
<b>startup window</b> shows what is happening (e.g. <i>Downloading pyside6</i>). It closes as soon as the viewer's
window is open. Problems are reported in a message box instead of silently doing nothing.</p>
<h2>The icon</h2>
<p><code>npyviewer-launcher.exe</code>, the viewer's windows and its taskbar button use
<code>src\\npyviewer\\resources\\npyviewer.ico</code>. For a shortcut to <code>npyviewer.vbs</code>:
right-click the shortcut &rarr; Properties &rarr; <i>Change Icon&hellip;</i> &rarr; choose that file.</p>
<p>The launcher's source is <code>launcher\\npyviewer-launcher.c</code> (with the icon and version info in
<code>npyviewer-launcher.rc</code>); the build commands are at the top of the .c file.</p>
"""),

_t("trouble", "Troubleshooting", "error problem warning red message missing key does not start nan failed", """
<h1>Troubleshooting</h1>
<table>
<tr><th>You see</th><th>What to do</th></tr>
<tr><td>Red text in a subplot</td><td>A variable could not be drawn: a key is missing, an expression has an error, or
  the lengths of X and Y differ. The message names the variable (and the file).</td></tr>
<tr><td><i>&#9888; NameError</i> in the Result column</td><td>The expression uses a name that does not exist.
  Expressions can only use variables <i>above</i> them &ndash; reorder with &#9650; &#9660;.</td></tr>
<tr><td><i>&#9888; 3/40 files</i></td><td>Fails in some files only &ndash; hover the cell to see which and why.</td></tr>
<tr><td>&ldquo;contains pickled Python objects&rdquo;</td><td>Tick <b>Allow pickle</b> (<a href="topic:pickle">Pickle</a>).</td></tr>
<tr><td>Lines instead of a heatmap</td><td>A heatmap is drawn for one 2-D array: use <code>fstack(y)</code> (all
  files stacked) instead of the per-file <code>y</code>. With several different 2-D arrays (one per file or per
  group) split the subplot or pick one.</td></tr>
<tr><td>The viewer does not start</td><td>Run <code>npyviewer-debug.bat</code> to see the error (<a href="topic:launch">Starting</a>).</td></tr>
<tr><td>Windows keeps asking which program should open .npy files</td><td>See <a href="topic:launch">Starting the viewer</a>
  &rarr; <code>fix-npy-association.reg</code>.</td></tr>
<tr><td>Unexpected error dialog</td><td>Contains the full traceback &ndash; useful for fixing the problem.</td></tr>
</table>
"""),

_t("extend", "Extending NPY Viewer", "extend develop code source helpers project layout architecture modules", """
<h1>Extending NPY Viewer</h1>
<p>The source is in <code>src/npyviewer</code>; changes take effect the next time you start the viewer.</p>
<ul>
<li><b>Your own expression functions</b>: add them to <code>HELPERS</code> in <code>expressions.py</code>.
    They are copied into exported scripts.</li>
<li><b>Drawing</b>: <code>render.py</code> draws the figure with plain matplotlib (no Qt);
    <code>heatmap_core.py</code> holds the heatmap code shared with exported scripts.</li>
<li><b>Export</b>: <code>export.py</code> writes the standalone script.</li>
<li><b>Loading</b>: <code>loader.py</code>; <b>finding files</b>: <code>datasets.py</code>.</li>
<li><b>GUI</b>: <code>main_window.py</code> and <code>widgets/</code>; this guide: <code>help/__init__.py</code>.</li>
</ul>
<p>The README in the project folder describes the layout in more detail.</p>
"""),
]

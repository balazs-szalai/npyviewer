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
<tr><td>Use as file value</td><td></td><td>A single number per file (e.g. the temperature) &ndash; the heatmap y axis
  and line colours, see <a href="topic:heatmaps">Heatmaps</a>.</td></tr>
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

_t("setup", "Plot setup: variables and roles", "plot setup variables role x y file value row col style result table rename order", """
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
<tr><td>Style</td><td><b>Lines</b> (one per file), an aggregate over the files such as <b>Mean of files</b>
  (<a href="topic:multi">Several files</a>), or a <b>Heatmap</b> variant (<a href="topic:heatmaps">Heatmaps</a>).</td></tr>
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

_t("expressions", "Expressions (computed variables)", "expression compute formula sqrt numpy function helper movavg db normalize deg d meta derived aggregate", """
<h1>Expressions</h1>
<p>Click <b>+ Expression&hellip;</b> to compute a variable that is not in the file:</p>
<p><img src="expression.png"></p>
<p>The <b>Result</b> line shows the shape of the result (or the error) while you type. An expression can use:</p>
<ul>
<li><b>variables above it</b> in the Plot setup, by name;</li>
<li><b>top-level keys</b> of the file directly (<code>x</code>, <code>time</code>, &hellip;) if they are valid Python names;</li>
<li><b><code>d</code></b> &ndash; the whole file, e.g. <code>d['meta']['T_K']</code>;</li>
<li><b>every NumPy function</b> without prefix: <code>sqrt, abs, arctan2, unwrap, angle, mean, gradient,
    cumsum, fft.fft, &hellip;</code> and <code>np.&hellip;</code>, <code>pi</code>, <code>e</code>, <code>j</code> (=1j);</li>
<li><b>helpers</b>: <code>movavg(a, n)</code> moving average, <code>db(a)</code> = 20&middot;log10|a|,
    <code>normalize(a)</code> to 0..1, <code>deg(a)</code>, <code>rad(a)</code>.</li>
</ul>
<h2>Examples</h2>
<table>
<tr><td><code>sqrt(x**2 + y**2)</code></td><td>magnitude of two quadratures</td></tr>
<tr><td><code>deg(unwrap(arctan2(y, x)))</code></td><td>continuous phase in degrees</td></tr>
<tr><td><code>time * 1e3</code></td><td>x axis in ms</td></tr>
<tr><td><code>signal - mean(signal)</code></td><td>remove the offset</td></tr>
<tr><td><code>movavg(r, 50)</code></td><td>smoothed curve</td></tr>
<tr><td><code>d['meta']['T_mK'] * 1e-3</code></td><td>a number from the metadata (e.g. as <a href="topic:heatmaps">file value</a>)</td></tr>
<tr><td><code>max(abs(fft.rfft(signal)))</code></td><td>one number per file derived from the data</td></tr>
</table>
<p>Expressions are evaluated separately for every file. Your own helper functions can be added to
<code>HELPERS</code> in <code>src/npyviewer/expressions.py</code> (<a href="topic:extend">Extending</a>).</p>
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
"""),

_t("multi", "Several files: per file or averaged", "multiple files overlay compare colours colors colormap legend file colours cycle average mean median std sum min max aggregate combine band per file value", """
<h1>Several files</h1>
<p>Variables are defined by key paths and expressions, so they are evaluated for <b>every ticked file</b>. A
setup with <code>time</code> as X and <code>r</code> as Y draws one line of <code>r</code> per file.</p>
<ul>
<li><b>File colours</b> (Figure tab): <i>Cycle</i> uses the standard colours and a legend; <i>Colormap</i>
    colours the files along the chosen colormap and adds a colorbar; <i>Auto</i> uses the cycle up to 10 files
    and the colormap above that.</li>
<li>With a <a href="topic:heatmaps">File value</a> (e.g. temperature), the colormap follows that value instead
    of the file number.</li>
<li>When a subplot holds several variables, they get different line styles; colours still mean files.</li>
<li>Untick files in the tree to hide them, or right-click &rarr; <b>Show only this file</b>.</li>
</ul>
<h2>One line from all files: averaging</h2>
<p>With many files, hundreds of lines are hard to read. Set the <b>Style</b> of a Y variable in the Plot setup to
an aggregate, and all ticked files are combined into <b>one line</b>:</p>
<p><img src="aggregate.png"></p>
<table>
<tr><th>Style</th><th>Draws</th></tr>
<tr><td>Mean of files</td><td>the average over the files</td></tr>
<tr><td>Mean &plusmn; std of files</td><td>the average, with a shaded band of &plusmn; one standard deviation</td></tr>
<tr><td>Median of files</td><td>the median &ndash; robust against a few outlier files</td></tr>
<tr><td>Min&ndash;max of files</td><td>the average, with a shaded band from the minimum to the maximum</td></tr>
<tr><td>Sum of files</td><td>the sum over the files</td></tr>
<tr><td>Mean per file value</td><td>one averaged line per <a href="topic:heatmaps">File value</a> &ndash; e.g. all files
  measured at the same temperature become one line, coloured by the temperature (right)</td></tr>
</table>
<p>The legend says how many files went into each line. Untick files in the tree to leave
them out. You can mix styles: e.g. the per-file lines in one subplot and their mean in another, or the same
variable twice (add an expression that just refers to it, e.g. <code>r_mean</code> = <code>r</code>, and give
that one the aggregate style). Aggregates work for 1-D
data; complex data is combined as shown by the complex mode (Abs for <i>Re &amp; Im</i>).</p>
<h2>Files with different or shifted x</h2>
<p>When the files were measured at different x values &ndash; shifted, different ranges or different lengths &ndash;
<b>Average on</b> in the Figure tab decides how they are combined:</p>
<p><img src="grid_modes.png"></p>
<table>
<tr><th>Average on</th><th>What happens</th></tr>
<tr><td>x of first file</td><td>every file is interpolated onto the x of the first file (default).</td></tr>
<tr><td>each x grid separately</td><td>files with <i>identical</i> x values are averaged together; every distinct x
  grid gives its own line &ndash; e.g. two shifted measurement series appear as two lines on top of each other.</td></tr>
<tr><td>common x (full range)</td><td>a common, evenly spaced x covering all files' ranges, as fine as the finest
  file; every file is interpolated onto it and counts only where it has data.</td></tr>
<tr><td>common x (overlap)</td><td>the same, but only where <i>all</i> files have data &ndash; every point averages
  the same files.</td></tr>
<tr><td>x bins</td><td>no interpolation: x is cut into bins about one point spacing wide and all measured points of
  all files in a bin are averaged (the line's x is the mean x of those points). Best for scattered or noisy x.</td></tr>
</table>
<p>This applies to all the &ldquo;&hellip; of files&rdquo; styles and to <i>Mean per file value</i>, and exported
scripts do the same. (Heatmap rows use <i>x of first file</i> for <i>Same y: Average / Median</i>.)</p>
<p class="tip">If a variable fails in some files (e.g. a key is missing), the rest is still drawn; the Result
column says <i>&#9888; k/n files</i> and the subplot lists the errors.</p>
"""),

_t("heatmaps", "Heatmaps: one row per file", "heatmap colormap image rows file value temperature y axis equal height fill gaps same y duplicates average median split robust log colour", """
<h1>Heatmaps</h1>
<p>Set the <b>Style</b> of a Y variable to a <b>Heatmap</b>: every file becomes one row, x comes from the
column's X, and the colour shows the value. Files with different x grids work. (A 2-D array gives one row per
array row.)</p>
<p><img src="heatmap.png"></p>
<h2>What the y axis shows</h2>
<p>The Style dropdown chooses it:</p>
<ul>
<li><b>Heatmap (auto)</b> &ndash; the <b>File value</b> variable if there is one, otherwise the file names.</li>
<li><b>Heatmap: <i>variable</i></b> &ndash; rows are placed at that variable's value, e.g. a temperature from the
    file or an expression like <code>1/d['meta']['T_K']</code>. It must be one number per file. Variables with
    the role <i>File value</i> or <i>&mdash;</i> are offered (right-click it in the tree &rarr; <i>Add as variable</i>).</li>
<li><b>Heatmap: file names</b> / <b>file #</b>.</li>
</ul>
<h2>Rows on a value axis</h2>
<p><img src="heatmap_rows.png"></p>
<ul>
<li><b>Heatmap rows: Fill gaps</b> &ndash; every row stretches to meet its neighbours (left).</li>
<li><b>Heatmap rows: Equal height</b> &ndash; all rows equally thick; gaps where nothing was measured stay
    empty, so values 1, 2, 10, 11 look like what they are (right).</li>
<li><b>log y</b> makes the value axis logarithmic.</li>
</ul>
<h2>Files with the same value</h2>
<p><b>Same y</b> decides what happens when several files have the same y value:</p>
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

_t("options", "Figure options", "figure options grid legend log style markers complex colormap toolbar zoom pan save navigation", """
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
<tr><td>Average on</td><td>How averaged lines combine files with different x &ndash; see <a href="topic:multi">Several files</a>.</td></tr>
<tr><td>Export script&hellip;</td><td>See <a href="topic:export">Exporting</a>.</td></tr>
</table>
<p>All options are remembered between sessions.</p>
"""),

_t("export", "Exporting a figure as a Python script", "export script python reproducible matplotlib code fine tuning savefig standalone", """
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
"""),

_t("speed", "Speed and large datasets", "performance speed fast slow cache caching parallel threads cores progress cancel large big gigabyte compute recompute many small files batch stacked element-wise", """
<h1>Speed and large datasets</h1>
<h2>Only what changed is computed</h2>
<p>Every computed variable is remembered per file. What is recomputed after a change:</p>
<table>
<tr><th>You change</th><th>Recomputed</th></tr>
<tr><td>a role, row/column, style, figure option, the selected file</td><td>nothing</td></tr>
<tr><td>an expression</td><td>that expression and the expressions that use it</td></tr>
<tr><td>a variable's name</td><td>nothing (expressions that use it are renamed too)</td></tr>
<tr><td>which files are ticked</td><td>only files that were not computed before</td></tr>
<tr><td>Reload (F5)</td><td>everything (the data may have changed)</td></tr>
</table>
<p>Values of the previous setup are kept as well, so undoing a change is instant. Closing or reloading files
frees their values.</p>
<h2>Many cores</h2>
<p>Files &ndash; and, within a file, expressions that do not depend on each other &ndash; are computed at the same
time by a pool of threads (<a href="topic:settings">Settings</a> &rarr; <i>Parallel computing</i>, default: all
cores). Threads share the data without copying it, and NumPy works outside Python's interpreter lock during
heavy operations, so large arrays really use the cores. Very cheap operations on small arrays gain less.</p>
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
<li>The work is cut into small blocks of about half a million values, handed to whichever thread is free and
written into one result array. Small blocks keep intermediate results in the processor's cache, and a single
very large file is split along its points, so it uses all threads too.</li>
<li>Everything else (<code>movavg</code>, <code>convolve</code>, indexing with a variable, <code>d['a']</code>,
arrays of different lengths, &hellip;) is computed file by file, exactly as before. The results are the
same either way.</li>
</ul>
<h2>Averages over files</h2>
<p>The &ldquo;&hellip; of files&rdquo; styles are computed in the background too, after the variables
(<i>Averaging 37 / 120 files</i>), in blocks of many files at a time handed to the threads; files on the same
x grid are taken straight from the stacked arrays. The averaged curves are remembered:
redrawing (grid, legend, colours, &hellip;) or switching back to an earlier <i>Average on</i> mode does not
recompute them.</p>
<h2>Progress</h2>
<p>Computations that take longer than a moment run in the background: the window stays usable and the status
bar shows <i>Computing 37 / 120</i> with a <b>Cancel</b> button (the figure then keeps its previous state).
Afterwards the status bar says how long it took and <b>how many threads were busy on average</b> &ndash; close
to 1 means the work could not be spread (e.g. one long chain of expressions, or Python-level work that holds
the interpreter lock). If you
change something meanwhile, the outdated computation stops and the new one starts &ndash; values that were already
finished are kept and not computed again.</p>
<p class="tip">With very many points per line, drawing the figure itself (matplotlib) can take a while too &ndash;
especially shaded bands (<i>Mean &plusmn; std</i>, <i>Min&ndash;max</i>) of noisy data. Plotting every n-th point,
e.g. <code>r[::100]</code> against <code>t[::100]</code>, makes it much faster. With large data, legends are placed
in the upper right corner instead of searching for the emptiest spot (that search alone can take seconds).</p>
"""),

_t("settings", "Settings", "settings preferences pickle ask mmap memory map large files encoding max items precision remember", """
<h1>Settings</h1>
<table>
<tr><th>Setting</th><th>Meaning</th></tr>
<tr><td>Allow loading pickled Python objects</td><td>Same as <b>Allow pickle</b> in the toolbar (<a href="topic:pickle">Pickle</a>).</td></tr>
<tr><td>Ask me when a file needs pickle</td><td>Otherwise such files are simply not loaded.</td></tr>
<tr><td>Memory-map plain arrays</td><td>Very large plain arrays are read from disk on demand instead of all at once.</td></tr>
<tr><td>Pickle encoding</td><td><code>latin1</code> for files pickled with Python 2.</td></tr>
<tr><td>Max items per tree node</td><td>Containers with more items show &ldquo;&hellip; N more&rdquo;.</td></tr>
<tr><td>Float precision</td><td>Digits in the Table and Info tabs.</td></tr>
<tr><td>Parallel computing</td><td>How many threads compute the plot variables (default <i>auto</i>: one per CPU
  core). See <a href="topic:speed">Speed and large datasets</a>.</td></tr>
<tr><td>Parallel file loading</td><td>How many files are read at the same time (default 8; 1 = one after another).
  Much faster for many files on network or ssh-mounted folders, where every file costs a few round trips &ndash;
  try 16&ndash;32 there.</td></tr>
<tr><td>Remember the plot setup</td><td>Restore variables and figure on the next start.</td></tr>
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
<tr><td>Heatmap shows file names instead of values</td><td>The chosen y variable is missing or not one number per file &ndash; the
  message in the plot says which.</td></tr>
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

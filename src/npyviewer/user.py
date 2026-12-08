"""Decorators for your own functions in user_functions.py (Tools -> User functions).

They tell NPY Viewer how a function may be computed for many files at once.
Without a decorator a function is simply called once per file, which is always
correct. In exported scripts they do nothing.

    @elementwise   value at every point depends only on the inputs at that point
                   (like sqrt or +): computed on all files' data stacked together
                   and split into pieces over the threads.

    @rowwise       works along the last axis: given a 2-D array with one row per
                   file it returns one row per file (like fft.rfft(a) or
                   scipy.signal.savgol_filter(a, 11, 3, axis=-1)). Must also work
                   on a single 1-D array (one file) - write it with axis=-1.

    @rowwise(reduces=True)
                   like @rowwise, but returns one number per row (like
                   a.max(axis=-1)): 2-D in -> 1-D out; for one file 1-D in -> number.
"""


def elementwise(fn):
    fn._npyviewer_kind = "elementwise"
    return fn


def rowwise(fn=None, *, reduces: bool = False):
    def mark(f):
        f._npyviewer_kind = "reduce" if reduces else "rows"
        return f
    return mark(fn) if fn is not None else mark

"""Colours that work with light and dark system themes (Qt follows the system's)."""

from PySide6.QtWidgets import QApplication


def is_dark() -> bool:
    app = QApplication.instance()
    if app is None:
        return False
    return app.palette().window().color().lightness() < 128


def error_color() -> str:
    return "#ff7b7b" if is_dark() else "#b00020"


def note_box_style() -> str:
    """The small notes on top of the figure ("Drawing the figure…")."""
    if is_dark():
        return "background: rgba(70, 66, 40, 235); color: #f2f2f2; border-radius: 4px;"
    return "background: rgba(255, 255, 220, 235); color: #202020; border-radius: 4px;"


def help_css() -> str:
    if is_dark():
        return """
body { font-size: 10pt; }
h1 { font-size: 17pt; margin-bottom: 6px; }
h2 { font-size: 12.5pt; margin-top: 16px; }
code { font-family: Consolas, 'Courier New', monospace; background: #3a3d42; color: #f0f0f0; }
pre { font-family: Consolas, 'Courier New', monospace; background: #2f3236; color: #f0f0f0; padding: 8px; }
span.c { color: #8fd18f; }
table { border-collapse: collapse; margin: 6px 0; }
th { background: #34404f; color: #f0f0f0; text-align: left; padding: 4px 8px; }
td { padding: 4px 8px; border-bottom: 1px solid #4a4a4a; vertical-align: top; }
td.n { font-weight: bold; color: white; background: #d9480f; text-align: center; width: 18px; }
p.tip { background: #2d3b2d; color: #eaeaea; padding: 6px; border-left: 3px solid #6fbf6f; }
a { color: #7fb4ff; }
"""
    return """
body { font-size: 10pt; }
h1 { font-size: 17pt; margin-bottom: 6px; }
h2 { font-size: 12.5pt; margin-top: 16px; }
code { font-family: Consolas, 'Courier New', monospace; background: #f0f0f0; color: #202020; }
pre { font-family: Consolas, 'Courier New', monospace; background: #f4f4f4; color: #202020; padding: 8px; }
span.c { color: #2a7a2a; }
table { border-collapse: collapse; margin: 6px 0; }
th { background: #e8eef6; color: #202020; text-align: left; padding: 4px 8px; }
td { padding: 4px 8px; border-bottom: 1px solid #e4e4e4; vertical-align: top; }
td.n { font-weight: bold; color: white; background: #d9480f; text-align: center; width: 18px; }
p.tip { background: #eef6ee; color: #202020; padding: 6px; border-left: 3px solid #4a9a4a; }
a { color: #1a5fb4; }
"""

@echo off
rem Debug launcher: runs NPY Viewer with a console window so errors are visible.
rem For everyday use: npyviewer-launcher.exe (no console, with the icon).
uv run --project "%~dp0." python -m npyviewer %*
if errorlevel 1 pause

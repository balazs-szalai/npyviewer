@echo off
rem Upload the program files in this folder to GitHub as a new version (see launcher\publish.ps1).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\publish.ps1" %*
echo.
pause

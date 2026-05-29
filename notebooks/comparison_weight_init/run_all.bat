@echo off
REM Educational Commenting:
REM This batch file is a wrapper script to run our PowerShell workflow automation script (run_all.ps1).
REM By default, Windows blocks executing custom PowerShell (.ps1) files via its Execution Policy.
REM
REM "%~dp0" resolves to the directory where this .bat file is stored.
REM "-ExecutionPolicy Bypass" allows this script to run in the current session without permanently changing
REM your system's global security policies.
REM "pause" keeps the command line window open so you can inspect the output when double-clicked.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1"
pause

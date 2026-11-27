@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Pseudo-label progress (live tail). Ctrl+C to stop.
echo ============================================================
powershell -NoProfile -Command "Get-Content outputs\_pseudo_run.log -Tail 30 -Wait"

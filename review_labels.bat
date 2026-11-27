@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Pseudo-label Review Server
echo  Browser: http://127.0.0.1:5000
echo  (Ctrl+C to stop)
echo ============================================================
.venv\Scripts\python.exe tools\review_pseudo_labels.py --dataset datasets/hakpa_sam3_pseudo --port 5000
pause

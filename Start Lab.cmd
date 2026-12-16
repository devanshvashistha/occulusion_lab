@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -c "import flask, cv2, sklearn, scipy, numpy; assert hasattr(cv2,'HOGDescriptor')" 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
)
echo Open http://127.0.0.1:5072/ once the server starts.
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start. Check Python 3.14 and the setup instructions in README.md.
pause
exit /b 1

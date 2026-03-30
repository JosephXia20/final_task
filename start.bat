@echo off
echo ====================================
echo  Motion Diff Description System
echo ====================================
echo.

echo [1/4] Checking Ollama...
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I "ollama.exe" >NUL
if %ERRORLEVEL% NEQ 0 (
    echo Ollama not running, starting...
    start "" "ollama" serve
    timeout /t 3 /nobreak > nul
    echo Ollama started.
) else (
    echo Ollama already running.
)
echo.

echo [2/4] Installing backend dependencies...
cd /d "%~dp0backend"
pip install -q -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [WARN] pip install failed, trying to continue anyway...
)
echo.

echo [3/4] Installing frontend dependencies...
cd /d "%~dp0frontend"
call npm install --silent
echo.

echo [4/4] Starting services...
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:5173
echo API Docs: http://localhost:8000/docs
echo.

start "Backend" cmd /k "cd /d %~dp0backend && python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
timeout /t 3 /nobreak > nul
start "Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo Services started!
pause

@echo off
echo Starting backend server...
echo API Docs: http://localhost:8000/docs
cd /d "%~dp0"
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

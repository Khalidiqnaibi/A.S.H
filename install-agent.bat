@echo off
cd /d "%~dp0"
python -m venv .venv-agent || exit /b 1
.venv-agent\Scripts\python -m pip install -r requirements-agent.txt || exit /b 1
start "" .venv-agent\Scripts\pythonw.exe agent_start.pyw --autostart
echo The ASH agent is in the tray and will start when you sign in.

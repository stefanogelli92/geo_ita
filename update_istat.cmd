@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist ".venv312\Scripts\python.exe" set "PY=.venv312\Scripts\python.exe"
set "TLS="
"%PY%" -c "import truststore" >nul 2>&1 && set "TLS=--system-certs"
"%PY%" -m tools.update_istat %TLS% %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Aggiornamento non completato. Controlla il messaggio di errore.
pause
exit /b %RESULT%

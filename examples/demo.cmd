@echo off
setlocal
cd /d "%~dp0"
set "dir=runs\demo-%RANDOM%-%RANDOM%"
synapse.exe doctor --profile local-cpu
if errorlevel 1 goto error
synapse.exe train --profile tiny-gpt-cpu --steps 100 --seed 42 --overfit --out "%dir%\first"
if errorlevel 1 goto error
synapse.exe resume --from "%dir%\first\latest" --additional-steps 4 --out "%dir%\second"
if errorlevel 1 goto error
synapse.exe generate --from "%dir%\second\latest" --prompt "int tick" --max-new-tokens 30 --greedy
if errorlevel 1 goto error
echo Checkpoint in %cd%\%dir%\second
if not "%1"=="--no-pause" pause
exit /b 0
:error
echo Synapse demo failed
if not "%1"=="--no-pause" pause
exit /b 1

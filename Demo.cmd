@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="lora" goto gpu
if /i "%~1"=="qlora" goto gpu
if /i "%~1"=="7b" goto gpu
if not "%~1"=="" if /i not "%~1"=="cpu" if /i not "%~1"=="--no-pause" goto usage
if not exist "build\synapse.exe" (
  call scripts\windows.cmd
  if errorlevel 1 goto failed
)
set "example=runs\demo-%RANDOM%-%RANDOM%"
build\synapse.exe doctor --profile local-cpu
if errorlevel 1 goto failed
build\synapse.exe train --profile tiny-gpt-cpu --steps 100 --seed 42 --overfit --out "%example%\first"
if errorlevel 1 goto failed
build\synapse.exe resume --from "%example%\first\latest" --additional-steps 4 --out "%example%\second"
if errorlevel 1 goto failed
build\synapse.exe generate --from "%example%\second\latest" --prompt "int tick" --max-new-tokens 30 --greedy
if errorlevel 1 goto failed
echo Checkpoint in "%CD%\%example%\second"
goto done
:gpu
if /i "%~2"=="--no-pause" (
  wsl.exe --distribution Ubuntu --cd "%CD%" --exec /bin/bash scripts/demo.sh "%~1"
) else (
  wsl.exe --distribution Ubuntu --cd "%CD%" --exec /bin/bash scripts/demo.sh "%~1" --interactive
)
if errorlevel 1 goto failed
:done
if /i not "%~1"=="--no-pause" if /i not "%~2"=="--no-pause" pause
exit /b 0
:usage
echo Usage: Demo.cmd [cpu^|lora^|qlora^|7b] [--no-pause]
exit /b 2
:failed
echo Demo failed. See the setup steps in README.md.
if /i not "%~1"=="--no-pause" if /i not "%~2"=="--no-pause" pause
exit /b 1

@echo off
setlocal
cd /d "%~dp0.."
if not exist build mkdir build
if not exist ".tools\windows\bin\blood.exe" (
  echo Run scripts\windows.ps1 -Bootstrap from an enabled development shell or extract the verified Windows Blood archive in .tools\windows 1>&2
  exit /b 2
)
for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "DEVTOOLS=%%V"
if not defined DEVTOOLS exit /b 2
call "%DEVTOOLS%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
if not defined BLOOD_CC for %%C in (clang.exe) do set "BLOOD_CC=%%~$PATH:C"
if not defined BLOOD_CC set "BLOOD_CC=%ProgramFiles%\Unity\Hub\Editor\6000.7.0f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK\toolchains\llvm\prebuilt\windows-x86_64\bin\clang.exe"
if not exist "%BLOOD_CC%" exit /b 2
for %%C in ("%BLOOD_CC%") do set "BIN=%%~dpC"
set "PATH=%BIN%;%PATH%"
if not exist "%BIN%lld-link.exe" if exist "%BIN%ld.lld.exe" (
  if not exist ".tools\windows\bin\lld-link.exe" copy "%BIN%ld.lld.exe" ".tools\windows\bin\lld-link.exe" >nul
  if not exist ".tools\windows\bin\lld-link.exe" exit /b 1
  set "PATH=%CD%\.tools\windows\bin;%PATH%"
)
set "BLOOD_TOOLCHAIN_AUTO=0"
.tools\windows\bin\blood.exe --frozen build --release --offline -o build\synapse.exe
if errorlevel 1 exit /b 1
build\synapse.exe doctor --profile local-cpu

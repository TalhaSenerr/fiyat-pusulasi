@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python ortami hazirlaniyor...
    where uv >nul 2>nul
    if errorlevel 1 (
        py -3.12 -m venv .venv
    ) else (
        uv venv --python 3.12 .venv
    )
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip --version >nul 2>nul
if errorlevel 1 ".venv\Scripts\python.exe" -m ensurepip
".venv\Scripts\python.exe" -m pip install -r requirements-lock.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" run.py
if errorlevel 1 goto fail
echo.
echo Proje tamamlandi. Rapor outputs\pdf klasorunde.
pause
exit /b 0
:fail
echo.
echo Islem tamamlanamadi. Yukaridaki hata mesajini kontrol edin.
pause
exit /b 1

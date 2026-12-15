@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title mai-blur 설치

echo.
echo  mai-blur 설치를 시작합니다.
echo.

rem ---- Python 3.10+ -------------------------------------------------------
set "PY="
where py >nul 2>nul && py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo  [1/3] Python 3.10 이상이 없습니다.
  choice /c YN /m "       지금 Python 3.12를 설치할까요"
  if errorlevel 2 goto :fail
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  echo.
  echo  Python 설치가 끝났습니다. 이 창을 닫고 setup.bat을 다시 실행해 주세요.
  pause
  exit /b 1
)
echo  [1/3] Python 확인 완료

rem ---- virtual environment + package -------------------------------------
if not exist ".venv\Scripts\python.exe" (
  echo  [2/3] 가상 환경을 만드는 중...
  %PY% -m venv .venv || goto :fail
)
echo  [2/3] 필요한 패키지를 설치하는 중... (처음에는 몇 분 걸립니다)
".venv\Scripts\python.exe" -m pip install --upgrade pip -q || goto :fail
".venv\Scripts\python.exe" -m pip install -e ".[gui]" -q || goto :fail
echo  [2/3] 패키지 설치 완료

rem ---- FFmpeg --------------------------------------------------------------
".venv\Scripts\python.exe" -c "import sys; from maiblur.render import find_ffmpeg; sys.exit(find_ffmpeg() is None)" >nul 2>nul
if errorlevel 1 (
  echo  [3/3] 영상을 만들 때 쓰는 FFmpeg가 없습니다.
  choice /c YN /m "       지금 FFmpeg를 설치할까요"
  if errorlevel 2 (
    echo        나중에 설치하려면: winget install Gyan.FFmpeg
  ) else (
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
  )
) else (
  echo  [3/3] FFmpeg 확인 완료
)

echo.
echo  설치가 끝났습니다. start.bat으로 실행하세요.
echo.
if /i not "%~1"=="--quiet" pause
exit /b 0

:fail
echo.
echo  설치에 실패했습니다. 위의 메시지를 확인해 주세요.
pause
exit /b 1

@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto fail
python sentiment.py || goto fail
pause
exit /b 0
:fail
echo Error vachindi. Ee window screenshot pampandi.
pause

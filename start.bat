@echo off
rem Starts Predict_ion locally. The first load downloads the model weights (about 1.3 GB, needs internet); they are cached after that.
cd /d "%~dp0"
start "" http://localhost:8080/
where py >nul 2>nul && (py -m http.server 8080 & goto :eof)
where python >nul 2>nul && (python -m http.server 8080 & goto :eof)
npx --yes http-server -p 8080

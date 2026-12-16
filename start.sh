#!/bin/sh
# Starts Predict_ion locally. The first load downloads the model weights (about 1.3 GB, needs internet); they are cached after that.
cd "$(dirname "$0")"
PORT=8080
URL="http://localhost:$PORT/"
echo "Predict_ion: $URL  (Ctrl+C to stop)"
(sleep 1; (xdg-open "$URL" || open "$URL") >/dev/null 2>&1) &
if command -v python3 >/dev/null 2>&1; then exec python3 -m http.server $PORT
elif command -v python >/dev/null 2>&1; then exec python -m http.server $PORT
else exec npx --yes http-server -p $PORT; fi

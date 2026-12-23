"""Local demo: python demo.py, then open http://127.0.0.1:8000"""
import json
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd

from evaluate import MODALITIES, pipeline
from features import extract

LIMIT = 200 * 1024 * 1024
# Accuracy on unseen court cases, from evaluate.py. Update when the features or data change.
TESTED = {"audio": 67, "video": 42, "both": 44}
NAMES = {"audio": "Аудио", "video": "Видео", "both": "Аудио + видео"}

PAGE = """<!doctype html><html lang="mk"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Детекција на лага: експеримент</title>
<style>body{font:18px system-ui;max-width:40rem;margin:3rem auto;padding:0 1rem}
.warn{border:2px solid #a40;padding:.8rem}button,input{font:inherit;margin:.5rem 0}td,th{text-align:left;padding:.4rem 1rem .4rem 0}</style>
<h1>Детекција на лага од видео</h1>
<p class="warn"><strong>Експериментално.</strong> Моделот често греши и е трениран само на снимки од судења на англиски.
Резултатот не е доказ дека некој лаже и не смее да се користи за одлуки за луѓе.</p>
<form><label for="f">Видео со звук, едно лице во кадар:</label><br>
<input id="f" type="file" accept="video/*" required><br><button>Анализирај</button></form>
<div id="out" role="status"></div>
<script>
const out = document.getElementById("out"), button = document.querySelector("button");
document.querySelector("form").onsubmit = async e => {
  e.preventDefault(); button.disabled = true; out.textContent = "Се анализира...";
  try {
    const r = await fetch("/predict", {method: "POST", body: document.getElementById("f").files[0]});
    const d = await r.json();
    if (d.error) { out.textContent = d.error; return; }
    out.innerHTML = "<table><tr><th>Модел</th><th>Предвидување</th><th>Точност при тестирање</th></tr>" +
      d.map(x => `<tr><td>${x.name}</td><td>${x.result}</td><td>${x.tested}%</td></tr>`).join("") +
      "</table><p>50% е исто како погодување.</p>";
  } catch { out.textContent = "Грешка при анализата."; } finally { button.disabled = false; }
};
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        self.reply(200, PAGE, "text/html") if self.path == "/" else self.reply(404, "{}")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= LIMIT:
            self.close_connection = True
            return self.reply(413, json.dumps({"error": "Датотеката е празна или поголема од 200 MB."}))
        with tempfile.NamedTemporaryFile(suffix=".video") as f:  # deleted as soon as it is analysed
            f.write(self.rfile.read(size))
            f.flush()
            try:
                row = pd.DataFrame([extract(f.name)]).reindex(columns=TRAIN.columns)
            except (ValueError, subprocess.CalledProcessError):
                return self.reply(422, json.dumps({"error": "Нема употреблив звук или форматот не е поддржан."}))
        has_face = row.filter(regex="^v_").notna().any(axis=None)
        result = []
        for m, clf in CLASSIFIERS.items():
            text = "нема доволно видливо лице"
            if m == "audio" or has_face:
                text = "лага" if clf.predict(row.filter(regex=MODALITIES[m]))[0] else "вистина"
            result.append({"name": NAMES[m], "result": text, "tested": TESTED[m]})
        self.reply(200, json.dumps(result))


if __name__ == "__main__":
    TRAIN = pd.read_csv("data/trial_features.csv")
    CLASSIFIERS = {m: pipeline("logistic").fit(TRAIN.filter(regex=c), TRAIN.label) for m, c in MODALITIES.items() if m in NAMES}
    print("http://127.0.0.1:8000")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()

import base64
from pathlib import Path
from flask import Flask, request, abort, send_from_directory
from study import cv2, split, explain, BUDGETS

app = Flask(__name__)


@app.get("/")
def home():
    return app.send_static_file("index.html")


def png(image):
    data = cv2.imencode(".png", image[:, :, ::-1])[1]
    return "data:image/png;base64," + base64.b64encode(data).decode()


@app.get("/sample")
def sample():
    def number(key, allowed):
        value = request.args.get(key, type=int)
        if value not in allowed:
            abort(400)
        return value

    source, target = (number(k, range(3)) for k in ('source', 'target'))
    seed = number('seed', range(10))
    slot = number('slot', range(90))
    budget = number('budget', BUDGETS)
    fill = request.args.get('fill')
    if fill not in ('mean', 'black'):
        abort(400)
    index = sorted(split(seed)[1], reverse=True)[slot]
    result, images = explain(source, target, seed, index, budget, fill)
    return dict(request.args, **result, images=list(map(png, images)))


@app.get('/results')
def results():
    return [p.stem for p in sorted(Path(app.root_path, 'results').glob('*.json'))]


@app.get('/results/<name>')
def result(name):
    if name not in [f'{f}-{b}.{ext}' for f in ('mean','black') for b in BUDGETS for ext in ('json','csv')]:
        abort(404)
    return send_from_directory('results', name)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8080, threaded=True, use_reloader=False)

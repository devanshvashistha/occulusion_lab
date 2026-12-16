"""Package a portable demonstration with a subset of real model evaluations."""
import json
from itertools import product
from pathlib import Path
from app import app

with app.test_client() as client:
    samples = {}
    for src, tgt, budget, fill in product(range(3), range(3), [10,25,40], ['mean','black']):
        for pos, slot in enumerate([0,1,45,46]):
            query = dict(source=src, target=tgt, seed=0, slot=slot, budget=budget, fill=fill)
            response = client.get('/sample', query_string=query)
            assert response.status_code == 200
            samples[f'{src},{tgt},{budget},{fill},{pos}'] = response.json
    results = {k:client.get(f'/results/{k}.json').json for k in client.get('/results').json}
    assert len(results) == 6
    csv = {k:Path(f'results/{k}.csv').read_text() for k in results}
    data = json.dumps(dict(samples=samples, results=results, csv=csv), allow_nan=False)

html = Path('static/index.html').read_text(encoding='utf8')
style = Path('static/style.css').read_text(encoding='utf8')
js = Path('static/lab.js').read_text(encoding='utf8')
html = html.replace('<link rel="stylesheet" href="/static/style.css">', '<style>'+style+'</style>')
html = html.replace('<script defer src="/static/lab.js"></script>', '')
html = html.replace('</body>', '<script>window.bundle='+data+';\n'+js+'</script></body>')
Path('Occlusion Lab.html').write_text(html, encoding='utf8')
print(len(samples), 'examples packaged')

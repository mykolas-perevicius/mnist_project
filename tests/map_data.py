"""Recompute the shipped map's precision using original MNIST and JS inference."""
import base64
import io
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path('scripts').resolve()))
from build_map import sample, extract, neighbours, overlap, N

data = json.loads(Path('docs/points.js').read_text().split('=', 1)[1].rstrip(';\n'))
report = json.loads(Path('results/map.json').read_text())


def array(name, dtype):
    return np.frombuffer(base64.b64decode(data[name]), dtype)


ids, x, y = sample(Path(sys.argv[1]))
assert np.array_equal(ids[:N], array("ids", "<u2"))
assert np.array_equal(y[:N], array("labels", "u1"))
atlas = np.asarray(Image.open(io.BytesIO(base64.b64decode(data['png']))))
assert np.array_equal(x[:N], atlas.reshape(50, 28, 60, 28).transpose(0, 2, 1, 3).reshape(N,28,28))
rows = extract(x)
probs = rows[:N,128:].reshape(N,3,10)
pred = probs.argmax(2)*1001 + np.rint(1000*probs.max(2))
assert np.array_equal(pred.ravel(),array('guesses','<u2'))
limits = array('limits','<u2').astype(float)
h = rows[:,:128]
codes = np.rint(h*32640/limits).clip(0,255)
assert np.array_equal(codes[:N].ravel(), array("codes","u1"))
decoded = codes*limits/32640
xy = decoded/10
for j, layer in enumerate(data['layers']):
    params = np.frombuffer(base64.b64decode(layer), '<i2').reshape(xy.shape[1]+1,-1)
    xy = (xy @ params[:-1]+params[-1])/4096
    if j < 2:
        xy = xy.clip(min=0)
cx, cy, span = data['transform']
xy = np.rint((.5+(xy*1e6-[cx,cy])/span)*65535)
assert np.array_equal(xy[:N].ravel(),array("xy","<u2"))
ref = neighbours(h)
assert overlap(ref,xy) == data['hits'] == report['map_hits']
assert overlap(ref,decoded) == report['quantized_hits']
print('Recall@5 hits', data['hits'], 'out of', report['denominators'])

# Exercise the actual new-input path with examples never used to fit the map.
project = """
const mapModel=require('./docs/projection');
require('./docs/points');
const model=mapModel(globalThis.digitPoints);
const codes=JSON.parse(require('node:fs').readFileSync(0,'utf8')).map(model.quantize);
console.log(JSON.stringify(codes.map(code=>[model.project(code),model.closest(code)])));
"""
result = subprocess.check_output(['node', '-e', project], text=True,
                                 input=json.dumps(h[N:].tolist()))
expected = neighbours(decoded)[N:]
for j, (location, matches) in enumerate(json.loads(result)):
    assert location == xy[N+j].tolist()
    assert matches == expected[j].tolist()
    if j < len(report['examples']):
        assert report['examples'][j] == dict(index=int(ids[N+j]), xy=location, neighbours=matches)

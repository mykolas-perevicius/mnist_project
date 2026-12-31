"""Build the compact map from the Keras MNIST archive, without network access."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for library in ("OMP", "OPENBLAS", "MKL", "BLIS"):
    os.environ[library + "_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

N, SEED = 3000, 42
ARCHIVE = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def sample(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE
    with np.load(path) as data:
        x, y = data['x_test'], data['y_test']
    rng = np.random.default_rng(SEED)
    ids = np.stack([rng.permutation(np.where(y == d)[0])[:350] for d in range(10)]).T.ravel()
    return ids, x[ids], y[ids]


def extract(x):
    with tempfile.TemporaryDirectory() as folder:
        src, dest = Path(folder)/'images', Path(folder)/'rows'
        x.tofile(src)
        subprocess.run(['node', 'scripts/features.js', src, dest], check=True)
        return np.fromfile(dest, '<f4').reshape(len(x), 158).astype(float)


def neighbours(points):
    distances = cdist(points, points[:N])
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind='stable')[:, :5]


def overlap(reference, points):
    indices = neighbours(points)
    hits = (indices[:, :, None] == reference[:len(points), None, :]).any(2).sum(1)
    return [int(hits[:N].sum()), int(hits[N:].sum())]


def encode(a):
    return base64.b64encode(a.tobytes()).decode()


def build(ids, images, labels, rows):
    from sklearn.manifold import TSNE
    from sklearn.neural_network import MLPRegressor

    h = rows[:, :128]
    # Store each feature's range in fixed point, rounded up using landmarks only.
    limits = np.ceil(h[:N].max(0) * 128).clip(min=1)
    assert limits.max() < 65536
    codes = np.rint(h * (128*255) / limits).clip(0, 255).astype('u1')
    decoded = codes * limits / (128*255)
    ref = neighbours(h)
    results = dict(seed=SEED, landmarks=N, held_out=len(h)-N, k=5,
                   denominators=[N*5, (len(h)-N)*5], quantized_hits=overlap(ref, decoded))
    centred = decoded - decoded[:N].mean(0)
    axes = np.linalg.svd(centred[:N], full_matrices=False)[2][:2]
    results['pca_hits'] = overlap(ref, centred @ axes.T)
    # Labels are used for sample balance and display only. Learn a function
    # from activations to t-SNE targets, then reproject *all* landmarks with it.
    target = TSNE(perplexity=22, random_state=SEED, max_iter=1000,
                  init="pca", n_jobs=1).fit_transform(decoded[:N])
    reg = MLPRegressor(hidden_layer_sizes=(192, 128), random_state=SEED, max_iter=300,
                       learning_rate_init=.002, batch_size=150,
                       tol=1e-8, n_iter_no_change=300).fit(decoded[:N]/10, target/50)
    layers = []
    xy = decoded/10
    for j, (weight, bias) in enumerate(zip(reg.coefs_, reg.intercepts_)):
        params = np.rint(np.vstack([weight, bias])*4096)
        assert np.abs(params).max() < 32768
        layers.append(encode(params.astype('<i2')))
        xy = (xy @ params[:-1] + params[-1])/4096
        if j < 2:
            xy = xy.clip(min=0)
    # Equal scale on both axes, with a margin for the crosshair.
    centre = (xy[:N].min(0)+xy[:N].max(0))/2
    transform = np.rint(np.r_[centre, np.ptp(xy[:N], axis=0).max()/0.88]*1e6).astype(int)
    xy = np.rint((.5+(xy*1e6-transform[:2])/transform[2])*65535)
    assert xy[:N].min() >= 0 and xy[:N].max() <= 65535
    results['map_hits'] = overlap(ref, xy)
    results['map_vs_quantized_hits'] = overlap(neighbours(decoded), xy)
    results['examples'] = [
        dict(index=int(ids[i]), xy=xy[i].astype(int).tolist(),
             neighbours=neighbours_for(decoded[i], decoded[:N]))
        for i in [N, N+1, N+2]]
    atlas = images[:N].reshape(50,60,28,28).transpose(0,2,1,3).reshape(1400,1680)
    png = io.BytesIO()
    Image.fromarray(atlas).save(png, format='PNG', optimize=True)
    probabilities = rows[:N, 128:].reshape(N, 3, 10)
    guesses = probabilities.argmax(2)*1001 + np.rint(1000*probabilities.max(2))
    packet = dict(ids=encode(ids[:N].astype('<u2')), labels=encode(labels[:N]),
                  xy=encode(xy[:N].astype('<u2')), codes=encode(codes[:N]),
                  limits=encode(limits.astype('<u2')), transform=transform.tolist(),
                  layers=layers, guesses=encode(guesses.astype('<u2')),
                  png=base64.b64encode(png.getvalue()).decode(), hits=results['map_hits'])
    out = Path("docs/points.js")
    out.write_text("globalThis.digitPoints="+json.dumps(packet, separators=(',', ':'))+";\n")
    results.update(bytes=out.stat().st_size, sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    Path("results/map.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results)


def neighbours_for(query, landmarks):
    return np.argsort(cdist(query[None, :], landmarks)[0], kind='stable')[:5].tolist()


if __name__ == "__main__":
    ids, images, labels = sample(Path(sys.argv[1]))
    build(ids, images, labels, extract(images))

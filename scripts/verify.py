"""From the repo root, export SavedModels and exercise the browser runtime."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import ndimage
import tensorflow as tf


def encode(a):
    return base64.b64encode(a.tobytes()).decode()


def javascript(mode, images):
    with tempfile.TemporaryDirectory() as d:
        src, dest = Path(d)/'input', Path(d)/'output'
        images.astype('<f4').tofile(src)
        subprocess.run(['node', 'scripts/run.js', mode, src, dest], check=True)
        return np.fromfile(dest, '<f4').reshape(len(images), -1)


def original(model, x):
    serve = model.signatures['serving_default']
    return np.concatenate([next(iter(serve(tf.constant(batch[..., None])).values())).numpy()
                           for batch in np.array_split(x, max(1, len(x)//128))])


_, (images, labels) = tf.keras.datasets.mnist.load_data()
x = images.astype('float32') / 255
rows = json.loads(Path('results/compare.json').read_text())
models = [tf.saved_model.load('results/models/' + r['preset']) for r in rows]
weights = [[encode(v.numpy().astype('<f4')) for v in m.trainable_variables] for m in models]
path = Path('docs/weights.js')
path.write_text('globalThis.weights = ' + json.dumps(weights) + ';\n')
report = dict(test_images=len(x), weight_bytes=path.stat().st_size,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest(), models={})
reference = np.stack([original(m, x) for m in models], axis=1)
guesses = reference.argmax(2)
print('accuracies', (guesses == labels[:, None]).mean(0), flush=True)
actual = javascript('predict', x).reshape(reference.shape)
for j, (row, model) in enumerate(zip(rows, models)):
    diff = abs(reference[:, j] - actual[:, j])
    stats = dict(parameters=sum(int(tf.size(v)) for v in model.trainable_variables),
                 correct=int((guesses[:, j] == labels).sum()),
                 disagreements=int((actual[:, j].argmax(1) != guesses[:, j]).sum()),
                 max_abs_error=float(diff.max()))
    report['models'][row['preset']] = stats
    print(stats, flush=True)
    assert stats['disagreements'] == 0 and stats['max_abs_error'] < 1e-4
    assert abs(stats['correct']/len(x) - row['test_accuracy']) < 1e-6

# Use the same paired sample and the actual page preprocessor in every trial.
sample = x[:1000]
variants = {
    'unchanged': sample,
    'shifted': ndimage.shift(sample, (0, 3, 4), order=0),
    'thin': ndimage.minimum_filter(sample, (1, 1, 2), mode='constant'),
    'thick': ndimage.maximum_filter(sample, (1, 3, 3), mode='constant'),
    'rotated': ndimage.rotate(sample, 20, axes=(1, 2), reshape=False, order=1),
}
report['trial_size'] = len(sample)
report['correct_before_after'] = {}
for name, raw in variants.items():
    pair = np.concatenate([raw, javascript('fit', raw).reshape(raw.shape)])
    report['correct_before_after'][name] = {
        row['preset']: (original(m, pair).argmax(1).reshape(2, -1) ==
                        labels[:len(sample)]).sum(1).tolist()
        for row, m in zip(rows, models)}
Path('results/browser.json').write_text(json.dumps(report, indent=2) + '\n')

examples = {
    321: "The short foot leaves a long diagonal like a 7.",
    445: "The large oval overshadows the short stem.",
    1901: "The open loop looks like the fork of a 4.",
    5955: "Both curves close into loops like an 8.",
}
gallery = []
for i, note in examples.items():
    assert (guesses[i] != labels[i]).all()
    gallery.append(dict(index=i, label=int(labels[i]), guesses=guesses[i].tolist(),
                        pixels=encode(images[i]), note=note))
Path('docs/examples.js').write_text('globalThis.examples = ' + json.dumps(gallery) + ';\n')

# Separate held-out slice for the complete page pipeline, including JS inference.
indices = np.random.default_rng(42).choice(np.arange(1000, 10000), 1000, replace=False)
centred = javascript('fit', x[indices])
page = javascript('predict', centred).reshape(1000, 3, 10).argmax(2)
evaluation = {'indices': indices.tolist(), 'models': {}}
for j, row in enumerate(rows):
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (labels[indices], page[:, j]), 1)
    evaluation['models'][row['preset']] = {
        'correct': int(confusion.trace()), 'confusion': confusion.tolist()}
Path('results/centred.json').write_text(json.dumps(evaluation, indent=2) + '\n')

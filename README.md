# Digit Lab · MNIST

**[Open the demo files](docs/)** · Download the repository, unzip it and open `docs/index.html` in a browser. Keep the folder together. The whole page is **4,072,427 bytes** uncompressed, including **4,045,773 bytes** of [weights](docs/weights.js). Check with `wc -c docs/*`. No server, external requests, analytics or saved drawings.

The first stroke replaces the example. Draw with a finger or mouse, or Tab to the pad and use the arrow keys with Space to toggle the pen. Delete clears it. Watch the three models rank the digits and inspect the CNN's first layer. The first eight filters appear by default. Each map shows post-ReLU responses before pooling, scaled to its own brightest pixel. Compare locations within a map, not brightness across filters. The gallery replays [real test mistakes](docs/examples.js) by zero-based index. The captions are visual hypotheses.

## Saved results

[compare.json](results/compare.json) supplies each preset's test accuracy, next_best_option.overall_percentage and top-k accuracies. [compare.txt](results/compare.txt) confirms the rounded values in the same order. Parameter counts are sums of trainable tensor sizes in the [SavedModels](results/models/), recorded in [browser.json](results/browser.json). [The audit](tests/audit.py) checks the tables. The reports identify GPU execution without specifying a GPU model.

| Preset | Parameters | Test accuracy | Next-best | Top-2 | Top-3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mlp-shallow | 101,770 | 0.9764 | 71.19% | 0.9932 | 0.9977 |
| mlp-deep | 235,146 | 0.9793 | 72.95% | 0.9944 | 0.9980 |
| cnn | 421,642 | 0.9925 | 86.67% | 0.9990 | 0.9999 |

Next-best is the share of errors where the runner-up was correct. Top-k includes all test examples.

## Does centring help?

[Paired counts](results/browser.json) below show correct guesses out of the first 1,000 MNIST test images, before → after the [page's preprocessing](docs/network.js). Drawings are area-resampled with aspect ratio preserved into a 20 × 20 box and translated by whole pixels to put the ink centroid near the centre of a 28 × 28 image. This approximates MNIST preparation. Already prepared test images bypass this step in the gallery and parity check.

| Variant | mlp-shallow | mlp-deep | cnn |
| --- | ---: | ---: | ---: |
| unchanged | 978 → 954 | 974 → 956 | 993 → 986 |
| shifted | 173 → 953 | 215 → 956 | 346 → 988 |
| thin | 962 → 932 | 953 → 949 | 986 → 979 |
| thick | 816 → 847 | 897 → 879 | 967 → 952 |
| rotated | 864 → 810 | 878 → 812 | 940 → 915 |

[Experiment code](scripts/verify.py) shifts right 4 and down 3 pixels, thins with a horizontal 2-pixel minimum, thickens with a 3 × 3 maximum or rotates 20° counterclockwise with bilinear interpolation. Each variant starts from the same originals with zero fill and clipping. The SavedModels score both inputs. Placement correction helped most on shifts. Only the shallow model improved on thick strokes. Thin and rotated samples lost accuracy across the board. These synthetic changes cannot predict performance on real fingers or pens.

## Reproduce and verify

Use Python 3.12 and Node 24 from the repository root. Setup and the first Keras dataset download need internet access.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python train_small.py
python scripts/verify.py
python tests/audit.py
node --test tests/network.test.js
python -m playwright install chromium --only-shell
python tests/browser.py
```

[train_small.py](train_small.py) trains the shallow preset on CPU with seed 42, 128 ReLU units, Adam, batch size 128, 10 epochs and a 10% validation split. It writes a separate ignored file, `shallow.keras`. Expect variation from the saved GPU run. For all training presets and the original detailed reports, install scikit-learn too and run `python mnist_portfolio.py --model all --device auto`. Use `--demo` for a quick subset or `--help` for export options.

[verify.py](scripts/verify.py) regenerates weights, gallery and [verification report](results/browser.json). It packs the original little-endian float32 tensors as base64, then runs [the actual page inference code](docs/network.js) under Node on the full unmodified test set scaled by 1/255. All three models matched TensorFlow's first choice on **10,000 of 10,000** images each. The largest absolute difference across all 300,000 probabilities was below **0.000002** in the recorded run. The check requires zero changed guesses and a maximum difference below 0.0001 to allow for platform-dependent floating-point accumulation. The [workflow](.github/workflows/demo.yml) also checks regenerated assets and exercises the page offline in Chromium.

# Digit Lab · MNIST

**[Open the demo files](docs/)** · Download the repository, unzip it and open `docs/index.html` in a browser. Keep the folder together. The whole page is **5,493,852 bytes** uncompressed, including **4,045,773 bytes** of [weights](docs/weights.js). Check with `wc -c docs/*`. No server, external requests, analytics or saved drawings.

To carry a single file, run `python scripts/standalone.py Digit-Lab.html` from the project root. This uses only the Python standard library. Open the resulting HTML in a browser with JavaScript enabled. The download bundles all assets and restricts scripts to the embedded code by hash.

The first stroke replaces the example. Draw with a finger or mouse, or Tab to the pad and use the arrow keys with Space to toggle the pen. Delete clears it. Watch the three models rank the digits and inspect the CNN's first layer. The first eight filters appear by default. Each map shows post-ReLU responses before pooling, scaled to its own brightest pixel. Compare locations within a map, not brightness across filters. The gallery replays [real test mistakes](docs/examples.js) by zero-based index. The captions are visual hypotheses.

## Six experiments

- **Fool them** asks you to write a specific digit. You judge whether another person could read it. Each wrong guess earns one point, once per round. Only the total goes to localStorage. Tabs sharing storage re-read the total before adding points and listen for updates. Web Locks serialize simultaneous submissions when available. Without locks, exactly simultaneous writes may still race. If the browser blocks storage, the score lasts for this tab. Local file storage can vary by browser and file location.
- **Explain** starts with a live [gradient × input](docs/network.js) estimate. Each pixel's intensity multiplies the derivative of the log odds of the winner against the runner-up. After a pause, [single-pixel occlusion](docs/lab.js) replaces that estimate by erasing one nonzero pixel at a time from the centred input. For the original winner and runner-up, it subtracts the new log probability ratio from the original one. Mint pixels support the winner, orange ones favour the runner-up. Brightness uses the square root of the absolute effect relative to the strongest effect in each map. This measures sensitivity to removing ink. It cannot explain interactions between strokes. The [test](tests/network.test.js) also erases every background pixel and checks all 784 differences for each network within 1e-10.
- **Stress test** rotates, blurs, shifts horizontally or thickens the centred input. Blur uses a separable Gaussian with a standard deviation of 0 to 5 pixels. Tap a model’s jump button to see the closest sampled setting that changes its guess. The change can occur between samples. The graph joins 21 evaluations of each original favourite's probability. The cards below show the current winners. This distinction matters when the original favourite loses. Edges clip. Thickening interpolates square maximum filters. Use the arrow keys on the slider.
- **Morph** blends two centred drawings pixel by pixel. The middle thumbnail is the current input. Try a 3 and an 8 to see when the second loop becomes convincing.
- **Teach** collects ten examples each of A and B. A [tiny network](docs/lab.js) averages neighbouring pixels into 14 × 14 inputs and trains eight tanh units and a sigmoid output with stochastic gradient descent. The chart shows binary cross-entropy over 21 epochs. The hit count uses training drawings, so try a new sketch before trusting the result. Reset or reload to discard the examples and weights.
- **The map** places your drawing among 3,000 real test images. The star follows your pen. Tap one of the five matches or any dot to see its true label, test index and all three models’ top guesses and probabilities. Pinch or use + and − to read individual numerals. Drag or use the arrow keys to pan. With the map focused, Enter selects near the centre, N and P browse every image and Home fits the map.

## How much does the map leave out?

The [build script](scripts/build_map.py) samples 300 test digits per class and sets aside 50 more per class. It runs [the same CNN](scripts/features.js) on the original 28 × 28 images and records the 128 ReLU values immediately before the classifier. Labels only balance the sample and identify dots. With seed 42, t-SNE makes training targets from the 3,000 compressed vectors. A 128 → 192 → 128 → 2 regressor learns those targets for 300 epochs. The same [fixed-point regressor](docs/projection.js) projects both the displayed points and new inputs. The five matches use Euclidean distance over the 128 features after byte quantization, so they can differ from the five closest dots.

[Recall at five](results/map.json) counts shared neighbours, ignoring order. Each query has five chances to match the nearest five in the original floating-point features. We exclude the query itself and always search the 3,000 plotted digits.

| Representation | 3,000 plotted queries | 500 unseen queries |
| --- | ---: | ---: |
| 128 byte features | 14,890/15,000 (99.3%) | 2,481/2,500 (99.2%) |
| Learned 2D map | 6,845/15,000 (45.6%) | 385/2,500 (15.4%) |

Nearby dots often share a label, but even two similar-looking digits can land far apart. The unseen queries are MNIST test images held out of both projection steps. Visitor drawings may behave differently.

The folder grew by 1,384,153 bytes relative to 1a84927. The portable HTML grew by 1,384,251 bytes to 5,494,149 bytes. The [map asset](docs/points.js) includes byte features, 16-bit parameters and coordinates, packed predictions and a lossless grayscale PNG atlas. No browser libraries or network access are needed.

To rebuild offline after caching the Keras archive and dependencies, use a separate Python 3.12 environment with Node 24 and `python -m pip install -r requirements-map.txt`. Run `python scripts/build_map.py ~/.keras/datasets/mnist.npz`, then `python tests/map_data.py ~/.keras/datasets/mnist.npz`. The fit uses one thread and a fixed iteration budget, so an iteration-limit warning is expected. Numerical libraries can affect the fit across machines. CI checks the shipped coordinates, images, predictions, new-input projection and overlap counts without refitting.

The map caches all the dots in one canvas. Run `python tests/map_frames.py` with Playwright Chromium for a 402 × 874 touch profile at 2× pixel density and 4× CPU slowdown. The [Actions trace](results/map-frames-ci.json) recorded a median animation frame interval of 16.7 ms for both gestures. The 95th percentile was 16.8 ms for panning and 16.7 ms for pinching. The [local sandbox trace](results/map-frames.json) had the same median with much longer stalls (133.4 ms and 183.3 ms at the 95th percentile). These numbers depend on the host. They measure animation callbacks, not physical display refresh or iPhone touch latency.

## Pen-up latency

The recorded median was **58.85 ms** and the slowest release took **170.1 ms**.

Run `python tests/latency.py` on an idle machine after installing Playwright Chromium. It dispatches touch strokes through Chrome DevTools at 402 × 874 with 6× CPU throttling. Each of four paths runs twice in Draw, Explain and Stress test. The [recorded times](results/latency.json) start at the pointer-up event timestamp and end at the first animation frame with all three current guesses and confidences in the DOM. A final move can already have produced the answer. The test fails if any of the 24 releases takes 200 ms or more.

[Local worker code](docs/compute.js) handles preprocessing and inference. The page can fall back to the main thread if a browser blocks workers. The measurement excludes initial loading, exact pixel checks, secondary charts and physical display latency. Chromium throttling may affect workers differently from the main thread. The numbers describe this test machine and cannot predict real iPhone performance.

## How well does the page read centred digits?

[centred.json](results/centred.json) records a separate 1,000-image draw from the held-out MNIST test set, with exact indices and confusion matrices (rows are labels, columns are guesses). [verify.py](scripts/verify.py) uses seed 42 and samples without replacement from indices 1,000–9,999 to keep this check separate from the distortion trial. It runs both the page's JavaScript centring and its JavaScript inference in Node. The source digits are already 28 × 28. This checks re-centring, not the experience of writing with a finger.

| Preset | Correct | Accuracy | Missed 9s |
| --- | ---: | ---: | ---: |
| mlp-shallow | 963/1,000 | 96.3% | 10/91 |
| mlp-deep | 962/1,000 | 96.2% | 9/91 |
| cnn | 987/1,000 | 98.7% | 3/91 |

Nine caused the most errors for all three. The shallow and deep MLPs called it an 8 five and three times respectively. The CNN called it a 4 twice and a 5 once. A single extra correct guess for the shallow MLP on this sample is weak evidence for choosing between the two MLPs.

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
node --test tests/network.test.js tests/map.test.js
python -m playwright install --with-deps chromium firefox webkit
for engine in chromium firefox webkit; do ENGINE=$engine python tests/browser.py && ENGINE=$engine python tests/tabs.py || exit 1; done
python tests/standalone.py
```

[train_small.py](train_small.py) trains the shallow preset on CPU with seed 42, 128 ReLU units, Adam, batch size 128, 10 epochs and a 10% validation split. It writes a separate ignored file, `shallow.keras`. Expect variation from the saved GPU run. For all training presets and the original detailed reports, install scikit-learn too and run `python mnist_portfolio.py --model all --device auto`. Use `--demo` for a quick subset or `--help` for export options.

[verify.py](scripts/verify.py) regenerates weights, gallery and [verification report](results/browser.json). It packs the original little-endian float32 tensors as base64, then runs [the actual page inference code](docs/network.js) under Node on the full unmodified test set scaled by 1/255. All three models matched TensorFlow's first choice on **10,000 of 10,000** images each. The largest absolute difference across all 300,000 probabilities was below **0.000002** in the recorded run. The check requires zero changed guesses and a maximum difference below 0.0001 to allow for platform-dependent floating-point accumulation. The [workflow](.github/workflows/demo.yml) also checks regenerated assets and exercises the page in Chromium, Firefox and WebKit at desktop and touch-enabled 402 × 874 sizes. Offline page tests block HTTP(S) and allow only local assets and in-memory workers. The two-tab test intercepts a shared test origin and serves all requests from the checkout. WebKit needs Playwright’s offline flag enabled after file navigation. The other engines start offline.

"""Cross-check the README against both saved reports and the browser export."""
import hashlib
import json
from pathlib import Path

readme = Path('README.md').read_text()
rows = json.loads(Path('results/compare.json').read_text())
reports = Path('results/compare.txt').read_text().split('Model: ')[1:]
proof = json.loads(Path('results/browser.json').read_text())
weights = Path('docs/weights.js').read_bytes()
assert hashlib.sha256(weights).hexdigest() == proof['sha256']
assert len(weights) == proof['weight_bytes']
for size in [len(weights), sum(p.stat().st_size for p in Path('docs').iterdir())]:
    assert f'{size:,} bytes' in readme
assert len(rows) == len(reports) == len(proof['models']) == 3
assert proof['test_images'] == 10000 and proof['trial_size'] == 1000
for row, report in zip(rows, reports):
    name = row['preset']
    result = proof['models'][name]
    assert result['disagreements'] == 0 and result['max_abs_error'] < 1e-4
    metrics = {
        'Test accuracy': f"{row['test_accuracy']:.4f}",
        'Next-Best Option (overall)': f"{row['next_best_option']['overall_percentage']:.2f}%",
        'Top-2 accuracy': f"{row['top2_accuracy']:.4f}",
        'Top-3 accuracy': f"{row['top3_accuracy']:.4f}",
    }
    assert f"{result['correct']/proof['test_images']:.4f}" == metrics['Test accuracy']
    for key, value in metrics.items():
        assert f'{key}: {value}' in report.splitlines()
    assert f"| {name} | {result['parameters']:,} | " + " | ".join(metrics.values()) + " |" in readme
for variant, counts in proof['correct_before_after'].items():
    pairs = [' → '.join(map(str, counts[row['preset']])) for row in rows]
    assert f'| {variant} | ' + ' | '.join(pairs) + ' |' in readme

centred = json.loads(Path('results/centred.json').read_text())
indices = centred['indices']
assert len(set(indices)) == len(indices) == 1000
assert min(indices) >= 1000 and max(indices) < 10000
for name in proof['models']:
    entry = centred['models'][name]
    matrix = entry['confusion']
    assert sum(map(sum, matrix)) == len(indices)
    correct = sum(row[i] for i, row in enumerate(matrix))
    assert correct == entry['correct']
    nines = sum(matrix[9])
    assert (f"| {name} | {correct}/1,000 | {correct/10:.1f}% | "
            f"{nines-matrix[9][9]}/{nines} |") in readme

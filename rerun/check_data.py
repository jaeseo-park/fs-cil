"""Check rebuilt evaluation arrays against hashes in all historical records."""
import json
from pathlib import Path
from run_support import sha256


def check(root):
    results = list((root.parent/'record'/'runs').glob('*/eval.json'))
    if len(results) != 48:
        raise ValueError('Expected 48 historical results')
    recorded = [json.loads(path.read_text())['data_sha256'] for path in results]
    if not all(x == recorded[0] for x in recorded) or len(recorded[0]) != 4:
        raise ValueError('Historical evaluation hashes are inconsistent')
    mismatches = []
    for name, expected in sorted(recorded[0].items()):
        path = root/'data'/name
        actual = sha256(path) if path.is_file() else 'missing'
        print(name, actual, 'OK' if actual == expected else 'MISMATCH')
        if expected != actual:
            mismatches.append(name)
    if mismatches:
        raise SystemExit("Check failed: " + ", ".join(mismatches))
    print('Evaluation data match. No reference hash exists for the original training stream.')


if __name__ == '__main__':
    check(Path(__file__).resolve().parent)

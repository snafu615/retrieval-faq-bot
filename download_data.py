"""Fetch official ECD sample or full Google Drive archive (no auto-extraction)."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

BASE = 'https://raw.githubusercontent.com/cooelf/DeepUtteranceAggregation/master/ECD_sample/'
FULL_ID = '154J-neBo20ABtSmJDvm7DK0eTuieAuvw'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', action='store_true')
    p.add_argument('--output', type=Path, default=Path('data/raw/sample'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in (['ECD.archive'] if a.full else ['train', 'valid', 'test']):
        target = a.output / name
        temp = target.with_suffix('.partial')
        if a.full:
            import gdown
            if not gdown.download(id=FULL_ID, output=str(temp), quiet=False):
                raise RuntimeError('Download failed; use the official Drive link manually.')
        else:
            urlretrieve(BASE + name, temp)
        temp.replace(target)
        digest = hashlib.sha256()
        with target.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        manifest[name] = {'sha256': digest.hexdigest(), 'bytes': target.stat().st_size,
                          'source': FULL_ID if a.full else BASE + name}
    (a.output / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()

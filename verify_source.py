"""Elimdeki telefon CSV'leri Kaggle'dakilerle aynı mı diye bakar.

    python verify_source.py

Yerel dosyalara dokunmaz, internet gerekir.
"""

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = 'https://api.kaggle.com/v1/datasets/download/iabhishekofficial/mobile-price-classification'


def main():
    request = urllib.request.Request(URL, headers={'User-Agent': 'kaggle-api-v1.7.4'})
    archive_bytes = urllib.request.urlopen(request, timeout=60).read()
    archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'download_url': URL,
              'archive_sha256': hashlib.sha256(archive_bytes).hexdigest(), 'files': {}}
    for name in ['train.csv', 'test.csv']:
        remote = hashlib.sha256(archive.read(name)).hexdigest()
        local = hashlib.sha256((ROOT / 'data' / name).read_bytes()).hexdigest()
        result['files'][name] = {'remote_sha256': remote, 'local_sha256': local,
                                  'match': remote == local}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(row['match'] for row in result['files'].values()):
        raise SystemExit('Dosyalar aynı değil. Veriyi değiştirmeden farkı inceleyin.')


if __name__ == '__main__':
    main()

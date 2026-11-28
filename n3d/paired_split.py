"""Resolve the locked paired benchmark split using object identity."""
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

KIT = Path(__file__).resolve().parents[1] / 'docs/eeg-followup/paired-encoder-comparison.zip'

ROSTER_HASH = 'ddaec052b9f1346fd8d6308498efeb20b41747b811dcdc361d495f5a460010c0'


def paired_splits(objects):
    with ZipFile(KIT) as archive:
        raw = archive.read('split.csv')
    if hashlib.sha256(raw).hexdigest() != ROSTER_HASH:
        raise ValueError('Paired roster differs from the verified benchmark.')
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    index = {name:i for i,name in enumerate(objects)}
    if len(index)!=len(objects) or set(index)!={row['object'] for row in rows}:
        raise ValueError('Packed object IDs differ from the paired roster.')
    roles = {'train':{'train'}, 'val':{'validation'}, 'test':{'new','original'}}
    return {key:np.array([index[r['object']] for r in rows if r['role'] in allowed])
            for key,allowed in roles.items()}

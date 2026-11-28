from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import hashlib
import json
import cv2
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[4]
assert hashlib.sha256((here / 'PROTOCOL.md').read_bytes()).hexdigest() == (here / 'lock.sha256').read_text().split()[0]
rolls = json.loads((root / 'benchmark/height_profiles/movies/height_alignment/projection/correspondence/roll/results.json').read_text())['fold_roll']
cv2.setNumThreads(1)

def raster(u, v):
    points = np.column_stack([u, v])
    center = (points.max(0) + points.min(0)) / 2
    xy = np.rint(31.5 + (points-center)*56 / np.ptp(points, axis=0).max()).astype(int)
    out = np.zeros((64, 64), np.uint8)
    out[xy[:, 1], xy[:, 0]] = 1
    return out

def observe(archive, name):
    views = []
    with NamedTemporaryFile(dir=here, suffix='.mp4') as tmp:
        tmp.write(archive.read(f'video_new/{name}.mp4'))
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for j in range(10):
            cap.set(cv2.CAP_PROP_POS_FRAMES, j*count//10)
            ok, img = cap.read()
            assert ok
            img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA).astype(float)
            bg = np.median(np.concatenate([img[0], img[-1], img[:,0], img[:,-1]]), axis=0)
            _, labels, stats, _ = cv2.connectedComponentsWithStats((abs(img-bg).max(2)>12).astype('uint8'), 8)
            yy, xx = np.nonzero(labels == 1+stats[1:, cv2.CC_STAT_AREA].argmax())
            views.append(raster(xx, yy))
        cap.release()
    return np.array(views, dtype=bool)

def project(cloud, elevation, roll):
    views = []
    x, y, z = cloud.T
    e, r = np.deg2rad([elevation, roll])
    for az in np.arange(10)*np.pi/5:
        u = x*np.cos(az) + z*np.sin(az)
        v = y*np.cos(e) - (-x*np.sin(az)+z*np.cos(az))*np.sin(e)
        mask = raster(u*np.cos(r)-v*np.sin(r), -(u*np.sin(r)+v*np.cos(r)))
        views.append(cv2.dilate(mask, np.ones((3,3), np.uint8)))
    return np.array(views, dtype=bool)

def align(movie, predicted):
    iou = np.sum(movie[:,None] & predicted, axis=(2,3)) / np.sum(movie[:,None] | predicted, axis=(2,3))
    j = np.arange(10)
    orders = [(phase+direction*j)%10 for phase in j for direction in (1,-1)]
    order = max(orders, key=lambda ix: iou[j,ix].mean())
    return iou[j,order].mean(), predicted[order]

rows = []
with np.load(root/'runs/diffusion-replication/fit.npz') as data, ZipFile(root/'data/neuro-3d/archives/video_new.zip') as archive:
    ids, clouds = data['ids'], data['points']
    categories = np.array([s.rsplit('_',1)[0] for s in ids])
    for cat in np.unique(categories)[::5]:
        name = min(ids[categories==cat])
        cloud = clouds[np.flatnonzero(ids==name)[0]]
        movie = observe(archive, name)
        overlays = []
        row = {'object': name}
        for el in (0,30):
            score, aligned = align(movie, project(cloud, el, rolls[0]))
            row[f'iou_{el}'] = score
            overlays.append(np.hstack([np.stack([b,a,b], axis=-1) for a,b in zip(movie,aligned)]))
        if not rows:
            assert cv2.imwrite(str(here/'example.png'), np.vstack(overlays).astype(np.uint8)*255)
        rows.append(row)
df = pd.DataFrame(rows)
assert len(df)==13 and df.object.is_unique
df.to_csv(here/'scores.csv', index=False)
print(df.mean(numeric_only=True), 'wins', sum(df.iou_30>df.iou_0))

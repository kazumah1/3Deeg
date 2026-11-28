"""Extract width profiles from the original rotating stimulus movies."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT/'runs/frame-widths'


def measurements(frame):
    img = cv2.resize(frame,(160,160),interpolation=cv2.INTER_AREA).astype(float)
    background = np.median(np.concatenate([img[0],img[-1],img[:,0],img[:,-1]]),axis=0)
    foreground = (np.abs(img-background).max(2)>12).astype('uint8')
    n,labels,stats,_ = cv2.connectedComponentsWithStats(foreground,8)
    if n<=1:
        raise ValueError('Empty foreground')
    largest = 1+stats[1:,cv2.CC_STAT_AREA].argmax()
    ys,xs = np.nonzero(labels==largest)
    h = np.ptp(ys)+1
    bands = np.minimum(3,4*(ys-ys.min())//h)
    spans = [np.ptp(xs[bands==i])+1 for i in range(4)]
    return np.array([np.ptp(xs)+1,h,*spans])/160, len(xs)


def main():
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True,exist_ok=True)
    with (ROOT/'runs/two-box-resplit/split.csv').open() as src:
        names = [r['object'] for r in csv.DictReader(src) if r['role'] in ('train','new','original')]
    assert len(set(names))==549
    features, crcs, areas = [], [], []
    with zipfile.ZipFile(ROOT/'data/neuro-3d/archives/video_new.zip') as archive:
        for name in names:
            entry=archive.getinfo('video_new/'+name+'.mp4')
            partial = CACHE/(name+'.npz')
            if partial.is_file():
                with np.load(partial) as stored:
                    assert stored['crc'].item()==entry.CRC
                    features.append(stored['features']); areas.append(stored['areas']); crcs.append(entry.CRC)
                continue
            with NamedTemporaryFile(dir=CACHE,suffix='.mp4') as scratch:
                scratch.write(archive.read(entry)); scratch.flush()
                cap=cv2.VideoCapture(scratch.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
                count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                assert count>=10,name
                current,area=[],[]
                for j in range(10):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,count*j//10)
                    ok, frame=cap.read()
                    if not ok: raise ValueError((name,j))
                    try:
                        v,a=measurements(frame)
                    except ValueError as err:
                        with (CACHE/'mask-failures.tsv').open('a') as log:
                            log.write(f'{name}\t{j}\t{err}\n')
                        v,a=None,0
                    current.append(v);area.append(a)
                cap.release()
                valid=[i for i,v in enumerate(current) if v is not None]
                if not valid: raise ValueError(f'No measurable views: {name}')
                for i,v in enumerate(current):
                    if v is None:
                        nearest=min(valid,key=lambda j:(min((i-j)%10,(j-i)%10),j))
                        current[i]=current[nearest]
            np.savez(partial, features=current, areas=area, crc=entry.CRC)
            features.append(current);areas.append(area);crcs.append(entry.CRC)
    np.savez_compressed(HERE/'measurements.npz',ids=names,features=features,crc=crcs,areas=areas)

if __name__=='__main__':
    main()

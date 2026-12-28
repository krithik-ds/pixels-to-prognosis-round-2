"""Private diagnostics. No test scans or parameter fitting."""
import numpy as np
from scipy import ndimage as ndi
from .preprocess import MODALITIES
from .config import save_json

def describe(item, cc, centers):
    y = item['seg']
    scans = {}
    for k, x, fg in zip(MODALITIES, item['img'], item['fg']):
        values = x[fg].astype('f')
        scans[k] = dict(nonzero=int(values.size),
                        normalized_p01_p50_p99=np.percentile(values,[1,50,99]).tolist())
    components = []
    for i, sl in enumerate(ndi.find_objects(cc),1):
        labels = y[sl][cc[sl] == i]
        components.append(dict(center_crop_xyz=centers[i-1], voxels=int(labels.size),
            extents=[s.stop-s.start for s in sl], touches_crop=any(
                s.start==0 or s.stop==n for s,n in zip(sl,y.shape)),
            label_counts=np.bincount(labels,minlength=4)[1:].tolist()))
    m=item['meta']
    return dict(components=components, scans=scans, crop=list(y.shape),
                policy=m['policy'], warnings=m['problems'],
                labels_outside_all_scans=int(np.count_nonzero((y>0)&~item['fg'].any(axis=0))))

def summarize(stats, split):
    report={}
    for group in ('train','val'):
        rows=[stats[i] for i in split[group]]
        sizes=[c['voxels'] for r in rows for c in r['audit']['components']]
        report[group]=dict(patients=len(rows), absent_ET=sum(r['ET']==0 for r in rows),
            multiple=sum(r['lesions']>1 for r in rows), components=len(sizes),
            component_counts_1_2to9_10to99_100to999_1000plus=np.histogram(
                sizes,[1,2,10,100,1000,np.inf])[0].tolist(),
            p05_p50_p95={k:np.percentile([r[k] for r in rows],[5,50,95]).tolist()
                         for k in ('WT','TC','ET','lesions')},
            flagged=[i for i in split[group] if stats[i]['audit']['warnings']
                     or stats[i]['audit']['labels_outside_all_scans']])
    return report

def write(out, stats, split):
    summary=summarize(stats,split)
    save_json(out/'dataset_audit.json',dict(summary=summary,
        patients={i:dict(split=g,**stats[i]['audit']) for g in ('train','val') for i in split[g]}))
    print('Training audit', summary['train'],flush=True)

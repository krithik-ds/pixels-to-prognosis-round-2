"""Inference-only extension. Keep the original training package intact."""
import numpy as np
from scipy import ndimage as ndi
from pxp import predict
from pxp.score85 import CONN
from pxp.postprocess import labels_from_masks

def candidates():
    ops = [dict(views=['base'], thresholds=[.5]*3, filter_weak=False, rescue=False)]
    for wt,tc,et,rescue in [
        (.6,.5,.6,False), (.55,.5,.6,False), (.6,.5,.5,False),
        (.6,.55,.6,False), (.6,.5,.6,True), (.55,.5,.6,True),
        (.6,.5,.55,False), (.6,.45,.6,False), (.5,.5,.6,False)]:
        ops.append(dict(views=['base','final','wide'],thresholds=[wt,tc,et],
                        filter_weak=False,rescue=rescue))
    return ops

def masks(sources, choices):
    avg = None
    cc = support = None
    for op in choices:
        if len(op['views']) == 1:
            yield predict.decode(sources['base'],op['thresholds'],False)
            continue
        if avg is None:
            avg = sources['base'].copy()
            avg += sources['final']
            avg += sources['wide']
            avg /= 3
        wt,tc,et = [a>=t for a,t in zip(avg,op['thresholds'])]
        if op['rescue']:
            # Restore detached regions supported by all three views at baseline
            # confidence, only when the stricter mask misses the whole region.
            if cc is None:
                cc,n = ndi.label(avg[0]>=.5,CONN)
                support = np.ones(wt.shape,bool)
                for k in op['views']:
                    support &= sources[k][0]>=.5
            keep = np.zeros(n+1,bool)
            keep[cc[support]] = True
            keep[cc[wt]] = False
            keep[0] = False
            wt |= keep[cc] & support
        tc &= wt
        et &= tc
        yield labels_from_masks(wt,tc,et)

def rank_options(g):
    # Use the weaker gain across both surface distance conventions.
    trimmed = (g.sum(0)-g.max(0))/(len(g)-1)
    lower = np.minimum(trimmed, np.clip(g,-2,2).mean(0))
    rank = (lower - .5*g.std(0,ddof=1)/np.sqrt(len(g))).min(1)
    eligible = (g[:,:,0]>0).mean(0)>=.55
    eligible[0] = True
    rank[0] = 0
    return int(np.where(eligible,rank,-np.inf).argmax()), rank, eligible


def assess(rows, seed):
    totals = np.array([[[m['total'],m['total_pooled']] for m in row] for row in rows])
    gains = totals - totals[:, :1]
    if len(rows)<10 or not np.isfinite(gains).all():
        raise ValueError('Insufficient or invalid validation scores')
    j,rank,eligible = rank_options(gains)
    rng = np.random.default_rng(seed)
    folds = []
    repeats = 25
    held_scores = np.zeros((repeats,len(rows),2))
    for repeat in range(repeats):
        for held in np.array_split(rng.permutation(len(rows)),5):
            k,_,_ = rank_options(np.delete(gains,held,axis=0))
            held_scores[repeat,held] = gains[held,k]
            folds.append(dict(repeat=repeat,selected=k,held=held.tolist(),
                candidate_gain=float(gains[held,j,0].mean()),
                independent_gain=float(gains[held,k,0].mean()),
                pooled_gain=float(gains[held,k,1].mean())))
    cv = held_scores.mean(axis=(0,1))
    stable = (held_scores.mean(axis=1)>0).all(axis=1).mean()
    reasons = []
    if not j:
        reasons.append('No eligible option beat baseline on robust rank')
    if cv.min()<=0 or stable<.6:
        reasons.append('Selection gains inconsistent across held-out patients')
    if j and np.mean([f['candidate_gain']>0 for f in folds])<.6:
        reasons.append('Provisional option improved too few folds')
    selected = 0 if reasons else j
    means = []
    for i in range(totals.shape[1]):
        m = {key:float(np.mean([row[i][key] for row in rows])) for key in rows[0][i]}
        d = gains[:,i,0]
        m.update(wins=int((d>0).sum()),median_gain=float(np.median(d)),
                 gain_without_best=float((d.sum()-d.max())/(len(d)-1)),
                 gain=float(d.mean()),se=float(d.std(ddof=1)/np.sqrt(len(d))),
                 rank_score=float(rank[i]),eligible=bool(eligible[i]),
                 mean_dice=float(np.mean([m['dice_'+k] for k in ('WT','TC','ET')])))
        means.append(m)
        print('Option',i,'score',round(m['total'],4),'wins',m['wins'],
              'Dice',round(m['mean_dice'],5),flush=True)
    assess.report = dict(provisional=j,selected=selected,reasons=reasons,
        repeats=repeats,held_gain=cv.tolist(),positive_repeat_fraction=float(stable),
        warning='Repeated splits reuse the same validation patients. Gains are exploratory.')
    print('Selection:',assess.report,flush=True)
    if selected==0:
        print('Baseline retained. Skip duplicate submission.',flush=True)
    return selected,means,folds


def install():
    predict.candidates=candidates
    predict.masks=masks
    predict.assess=assess
    original_save = predict.save_json
    def save_report(path,data):
        if path.name=='validation.json':
            data['selection']=assess.report
        original_save(path,data)
    predict.save_json=save_report

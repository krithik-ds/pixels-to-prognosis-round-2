import json
from pathlib import Path
from refine import candidates, masks, assess, predict, install, np
root=Path('Output')
x=json.loads((root/'V6_prediction/scratch_eval/validation.json').read_text())
assert predict.state5.source_key()==json.loads((root/'V6_completed/scratch_model/complete.json').read_text())['code']
ops=candidates()
old=predict.masks
install()
s={k:np.random.default_rng(i).random((3,16,16,16),dtype='f') for i,k in enumerate(['base','final','wide'])}
all_masks=list(masks(s,ops))
for op,mask in zip(ops,all_masks):
    assert np.array_equal(mask,next(masks({k:s[k] for k in op['views']},[op])))
    if not op['rescue']:
        assert np.array_equal(mask,next(old(s,[op])))
hits=[]
assert len(predict.compare({'seg':all_masks[1]},s,ops,hits))==len(ops)==len(hits)
for p in s.values():
    p.fill(0)
    p[0,2,2,2]=.52
    p[0,9,9,9]=.8
    p[0,9,9,10]=.52
s['wide'][0,2,2,3]=.95
r=list(masks(s,ops))[5]
assert r[2,2,2]==2 and r[9,9,9]==2 and r[9,9,10]==0
rows=[[r[0],r[25]] for r in x['patients'].values()]
j,m,f=assess(rows,42)
assert j==1 and m[1]['wins']==36
for a,b in rows:
    for k in ['total','total_pooled']: b[k]=a[k]+.4
assert assess(rows,42)[0]==1
print('OK')
assert len(f)==125
for repeat in range(25):
    assert sorted(i for fold in f if fold['repeat']==repeat for i in fold['held'])==list(range(46))
for i,(a,b) in enumerate(rows):
    for key in ['total','total_pooled']:
        b[key]=a[key]+(20 if i==0 else -.01)
assert assess(rows,42)[0]==0
for a,b in rows:
    b['total']=a['total']+.4
    b['total_pooled']=a['total_pooled']-.05
assert assess(rows,42)[0]==0
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    dest=Path(tmp)/'validation.json'
    predict.save_json(dest,{})
    assert json.loads(dest.read_text())['selection']['selected']==0
from pxp.score85 import Patient
gt=np.zeros((12,12,12),'B')
gt[3:5,3:5,3:5]=3
probs={k:np.zeros((3,12,12,12),'f') for k in s}
for p in probs.values():
    p[:,3:5,3:5,3:5]=.8
    p[0,9,9,9]=.51
scores=predict.compare({'seg':gt},probs,ops)
assert scores==[Patient(gt).score(mask) for mask in masks(probs,ops)]
print('Regression checks passed')

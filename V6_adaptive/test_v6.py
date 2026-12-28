import tempfile
from pathlib import Path
import torch, numpy as np
from pxp import learn, sampling, prepare, predict, encoder, loss, state5
from pxp.score85 import Patient

torch.set_num_threads(2)
assert learn.allowance(0,2)==14100 and learn.allowance(6,2)==3300
for used,n in [(None,2),(8,2),(8.8,2),(0,1),(-1,2),(False,2)]:
    try: learn.allowance(used,n)
    except ValueError: continue
    raise AssertionError('budget')
cfg=learn.config(32,1)
cfg.train.total_steps=10
cfg.train.workers=0
seg=np.zeros((32,)*3,np.uint8)
seg[12:16,12:16,12:16]=3
seg[18,18,18]=2
with tempfile.TemporaryDirectory(dir='.') as tmp:
    folder=Path(tmp)
    stats=prepare.pack(folder,'toy',dict(img=np.random.default_rng(0).normal(size=(4,32,32,32)).astype('f'),seg=seg,fg=np.ones((4,32,32,32),bool),meta={'source_sha256':{},'policy':'shared_grid','problems':[]}))
    assert stats['lesions']==2
    ds=sampling.Patients(folder,{'patients':{'toy':stats},'split':{'train':['toy']}},cfg)
    for serial in range(20):
        batch=[z.unsqueeze(0) for z in ds[0,serial]]
        _,y,a=sampling.augment(batch,'cpu',42,serial)
        assert (y[:,0]>=y[:,1]).all() and (y[:,1]>=y[:,2]).all()
        assert (y[:,0][a]==1).all()
        if a.sum()==2: break
    assert a.sum()==2
    z=torch.zeros_like(y,requires_grad=True)
    loss.component_loss(z,a).backward()
    assert (z.grad[:,0][a]<0).all() and torch.count_nonzero(z.grad)==2
    assert loss.component_loss(z,a&False)==0
    engine=learn.Engine(cfg,['cpu'])
    engine.update(batch)
    assert engine.step==1
    state5.save_step(folder/'recovery',engine.state(),'toy',['toy'],0.2)
    for sig,h in [('other',1),('toy',0)]:
        try: state5.restore(folder,sig,h)
        except ValueError: continue
        raise AssertionError('resume')
    old=state5.restore(folder,'toy',0.3)
    resumed=learn.Engine(cfg,['cpu'],old['state'])
    resumed.update(batch)
    assert resumed.step==2
prob=np.stack([seg>0,seg==3,seg==3]).astype('f')
scores=predict.compare({'seg':seg},dict.fromkeys(['base','wide','final'],prob),predict.candidates())
assert all(abs(s['total']-85)<1e-6 for s in scores)
assert predict.assess([scores]*46,42)[0]==0
vol=np.zeros(encoder.SHAPE,np.uint8)
vol[:32,:32,:32]=seg
assert np.array_equal(encoder.decode(encoder.encode(vol)),vol)
print('Passed CPU checks including scratch update, recovery, scoring and RLE')
from pxp import audit
assert [c['voxels'] for c in stats['audit']['components']]==[64,1]
summary=audit.summarize({'a':stats,'b':stats},{'train':['a'],'val':['b']})
assert summary['train']['component_counts_1_2to9_10to99_100to999_1000plus']==[1,0,1,0,0]
prob[:,18,18,18]=0
hits=[]
predict.compare({'seg':seg},{'base':prob},predict.candidates()[:1],hits)
assert hits==[[1]]
print('Passed audit checks')
# Every region remains a uniform sample over exactly its own foreground voxels.
from pxp.shared import extract
from pxp.preprocess import restore_orientation
with tempfile.TemporaryDirectory(dir='.') as tmp:
    folder=Path(tmp)
    labels=seg.copy()
    labels[14,14,14]=1
    item=dict(img=np.zeros((4,*labels.shape),'e'),seg=labels,fg=np.ones((4,*labels.shape),bool),meta={'source_sha256':{},'policy':'shared_grid','problems':[]})
    row=prepare.pack(folder,'case',item)
    for region,mask in [('WT',labels>0),('TC',(labels==1)|(labels==3)),('ET',labels==3)]:
        assert np.array_equal(np.sort(item['voxels'][:row[region]]),np.flatnonzero(mask))
    meta=dict(patients={'case':row},split={'train':['case']})
    expanded=folder/'expanded'
    expanded.mkdir()
    sampling.stage(folder,expanded,meta,lambda:None)
    raw=sampling.Patients(folder,meta,cfg)
    staged=sampling.Patients(expanded,meta,cfg)
    for i in range(30):
        assert all(torch.equal(x,y) for x,y in zip(raw[0,i],staged[0,i]))
print('Passed indexed sampling and staged cache tests')
from pxp import adapt
import copy
train_only={'patients':{'a':stats,'held':{}},'split':{'train':['a'],'val':['held']}}
fitted=adapt.fit(copy.deepcopy(cfg),train_only)
assert .35 < fitted.train.mean_component_probability < .45
x,y,a=sampling.augment(batch,'cpu',42,2,fitted.train.intensity)
assert x.shape==batch[0].shape and torch.isfinite(x).all()
assert torch.equal(x,sampling.augment(batch,'cpu',42,2,fitted.train.intensity)[0])
assert np.isclose(sum(adapt.probabilities(cfg.train.sample_probs,stats)),1)
assert adapt.imbalance({'audit':{'components':[{'voxels':2}]},'WT':2})==0
learn.Engine(fitted,['cpu']).update(batch)
print('Passed training-only calibration and adaptive scratch update')

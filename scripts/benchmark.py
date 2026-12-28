"""Local CPU microbenchmarks using generated labels only."""
import numpy as np
from time import perf_counter
from pxp import sampling,score85
rng=np.random.default_rng(42)
y=np.zeros((153,189,147),np.uint8)
y[60:105,60:105,60:105]=2
y[75:90,75:90,75:90]=1
y[75:80,75:90,75:90]=3
v=np.concatenate([np.flatnonzero(y==l).astype(np.int32) for l in (3,1,2)])
def measure(f,n):
    f()
    times=[]
    for _ in range(3):
        start=perf_counter()
        for i in range(n):f()
        times.append((perf_counter()-start)*1000/n)
    return round(float(np.median(times)),5)
print('WT centre selection, ms/draw',measure(lambda:np.unravel_index(rng.choice(np.flatnonzero(y>0)),y.shape),40),measure(lambda:sampling.draw(v,len(v),y.shape,rng),5000))
g=y>0
p=g.copy()
p[15:25,15:25,15:25]=True
cc=score85.ndi.label(g,score85.CONN)
assert score85.lesions(p,g)==score85.lesions(p,g,cc)
print('WT lesion scoring, ms/mask',measure(lambda:score85.lesions(p,g),4),measure(lambda:score85.lesions(p,g,cc),4))

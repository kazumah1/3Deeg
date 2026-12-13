import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from itertools import product
fig,ax=plt.subplots(figsize=(16,3.3))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,16),ylim=(0,3.3),aspect='equal');ax.axis('off')
ink='#243751'; teal='#19776f'; rng=np.random.default_rng(8)
def chair(cx,cy,angle,points=False,scale=.7):
    boxes=[([0,0,.3],[1,.88,.13]),([0,.38,.8],[1,.14,.88])]+[([x,y,-.13],[.12,.12,.8]) for x,y in product([-.39,.39],[-.32,.32])]
    def project(v):
        x,y,z=v.T
        h=x*np.cos(angle)-y*np.sin(angle); d=x*np.sin(angle)+y*np.cos(angle)
        return np.c_[cx+scale*h,cy+scale*(z+.3*d)]
    for center,size in boxes:
        c=np.array(center); b=np.array(size)
        if points:
            a=rng.uniform(-.5,.5,(170,3)); ii=rng.integers(3,size=len(a));a[np.arange(len(a)),ii]=rng.choice([-.5,.5],len(a));v=project(c+a*b);ax.scatter(*v.T,s=1.7,color=teal if center[2]>0 else ink,linewidths=0)
        else:
            v=np.array(list(product([-.5,.5],repeat=3)));p=project(c+v*b)
            for i,j in product(range(8),repeat=2):
                if i<j and np.count_nonzero(v[i]!=v[j])==1:ax.plot(*p[[i,j]].T,color=ink,linewidth=.85)
def label(x,t): ax.text(x,.45,t,ha='center',va='center',fontsize=17,color=ink)
def arrow(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=19,linewidth=1.7,color=ink))
for x,a in zip([.85,1.8,2.75],[-.55,.2,.85]):chair(x,1.76,a)
label(1.8,'Static and rotating views')
for y in [1.59,2.17]:
    x=np.linspace(4.1,6.0,240);w=np.sin(15*x+y)+.55*np.sin(29*x)+.2*np.cos(56*x+y);ax.plot(x,y+.12*w,color=teal,lw=1.5)
label(5.05,'Recorded EEG')
ax.text(8.65,1.91,'Static + dynamic\nEEG encoder',ha='center',va='center',fontsize=18,color=ink,bbox=dict(boxstyle='round,pad=.45',fc='#e7f1ef',ec=teal,lw=1.4))
ax.text(11.76,2.32,'Shape',ha='center',fontsize=16,color=ink);ax.text(11.76,1.32,'Color',ha='center',fontsize=16,color=ink)
chair(14.55,1.76,-.55,True,1.05);label(14.5,'Colored point cloud')
for a in [(3.26,1.9,3.92,1.9),(6.18,1.9,7.28,1.9),(10.02,1.9,11,2.44),(10.02,1.9,11,1.43),(12.32,2.44,13.55,1.92),(12.32,1.43,13.55,1.92)]:arrow(*a)
fig.savefig('docs/eeg-followup/figures/neuro3d-pipeline.png',dpi=180,facecolor='white')

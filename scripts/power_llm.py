# smallest effect the language-model stage can detect, with the learned model standing in for the LLM. Development seeds.
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_llm import shadow
from dtom.robust import game as G
from dtom.adapt import estimators as est
SW=dict(kind='switch',prior=.5,hazard=.02); E=600
for B in (1,2):
    S={}
    for z in (0,1):
        Z=np.full((E,60),float(z)); R=G.run(.5,'filter',6000,E,Z,B,record=True); x=R['x']
        for nm in ('learned','filter'):
            s=G.source(nm,x['crit'],G.params(),6000,(0,0)); e=est.make(SW,E); U1,U2,ph=[],[],[]
            for t in range(60):
                if t: o=x['obs'][:,t-1]; e.step(s.update(o[...,0],o[...,1],o[...,2],x['dec'][:,(t-1)//5]))
                if t%5==0: a,b=s.utilities(np.ones_like(x['crit'])); U1.append(a);U2.append(b);ph.append(e.phi.copy())
            U1,U2,ph=map(np.array,(U1,U2,ph))
            for k in range(E):
                r=dict(src={nm:dict(U1=U1[:,k],U2=U2[:,k],evidence=ph[:,k])},budget=B,crit=x['crit'][k],true=x['true'][k])
                for f in (.3,.5,'evidence'): S.setdefault((nm,f),np.zeros((2,E)))[z,k]=shadow(r,nm,f)
    base=S['learned',.5].mean()
    for a,b,l in ((('learned','evidence'),('learned',.5),'adaptive vs 0.5'),(('learned','evidence'),('learned',.3),'adaptive vs 0.3'),(('learned','evidence'),('filter','evidence'),'learned vs filter')):
        d=(S[b]-S[a]).mean(0); sd=d.std(ddof=1)
        print('replay budget',B,l,'effect %.3f'%(d.mean()/base),{n:round(2.8*sd/n**.5/base,3) for n in (30,50,100,200)})
    a=[[G.run(f,s,6000,E,np.full((E,60),float(z)),B)['loss'] for z in (0,1)] for f,s in ((SW,'learned'),(.5,'learned'),(SW,'filter'))]
    a=[np.mean(q,0) for q in a]
    for i,l in ((1,'adaptive vs 0.5'),(2,'learned vs filter')):
        d=a[i]-a[0]; print('closed loop budget',B,l,'effect %.3f'%(d.mean()/a[i].mean()),{n:round(2.8*d.std(ddof=1)/n**.5/a[i].mean(),3) for n in (30,50,100,200)})

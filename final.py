import numpy as np,json,pandas as pd,sys
from ana import nb,v
from itertools import product
TFN={'A':'All 5-min','B':'Trend+momentum 15-min, rest 5-min','C':'Trend 60, momentum 15, rest 5-min','D':'All 15-min'}
G=['Trend','Momentum','Direction','Retest']
import os;OUT=os.environ.get('OUT','results')
MN=int(sys.argv[1]);SM=int(sys.argv[2])
def go(suf,mn=MN,per=24,sm=SM):
    S=[];TRs=[];TEs=[];Y=[]
    for t in 'ABCD':
        st=np.load(f'st_{t}{suf}.npy',mmap_mode='r');M=json.load(open(f'meta_{t}{suf}.json'));P=M['P'];k=round(P*.6) if P>4 else 2
        tot=np.zeros((65536,4))
        for i in range(len(st)):tot+=st[i,:k].sum(0)
        a=tot[:,2]/np.maximum(tot[:,0],1);c=[]
        for p in product(range(1,5),repeat=4):
            z=np.where((nb==p).all(1)&(tot[:,0]>=mn))[0]
            if len(z):c.append(z[np.argmax(a[z])])
        c=np.array(sorted(c,key=lambda x:-a[x])[:per])
        S+=[(t,x) for x in c];TRs.append(st[:,:k][:,:,c].sum(1));TEs.append(st[:,k:][:,:,c].sum(1));Y.append(st[:,:,c].sum(0))
    TR=np.concatenate(TRs,1);TE=np.concatenate(TEs,1);nm=M['names']
    rows=[]
    for i,(t,x) in enumerate(S):
        A=TR[:,i].sum(0);B=TE[:,i].sum(0);r=dict(ID=f'{t}{i%per+1:02d}',Mix='+'.join(map(str,nb[x])),Timeframes=TFN[t])
        for g in range(4):r[G[g]]=' + '.join(nm[4*g+b] for b in range(4) if x>>(4*g+b)&1)
        r.update(n1=A[0],w1=A[1]/A[0]*100,a1=A[2]/A[0],o1=A[3]/A[0],n2=B[0],w2=B[1]/B[0]*100,a2=B[2]/B[0],o2=B[3]/B[0]);rows.append(r)
    s=pd.DataFrame(rows);R=[];Y=np.concatenate(Y,1);print(suf,'cuts',M['first'],M['cut'],M['last'],'choose on first',k,'of',P);print(' all 96 by period: net',(Y[:,:,2].sum(1)/Y[:,:,0].sum(1)).round(4),'option',(Y[:,:,3].sum(1)/Y[:,:,0].sum(1)).round(2))
    for y in range(P):s[f'net_p{y+1}']=Y[y,:,2]/np.maximum(Y[y,:,0],1)
    for i,sy in enumerate(M['sym']):
        n=TR[i,:,0];x=np.where(n>=sm,TR[i,:,2]/np.maximum(n,1),-9);j=x.argmax()
        if x[j]<=-9:continue
        A=TR[i,j];B=TE[i,j];z=max(B[0],1);R.append(dict(Stock=sy,ID=s.ID[j],n1=A[0],w1=A[1]/A[0]*100,a1=x[j],o1=A[3]/A[0],n2=B[0],w2=B[1]/z*100,a2=B[2]/z,o2=B[3]/z))
    R=pd.DataFrame(R)
    w=lambda d,c,n:(d[c]*d[n]).sum()/d[n].sum()
    print(suf,'96:',len(s),'train',round(w(s,'a1','n1'),4),'test',round(w(s,'a2','n2'),4),'opt',round(w(s,'o1','n1'),2),round(w(s,'o2','n2'),2),'win',round(w(s,'w2','n2'),1),'n',s.n1.sum()+s.n2.sum(),'test>0',(s.a2>0).sum(),'both',((s.a1>0)&(s.a2>0)).sum())
    print(s.groupby(s.ID.str[0]).a2.agg(['mean','max']).round(4).T.to_string())
    print('stocks',len(R),'train',round(w(R,'a1','n1'),4),'win',round(w(R,'w1','n1'),1),'-> test',round(w(R,'a2','n2'),4),'opt',round(w(R,'o2','n2'),2),'win',round(w(R,'w2','n2'),1),'both+',((R.a1>0)&(R.a2>0)).sum(),'opt both+',((R.o1>0)&(R.o2>0)).sum(),'n test',R.n2.sum())
    return s,R
s,R=go('atr');s.to_csv(OUT+'/strategies_96.csv',index=False);R.to_csv(OUT+'/stock_match.csv',index=False);go('s')
R.to_csv(OUT+'/stock_match.csv',index=False)

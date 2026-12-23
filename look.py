# no-peeking test: signals from data cut off at a candle must equal the signals from the full data
import sys;sys.argv=['x','--tf','60,15,5'];import combo as C,numpy as np,pandas as pd
bad=tot=0
for k in ('NSE_EQ_25','NSE_EQ_13','NSE_EQ_3563'):
    d=C.load(k);d['nb']=0.;tp=((d.high+d.low+d.close)/3*d.volume).groupby(d.day).cumsum();d['vw']=tp/d.volume.groupby(d.day).cumsum()
    D=d.groupby('day').agg(H=('high','max'),L=('low','min'),C=('close','last'));p=(D.H+D.L+D.C)/3;b=(D.H+D.L)/2;d['top']=d.day.map(np.maximum(b,2*p-b).shift(1));d['bot']=d.day.map(np.minimum(b,2*p-b).shift(1))
    def sig(d,i):
        r=[]
        for s in (1,-1):
            for g,n in enumerate((60,15,5,5)):
                f,mp=C.frame(d,n)
                for x in C.group(f,g,s):r.append(np.nan_to_num(np.asarray(x,float))[mp[i]] if mp[i]>=0 else 0)
        return np.array(r)>0
    for i in np.random.default_rng(1).integers(3000,len(d)-100,40):
        bad+=(sig(d,i)!=sig(d.iloc[:i+1].copy(),i)).sum();tot+=32
print('signals that change when the future is removed:',bad,'of',tot)

import numpy as np,json,sys
from itertools import product
m=np.arange(65536);nb=np.stack([[bin((x>>(4*g))&15).count('1') for x in m] for g in range(4)],1);v=(nb>0).all(1)
def an(tag,mn=300,sm=8,K=96):
    st=np.load(f'st{tag}.npy',mmap_mode='r');M=json.load(open(f'meta{tag}.json'));P=M['P'];k=round(P*.6) if P>4 else 2
    TR=np.stack([st[i,:k].sum(0) for i in range(len(st))]);TE=np.stack([st[i,k:].sum(0) for i in range(len(st))])
    A=TR.sum(0,dtype=float);B=TE.sum(0,dtype=float);d=lambda X,j:X[...,j]/np.maximum(X[...,0],1)
    a,b,ao,bo=d(A,2),d(B,2),d(A,3),d(B,3);ok=v&(A[:,0]>=mn)&(B[:,0]>=mn)
    print('\n==',tag,'enough trades',ok.sum(),'| train>0',(a[ok]>0).sum(),'test>0',(b[ok]>0).sum(),'both',((a>0)&(b>0)&ok).sum(),'| opt>0 train',(ao[ok]>0).sum(),'both',((ao>0)&(bo>0)&ok).sum(),'| corr',np.corrcoef(a[ok],b[ok])[0,1].round(3),'| avg',np.average(a[ok],weights=A[ok,0]).round(4),np.average(b[ok],weights=B[ok,0]).round(4))
    c=[]
    for p in product(range(1,5),repeat=4):
        z=np.where((nb==p).all(1)&(A[:,0]>=mn))[0]
        if len(z):c.append(z[np.argmax(a[z])])
    np_=len(c);c=np.array(sorted(c,key=lambda x:-a[x])[:K]);s=lambda X,j:(X[c,j].sum()/X[c,0].sum())
    print(' patterns',np_,'chosen',len(c),'train net %.4f opt %.2f win %.3f | test net %.4f opt %.2f win %.3f'%(s(A,2),s(A,3),s(A,1),s(B,2),s(B,3),s(B,1)),'test>0:',(b[c]>0).sum())
    R=[]
    for i in range(len(st)):
        n=TR[i,c,0];x=np.where(n>=sm,TR[i,c,2]/np.maximum(n,1),-9);j=x.argmax()
        if x[j]>-9:R.append((i,c[j],*TR[i,c[j]],*TE[i,c[j]]))
    R=np.array(R);n=R[:,6]
    print(' stock match',len(R),'train %.4f'%(R[:,4].sum()/R[:,2].sum()),'test net %.4f opt %.2f win %.3f'%(R[:,8].sum()/n.sum(),R[:,9].sum()/n.sum(),R[:,7].sum()/n.sum()),'positive on test',(R[:,8]>0).sum(),'of',(n>0).sum())
    return M,A,B,c,R,TR,TE
if __name__=='__main__':
    for t in sys.argv[1:]:an(t)

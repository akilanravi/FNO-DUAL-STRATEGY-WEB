import json,gzip,sys,numpy as np
J=json.load(gzip.open(sys.argv[1]+'/stats.json.gz'));S={k:v for k,v in J['sym'].items() if 'R' in v};print(len(S),J['first'],J['cut'],J['last'])
f=lambda q:(sum(x[0] for x in q),round(sum(x[1] for x in q)/max(1,sum(x[0] for x in q))*100,1),round(sum(x[2] for x in q)/max(1,sum(x[0] for x in q)),4),round(sum(x[3] for x in q)/max(1,sum(x[0] for x in q)),4))
al=[(s,i) for s in S for i in S[s]['R']];print('all n,win,gross,net',f([S[s]['R'][i]['a'] for s,i in al]),'train',f([S[s]['R'][i]['tr'] for s,i in al]),'test',f([S[s]['R'][i]['te'] for s,i in al]))
print('top3 full',f([S[s]['R'][i]['a'] for s in S for i in S[s]['P']]))
print('picked on train: train',f([S[s]['R'][i]['tr'] for s in S for i in S[s]['Q']]),'test',f([S[s]['R'][i]['te'] for s in S for i in S[s]['Q']]),'positive in test',sum(S[s]['R'][i]['te'][3]>0 for s in S for i in S[s]['Q']),'of',sum(len(S[s]['Q']) for s in S))
I=sorted({i for s,i in al});z={i:f([S[s]['R'][i]['a'] for s in S]) for i in I}
for i in sorted(I,key=lambda i:-z[i][3])[:6]+I[:3]+['B-S01','B-S02','B-S96']:print(i,z[i])
print('few-trade strategies',[(i,z[i][0]) for i in I if z[i][0]<20*len(S)])

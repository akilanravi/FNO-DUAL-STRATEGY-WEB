"""5 years of 1-minute Dhan candles for the F&O list + indices. Reads the token from the environment only and never prints it."""
import io,json,os,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
import pandas as pd,requests
IST=timezone(timedelta(hours=5,minutes=30));OUT='c1';F=['timestamp','open','high','low','close','volume'];os.makedirs(OUT,exist_ok=True)
H={'access-token':os.environ['DHAN_ACCESS_TOKEN'].strip(),'client-id':os.environ.get('DHAN_CLIENT_ID','').strip()}
J=json.load(open('symbol_files.json'))
try:
    m=pd.read_csv(io.BytesIO(requests.get('https://images.dhan.co/api-data/api-scrip-master-detailed.csv',timeout=90).content),dtype=str).fillna('');m.columns=m.columns.str.strip().str.upper()
    x=m[m.INSTRUMENT.isin(['OPTIDX','FUTIDX'])]
    for a,b in x[['UNDERLYING_SYMBOL','UNDERLYING_SECURITY_ID']].drop_duplicates().values:
        if a in('SENSEX','MIDCPNIFTY') and b.isdigit():J[a]='IDX_I_'+b
except Exception as e:print('master not read',type(e).__name__)
json.dump(J,open('files.json','w'));print({k:v for k,v in J.items() if v.startswith('IDX')},len(J),flush=True)
end=(datetime.now(IST)+timedelta(days=1)).date();start=end-timedelta(days=1827);L=threading.Lock();nx=[0.];stop=threading.Event()
def ask(b):
    for a in range(9):
        if stop.is_set():return None
        with L:
            w=max(0,nx[0]-time.monotonic());nx[0]=time.monotonic()+w+.3
        time.sleep(w)
        try:r=requests.post('https://api.dhan.co/v2/charts/intraday',headers=H,json=b,timeout=60)
        except requests.RequestException:time.sleep(2);continue
        if r.status_code in(401,403):
            stop.set();print('DHAN SIGN-IN FAILED',r.status_code,flush=True);return None
        if r.status_code==429 or r.status_code>=500:time.sleep(1.5*(a+1));continue
        try:p=r.json()
        except ValueError:continue
        if r.ok and all(k in p for k in F):return pd.DataFrame({k:p[k] for k in F})
        return str(p.get('errorCode',''))+' '+str(p.get('errorMessage',''))[:80]
    return 'gave up'
def one(q):
    s,k=q;seg,sid=k.rsplit('_',1);P=[];err=[];a=start
    while a<end and not stop.is_set():
        b=min(a+timedelta(days=85),end);r=ask(dict(securityId=sid,exchangeSegment=seg,instrument='INDEX' if seg=='IDX_I' else 'EQUITY',interval='1',oi=False,fromDate=f'{a} 00:00:00',toDate=f'{b} 00:00:00'))
        if isinstance(r,pd.DataFrame):P.append(r)
        else:err.append(f'{a}:{r}')
        a=b
    if stop.is_set() or not P:return s,0,'','',err
    d=pd.concat(P).drop_duplicates('timestamp').sort_values('timestamp')
    if not len(d):return s,0,'','',err
    d['datetime']=pd.to_datetime(d.timestamp.astype('int64'),unit='s',utc=True).dt.tz_convert('Asia/Kolkata');d=d.drop(columns='timestamp')
    d.to_parquet(f'{OUT}/{k}.parquet',index=False);return s,len(d),str(d.datetime.iloc[0]),str(d.datetime.iloc[-1]),err
R=[];t=time.time()
with ThreadPoolExecutor(6) as p:
    for i,r in enumerate(p.map(one,sorted(J.items(),key=lambda z:not z[1].startswith('IDX')))):
        R.append(r)
        if i%10==0:print(i,r[:4],r[4][:2],round(time.time()-t),'s',flush=True)
pd.DataFrame(R,columns=['symbol','bars','first','last','errors']).to_csv('results/coverage.csv',index=False)
n=sum(r[1]>0 for r in R);print('downloaded',n,'of',len(R),flush=True)
open('ok1','w').write('1') if n>=.9*len(R) else None

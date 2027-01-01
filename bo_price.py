import json,time
import nifty_algo_prices as N
import bo_data
memo={};ALT={};t0=time.time()
def get(*k):
    if k not in memo: memo[k]=N.feed(*k)
    return memo[k]
for i,t in enumerate(sorted(bo_data.A,reverse=True)+sorted(bo_data.B,reverse=True)):
    if len(memo)>300: memo.clear()
    try: r=N.price([*t],get)
    except Exception as e: print("error",t[0],type(e).__name__); r=None
    al={};n=round((t[8]-t[5])/50)
    for q in (n,n-1,n+1,n-2,n+2):
        f=get(t[0],t[2],q) or {}
        al.update({w:v[0] for w,v in f.items() if t[3]-2<=w<=t[4]+6 and abs(v[2]-t[8])<1})
    ALT[f"{t[0]} {t[3]} {t[4]}"]={"r":list(r) if r else None,"al":al}
    if i%40==0: print(i,t[0],r,round(time.time()-t0),flush=True); json.dump(ALT,open("bo_out.json","w"))
json.dump(ALT,open("bo_out.json","w"));print("done",len(ALT),sum(bool(v["r"]) for v in ALT.values()),round(time.time()-t0))

"""One-time check. Prints only yes/no results, HTTP codes and Dhan's error text. Never prints the token or any client ID."""
import base64, json, os, re, time, urllib.error, urllib.request
raw_c, raw_t = os.environ.get("CID", ""), os.environ.get("TOK", ""); cid, tok = raw_c.strip(), raw_t.strip()
hide = lambda s: re.sub(r"\d{6,}", "[hidden]", s.replace(tok, "[hidden]") if tok else s)[:220]
print("client ID saved:", bool(cid), "| digits only:", cid.isdigit(), "| token saved:", bool(tok), "| space/newline inside:", bool(re.search(r"\s", cid + tok)))
own = ""
try:
    p = tok.split(".")[1]; j = json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4))); own = str(j.get("dhanClientId", ""))
    print("token's account = saved client ID:", "MATCH" if own == cid else "NO MATCH" if own else "token holds no ID")
    print("token expired:", time.time() > j.get("exp", 0), "| hours left:", round((j.get("exp", 0) - time.time()) / 3600, 1), "| type:", j.get("tokenConsumerType"))
except Exception as e: print("token could not be read:", type(e).__name__)
def call(name, path, body=None, c=cid):
    time.sleep(3.5)
    q = urllib.request.Request("https://api.dhan.co/v2" + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "python-requests/2.32", "access-token": tok, "client-id": c})
    try:
        with urllib.request.urlopen(q, timeout=25) as r: s, t = r.status, r.read().decode()
    except urllib.error.HTTPError as e: s, t = e.code, e.read().decode(errors="replace")
    except Exception as e: s, t = 0, type(e).__name__
    print(f"{name}: HTTP {s}", "OK" if s == 200 else hide(t)); return s, t
s, t = call("profile", "/profile")
if s == 200:
    p = json.loads(t); print("  data plan:", p.get("dataPlan"), "| valid until:", p.get("dataValidity"), "| profile ID = saved ID:", str(p.get("dhanClientId")) == cid)
b = {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I"}
call("option chain, saved client ID", "/optionchain/expirylist", b)
if own and own != cid: call("option chain, token's own ID", "/optionchain/expirylist", b, own)

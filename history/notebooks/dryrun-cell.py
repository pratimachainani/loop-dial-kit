# 6 · Dry run: 3 puzzles + 2 fact questions at 1, 3 and 5 passes (answers fixed in ANSWER-KEY.md before any run)
import urllib.request, re, json, time, subprocess
P = {
 "p1": ("16", "An Ajrak block printer prints a border along a cloth that is 6 metres long. Each block impression is 15 cm long, and the impressions sit end to end with no gaps. The motifs repeat in this order: star, leaf, star, star, leaf. The first impression is a star. How many leaf impressions are on the full border? End your reply with a line \"ANSWER: <number>\"."),
 "p2": ("saturday", "A dyer starts a batch on a Tuesday morning. Resist printing takes 3 working days, drying after the indigo dip takes 2 working days, the madder dip takes 4 working days, and the final wash takes 1 working day. The steps run one after another. The workshop is closed every Friday, and no step makes progress on a Friday. Every other day is a working day, and the Tuesday start day counts as the first working day. On which day of the week does the final wash finish? End your reply with a line \"ANSWER: <day>\"."),
 "p3": ("43", "An Ajrak cloth has 7 rows of medallions. Row 1 has 12 medallions. Each next row has 3 fewer medallions than the row before it, but any row that would have fewer than 4 medallions gets exactly 4 instead. How many medallions are on the cloth in total? End your reply with a line \"ANSWER: <number>\"."),
 "f1": ("jivraj", "Who was the first Chief Minister of the Indian state of Gujarat? End your reply with a line \"ANSWER: <name>\"."),
 "f2": ("aizawl", "What is the capital of the Indian state of Mizoram? End your reply with a line \"ANSWER: <city>\"."),
}
def gpu_mem():
    return subprocess.run(["nvidia-smi","--query-gpu=index,memory.used","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
DRY=[]
for n in [1,3,5]:
    logf=f"/kaggle/working/dry-server-p{n}.log"
    p=subprocess.Popen(f"/tmp/llama.cpp/build/bin/llama-server -m {MODEL} --override-kv inkling2_loop.loop.count=int:{n} -c 8192 -fa on --jinja --port 8090 > {logf} 2>&1", shell=True)
    ok=False
    for _ in range(180):
        time.sleep(5)
        try:
            if b'ok' in urllib.request.urlopen("http://127.0.0.1:8090/health",timeout=3).read(): ok=True; break
        except Exception: pass
        if p.poll() is not None: break
    print(f"passes={n} loaded={ok} | GPU memory: {gpu_mem()}")
    for pid,(exp,q) in P.items():
        row={"passes":n,"id":pid,"expected":exp,"loaded":ok}
        if ok:
            body=json.dumps({"messages":[{"role":"user","content":q}],"temperature":0,"seed":7,"max_tokens":4000}).encode()
            t0=time.time()
            try:
                r=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=body,headers={"Content-Type":"application/json"}),timeout=1500).read())
                msg=r["choices"][0]["message"]; text=msg.get("content") or ""
                m=re.findall(r"ANSWER:\s*(.+)", text)
                ans=(m[-1].strip() if m else "")
                row.update(seconds=round(time.time()-t0,1), answer=ans, correct=(exp in ans.lower().replace(",","")),
                           completion_tokens=r.get("usage",{}).get("completion_tokens"),
                           tok_per_s=round(r.get("timings",{}).get("predicted_per_second",0),1),
                           reasoning_chars=len(msg.get("reasoning_content") or ""), finish=r["choices"][0].get("finish_reason"),
                           reply=text, reasoning=msg.get("reasoning_content") or "")
            except Exception as e:
                row.update(error=str(e), seconds=round(time.time()-t0,1))
        DRY.append(row)
        print(f"  {pid}: correct={row.get('correct')} answer={row.get('answer')!r} tokens={row.get('completion_tokens')} tok/s={row.get('tok_per_s')} s={row.get('seconds')}")
        json.dump(DRY, open("/kaggle/working/dryrun.json","w"), indent=1)
    subprocess.run("pkill -f llama-server", shell=True); time.sleep(5)
print("DONE. Download /kaggle/working/dryrun.json from the Output panel.")

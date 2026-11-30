# 1 · GPUs and disk
import subprocess, shutil, json, time, os
print(subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv"],capture_output=True,text=True).stdout)
gpus=subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True).stdout.strip().splitlines()
print(subprocess.run(["df","-h","/tmp","/kaggle/working"],capture_output=True,text=True).stdout)
RESULT={"gpus":len(gpus)}
assert len(gpus)==2, "Need GPU T4 x2. Settings panel -> Accelerator -> GPU T4 x2, then Run All again."
print("OK: 2 GPUs")

# 2 · Build llama.cpp for T4 (sm_75). About 10-20 min.
t0=time.time()
os.chdir("/tmp")
if not os.path.exists("/tmp/llama.cpp"):
    subprocess.run("git clone --depth 300 https://github.com/ggml-org/llama.cpp", shell=True, check=True)
os.chdir("/tmp/llama.cpp")
commit=subprocess.run("git rev-parse --short HEAD",shell=True,capture_output=True,text=True).stdout.strip()
log=subprocess.run("git log --oneline -300",shell=True,capture_output=True,text=True).stdout
has_layout, has_fix = "32694" in log, "32704" in log
print("commit", commit, "| #32694:", has_layout, "| #32704:", has_fix)
nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
os.environ["CUDACXX"] = nvcc
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
cands = subprocess.run("ls /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/local/nvidia/lib64/libcuda.so.1 2>/dev/null; find / -name 'libcuda.so*' -not -path '*/proc/*' 2>/dev/null | head -5",
                       shell=True, capture_output=True, text=True).stdout.split()
print("libcuda candidates:", cands)
assert cands, "No libcuda found. Check the paths printed above."
libcuda = cands[0]
if not libcuda.endswith(".so"):
    os.makedirs("/tmp/cudalink", exist_ok=True)
    if not os.path.exists("/tmp/cudalink/libcuda.so"):
        os.symlink(libcuda, "/tmp/cudalink/libcuda.so")
    libcuda = "/tmp/cudalink/libcuda.so"
print("using:", libcuda)
subprocess.run("rm -rf build", shell=True)
c=subprocess.run(f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF -DCUDA_cuda_driver_LIBRARY={libcuda} > /tmp/cmake.log 2>&1", shell=True)
b=c
if c.returncode:
    print("CMAKE FAILED:\n", open('/tmp/cmake.log').read()[-2500:])
else:
    b=subprocess.run("cmake --build build --config Release -j 4 --target llama-server > /tmp/build.log 2>&1", shell=True)
    print("build exit code", b.returncode, "| minutes", round((time.time()-t0)/60,1))
    if b.returncode: print("BUILD FAILED:\n", open('/tmp/build.log').read()[-2500:])
ok = c.returncode==0 and b.returncode==0
RESULT.update(commit=commit, has_layout_pr=has_layout, has_fix_pr=has_fix, build_ok=ok, build_min=round((time.time()-t0)/60,1))
assert ok, "Build failed. Read the first error in the FAILED text above."

# 3 · Download the model (about 17.6 GB) to /tmp
subprocess.run("pip -q install -U huggingface_hub", shell=True)
from huggingface_hub import list_repo_files, hf_hub_download
REPO="ggml-org/TML-d24-varloop-research-GGUF"
files=[f for f in list_repo_files(REPO) if f.endswith(".gguf") and "IQ4_NL" in f and "mmproj" not in f]
print(files)
t0=time.time()
paths=[hf_hub_download(REPO, f, local_dir="/tmp/models") for f in files]
MODEL=sorted(paths)[0]
print("model:", MODEL, "| minutes", round((time.time()-t0)/60,1))
RESULT.update(model_file=os.path.basename(MODEL), download_min=round((time.time()-t0)/60,1))

# 4 · Load with layer-split (nothing forced) and ask one question at 1 and 3 passes
import urllib.request, re
Q = "What is 17 multiplied by 23? Think it through, then end your reply with a line 'ANSWER: <number>'."
def gpu_mem():
    return subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
def run(n):
    logf=f"/kaggle/working/server-p{n}.log"
    p=subprocess.Popen(f"/tmp/llama.cpp/build/bin/llama-server -m {MODEL} --override-kv inkling2_loop.loop.count=int:{n} -c 4096 -fa on --jinja --port 8090 > {logf} 2>&1", shell=True)
    ok=False
    for _ in range(180):
        time.sleep(5)
        try:
            if b'ok' in urllib.request.urlopen("http://127.0.0.1:8090/health",timeout=3).read(): ok=True; break
        except Exception: pass
        if p.poll() is not None: break
    out={"passes":n,"loaded":ok,"gpu_mem":gpu_mem()}
    log=open(logf).read()
    out["log_offload"]=[l for l in log.splitlines() if re.search(r"offload|CUDA0|CUDA1|out of memory|error",l,re.I)][:25]
    if ok:
        body=json.dumps({"messages":[{"role":"user","content":Q}],"temperature":0,"seed":7,"max_tokens":3000}).encode()
        t0=time.time()
        r=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=body,headers={"Content-Type":"application/json"}),timeout=900).read())
        msg=r["choices"][0]["message"]
        text=(msg.get("content") or "")
        m=re.findall(r"ANSWER:\s*([0-9,]+)",text)
        out.update(seconds=round(time.time()-t0,1), answer=(m[-1] if m else None), correct=(bool(m) and m[-1].replace(",","")=="391"),
                   completion_tokens=r.get("usage",{}).get("completion_tokens"), tok_per_s=r.get("timings",{}).get("predicted_per_second"),
                   reasoning_chars=len(msg.get("reasoning_content") or ""), reply_tail=text[-300:])
    subprocess.run("pkill -f llama-server", shell=True); time.sleep(5)
    return out
RESULT["runs"]=[run(1), run(3)]
for r in RESULT["runs"]: print(json.dumps(r, indent=1))

# 5 · Verdict
runs=RESULT["runs"]
both_gpus = all(("CUDA1" in " ".join(r["log_offload"])) for r in runs if r["loaded"])
RESULT["verdict"] = "PASS" if all(r["loaded"] and r.get("correct") for r in runs) and both_gpus else "FAIL"
RESULT["both_gpus_used"]=both_gpus
json.dump(RESULT, open("/kaggle/working/check-result.json","w"), indent=1)
print("VERDICT:", RESULT["verdict"])
print("loaded 1/3:", [r["loaded"] for r in runs], "| correct 1/3:", [r.get("correct") for r in runs], "| both GPUs used:", both_gpus)
print("tok/s 1/3:", [r.get("tok_per_s") for r in runs])
print("Download check-result.json and the server-p*.log files from the Output panel.")

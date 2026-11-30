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

# 4 · Your repo and the agent
subprocess.run("rm -rf /tmp/tokeniser-tax && git clone --depth 1 https://github.com/pratimachainani/tokeniser-tax /tmp/tokeniser-tax", shell=True, check=True)
os.makedirs("/tmp/kit", exist_ok=True)
open("/tmp/kit/tasks.py","w").write('"""Five coding tasks on pratimachainani/tokeniser-tax, with hidden checks.\nFixed 27 Nov 2026 before any model run. Do not change after results are seen.\nEach task: setup(repo) plants the starting state, check(repo, run) -> (passed, note)."""\nimport pathlib, subprocess, sys, re, csv\n\ndef sh(cmd, cwd):\n    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=120)\n\ndef edit(repo, rel, old, new):\n    p = pathlib.Path(repo) / rel\n    t = p.read_text(encoding="utf-8")\n    assert old in t, f"setup anchor missing in {rel}"\n    p.write_text(t.replace(old, new, 1), encoding="utf-8")\n\ndef summarise(repo, run, extra=""):\n    return sh(f"{sys.executable} harness/summarise.py {run} {extra}", repo)\n\n# T1 · easy · add a language\ndef t1_setup(repo): pass\ndef t1_check(repo, run):\n    r = sh(f"{sys.executable} -c \\"import sys; sys.path.insert(0,\'harness\'); import common; "\n           f"print(common.LANGS.get(\'tam_Taml\'), \'tam_Taml\' in common.FLORES_LANGS)\\"", repo)\n    ok_lists = r.stdout.strip() == "Tamil True"\n    ok_run = summarise(repo, run).returncode == 0\n    return ok_lists and ok_run, f"lists={r.stdout.strip()!r} summarise_ok={ok_run}"\n\n# T2 · easy-medium · script detector bug\ndef t2_setup(repo):\n    edit(repo, "harness/summarise.py", \'"Deva": [(0x900, 0x97F)]\', \'"Deva": [(0x980, 0x9FF)]\')\ndef t2_check(repo, run):\n    code = ("import sys; sys.path.insert(0,\'harness\'); from summarise import main_script as m; "\n            "print(m(\'नमस्ते दुनिया\'), m(\'নমস্কার\'), m(\'سلام دنيا\'), m(\'hello\'))")\n    r = sh(f"{sys.executable} -c \\"{code}\\"", repo)\n    return r.stdout.strip() == "Deva Beng Arab Latn", f"got={r.stdout.strip()!r} err={r.stderr[-200:]!r}"\n\n# T3 · medium · Indic average bug\ndef t3_setup(repo):\n    edit(repo, "harness/summarise.py", \'indic = [c for c in langs if c != "eng_Latn"]\', \'indic = [c for c in langs]\')\ndef t3_check(repo, run):\n    r = summarise(repo, run)\n    md = (pathlib.Path(run) / "summary.md").read_text(encoding="utf-8") if r.returncode == 0 else ""\n    ok = "**1.6x** | **1.8x** | **3.4x** | **5.5x**" in md\n    return ok, f"returncode={r.returncode}"\n\n# T4 · hard · --lang option\ndef t4_setup(repo): pass\ndef t4_check(repo, run):\n    r = summarise(repo, run, "--lang mar_Deva")\n    pairs = re.findall(r"^(.+?):\\s*([0-9]+\\.[0-9])x\\s*$", r.stdout, re.M)\n    want = [("Sarvam 105B", "1.4"), ("Gemma 4 31B", "1.4"), ("DeepSeek V4.1 Flash", "3.1"), ("GLM 5.3", "4.7")]\n    ok_lang = [(a.strip(), b) for a, b in pairs] == want\n    r2 = summarise(repo, run)\n    md = (pathlib.Path(run) / "summary.md").read_text(encoding="utf-8") if r2.returncode == 0 else ""\n    ok_plain = "**1.6x** | **1.8x** | **3.4x** | **5.5x**" in md\n    return ok_lang and ok_plain, f"pairs={pairs[:6]} plain_ok={ok_plain}"\n\n# T5 · hard · cheapest.csv\ndef t5_setup(repo): pass\ndef t5_check(repo, run):\n    r = summarise(repo, run)\n    p = pathlib.Path(run) / "cheapest.csv"\n    if r.returncode or not p.exists():\n        return False, f"returncode={r.returncode} file={p.exists()}"\n    rows = {row["language"]: (row["cheapest_model"], row["tax"]) for row in csv.DictReader(p.open(encoding="utf-8"))}\n    want = {"Hindi": ("Sarvam 105B", "1.309"), "Marathi": ("Sarvam 105B", "1.405"), "Gujarati": ("Sarvam 105B", "1.541"),\n            "Punjabi": ("Sarvam 105B", "1.560"), "Sindhi (Arabic)": ("Sarvam 105B", "1.988")}\n    got = {k: (v[0], f"{float(v[1]):.3f}") for k, v in rows.items() if k in want}\n    return got == want and "English" not in rows, f"got={got}"\n\nRUN_CMD = "python3 harness/summarise.py /work/run"\nTASKS = [\n {"id": "T1", "level": "easy", "setup": t1_setup, "check": t1_check,\n  "prompt": "Add Tamil to this kit as a FLORES language. Its code is tam_Taml and its display name is Tamil. "\n            f"It must appear in the language list and in the FLORES language list. The summary must still run: {RUN_CMD}"},\n {"id": "T2", "level": "easy-medium", "setup": t2_setup, "check": t2_check,\n  "prompt": "The script detector in harness/summarise.py is broken: main_script() returns None for Hindi text like "\n            "\'नमस्ते दुनिया\' but it should return \'Deva\'. Find the cause and fix it without breaking the other scripts."},\n {"id": "T3", "level": "medium", "setup": t3_setup, "check": t3_check,\n  "prompt": f"Run {RUN_CMD} and look at the \'Indic average\' row in /work/run/summary.md. The averages are too low: "\n            "Sarvam 105B should be 1.6x, not 1.3x. Find the cause in the code and fix it."},\n {"id": "T4", "level": "hard", "setup": t4_setup, "check": t4_check,\n  "prompt": "Add a --lang option to harness/summarise.py. Example: python3 harness/summarise.py /work/run --lang mar_Deva "\n            "must print one line per model that has a tax for that language, in the form \'<model label>: <tax>x\' with one "\n            "decimal (for example \'GLM 5.3: 4.7x\'), sorted from the lowest tax to the highest. Models with no tax are left out. "\n            f"Without --lang, the script must work exactly as before: {RUN_CMD}"},\n {"id": "T5", "level": "hard", "setup": t5_setup, "check": t5_check,\n  "prompt": "Make harness/summarise.py also write cheapest.csv in the run folder, next to matrix.csv, with the columns "\n            "language,cheapest_model,tax. One row per Indian language (not English): the display name of the language, the "\n            "label of the model with the lowest tax for it, and that tax with 3 decimals. Only count models that really have a "\n            f"tax for that language. Test with: {RUN_CMD}"},\n]\n')
open("/tmp/kit/agent_loop.py","w").write('# A small coding agent: the model gets a shell, one bash block per turn. Same loop for every pass count.\nimport json, re, time, subprocess, urllib.request, shutil, pathlib, sys\nSYSTEM = """You are a coding agent working in a Linux shell. The repository is at /work/repo, which is the current directory. A copy of one results run is at /work/run.\nEach turn, write one short sentence about what you will do, then exactly one bash code block:\n```bash\n<command>\n```\nI run it and show you the output. Read files with cat, sed -n or grep. Edit files with sed -i or a small python3 script. Run the code to test your change.\nWhen the task is done and tested, reply with the word TASK_DONE and no code block."""\nBLOCK = re.compile(r"```(?:bash|sh|shell)?\\s*\\n(.*?)```", re.S)\nMAX_TURNS, TURN_TOKENS, TASK_SECONDS, OUT_CHARS, HIST_CHARS = 25, 4096, 1500, 3000, 45000\n\ndef chat(messages, port=8090):\n    body = json.dumps({"messages": messages, "temperature": 0, "seed": 7, "max_tokens": TURN_TOKENS}).encode()\n    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})\n    return json.loads(urllib.request.urlopen(req, timeout=900).read())\n\ndef clip(s):\n    return s if len(s) <= OUT_CHARS else s[:OUT_CHARS//2] + "\\n...[cut]...\\n" + s[-OUT_CHARS//2:]\n\ndef trim(messages):\n    i = 2\n    while sum(len(m["content"]) for m in messages) > HIST_CHARS and i < len(messages) - 2:\n        if messages[i]["role"] == "user" and messages[i]["content"].startswith("Output"):\n            messages[i]["content"] = "Output: [trimmed to save context]"\n        i += 1\n\ndef run_agent(task_prompt, cwd="/work/repo"):\n    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt}]\n    log = {"turns": 0, "completion_tokens": 0, "reasoning_chars": 0, "stop": "max_turns", "steps": []}\n    t0 = time.time()\n    for turn in range(MAX_TURNS):\n        if time.time() - t0 > TASK_SECONDS:\n            log["stop"] = "time"; break\n        try:\n            r = chat(msgs)\n        except Exception as e:\n            log["stop"] = f"api_error: {str(e)[:200]}"; break\n        ch = r["choices"][0]; msg = ch["message"]; text = msg.get("content") or ""\n        log["turns"] += 1\n        log["completion_tokens"] += r.get("usage", {}).get("completion_tokens", 0)\n        log["reasoning_chars"] += len(msg.get("reasoning_content") or "")\n        blocks = BLOCK.findall(text)\n        step = {"turn": turn + 1, "reply": text, "finish": ch.get("finish_reason")}\n        if not blocks:\n            if "TASK_DONE" in text:\n                log["stop"] = "done"; log["steps"].append(step); break\n            msgs += [{"role": "assistant", "content": text},\n                     {"role": "user", "content": "Reply with exactly one bash code block, or TASK_DONE when finished."}]\n            log["steps"].append(step); continue\n        try:\n            p = subprocess.run(blocks[0], shell=True, cwd=cwd, capture_output=True, text=True, timeout=90)\n            out = (p.stdout + p.stderr) or "(no output)"\n        except subprocess.TimeoutExpired:\n            out = "(command timed out after 90 s)"\n        step["command"], step["output"] = blocks[0], clip(out)\n        log["steps"].append(step)\n        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\\n" + clip(out)}]\n        trim(msgs)\n    log["seconds"] = round(time.time() - t0, 1)\n    return log\n')
import sys; sys.path.insert(0, "/tmp/kit")
import importlib, tasks, agent_loop; importlib.reload(tasks); importlib.reload(agent_loop)
print("tasks:", [t["id"] + " " + t["level"] for t in tasks.TASKS])

# 5 · The test: 5 tasks x passes 1, 3, 5. About 1.5 to 3 hours. Saves after every task.
import urllib.request
AG = "/kaggle/working/agent"; os.makedirs(AG, exist_ok=True)
def fresh_work():
    shutil.rmtree("/work", ignore_errors=True)
    shutil.copytree("/tmp/tokeniser-tax", "/work/repo", ignore=shutil.ignore_patterns(".git"))
    shutil.copytree("/work/repo/results/20261123-000850", "/work/run")
def start(n):
    logf = f"{AG}/server-p{n}.log"
    p = subprocess.Popen(f"/tmp/llama.cpp/build/bin/llama-server -m {MODEL} --override-kv inkling2_loop.loop.count=int:{n} -c 16384 -fa on --jinja --port 8090 > {logf} 2>&1", shell=True)
    for _ in range(180):
        time.sleep(5)
        try:
            if b'ok' in urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=3).read(): return True
        except Exception: pass
        if p.poll() is not None: return False
    return False
AGENT = []
for n in [1, 3, 5]:
    ok = start(n); print(f"passes={n} loaded={ok}")
    for t in tasks.TASKS:
        fresh_work(); t["setup"]("/work/repo")
        log = agent_loop.run_agent(t["prompt"]) if ok else {"stop": "not_loaded", "turns": 0}
        passed, note = t["check"]("/work/repo", "/work/run") if ok else (False, "not loaded")
        row = {"passes": n, "task": t["id"], "level": t["level"], "passed": passed, "note": note,
               "turns": log.get("turns"), "tokens": log.get("completion_tokens"), "reasoning_chars": log.get("reasoning_chars"),
               "seconds": log.get("seconds"), "stop": log.get("stop")}
        AGENT.append(row)
        json.dump({**row, "steps": log.get("steps", [])}, open(f"{AG}/p{n}-{t['id']}.json", "w"), indent=1, ensure_ascii=False)
        json.dump(AGENT, open(f"{AG}/agent-results.json", "w"), indent=1)
        print(f"  {t['id']} ({t['level']}): {'PASS' if passed else 'fail'} | turns={row['turns']} tokens={row['tokens']} s={row['seconds']} stop={row['stop']}")
    subprocess.run("pkill -f llama-server", shell=True); time.sleep(5)
print("DONE")

# 6 · Summary
print("task  level        1 pass        3 passes      5 passes")
for t in tasks.TASKS:
    cells = []
    for n in [1, 3, 5]:
        r = next((a for a in AGENT if a["task"] == t["id"] and a["passes"] == n), None)
        cells.append("-" if not r else f"{'PASS' if r['passed'] else 'fail'} {r['seconds'] or 0:>5.0f}s")
    print(f"{t['id']:5} {t['level']:12} " + "   ".join(f"{c:12}" for c in cells))
for n in [1, 3, 5]:
    print(f"passes={n}: solved {sum(a['passed'] for a in AGENT if a['passes']==n)}/5")
print("Download the whole /kaggle/working/agent folder from the Output panel.")

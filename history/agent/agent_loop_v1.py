# A small coding agent: the model gets a shell, one bash block per turn. Same loop for every pass count.
import json, re, time, subprocess, urllib.request, shutil, pathlib, sys
SYSTEM = """You are a coding agent working in a Linux shell. The repository is at /work/repo, which is the current directory. A copy of one results run is at /work/run.
Each turn, write one short sentence about what you will do, then exactly one bash code block:
```bash
<command>
```
I run it and show you the output. Read files with cat, sed -n or grep. Edit files with sed -i or a small python3 script. Run the code to test your change.
When the task is done and tested, reply with the word TASK_DONE and no code block."""
BLOCK = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.S)
MAX_TURNS, TURN_TOKENS, TASK_SECONDS, OUT_CHARS, HIST_CHARS = 25, 4096, 1500, 3000, 45000

def chat(messages, port=8090):
    body = json.dumps({"messages": messages, "temperature": 0, "seed": 7, "max_tokens": TURN_TOKENS}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())

def clip(s):
    return s if len(s) <= OUT_CHARS else s[:OUT_CHARS//2] + "\n...[cut]...\n" + s[-OUT_CHARS//2:]

def trim(messages):
    i = 2
    while sum(len(m["content"]) for m in messages) > HIST_CHARS and i < len(messages) - 2:
        if messages[i]["role"] == "user" and messages[i]["content"].startswith("Output"):
            messages[i]["content"] = "Output: [trimmed to save context]"
        i += 1

def run_agent(task_prompt, cwd="/work/repo"):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt}]
    log = {"turns": 0, "completion_tokens": 0, "reasoning_chars": 0, "stop": "max_turns", "steps": []}
    t0 = time.time()
    for turn in range(MAX_TURNS):
        if time.time() - t0 > TASK_SECONDS:
            log["stop"] = "time"; break
        try:
            r = chat(msgs)
        except Exception as e:
            log["stop"] = f"api_error: {str(e)[:200]}"; break
        ch = r["choices"][0]; msg = ch["message"]; text = msg.get("content") or ""
        log["turns"] += 1
        log["completion_tokens"] += r.get("usage", {}).get("completion_tokens", 0)
        log["reasoning_chars"] += len(msg.get("reasoning_content") or "")
        blocks = BLOCK.findall(text)
        step = {"turn": turn + 1, "reply": text, "finish": ch.get("finish_reason")}
        if not blocks:
            if "TASK_DONE" in text:
                log["stop"] = "done"; log["steps"].append(step); break
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Reply with exactly one bash code block, or TASK_DONE when finished."}]
            log["steps"].append(step); continue
        try:
            p = subprocess.run(blocks[0], shell=True, cwd=cwd, capture_output=True, text=True, timeout=90)
            out = (p.stdout + p.stderr) or "(no output)"
        except subprocess.TimeoutExpired:
            out = "(command timed out after 90 s)"
        step["command"], step["output"] = blocks[0], clip(out)
        log["steps"].append(step)
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + clip(out)}]
        trim(msgs)
    log["seconds"] = round(time.time() - t0, 1)
    return log

# A small coding agent, v2 (27 Nov 2026): native tool calling (one "bash" tool), with code-block fallback.
# v1 failed because Inkling answered with no usable text: it expects a tool to call. Same loop for every pass count.
import json, re, time, subprocess, urllib.request
SYSTEM = """You are a coding agent working in a Linux shell. The repository is at /work/repo, which is the current directory. A copy of one results run is at /work/run.
Use the bash tool to run one shell command at a time: read files with cat, sed -n or grep; edit files with sed -i or a small python3 script; run the code to test your change.
When the task is done and tested, reply with the word TASK_DONE and do not call a tool."""
TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run one shell command in the repository and return its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The shell command to run."}},
                   "required": ["command"]}}}]
BLOCK = re.compile(r"```(?:bash|sh|shell)?\s*\n(.*?)```", re.S)
MAX_TURNS, TURN_TOKENS, TASK_SECONDS, OUT_CHARS, HIST_CHARS = 25, 4096, 1500, 3000, 45000

def chat(messages, port=8090):
    body = json.dumps({"messages": messages, "tools": TOOLS, "tool_choice": "auto",
                       "temperature": 0, "seed": 7, "max_tokens": TURN_TOKENS}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())

def clip(s):
    return s if len(s) <= OUT_CHARS else s[:OUT_CHARS//2] + "\n...[cut]...\n" + s[-OUT_CHARS//2:]

def run_cmd(cmd, cwd):
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=90)
        return clip((p.stdout + p.stderr) or "(no output)")
    except subprocess.TimeoutExpired:
        return "(command timed out after 90 s)"

def trim(messages):
    i = 2
    while sum(len(m.get("content") or "") for m in messages) > HIST_CHARS and i < len(messages) - 2:
        if messages[i]["role"] == "tool" or (messages[i]["role"] == "user" and messages[i]["content"].startswith("Output")):
            messages[i]["content"] = "[output trimmed to save context]"
        i += 1

def get_command(call):
    args = call.get("function", {}).get("arguments") or "{}"
    try:
        a = json.loads(args) if isinstance(args, str) else args
        return a.get("command") or a.get("cmd") or ""
    except Exception:
        return args if isinstance(args, str) else ""

def run_agent(task_prompt, cwd="/work/repo", max_turns=MAX_TURNS):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt}]
    log = {"turns": 0, "completion_tokens": 0, "reasoning_chars": 0, "commands": 0, "stop": "max_turns", "steps": []}
    t0 = time.time()
    for turn in range(max_turns):
        if time.time() - t0 > TASK_SECONDS:
            log["stop"] = "time"; break
        try:
            r = chat(msgs)
        except Exception as e:
            log["stop"] = f"api_error: {str(e)[:300]}"; break
        ch = r["choices"][0]; msg = ch["message"]; text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        calls = msg.get("tool_calls") or []
        log["turns"] += 1
        log["completion_tokens"] += r.get("usage", {}).get("completion_tokens", 0)
        log["reasoning_chars"] += len(reasoning)
        step = {"turn": turn + 1, "finish": ch.get("finish_reason"), "reply": text,
                "raw_message": json.dumps(msg, ensure_ascii=False)[:4000]}
        if calls:
            msgs.append({"role": "assistant", "content": text, "tool_calls": calls})
            step["commands"] = []
            for c in calls:
                cmd = get_command(c); out = run_cmd(cmd, cwd) if cmd else "(no command given)"
                log["commands"] += 1 if cmd else 0
                step["commands"].append({"command": cmd, "output": out})
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
        else:
            blocks = BLOCK.findall(text) or BLOCK.findall(reasoning)
            if blocks:
                out = run_cmd(blocks[0], cwd); log["commands"] += 1
                step["commands"] = [{"command": blocks[0], "output": out, "via": "code block"}]
                msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + out}]
            elif "TASK_DONE" in text:
                log["stop"] = "done"; log["steps"].append(step); break
            else:
                msgs += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Use the bash tool to run a command, or reply TASK_DONE when the task is finished."}]
        log["steps"].append(step)
        trim(msgs)
    log["seconds"] = round(time.time() - t0, 1)
    return log

"""Five coding tasks on pratimachainani/tokeniser-tax, with hidden checks.
Fixed 27 Nov 2026 before any model run. Do not change after results are seen.
Each task: setup(repo) plants the starting state, check(repo, run) -> (passed, note)."""
import pathlib, subprocess, sys, re, csv

def sh(cmd, cwd):
    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=120)

def edit(repo, rel, old, new):
    p = pathlib.Path(repo) / rel
    t = p.read_text(encoding="utf-8")
    assert old in t, f"setup anchor missing in {rel}"
    p.write_text(t.replace(old, new, 1), encoding="utf-8")

def summarise(repo, run, extra=""):
    return sh(f"{sys.executable} harness/summarise.py {run} {extra}", repo)

# T1 · easy · add a language
def t1_setup(repo): pass
def t1_check(repo, run):
    r = sh(f"{sys.executable} -c \"import sys; sys.path.insert(0,'harness'); import common; "
           f"print(common.LANGS.get('tam_Taml'), 'tam_Taml' in common.FLORES_LANGS)\"", repo)
    ok_lists = r.stdout.strip() == "Tamil True"
    ok_run = summarise(repo, run).returncode == 0
    return ok_lists and ok_run, f"lists={r.stdout.strip()!r} summarise_ok={ok_run}"

# T2 · easy-medium · script detector bug
def t2_setup(repo):
    edit(repo, "harness/summarise.py", '"Deva": [(0x900, 0x97F)]', '"Deva": [(0x980, 0x9FF)]')
def t2_check(repo, run):
    code = ("import sys; sys.path.insert(0,'harness'); from summarise import main_script as m; "
            "print(m('नमस्ते दुनिया'), m('নমস্কার'), m('سلام دنيا'), m('hello'))")
    r = sh(f"{sys.executable} -c \"{code}\"", repo)
    return r.stdout.strip() == "Deva Beng Arab Latn", f"got={r.stdout.strip()!r} err={r.stderr[-200:]!r}"

# T3 · medium · Indic average bug
def t3_setup(repo):
    edit(repo, "harness/summarise.py", 'indic = [c for c in langs if c != "eng_Latn"]', 'indic = [c for c in langs]')
def t3_check(repo, run):
    r = summarise(repo, run)
    md = (pathlib.Path(run) / "summary.md").read_text(encoding="utf-8") if r.returncode == 0 else ""
    ok = "**1.6x** | **1.8x** | **3.4x** | **5.5x**" in md
    return ok, f"returncode={r.returncode}"

# T4 · hard · --lang option
def t4_setup(repo): pass
def t4_check(repo, run):
    r = summarise(repo, run, "--lang mar_Deva")
    pairs = re.findall(r"^(.+?):\s*([0-9]+\.[0-9])x\s*$", r.stdout, re.M)
    want = [("Sarvam 105B", "1.4"), ("Gemma 4 31B", "1.4"), ("DeepSeek V4.1 Flash", "3.1"), ("GLM 5.3", "4.7")]
    ok_lang = [(a.strip(), b) for a, b in pairs] == want
    r2 = summarise(repo, run)
    md = (pathlib.Path(run) / "summary.md").read_text(encoding="utf-8") if r2.returncode == 0 else ""
    ok_plain = "**1.6x** | **1.8x** | **3.4x** | **5.5x**" in md
    return ok_lang and ok_plain, f"pairs={pairs[:6]} plain_ok={ok_plain}"

# T5 · hard · cheapest.csv
def t5_setup(repo): pass
def t5_check(repo, run):
    r = summarise(repo, run)
    p = pathlib.Path(run) / "cheapest.csv"
    if r.returncode or not p.exists():
        return False, f"returncode={r.returncode} file={p.exists()}"
    rows = {row["language"]: (row["cheapest_model"], row["tax"]) for row in csv.DictReader(p.open(encoding="utf-8"))}
    want = {"Hindi": ("Sarvam 105B", "1.309"), "Marathi": ("Sarvam 105B", "1.405"), "Gujarati": ("Sarvam 105B", "1.541"),
            "Punjabi": ("Sarvam 105B", "1.560"), "Sindhi (Arabic)": ("Sarvam 105B", "1.988")}
    got = {k: (v[0], f"{float(v[1]):.3f}") for k, v in rows.items() if k in want}
    return got == want and "English" not in rows, f"got={got}"

RUN_CMD = "python3 harness/summarise.py /work/run"
TASKS = [
 {"id": "T1", "level": "easy", "setup": t1_setup, "check": t1_check,
  "prompt": "Add Tamil to this kit as a FLORES language. Its code is tam_Taml and its display name is Tamil. "
            f"It must appear in the language list and in the FLORES language list. The summary must still run: {RUN_CMD}"},
 {"id": "T2", "level": "easy-medium", "setup": t2_setup, "check": t2_check,
  "prompt": "The script detector in harness/summarise.py is broken: main_script() returns None for Hindi text like "
            "'नमस्ते दुनिया' but it should return 'Deva'. Find the cause and fix it without breaking the other scripts."},
 {"id": "T3", "level": "medium", "setup": t3_setup, "check": t3_check,
  "prompt": f"Run {RUN_CMD} and look at the 'Indic average' row in /work/run/summary.md. The averages are too low: "
            "Sarvam 105B should be 1.6x, not 1.3x. Find the cause in the code and fix it."},
 {"id": "T4", "level": "hard", "setup": t4_setup, "check": t4_check,
  "prompt": "Add a --lang option to harness/summarise.py. Example: python3 harness/summarise.py /work/run --lang mar_Deva "
            "must print one line per model that has a tax for that language, in the form '<model label>: <tax>x' with one "
            "decimal (for example 'GLM 5.3: 4.7x'), sorted from the lowest tax to the highest. Models with no tax are left out. "
            f"Without --lang, the script must work exactly as before: {RUN_CMD}"},
 {"id": "T5", "level": "hard", "setup": t5_setup, "check": t5_check,
  "prompt": "Make harness/summarise.py also write cheapest.csv in the run folder, next to matrix.csv, with the columns "
            "language,cheapest_model,tax. One row per Indian language (not English): the display name of the language, the "
            "label of the model with the lowest tax for it, and that tax with 3 decimals. Only count models that really have a "
            f"tax for that language. Test with: {RUN_CMD}"},
]

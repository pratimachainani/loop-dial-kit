# Proves each check FAILS on the starting state and PASSES on a reference fix. Not shown to the model.
import shutil, tempfile, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from tasks import TASKS, edit
SRC, RUN = sys.argv[1], sys.argv[2]
def fresh():
    d = pathlib.Path(tempfile.mkdtemp()); shutil.copytree(SRC, d/"repo", ignore=shutil.ignore_patterns(".git","__pycache__")); shutil.copytree(RUN, d/"run"); return d/"repo", d/"run"
def ref_fix(tid, repo):
    s = "harness/summarise.py"
    if tid=="T1":
        edit(repo,"harness/common.py",'"eng_Latn": "English",','"eng_Latn": "English", "tam_Taml": "Tamil",')
        edit(repo,"harness/common.py",'FLORES_LANGS = ["eng_Latn",','FLORES_LANGS = ["eng_Latn", "tam_Taml",')
    if tid=="T2": edit(repo,s,'"Deva": [(0x980, 0x9FF)]','"Deva": [(0x900, 0x97F)]')
    if tid=="T3": edit(repo,s,'indic = [c for c in langs]','indic = [c for c in langs if c != "eng_Latn"]')
    if tid=="T4":
        edit(repo,s,'def summarise(run_dir):','def summarise(run_dir, only_lang=None):')
        edit(repo,s,'    labels = list(data)\n','    labels = list(data)\n    if only_lang:\n        for lb in sorted([lb for lb in labels if (lb, only_lang) in tax], key=lambda lb: tax[(lb, only_lang)]):\n            print(f"{lb}: {tax[(lb, only_lang)]:.1f}x")\n        return\n')
        edit(repo,s,'    if len(sys.argv) != 2:\n        sys.exit(__doc__)\n    summarise(sys.argv[1])','    a = sys.argv[1:]\n    if "--lang" in a:\n        i = a.index("--lang"); summarise(a[0], a[i+1])\n    else:\n        summarise(a[0])')
    if tid=="T5":
        edit(repo,s,'    # Per model averages over Indic languages.','    with open(run_dir / "cheapest.csv", "w", newline="", encoding="utf-8") as f:\n        w = csv.writer(f); w.writerow(["language", "cheapest_model", "tax"])\n        for c in indic:\n            have = [(tax[(lb, c)], lb) for lb in labels if (lb, c) in tax]\n            if have:\n                v, lb = min(have); w.writerow([LANGS[c], lb, f"{v:.3f}"])\n    # Per model averages over Indic languages.')
for t in TASKS:
    repo, run = fresh(); t["setup"](repo); before = t["check"](repo, run)
    repo, run = fresh(); t["setup"](repo); ref_fix(t["id"], repo); after = t["check"](repo, run)
    print(t["id"], "start:", "FAIL" if not before[0] else "PASS(!)", "| reference fix:", "PASS" if after[0] else "FAIL(!) "+after[1])

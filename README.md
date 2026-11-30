# loop-dial-kit

Turn the dial on a looped model, on free GPUs, and measure where more passes pay.

A looped transformer runs a block of middle layers more than once per token. The research build of Inkling 2 Mini lets you set that loop count when the server starts: 1, 3 or 5 passes. This kit runs it on Kaggle's free 2× T4 and tests it on easy questions and on real coding tasks.

## What is in here

| Path | What it is |
|---|---|
| `notebooks/loop-dial-walkthrough.ipynb` | Step by step: build the llama server, download the model, run 1 / 3 / 5 passes, watch speed and thinking tokens, run the agent live |
| `notebooks/loop-dial-agent-grid.ipynb` | The full test: 5 coding tasks × 1, 3, 5 passes (about 4 hours of GPU time, including the build) |
| `agent/agent_loop.py` | A small coding agent: one `bash` tool, native tool calling, 25-turn cap |
| `agent/tasks.py` | The 5 tasks and their hidden checks |
| `agent/selftest.py` | Proves every check fails on the broken code and passes on a reference fix |
| `prompts/` | The puzzle and fact prompts, and the answer key (fixed before any run) |
| `results/` | The overnight results (`v4-agent-results.json`) and the raw agent transcripts and server logs (`raw-v4/`) |
| `history/` | The two failed harness versions and why they failed |

## Run it

1. On Kaggle, create a new notebook and import `notebooks/loop-dial-walkthrough.ipynb` (File → Import Notebook). If import is not available on your account, paste the cells in order.
2. Settings: **Accelerator: GPU T4 x2**, **Internet: On**.
3. Run the cells in order. The build takes about 40 minutes. The model download (17.6 GB) goes to `/tmp`, because the working folder has a 20 GB limit.

Requirements: llama.cpp with pull requests #32694 (looped models) and #32704 (loop-pass scale fix). The notebook checks for both before it builds.

Model: `ggml-org/TML-d24-varloop-research-GGUF`, IQ4_NL. Pass count: `--override-kv inkling2_loop.loop.count=int:N`.

## The tasks

The agent works on [github.com/pratimachainani/tokeniser-tax](https://github.com/pratimachainani/tokeniser-tax), the kit from my sovereign AI video.

| Task | Level | Job |
|---|---|---|
| T1 | easy | Add Tamil (tam_Taml) to the language lists |
| T2 | easy–medium | Hindi not detected: a planted wrong Devanagari range |
| T3 | medium | Indic average too low: English counted in the average |
| T4 | hard | New `--lang` flag: one line per model, sorted |
| T5 | hard | Write `cheapest.csv` per Indian language |

## Results (one run per cell, temperature 0, seed 7)

| | 1 pass | 3 passes | 5 passes |
|---|---|---|---|
| Tasks passed | 0 / 5 | 3 / 5 | 3 / 5 |
| Wall clock, all 5 tasks | 22.5 min | 62.5 min | 112 min |
| Decode speed | ~62 tok/s | ~16 tok/s | ~9 tok/s |

T1 and T4 failed at every setting. In a later live run, 1 pass solved T2, which it had failed overnight: same settings, different outcome. Treat these numbers as a direction, not a benchmark.

## Limits

One run per cell, one repo, one model, two T4s. Run each cell a few times and on your own repo before you trust a pass count.

## Licence

MIT

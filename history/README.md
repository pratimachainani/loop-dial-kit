# History: the attempts before the harness worked

Kept on purpose. The video talks about these two failed starts.

| Version | What happened | Fix in the next version |
|---|---|---|
| v1 (`agent/agent_loop_v1.py`, `notebooks/agent-test-v1.ipynb`, `runs/v1`) | The tool was described in the prompt text. The model replied with empty messages and ran no command. | v2: native tool calling through the API |
| v2 (`agent/agent_loop_v2.py`, `runs/v2`) | Requests failed with HTTP 400 at turn 14: the context window filled up because the agent read whole files. | v3: trim old turns and retry |
| v3 (`agent/agent_loop_v3.py`) | Worked, but still tight on context. | v4 (main folder): 32K context, q8_0 KV cache, "search first, then read 60 lines" |

Also here: `kaggle-check.ipynb` (first check that the model splits across both T4s), the one-cell variants of the notebooks, and `mac-dryrun.sh` (an early attempt on a Mac, dropped for Kaggle).

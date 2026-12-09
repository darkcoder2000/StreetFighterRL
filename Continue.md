# Continue the training campaign on another machine

Paste the prompt below into Claude Code, started in the root of this repository on the new machine.

---

## Prompt for Claude Code

> Continue the training campaign described in `Continue.md` (section "Briefing"). Goal: a superhuman Street Fighter II agent. Don't stop until the agent meets the target. Set up the machine first, then resume from the phase 6 model and continue with phase 7, using all GPUs sensibly. Before you start, ask me how many CPU cores the training may use. Report progress after each phase: per-opponent win-rate and how many ladder stages it clears. When committing, author as me and don't mention Claude or similar as author or co-author.

---

## Briefing

### Goal and target
- A PPO agent (Stable-Baselines3, `CnnPolicy`, color observations) that plays SF2' Special Champion Edition (Genesis) as Ryu.
- **"Really good" means:** at least 90% round win-rate against every opponent (`evaluate.py --states states/`), and clearing the full 12-stage arcade ladder in at least 80% of playthroughs (`evaluate.py --episode game`). In practice, the agent attacks the opponent effectively and blocks the opponent's attacks reliably.

### Where we are (as of 2026-12-07)
Six phases of population-based training (PBT) ran on a Linux box with 4× RTX 3070 and 36 logical cores. Each phase trained 4 variants for 4M steps each, about 2.5–3 h per phase. The full per-phase results are in `runs/campaign/report.md` on the old machine. Summary:

| Phase | best det. round win-rate | ladder mean stages | full clears |
|---|---|---|---|
| 1 | 45% | 0.73 | 0/48 |
| 2 | 60% | 1.98 | 0/48 |
| 3 | 52% | 2.77 | 0/48 |
| 4 | 59% | 2.10 | 0/48 |
| 5 | 47% | 2.38 | 0/48 |
| 6 | 53% (69% over full ladder runs) | 2.83 (best: stage 10) | 0/48 |

Per-opponent results for phase 6 (deterministic, start states): Sagat 6%, Blanka 18%, Balrog 28%, Dhalsim 47%, E.Honda 50%, Vega 53%, Ryu 64%, Ken 68%, Zangief 77%, Guile 79%, Chun-Li 94%. Sagat, Blanka and Balrog are the weak spots. M.Bison (stage 12) has not been reached yet, so there is no start state for him.

The round win-rate measured on start states stalls around 50%, while ladder progress keeps improving slowly. **Next steps worth trying:** longer phases (8–10M steps), `--episode match` phases (already in the schedule), and more aggressive opponent weighting for Sagat, Blanka and Balrog. If approx_kl or clip_fraction stay high, use a lower `--lr` / larger `--batch-size`.

### The model to continue from
**Models are not in git** (`runs/` is gitignored). The phase 6 best model is `runs/campaign/best_p6.zip` (47 MB, color). It is attached to the GitHub release [`model-p6`](https://github.com/darkcoder2000/StreetFighterRL/releases/tag/model-p6). Download it to the same path on the new machine:
```bash
mkdir -p runs/campaign
gh release download model-p6 -p best_p6.zip -D runs/campaign/
sha256sum runs/campaign/best_p6.zip   # aa6277b4a3f24ae436864c4f104d3e78aeb3c28eb5d90f9bba9143dd6b69b6f6
```
(Without `gh`: `curl -L -o runs/campaign/best_p6.zip https://github.com/darkcoder2000/StreetFighterRL/releases/download/model-p6/best_p6.zip`.) Attach future milestone models the same way, as `model-pN` releases with `--latest=false`, so the stable-retro wheel release stays "Latest".

### Tooling
- `tools/campaign.py --phase N --resume <model> --deadline <ISO time>` is the PBT orchestrator. Each phase it runs `tools/pbt_phase.sh` (4 variants, one per GPU), evaluates every variant in parallel (`tools/eval_parallel.py`), keeps the best, runs full ladder runs, harvests new start states, and writes opponent weights (`runs/campaign/weights_pN.json`, `train.py --opponent-weights`) so that opponents with a higher loss rate are sampled more often. Then it starts the next phase from the best model. It stops when the target is met or when the deadline leaves no time for another phase. It appends to `runs/campaign/report.md` and `campaign.log`.
- Continue with: `nohup uv run tools/campaign.py --phase 7 --resume runs/campaign/best_p6.zip --deadline <ISO time> > runs/campaign.out 2>&1 &`
- **Machine-specific values; adjust them to the new box:**
  - `tools/pbt_phase.sh` pins each run with `taskset` to 3 physical cores plus their hyperthreads, assuming 18 physical / 36 logical cores (`cpus=...`, `18+3*g`). It also assumes 4 GPUs (`for g in 0 1 2 3`).
  - `tools/campaign.py`: `--envs` (default 12 per run), `--cpus` (default `0-11,18-29`, used for eval/harvest), and `STEPS_PER_HOUR = 1.6e6`, which is used to decide whether another phase still fits before the deadline. Measure the speed on the new box and update it.
  - `tools/eval_parallel.py --cpus 0-23 --shards 24`.
- Single runs are still possible by hand: `PYTHONUNBUFFERED=1 uv run train.py --states states/ --color --resume <model> ...`, then `evaluate.py <model> --states states/ --episodes 200 --deterministic` and `--episode game --episodes 20`.

### Start states (curriculum)
`states/` holds 27 start states covering 11 of the 12 opponents (all except M.Bison): the 3 hand-made ones (stage01 Guile, stage02 Ken, stage03 Chun-Li) plus states harvested in phases 1–5. `states_bonus/` holds a bonus-stage state; bonus stages are detected and skipped. File names are `stageNN_seedS_tryT.state`. The stage number means ladder progress; the opponent order can differ between playthroughs, so the campaign identifies opponents from RAM and balances sampling per opponent. Commit new `states/*.state` files; they are small. Don't commit models or `runs/`.

### Machine setup (Ubuntu)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # if uv is missing
uv sync                                              # Linux: stable-retro and CUDA torch from PyPI
uv run python -m stable_retro.import roms            # the ROM is in roms/
uv run python -c "import torch; print(torch.cuda.device_count(), torch.zeros(1).cuda())"
```
**Torch vs. NVIDIA driver:** `uv.lock` pins torch 2.15 (CUDA 13), which needs a recent driver. On the old box (driver 570, CUDA 12.8) it fails with `libtorch_nvshmem.so: undefined symbol`. In that case, install a matching build into the venv:
```bash
uv pip install --python .venv/bin/python "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
```
After that, **set `UV_NO_SYNC=1` for every `uv run`** (e.g. `export UV_NO_SYNC=1`). Otherwise `uv run` silently re-syncs to the locked torch and breaks CUDA again. `pbt_phase.sh` already sets it.

Run training in the background (nohup or tmux). Use `PYTHONUNBUFFERED=1`; otherwise the log stays empty.

### Pitfalls already hit
- Attack buttons must be released on the last frame of every step (`sf2rl/env.py`). SF2 triggers attacks only on the press. This was the big fix in commit 5116134; all models before it were useless.
- Grayscale makes the fighters blend into the background, so always use `--color`. `evaluate.py` and `harvest_states.py` detect color models automatically; `--resume` must match.
- Loading a model saved under another Python version can crash when unpickling the lr/clip schedules. `evaluate.py` and `harvest_states.py` pass `custom_objects`; `train.py --resume` replaces them too.
- The win-rate in the training log uses sampled actions; deterministic play is usually better, and that is what the campaign selects on.
- PPO stats were high (approx_kl 0.03–0.07, clip_fraction 0.3–0.4). The current variants use `--batch-size` 1024–4096 and `--n-steps 1024`.

# Continue the training campaign on another machine

Paste the prompt below into Claude Code, started in the root of this repository on the new machine.

---

## Prompt for Claude Code

> Continue the training campaign described in `Continue.md` (section "Briefing"). Goal: a superhuman Street Fighter II agent. Don't stop until the agent meets the target. Set up the machine first, then run the training loop, using all 4 GPUs sensibly. Before you start, ask me how many CPU cores the training may use. Report progress after each phase: per-opponent win-rate and how many ladder stages it clears. When committing, author as me and don't mention Claude or similar as author or co-author.

---

## Briefing

### Goal and target
- A PPO agent (Stable-Baselines3, `CnnPolicy`) that plays SF2' Special Champion Edition (Genesis) as Ryu.
- **"Really good" means:** at least 90% round win-rate against every opponent (`evaluate.py --states states/`), and clearing the full 12-stage arcade ladder in at least 80% of playthroughs (`evaluate.py --episode game`). That mean the player attacks effecticly the enemy and blocks attacks from enemy successfully.

### What has been learned so far (December 2026, Windows box, 16 CPU cores + RTX 4070)
- Runs c1–c3 used grayscale and about 45M steps. They reached only about 40% round win-rate. Over 100 rounds: random actions 29%, the trained policy sampled 45%, deterministic 59%. The policy entropy stayed near uniform (3.9 of a 4.23 maximum).
- **Root cause, fixed in commit 5116134:** attack buttons were held across steps, and SF2 triggers attacks only on the button press, so choosing the same attack again did nothing. In a test, repeating `right+hk` dealt 0 damage before the fix and won the round 176:54 after it. `sf2rl/env.py` now releases the attack buttons on the last frame of every step.
- Also added `train.py --color` (RGB observations). In grayscale the fighters blend into the crowd and background. `evaluate.py` and `harvest_states.py` detect color models automatically.
- **All models trained before the fix (c1–c3 and the old demo model) are obsolete and have been deleted.** Start fresh with `--color`. A fresh color run (c4) was stopped at 0.6M steps when the work moved machines; it was not kept.
- Throughput on the old box: the env takes about 4,300 steps/s on 16 cores. With the GPU, training ran at about 1,800 steps/s (grayscale) and about 1,250 (color). The emulator is CPU-bound, so CPU cores set the speed.
- PPO stats from the old runs: approx_kl was 0.03–0.07 and clip_fraction 0.3–0.4, which is high. If learning is noisy, try a larger `--batch-size` (2048–4096) or a lower `--lr`.

### Start states (curriculum)
`states/` holds the 3 hand-made start states: stage01 Guile, stage02 Ken, stage03 Chun-Li. The states harvested with the old, pre-fix models were deleted. Harvest new ones once the first color run is reasonably strong.

`harvest_states.py <model> --states states/ --tries 40 --seed <new seed>` plays the arcade ladder and saves a state each time a new opponent is reached. The stage number means ladder progress; the opponent order can differ between playthroughs.

### The loop
1. Train: `PYTHONUNBUFFERED=1 uv run train.py --states states/ --color --n-envs <N> --total-steps 50000000 --lr 2.5e-4 --lr-end 5e-5 --clip 0.15 --clip-end 0.05 --run-name <name>`. Outputs go to `runs/<name>/` (gitignored): `final_model.zip`, `best_model.zip`, `checkpoints/`, `tb/`.
2. Evaluate: `uv run evaluate.py runs/<name>/final_model.zip --states states/ --episodes 200`, both with and without `--deterministic`. Deterministic played clearly better before. Compare against `random`, which wins about 29%. Then run full ladder runs with `--episode game --episodes 20`.
3. Harvest new states with the new model, as above.
4. Continue training with `--resume runs/<name>/final_model.zip` on the enlarged `states/` (`--color` must match the model). Once the ladder is mostly covered, add phases with `--episode match`.
5. Commit new `states/*.state` files; they are small. Don't commit models or `runs/`.

### Using 4 GPUs
SB3 PPO trains on one GPU per process, and the emulator is CPU-bound. Sensible options:
- **Recommended:** run 4 independent runs at once, one per GPU (`CUDA_VISIBLE_DEVICES=0..3`, `--device cuda`), with `--n-envs` ≈ the allowed cores / 4 each. Use them as variants: different seeds, `--batch-size`, `--ent-coef`, `--gamma`. Every few million steps, keep the best (deterministic eval) and resume the others from it. This is a simple population-based training.
- Alternatively, run one big run with many envs. That only pays off with a lot of CPU cores, since one GPU is not the bottleneck.

### Machine setup (Ubuntu)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # if uv is missing
uv sync                                              # Linux: stable-retro and CUDA torch from PyPI
uv run python -m stable_retro.import roms            # the ROM is in roms/
uv run python -c "import torch; print(torch.cuda.device_count())"   # expect 4
```
Run training in the background (nohup or tmux) and log to `runs/<name>.log`. Use `PYTHONUNBUFFERED=1`; otherwise the log stays empty.

### Pitfalls already hit
- Loading a model that was saved under another Python version can crash when unpickling the lr/clip schedules. `evaluate.py` and `harvest_states.py` pass `custom_objects` for this. `train.py --resume` replaces them too.
- The win-rate in the training log uses sampled actions, so it understates deterministic play.

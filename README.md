# Street Fighter II RL

A PPO agent (Stable-Baselines3) that learns to play **Street Fighter II' Special Champion Edition (Sega Genesis)** as Ryu, using [stable-retro](https://github.com/Farama-Foundation/stable-retro).

<!-- current-model:begin -->
## Current model: phase 61

[![The agent playing the arcade ladder](docs/gameplay.gif)](docs/gameplay.mp4)

[One-minute highlight video](docs/gameplay.mp4): the final seconds of every won fight in a full run through all 12 stages
(deterministic actions, Ryu from the Level 1 start). Download the model from the
[model-p61 release](../../releases/tag/model-p61).

- Deterministic round win-rate from start states: **84.8%** (all 12 opponents)
- Full ladder runs: **22/48** cleared all 12 stages, mean 9.08 stages,
  86.4% of rounds won

| Opponent | Round win-rate | Rounds won |
|---|---|---|
| Sagat | 74% | 46/62 |
| Blanka | 78% | 38/49 |
| Vega | 78% | 47/60 |
| M.Bison | 82% | 58/71 |
| Ken | 82% | 65/79 |
| Chun-Li | 83% | 52/63 |
| Dhalsim | 83% | 54/65 |
| E.Honda | 84% | 51/61 |
| Ryu | 89% | 54/61 |
| Zangief | 90% | 64/71 |
| Balrog | 94% | 65/69 |
| Guile | 100% | 57/57 |
<!-- current-model:end -->

## Why the old setup didn't learn well

| Problem in the tutorial code | Effect | Fix here |
|---|---|---|
| `frame_delta = obs - previous_frame` on `uint8` | Negative values wrap around (10 − 20 = 246), so the agent mostly saw noise | Feed real frames and stack 4 of them (`VecFrameStack`) |
| Reward = change in score | The agent was rewarded for hits but never penalised for taking damage, so it learned to button-mash | Reward = (damage dealt − damage taken) / 176, plus ±1 per round won or lost |
| One decision per frame (60/s) | Credit assignment is very hard and training is 4× slower | Frame skip 4, using the max of the last 2 frames |
| `MultiBinary(12)` including START and MODE | 4096 mostly useless combos, and START pauses the game | 63 stick+button actions + 6 special-move macros (hadouken, shoryuken, tatsumaki, both directions) |
| An episode was the whole game, including continue screens | Very long, noisy episodes | One episode = one round (configurable: `round`, `match` or `game`) |
| One start state (Guile, Level 1) | Overfits to one opponent | Train on several opponents' states, and `harvest_states.py` collects more |
| 1 environment, Optuna trials of 50–100k steps | Too few samples, and a hyperparameter search on runs that short is just noise | 16 parallel envs, sensible PPO defaults, 10M+ steps |
| `gym-retro` (dead, Python ≤ 3.8) | Hard to install | `stable-retro` + `gymnasium` (Python 3.11–3.14) |

## Setup

Works on **Linux, macOS and Windows** (natively, no WSL needed).

```bash
# install uv: https://docs.astral.sh/uv/getting-started/installation/
uv sync                                  # creates .venv from uv.lock (Python 3.12, see .python-version)

# import your ROM (scans the folder, including zip files)
uv run python -m stable_retro.import roms
```

On Windows, `pyproject.toml` installs the CUDA build of `torch` (cu132 index), because PyPI's Windows `torch` is CPU-only. Linux uses PyPI's `torch`, which already includes CUDA.

### Windows: stable-retro wheel

stable-retro publishes wheels only for Linux and macOS. On Windows, `uv sync` installs our own build of stable-retro 1.0.2 instead: all emulator cores and all game data, for CPython 3.12. It is attached to a GitHub release of this repo and wired up in `pyproject.toml` (`[tool.uv.sources]`). For SF2 it is bit-identical to the official Linux wheel: same rewards, RAM and frames for the same inputs.

To rebuild it (for example for another Python version), install [MSYS2](https://www.msys2.org/) and run:

```powershell
C:\msys64\usr\bin\bash.exe -lc "pacman -S --needed --noconfirm make git patch mingw-w64-ucrt-x86_64-{gcc,cmake,zlib,pkgconf,binutils}"
$env:MSYSTEM = "UCRT64"; $env:MSYS2_PATH_TYPE = "inherit"; $env:CHERE_INVOKING = "1"
C:\msys64\usr\bin\bash.exe -lc "PYVER=3.12 tools/windows-wheel/build.sh"   # -> dist/stable_retro-1.0.2-cp312-cp312-win_amd64.whl
```

The script clones upstream at `v1.0.2` into `build/` and applies `tools/windows-wheel/stable-retro-1.0.2-windows.patch`. It builds with MinGW-GCC, links the MinGW runtime statically, and checks the result with `check_wheel.py`. The patch contains these fixes:
- CMake picked FBNeo's standalone `makefile` on the case-insensitive filesystem.
- A name clash with `<io.h>` in FBNeo.
- A missing `<cstdint>`.
- gambatte overwrote `LDFLAGS`.
- The libretro `mmap()` shim aborted under UCRT for anonymous mappings (crashed PicoDrive/32X).

## Train

```bash
# 3 opponents are included in states/: stage01 Guile, stage02 Ken, stage03 Chun-Li
uv run train.py --states states/ --n-envs 16 --total-steps 10_000_000 --run-name ryu_v1
uv run tensorboard --logdir runs/                # watch sf2/round_win_rate
```

The emulator runs on the CPU, so the number of CPU cores sets the speed. Set `--n-envs` to about your core count. A GPU helps with the network updates.
Outputs go to `runs/<name>/`: `best_model.zip` (highest rolling round win-rate), `final_model.zip`, `checkpoints/` and TensorBoard logs.

## Evaluate / watch

```bash
uv run evaluate.py runs/ryu_v1/best_model.zip --states states/ --episodes 60      # per-opponent win-rate
uv run evaluate.py runs/ryu_v1/best_model.zip --episode game --episodes 1 --video ladder.mp4   # full arcade run
uv run evaluate.py runs/ryu_v1/best_model.zip --episode match --render            # live window (q to quit)
uv run evaluate.py random --states states/ --episodes 60                          # random baseline
uv run --with imageio-ffmpeg tools/make_video.py runs/campaign/best_p31.zip --out ladder.mp4   # 1-minute highlight video
```

`tools/publish_model.py <phase>` records that video for a campaign phase's best model and puts it in `docs/` and the
"Current model" section of this README. It then commits and pushes these files and creates the `model-p<phase>` release.

## Climbing the ladder (curriculum loop)

The game integration ships only one start state. To train against the whole roster:

```bash
uv run harvest_states.py runs/ryu_v1/best_model.zip --tries 30   # saves stageNN_*.state when it reaches a new opponent
uv run train.py --states states/ --resume runs/ryu_v1/best_model.zip --total-steps 10_000_000 --run-name ryu_v2
# repeat: harvest -> train, until every opponent is covered
```

Tips:
- Keep 2–3 states per opponent (`--max-per-stage`), so the agent doesn't memorise one exact start.
- If one opponent has a low win-rate (see `sf2_state/*` in TensorBoard), duplicate its state file so it is sampled more often.
- Also train with `--episode match` near the end, because winning 2 rounds in a row is harder than winning 1.
- Evaluate with sampled actions (the default). Argmax (`--deterministic`) often gets stuck in loops in fighting games.

## What to expect

- A random agent wins ~22% of rounds against the three included opponents (45% vs Guile on Level 1, ~5% vs Ken).
- Published projects that beat the final boss reliably used ~10⁷–10⁸ environment steps. One example is [linyiLYi/street-fighter-ai](https://github.com/linyiLYi/street-fighter-ai): 100% vs M. Bison, but from one fixed save state, so it overfits. Another is [FightLadder](https://sites.google.com/view/fightladder/home): a curriculum over all levels with ~250M steps.
- "Perfect" (never losing against any opponent from any situation) is not realistic. "Clears the arcade ladder most of the time" is a realistic goal with the curriculum loop and enough compute.

## Files

```
sf2rl/env.py        Gymnasium env: actions, reward, episodes, preprocessing, multi-state sampling
sf2rl/actions.py    discrete action table + special-move macros
train.py            PPO training (parallel envs, win-rate logging, best-model saving)
evaluate.py         win-rate per opponent, full-ladder runs, video / live view
harvest_states.py   collect save states of new opponents for the curriculum
states/             start states (stage01 = bundled Level 1 Guile)
tools/windows-wheel/         build script + patch for the native Windows stable-retro wheel
```

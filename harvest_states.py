"""Collect save-states for later opponents (curriculum).

The game integration only ships one start state (Level 1, Ryu vs Guile).
To train against the rest of the roster, let an agent play the arcade ladder
and save the emulator state at the start of every new opponent it reaches.
Then train on all of them with ``python train.py --states states/``.

Repeat the loop  train -> harvest -> train  and the agent climbs the ladder.

Examples
--------
    python harvest_states.py random --tries 50                   # random play reaches stage 2 sometimes
    python harvest_states.py runs/ryu_v1/best_model.zip --tries 30
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from sf2rl.env import SF2Env, find_states, MAX_HEALTH


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model .zip or 'random'")
    ap.add_argument("--states", nargs="*", default=None, help="start states (default: bundled Level 1)")
    ap.add_argument("--out", default="states")
    ap.add_argument("--tries", type=int, default=20, help="number of playthroughs")
    ap.add_argument("--max-per-stage", type=int, default=3, help="keep at most this many states per stage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # Schedules are only needed for training; unpickling them across Python versions can crash.
    custom_objects = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    model = None if args.model == "random" else PPO.load(args.model, device="cpu", custom_objects=custom_objects)
    color = model is not None and 12 in (model.observation_space.shape[0], model.observation_space.shape[-1])  # 4 stacked RGB frames (SB3 may store channel-first)
    env = SF2Env(states=find_states(args.states), episode="game", seed=args.seed, grayscale=not color)
    venv = VecFrameStack(DummyVecEnv([lambda: env]), 4, channels_order="last")

    def count(stage):
        return len([f for f in os.listdir(args.out) if f.startswith(f"stage{stage:02d}_")])

    obs = venv.reset()
    tries, pending, saved = 0, False, 0
    last_stage = 0
    while tries < args.tries:
        action = (np.array([venv.action_space.sample()]) if model is None
                  else model.predict(obs, deterministic=False)[0])
        obs, _, done, infos = venv.step(action)
        if done[0]:
            tries += 1
            print(f"playthrough {tries}: cleared {infos[0]['stages_cleared']} stage(s)")
            pending, last_stage = False, 0
            continue
        if env.matches_won > last_stage:      # just beat an opponent
            last_stage = env.matches_won
            pending = True
        ram = env.prev
        # bonus stages (car, barrels, drums) are not fights: wait for the next opponent
        if pending and not env.is_bonus_stage() and ram["health"] == MAX_HEALTH and ram["enemy_health"] == MAX_HEALTH \
                and ram["matches_won"] == 0 and ram["enemy_matches_won"] == 0:
            pending = False
            name = os.path.basename(env.state_name)
            base = int(name[5:7]) if name.startswith("stage") and name[5:7].isdigit() else 1
            stage = base + last_stage          # the bundled Level 1 state counts as stage 1
            if count(stage) < args.max_per_stage:
                path = os.path.join(args.out, f"stage{stage:02d}_seed{args.seed}_try{tries}.state")
                env.save_state(path)
                saved += 1
                print(f"  saved {path}")
    print(f"done, saved {saved} new state(s) in {args.out}/")


if __name__ == "__main__":
    main()

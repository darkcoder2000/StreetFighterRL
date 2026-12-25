"""Evaluate a trained agent, optionally record a video or watch it live.

Examples
--------
Win-rate over 50 rounds on every state in states/:
    python evaluate.py runs/ryu_v1/best_model.zip --states states/ --episodes 50

How far does it get in the arcade ladder? (one full playthrough, with video)
    python evaluate.py runs/ryu_v1/best_model.zip --episode game --episodes 1 --video ladder.mp4

Watch it in a window (needs a display):
    python evaluate.py runs/ryu_v1/best_model.zip --episode match --render
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from sf2rl.env import SF2Env, find_states, obs_options_for


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="path to model .zip, or 'random' for a random-action baseline")
    ap.add_argument("--states", nargs="*", default=None)
    ap.add_argument("--episode", default="round", choices=["round", "match", "game"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--deterministic", action="store_true",
                    help="argmax actions (default: sample, which usually plays better)")
    ap.add_argument("--video", default=None, help="write an .mp4 of the first episodes")
    ap.add_argument("--video-episodes", type=int, default=1)
    ap.add_argument("--render", action="store_true", help="show a live window")
    ap.add_argument("--frame-stack", type=int, default=4)
    ap.add_argument("--no-specials", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--round-noops", type=int, default=0,
                    help="random idle frames (0..n) after each round, so ladder runs differ beyond the reset")
    args = ap.parse_args()

    # The schedules are cloudpickled lambdas (Python bytecode). They are not needed for
    # inference, and unpickling them under a different Python version can crash,
    # so replace them.
    custom_objects = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    model = None if args.model == "random" else PPO.load(args.model, device="cpu", custom_objects=custom_objects)
    # Color or grayscale, with or without the RAM feature vector: read it off the model.
    obs_opts = obs_options_for(model) if model is not None else {"grayscale": True}

    states = find_states(args.states)
    env = SF2Env(states=states, episode=args.episode, use_specials=not args.no_specials, seed=args.seed, round_noops=args.round_noops,
                 **obs_opts)
    raw_env = env
    venv = VecFrameStack(DummyVecEnv([lambda: env]), args.frame_stack, channels_order="last")

    writer = None
    if args.video:
        h, w = 200, 256
        writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), 60 / raw_env.frame_skip, (w * 2, h * 2))

    per_state = defaultdict(list)
    per_opp = defaultdict(list)
    stages, rounds_w, rounds_l = [], 0, 0
    obs = venv.reset()
    ep = 0
    ep_reward = 0.0
    while ep < args.episodes:
        if model is None:
            action = np.array([venv.action_space.sample()])
        else:
            action, _ = model.predict(obs, deterministic=args.deterministic)
        obs, reward, done, infos = venv.step(action)
        ep_reward += float(reward[0])
        info = infos[0]
        frame = raw_env.last_rgb
        if writer is not None and ep < args.video_episodes:
            writer.write(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=2, fy=2,
                                    interpolation=cv2.INTER_NEAREST))
        if args.render:
            cv2.imshow("SF2 agent", cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=3, fy=3,
                                               interpolation=cv2.INTER_NEAREST))
            if cv2.waitKey(16) & 0xFF == ord("q"):
                break
        if info.get("round_result"):
            per_state[info["state"]].append(info["round_result"] == "win")
            per_opp[info["opponent"]].append(info["round_result"] == "win")
        if done[0]:
            ep += 1
            rounds_w += info["rounds_won"]
            rounds_l += info["rounds_lost"]
            stages.append(info["stages_cleared"])
            print(f"episode {ep:>3}: reward={ep_reward:+.2f} rounds W/L={info['rounds_won']}/{info['rounds_lost']} "
                  f"stages_cleared={info['stages_cleared']} dmg dealt/taken={info['damage_dealt']}/{info['damage_taken']} "
                  f"[{info['state']}]")
            ep_reward = 0.0

    if writer is not None:
        writer.release()
        print("video written to", args.video)
    print("\n=== summary ===")
    total = sum(len(v) for v in per_state.values())
    wins = sum(sum(v) for v in per_state.values())
    if total:
        print(f"round win-rate: {wins}/{total} = {wins / total:.1%}")
    for s, v in sorted(per_state.items()):
        print(f"  {s:<45} {sum(v):>3}/{len(v):<3} = {np.mean(v):.0%}")
    print("per opponent:")
    for o, v in sorted(per_opp.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {o:<10} {sum(v):>3}/{len(v):<3} = {np.mean(v):.0%}")
    if args.episode == "game":
        print(f"stages cleared per playthrough: {stages} (mean {np.mean(stages):.2f})")
    venv.close()


if __name__ == "__main__":
    main()

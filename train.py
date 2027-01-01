"""Train a PPO agent on Street Fighter II' SCE (Genesis).

Examples
--------
Quick sanity run (CPU, few minutes):
    python train.py --n-envs 4 --total-steps 200_000 --run-name smoke

Serious run on a GPU box (8+ CPU cores recommended, the emulator is CPU-bound):
    python train.py --n-envs 16 --total-steps 20_000_000 --run-name ryu_v1

Train on every harvested opponent and continue from a previous model:
    python train.py --states states/ --resume runs/ryu_v1/best_model.zip \
        --total-steps 20_000_000 --run-name ryu_v2
"""
from __future__ import annotations

import argparse
import json
import os
import signal
from collections import defaultdict, deque

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecFrameStack, VecMonitor

from sf2rl.env import make_env, find_states


def linear(start: float, end: float):
    """SB3 schedule: progress_remaining goes 1 -> 0."""
    return lambda p: end + p * (start - end)


class WinRateCallback(BaseCallback):
    """Logs round win-rate (overall and per start state) and keeps the best model."""

    def __init__(self, save_dir: str, window: int = 200, min_rounds: int = 100, verbose: int = 1):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.window = window
        self.min_rounds = min_rounds
        self.results = deque(maxlen=window)
        self.per_state = defaultdict(lambda: deque(maxlen=100))
        self.best = -1.0
        self.rounds_seen = 0
        self.last_print = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            res = info.get("round_result")
            if res is None:
                continue
            win = 1.0 if res == "win" else 0.0
            self.results.append(win)
            self.per_state[info.get("state", "?")].append(win)
            self.rounds_seen += 1

        if self.rounds_seen >= self.min_rounds and len(self.results) == self.window:
            wr = float(np.mean(self.results))
            self.logger.record("sf2/round_win_rate", wr)
            for s, d in self.per_state.items():
                self.logger.record(f"sf2_state/{s.replace('.state', '')}", float(np.mean(d)))
            if wr > self.best:
                self.best = wr
                self.model.save(os.path.join(self.save_dir, "best_model"))
                if self.verbose:
                    print(f"[{self.num_timesteps:>10,} steps] new best round win-rate {wr:.1%} -> saved best_model.zip")
        if self.verbose and self.num_timesteps - self.last_print >= 100_000 and self.results:
            self.last_print = self.num_timesteps
            print(f"[{self.num_timesteps:>10,} steps] rounds={self.rounds_seen} "
                  f"win-rate(last {len(self.results)})={np.mean(self.results):.1%}")
        return True


def split_critic(old, venv, args, run_dir):
    """Same model, but the value function gets its own copy of the shared features extractor."""
    import torch
    kwargs = {**old.policy_kwargs, "share_features_extractor": False}
    new = PPO(type(old.policy), venv, policy_kwargs=kwargs,
              learning_rate=linear(args.lr, args.lr_end), clip_range=linear(args.clip, args.clip_end),
              n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
              gamma=args.gamma, gae_lambda=args.gae_lambda, ent_coef=args.ent_coef,
              vf_coef=old.vf_coef, max_grad_norm=old.max_grad_norm,
              tensorboard_log=os.path.join(run_dir, "tb"), device=old.device, seed=args.seed, verbose=0)
    op, np_ = old.policy, new.policy
    fe = op.features_extractor.state_dict()
    np_.pi_features_extractor.load_state_dict(fe)
    np_.vf_features_extractor.load_state_dict(fe)
    for name in ("mlp_extractor", "action_net", "value_net"):
        getattr(np_, name).load_state_dict(getattr(op, name).state_dict())
    sample = venv.observation_space.sample()  # random observation: the outputs must match exactly
    obs = {k: v[None] for k, v in sample.items()} if isinstance(sample, dict) else sample[None]
    with torch.no_grad():
        po = op.get_distribution(op.obs_to_tensor(obs)[0]).distribution.probs
        pn = np_.get_distribution(np_.obs_to_tensor(obs)[0]).distribution.probs
        vo, vn = op.predict_values(op.obs_to_tensor(obs)[0]), np_.predict_values(np_.obs_to_tensor(obs)[0])
    assert torch.allclose(vo, vn, atol=1e-4), "split critic changed the value function"
    assert torch.allclose(po, pn, atol=1e-5), "split critic changed the policy"
    new.num_timesteps = old.num_timesteps
    print("Split the critic off: the value function now has its own CNN")
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", nargs="*", default=None,
                    help=".state files or folders; default = bundled Level1 Ryu vs Guile")
    ap.add_argument("--episode", default="round", choices=["round", "match", "game"])
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--total-steps", type=int, default=10_000_000)
    ap.add_argument("--run-name", default="ppo_sf2")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--resume", default=None, help="path to a .zip model to continue from")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    # PPO hyper-parameters (defaults work well for this game; see README)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lr-end", type=float, default=2.5e-6)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--clip-end", type=float, default=0.025)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--n-epochs", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    # env options
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--frame-stack", type=int, default=4)
    ap.add_argument("--no-specials", action="store_true")
    ap.add_argument("--color", action="store_true",
                    help="RGB observations instead of grayscale (the fighters stand out from the crowd)")
    ap.add_argument("--opponent-weights", default=None,
                    help="JSON file {opponent: weight} to sample opponents non-uniformly")
    ap.add_argument("--vector-obs", action="store_true",
                    help="add RAM features (positions, health, opponent id) to the observation; "
                         "automatic when --resume points to such a model (tools/expand_model.py)")
    ap.add_argument("--damage-taken-weight", type=float, default=1.0,
                    help="reward weight of damage taken relative to damage dealt (<1 = more aggressive)")
    ap.add_argument("--distance-penalty", type=float, default=0.0,
                    help="per-step penalty for standing far from the opponent (see SF2Env)")
    ap.add_argument("--split-critic", action="store_true",
                    help="give the value function its own CNN (a copy of the shared one when resuming "
                         "a model that shares it), so value learning no longer pulls on the policy features")
    ap.add_argument("--checkpoint-every", type=int, default=1_000_000)
    args = ap.parse_args()

    # Background jobs (nohup ... &) start with SIGINT ignored. Make SIGINT and SIGTERM
    # interrupt the run (installed first, so a signal during startup can't leave a
    # half-started run hanging); during training the finally-block saves final_model.zip.
    def _interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)

    run_dir = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    states = find_states(args.states)
    print(f"Training on {len(states)} start state(s):")
    for s in states:
        print("   ", s)
    if args.resume and not args.vector_obs:
        from gymnasium import spaces
        from stable_baselines3.common.save_util import load_from_zip_file
        saved, _, _ = load_from_zip_file(args.resume, device="cpu", load_data=True, print_system_info=False)
        args.vector_obs = isinstance(saved["observation_space"], spaces.Dict)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "states": states}, f, indent=2)

    env_kwargs = dict(states=states, vector_obs=args.vector_obs, episode=args.episode, frame_skip=args.frame_skip,
                      use_specials=not args.no_specials, grayscale=not args.color,
                      damage_taken_weight=args.damage_taken_weight, distance_penalty=args.distance_penalty)
    if args.opponent_weights:
        with open(args.opponent_weights) as f:
            env_kwargs["opponent_weights"] = json.load(f)
        print("Opponent weights:", env_kwargs["opponent_weights"])
    fns = [make_env(i, args.seed, **env_kwargs) for i in range(args.n_envs)]
    venv = SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv)
    venv = VecFrameStack(venv, args.frame_stack, channels_order="last")

    if args.resume:
        print("Resuming from", args.resume)
        model = PPO.load(args.resume, env=venv, device=args.device,
                         custom_objects={"learning_rate": linear(args.lr, args.lr_end),
                                         "clip_range": linear(args.clip, args.clip_end),
                                         # let a resumed run take new hyperparameters
                                         # (population-based training variants)
                                         "n_steps": args.n_steps, "batch_size": args.batch_size,
                                         "n_epochs": args.n_epochs, "gamma": args.gamma,
                                         "gae_lambda": args.gae_lambda, "ent_coef": args.ent_coef})
        model.tensorboard_log = os.path.join(run_dir, "tb")
        if args.split_critic and model.policy.share_features_extractor:
            model = split_critic(model, venv, args, run_dir)
    else:
        model = PPO(
            "MultiInputPolicy" if args.vector_obs else "CnnPolicy", venv,
            # MultiInputPolicy defaults to 64-64 MLP heads; keep the CnnPolicy layout (linear heads)
            policy_kwargs={"net_arch": [], "features_extractor_kwargs": {"cnn_output_dim": 512},
                           "share_features_extractor": not args.split_critic}
            if args.vector_obs else {"share_features_extractor": not args.split_critic},
            learning_rate=linear(args.lr, args.lr_end),
            clip_range=linear(args.clip, args.clip_end),
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
            gamma=args.gamma, gae_lambda=args.gae_lambda, ent_coef=args.ent_coef,
            vf_coef=0.5, max_grad_norm=0.5,
            tensorboard_log=os.path.join(run_dir, "tb"),
            device=args.device, seed=args.seed, verbose=0,
        )

    callbacks = CallbackList([
        WinRateCallback(run_dir),
        CheckpointCallback(max(args.checkpoint_every // args.n_envs, 1), os.path.join(run_dir, "checkpoints"),
                           name_prefix="ppo_sf2"),
    ])
    out = "final_model"  # also what an interrupted run (SIGTERM, Ctrl-C) saves
    try:
        model.learn(total_timesteps=args.total_steps, callback=callbacks,
                    reset_num_timesteps=True, progress_bar=False)
    except Exception:
        # Not final_model: the campaign would evaluate a run that died early as a finished one.
        out = "crashed_model"
        raise
    finally:
        model.save(os.path.join(run_dir, out))
        venv.close()
        print("Saved", os.path.join(run_dir, f"{out}.zip"))


if __name__ == "__main__":
    main()

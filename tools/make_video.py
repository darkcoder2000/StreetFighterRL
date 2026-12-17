"""Record a highlight video of a trained agent playing the arcade ladder.

Plays full ladder runs (from the Level 1 start state, deterministic actions) until one clears
all 12 stages or --tries runs are used up, keeps the run that got furthest, and cuts the last
seconds before (and a moment after) every won match into one clip of about --seconds length.
Writes an H.264 .mp4 (plays in browsers and on GitHub) and an optional short .gif teaser.

    uv run --with imageio-ffmpeg tools/make_video.py runs/campaign/best_p31.zip \
        --out docs/gameplay.mp4 --gif docs/gameplay.gif
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack  # noqa: E402

from sf2rl.env import SF2Env, obs_options_for  # noqa: E402

FPS = 60
AFTER = 90  # frames kept after the winning KO


def play(model, obs_opts, seed, keep, max_stage_frames):
    """One ladder run. Returns (stages cleared, [(label, frames)])."""
    env = SF2Env(states=["states/stage01_guile.state"], episode="game", seed=seed, **obs_opts)
    venv = VecFrameStack(DummyVecEnv([lambda: env]), 4, channels_order="last")
    obs = venv.reset()
    buf = deque(maxlen=keep)
    clips, pending, label, stage_frames = [], 0, None, 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, infos = venv.step(action)
        info = infos[0]
        frames = getattr(env, "last_frames", [env.last_rgb])
        stage_frames += len(frames)
        if pending:
            clips[-1][1].extend(frames[:pending])
            pending = max(0, pending - len(frames))
        buf.extend(frames)
        cleared = info["stages_cleared"]
        if cleared > len(clips):
            label = f"Stage {cleared}: Ryu vs {info['opponent']}"
            clips.append((label, list(buf)))
            buf.clear()
            pending, stage_frames = AFTER, 0
        if done[0] or stage_frames > max_stage_frames:
            venv.close()
            return info["stages_cleared"], clips


def overlay(frame, text, scale):
    img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    org = (8 * scale // 2, img.shape[0] - 8 * scale // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.3 * scale + 0.1, (0, 0, 0), 3 * scale // 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.3 * scale + 0.1, (255, 255, 255), max(1, scale // 2),
                cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out", default="docs/gameplay.mp4")
    ap.add_argument("--gif", default=None, help="also write a short .gif teaser (the final KO)")
    ap.add_argument("--gif-seconds", type=float, default=6)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scale", type=int, default=2)
    args = ap.parse_args()

    import imageio_ffmpeg  # provided by `uv run --with imageio-ffmpeg`

    custom_objects = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    model = PPO.load(args.model, device="cpu", custom_objects=custom_objects)
    obs_opts = obs_options_for(model)

    keep = int(10 * FPS)  # longest clip per stage we may need
    best = (-1, [])
    for t in range(args.tries):
        stages, clips = play(model, obs_opts, args.seed + t, keep, max_stage_frames=20 * 60 * FPS)
        print(f"run {t + 1}: {stages} stage(s) cleared", flush=True)
        if stages > best[0]:
            best = (stages, clips)
        if stages >= 12:
            break
    stages, clips = best
    if not clips:
        sys.exit("the agent cleared no stage; nothing to show")

    per_clip = int(min(10, args.seconds / len(clips)) * FPS)  # frames per clip, KO aftermath included
    out_frames = []
    for label, frames in clips:
        tail = frames[-per_clip:]
        out_frames += [overlay(f, label, args.scale) for f in tail]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    h, w = out_frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(args.out, (w, h), fps=FPS, codec="libx264", quality=None,
                                         pix_fmt_out="yuv420p", macro_block_size=1,
                                         output_params=["-crf", "28", "-preset", "slow", "-movflags", "+faststart"])
    writer.send(None)
    for f in out_frames:
        writer.send(np.ascontiguousarray(f))
    writer.close()
    print(f"wrote {args.out}: {len(out_frames) / FPS:.0f}s, {len(clips)} clip(s), "
          f"best run cleared {stages} stage(s), {os.path.getsize(args.out) / 1e6:.1f} MB")

    if args.gif:
        from PIL import Image
        n = int(args.gif_seconds * FPS)
        _, last = clips[-1]
        tail = last[-n:]
        imgs = [Image.fromarray(overlay(f, clips[-1][0], 1)).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
                for f in tail[::3]]  # 20 fps
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=50, loop=0, optimize=True)
        print(f"wrote {args.gif}: {os.path.getsize(args.gif) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Publish the best model of a campaign phase.

Records a highlight video (docs/gameplay.mp4 + docs/gameplay.gif), updates the "Current model"
section of README.md, commits and pushes that, and creates the GitHub release model-p<N>
(not marked latest) with the model zip and the video attached.

    uv run --with imageio-ffmpeg tools/publish_model.py 31 [--cpu 13] [--no-push]

Commit author comes from the environment (GIT_AUTHOR_NAME / GIT_AUTHOR_EMAIL, or git config).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEGIN, END = "<!-- current-model:begin -->", "<!-- current-model:end -->"


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=True, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", type=int)
    ap.add_argument("--cpu", default=None, help="pin the video recording to this core")
    ap.add_argument("--tries", type=int, default=30, help="ladder runs to find a full clear for the video")
    ap.add_argument("--no-push", action="store_true", help="commit only; no push, no release")
    ap.add_argument("--ladder-json", default=None,
                    help="ladder result (eval_parallel.py --json) to report instead of the phase report's")
    args = ap.parse_args()

    n = args.phase
    rep = json.load(open(os.path.join(ROOT, "runs", "campaign", f"phase{n}.json")))
    model = os.path.join(ROOT, "runs", "campaign", f"best_p{n}.zip")
    det, lad = rep["deterministic"], rep["ladder"]
    if args.ladder_json:
        lad = json.load(open(args.ladder_json))
    per = sorted(det["per_opponent"].items(), key=lambda kv: kv[1]["rate"])
    clears = lad.get("full_clears", 0)
    runs = len(lad.get("stages", [])) or 48

    # --- video ---------------------------------------------------------------------
    vid = [sys.executable, "tools/make_video.py", model, "--out", "docs/gameplay.mp4",
           "--gif", "docs/gameplay.gif", "--tries", str(args.tries)]
    if args.cpu is not None:
        vid = ["taskset", "-c", str(args.cpu)] + vid
    out = run(vid, capture_output=True, text=True,
              env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}).stdout
    print(out)
    m = re.search(r"best run cleared (\d+) stage", out)
    video_stages = int(m.group(1)) if m else None

    # --- README --------------------------------------------------------------------
    rows = "\n".join(f"| {o} | {v['rate']:.0%} | {v['wins']}/{v['rounds']} |" for o, v in per)
    shown = ("a full run through all 12 stages" if video_stages == 12
             else f"a run that cleared {video_stages} stages")
    section = f"""{BEGIN}
## Current model: phase {n}

[![The agent playing the arcade ladder](docs/gameplay.gif)](docs/gameplay.mp4)

[One-minute highlight video](docs/gameplay.mp4): the final seconds of every won fight in {shown}
(deterministic actions, Ryu from the Level 1 start). Download the model from the
[model-p{n} release](../../releases/tag/model-p{n}).

- Deterministic round win-rate from start states: **{det['round_win_rate']:.1%}** (all 12 opponents)
- Full ladder runs: **{clears}/{runs}** cleared all 12 stages, mean {lad['mean_stages']:.2f} stages,
  {lad['round_win_rate']:.1%} of rounds won

| Opponent | Round win-rate | Rounds won |
|---|---|---|
{rows}
{END}"""
    readme_path = os.path.join(ROOT, "README.md")
    readme = open(readme_path, encoding="utf-8").read()
    if BEGIN in readme:
        readme = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: section, readme, flags=re.S)
    else:  # first time: after the intro paragraph
        first = readme.index("\n## ")
        readme = readme[:first] + "\n" + section + "\n" + readme[first:]
    open(readme_path, "w", encoding="utf-8").write(readme)

    # --- commit, push, release -----------------------------------------------------
    run(["git", "add", "README.md", "docs/gameplay.mp4", "docs/gameplay.gif"])
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode:
        run(["git", "commit", "-q", "-m", f"Show the phase {n} model in the README, with a gameplay video"])
    if args.no_push:
        return
    run(["git", "push", "-q", "origin", "HEAD"])

    sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
    weakest = ", ".join(f"{o} {v['rate']:.0%}" for o, v in per[:5])
    notes = f"""Best model after PBT phase {n} (`runs/campaign/best_p{n}.zip`, color observations plus the RAM feature vector, `MultiInputPolicy`). Resume with `tools/campaign.py --phase {n + 1} --resume runs/campaign/best_p{n}.zip`; `train.py`, `evaluate.py` and `harvest_states.py` detect the observation type from the model.

- Deterministic round win-rate on start states: {det['round_win_rate']:.1%} (all 12 opponents); sampled {rep['sampled']['round_win_rate']:.1%}
- Full ladder runs: {lad['round_win_rate']:.1%} rounds won, mean {lad['mean_stages']:.2f} stages, {clears}/{runs} full clears
- Weakest opponents: {weakest}
- `gameplay.mp4`: one-minute highlight video of this model on the ladder

sha256: {sha}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(notes)
    run(["gh", "release", "create", f"model-p{n}", model, "docs/gameplay.mp4", "--latest=false", "--target", "main",
         "--title", f"Model: PBT phase {n} best (color + RAM features, Ryu)", "--notes-file", f.name])
    os.unlink(f.name)


if __name__ == "__main__":
    main()

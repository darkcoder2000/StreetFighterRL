"""Run evaluate.py in parallel shards (different seeds) and aggregate the results.

usage: python tools/eval_parallel.py <model.zip> [--episode round|game] [--episodes 200]
       [--shards 24] [--cpus 0-23] [--deterministic] [--states states/]
Prints overall round win-rate, per-opponent win-rate and, for --episode game,
the stages cleared per playthrough. --json writes the aggregate to a file.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict


def parse_cpus(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--episode", default="round", choices=["round", "match", "game"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--shards", type=int, default=24)
    ap.add_argument("--cpus", default="0-23")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--states", default="states/")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--round-noops", type=int, default=0, help="passed to evaluate.py")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cpus = parse_cpus(args.cpus)
    shards = min(args.shards, args.episodes)
    per = [args.episodes // shards + (i < args.episodes % shards) for i in range(shards)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    procs = []
    for i, n in enumerate(per):
        cmd = ["taskset", "-c", str(cpus[i % len(cpus)]), sys.executable, "evaluate.py", args.model,
               "--states", args.states, "--episode", args.episode, "--episodes", str(n),
               "--seed", str(args.seed + i), "--round-noops", str(args.round_noops)]
        if args.deterministic:
            cmd.append("--deterministic")
        procs.append(subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True))

    opp = defaultdict(lambda: [0, 0])
    stages = []
    for p in procs:
        out, _ = p.communicate()
        section = None
        for line in out.splitlines():
            if line.startswith("per opponent"):
                section = "opp"
                continue
            m = re.match(r"\s+(\S+)\s+(\d+)/(\d+)\s+=", line)
            if section == "opp" and m:
                opp[m[1]][0] += int(m[2])
                opp[m[1]][1] += int(m[3])
            m = re.match(r"stages cleared per playthrough: \[(.*)\]", line)
            if m and m[1].strip():
                stages += [int(x) for x in m[1].split(",")]

    wins = sum(w for w, _ in opp.values())
    total = sum(n for _, n in opp.values())
    res = {"model": args.model, "episode": args.episode, "deterministic": args.deterministic,
           "round_win_rate": wins / total if total else None, "rounds": total,
           "per_opponent": {o: {"wins": w, "rounds": n, "rate": w / n} for o, (w, n) in opp.items()}}
    mode = "deterministic" if args.deterministic else "sampled"
    print(f"{args.model} [{args.episode}, {mode}] round win-rate {wins}/{total} = "
          f"{(wins / total if total else 0):.1%}")
    for o, (w, n) in sorted(opp.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f"  {o:<10} {w:>4}/{n:<4} = {w / n:.0%}")
    if stages:
        full = sum(s >= 12 for s in stages)
        res.update(stages=stages, mean_stages=sum(stages) / len(stages), full_clears=full)
        print(f"  ladder: stages cleared {sorted(stages)}  mean {sum(stages) / len(stages):.2f}  "
              f"full clears {full}/{len(stages)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

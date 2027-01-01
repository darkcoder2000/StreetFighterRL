"""Population-based training campaign: train 4 variants (one per GPU), evaluate,
keep the best, harvest new start states with it, resume all variants from it.

usage: python tools/campaign.py --phase 1 [--resume model.zip] --deadline 2026-12-07T07:00
       [--steps 4000000] [--envs 12] [--cpus 0-5,8-13]
The variant/CPU/GPU layout of the training runs is set in tools/pbt_phase.sh (PBT_* variables).
If runs/<phase-name>{a,b,c,d} are already training, it waits for them first.
Writes runs/campaign/report.md (one block per phase) and phaseN.json.
Stops when the target is met, or when there is no time left for a useful phase.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "campaign")
STEPS_PER_HOUR = 1.4e6          # per run, measured: 2 runs x 12 envs on 6 threads each, 1 RTX 4090, Xeon E5-2650 v2
EVAL_HOURS = 1.25               # evaluation + harvest between phases (upper estimate, 12 slow cores)
TARGET_OPP, TARGET_LADDER = 0.90, 0.80


def log(msg):
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "campaign.log"), "a") as f:
        f.write(line + "\n")


def trainer_pids(phase_name):
    out = subprocess.run(["pgrep", "-f", f"train.py .*--run-name {phase_name}[abcd]( |$)"],
                         capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def crashed_variants(phase_name):
    return [v for v in "abcd"
            if os.path.exists(os.path.join(ROOT, "runs", f"{phase_name}{v}", "crashed_model.zip"))]


def wait_for_phase(phase_name, stop_at):
    reported = set()
    while True:
        for v in set(crashed_variants(phase_name)) - reported:
            log(f"ERROR: {phase_name}{v} crashed, see runs/{phase_name}{v}.log; it is left out of the evaluation")
            reported.add(v)
        pids = [p for p in trainer_pids(phase_name)
                if "python" in open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")[0].decode(errors="ignore")]
        if not pids:
            return
        if dt.datetime.now() >= stop_at:
            log(f"deadline reached, terminating {phase_name} trainers {pids} (they save final_model)")
            for p in pids:
                try:
                    os.kill(p, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(90)
            continue
        time.sleep(60)


def evaluate(model, cpus, episode="round", episodes=192, deterministic=True, states="states/", seed=1000,
             round_noops=0):
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    cmd = [PY, "tools/eval_parallel.py", model, "--episode", episode, "--episodes", str(episodes),
           "--shards", str(min(episodes, len(parse_cpus(cpus)))), "--cpus", cpus, "--states", states,
           "--json", path, "--seed", str(seed), "--round-noops", str(round_noops)]
    if deterministic:
        cmd.append("--deterministic")
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    log(out.rstrip())
    with open(path) as f:
        res = json.load(f)
    os.remove(path)
    return res


def parse_cpus(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


_classifier = None


def opponent_of(state):
    """Opponent in a start state ("Bonus" for bonus stages)."""
    global _classifier
    if _classifier is None:
        sys.path.insert(0, ROOT)
        from sf2rl.env import SF2Env
        _classifier = SF2Env(states=[state], grayscale=False)
    _classifier.reset(options={"state": state})
    return _classifier.opponent()


def harvest(model, cpus, phase, per_opp_cap=14, tries=6):
    """Play the ladder from every start state in parallel; add states for thinly covered opponents."""
    sdir = os.path.join(ROOT, "states")
    have = {}
    for f in os.listdir(sdir):
        if f.endswith(".state"):
            o = opponent_of(os.path.join(sdir, f))
            have[o] = have.get(o, 0) + 1
    # Guile is always the first ladder opponent, so the harvest never yields Guile states
    if len(have) >= 12 and all(n >= per_opp_cap for o, n in have.items() if o != "Guile"):
        log(f"harvest: skipped, every reachable opponent has {per_opp_cap} states")
        return [], have
    cpu_list = parse_cpus(cpus)
    tmp = tempfile.mkdtemp(prefix="harvest_")
    procs = []
    for i, c in enumerate(cpu_list):
        seed = phase * 100 + i
        d = os.path.join(tmp, str(i))
        procs.append(subprocess.Popen(
            ["taskset", "-c", str(c), PY, "harvest_states.py", model, "--states", "states/",
             "--out", d, "--tries", str(tries), "--max-per-stage", "2", "--seed", str(seed)],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}))
    for p in procs:
        p.wait()
    have = {}
    for f in os.listdir(sdir):
        if f.endswith(".state"):
            o = opponent_of(os.path.join(sdir, f))
            have[o] = have.get(o, 0) + 1
    cands = []
    for f in glob.glob(os.path.join(tmp, "*", "stage*.state")):
        o = opponent_of(f)
        if o != "Bonus":
            cands.append((o, f))
    # rarest opponents first, deeper stages first
    cands.sort(key=lambda of: (have.get(of[0], 0), -int(os.path.basename(of[1])[5:7])))
    added = []
    for o, f in cands:
        dst = os.path.join(sdir, os.path.basename(f))
        if have.get(o, 0) < per_opp_cap and not os.path.exists(dst):
            shutil.copy(f, dst)
            have[o] = have.get(o, 0) + 1
            added.append(f"{os.path.basename(f)}={o}")
    seen = sorted({o for o, _ in cands})
    shutil.rmtree(tmp)
    log(f"harvest: reached {seen}; added {len(added)} state(s): {added}; per opponent now {dict(sorted(have.items()))}")
    return added, have


def schedule(phase):
    """Learning-rate / clip schedule per phase, decaying over the campaign."""
    lr = max(2.5e-4 * 0.75 ** (phase - 1), 5e-5)
    return ["--lr", f"{lr:.2e}", "--lr-end", f"{lr * 0.4:.2e}",
            "--clip", "0.15" if phase <= 2 else "0.1", "--clip-end", "0.05"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--deadline", required=True, help="ISO time when GPUs must be free")
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--cpus", default="0-5,8-13", help="cores for eval/harvest (the training cores)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    deadline = dt.datetime.fromisoformat(args.deadline)
    stop_at = deadline - dt.timedelta(minutes=10)

    phase, resume = args.phase, args.resume
    while True:
        name = f"p{phase}"
        if not trainer_pids(name) and not glob.glob(os.path.join(ROOT, "runs", f"{name}[abcd]")):
            hours_left = (stop_at - dt.datetime.now()).total_seconds() / 3600 - EVAL_HOURS
            steps = int(min(args.steps, hours_left * STEPS_PER_HOUR) // 100_000 * 100_000)
            if steps < 1_000_000:
                log(f"not enough time for another phase ({hours_left:.2f} h); stopping")
                break
            opps = {opponent_of(os.path.join(ROOT, "states", f))
                    for f in os.listdir(os.path.join(ROOT, "states")) if f.endswith(".state")}
            # once most opponents have start states, train on whole matches
            episode = "match" if len(opps) >= 10 else "round"
            extra = schedule(phase) + ["--episode", episode]
            # weight opponents by the recent best models' loss rate ((1 - rate)^2, floor 0.03)
            prev = os.path.join(OUT, f"phase{phase - 1}.json")
            if os.path.exists(prev):
                with open(prev) as f:
                    prev_rep = json.load(f)
                # Pool the last 3 phase reports: one eval has only ~60 rounds per opponent
                # (about +-6%), so a single report makes the weights jump from phase to phase.
                wins, rounds = {}, {}
                for k in range(1, 4):
                    path = os.path.join(OUT, f"phase{phase - k}.json")
                    if not os.path.exists(path):
                        continue
                    with open(path) as f:
                        for o, d in json.load(f)["deterministic"]["per_opponent"].items():
                            wins[o] = wins.get(o, 0) + d["wins"]
                            rounds[o] = rounds.get(o, 0) + d["rounds"]
                # superlinear in the loss rate, so the weak opponents dominate the sampling
                # (until phase 66: exponent 1.5 with floor 0.1, which capped the spread at about 2x)
                start_w = {o: max(0.03, (1 - wins[o] / rounds[o]) ** 2) for o in rounds}
                # Blend in each opponent's share of the rounds lost on the ladder: an early
                # opponent (Ken at stage 2) ends most runs even at a middling start-state rate.
                ladder_opp = prev_rep.get("ladder", {}).get("per_opponent", {})
                lost = {o: d["rounds"] - d["wins"] for o, d in ladder_opp.items()}
                total_w, total_lost = sum(start_w.values()), sum(lost.values())
                if total_lost >= 30:
                    weights = {o: round(max(0.02, 0.5 * w / total_w + 0.5 * lost.get(o, 0) / total_lost), 3)
                               for o, w in start_w.items()}
                else:
                    weights = {o: round(w, 3) for o, w in start_w.items()}
                wpath = os.path.join(OUT, f"weights_p{phase}.json")
                with open(wpath, "w") as f:
                    json.dump(weights, f)
                extra += ["--opponent-weights", wpath]
            log(f"starting phase {phase}: {steps:,} steps per run, resume={resume or 'fresh'}, {' '.join(extra)}")
            subprocess.run(["tools/pbt_phase.sh", name, str(steps), str(args.envs), resume] + extra,
                           cwd=ROOT, check=True)
            time.sleep(60)
        log(f"waiting for phase {phase} to finish")
        wait_for_phase(name, stop_at)

        # evaluate the population (deterministic, as that plays better). A new seed every phase:
        # with a fixed one, a model that got a lucky score would keep it and could not be beaten.
        eval_seed = 1000 + 100 * phase
        results = {}
        for v in "abcd":
            m = os.path.join(ROOT, "runs", f"{name}{v}", "final_model.zip")
            if os.path.exists(m):
                results[v] = evaluate(m, args.cpus, episodes=768, seed=eval_seed)  # 384 was still too noisy to rank variants
        if not results:
            raise SystemExit(f"ERROR: no variant of phase {phase} finished training")
        # The model the phase started from competes too, so a phase that made things worse
        # does not become the starting point of the next one.
        sources = {v: os.path.join(ROOT, "runs", f"{name}{v}", "final_model.zip") for v in results}
        if resume and os.path.exists(resume):
            results["prev"] = evaluate(resume, args.cpus, episodes=768, seed=eval_seed)
            sources["prev"] = resume
        def score(r):
            rates = [o["rate"] for o in r["per_opponent"].values()]
            return r["round_win_rate"] + 0.5 * min(rates)
        best_v = max(results, key=lambda v: score(results[v]))
        best = os.path.join(OUT, f"best_p{phase}.zip")
        if os.path.abspath(sources[best_v]) != os.path.abspath(best):
            shutil.copy(sources[best_v], best)
        log(f"phase {phase}: best variant {best_v}")

        sampled = evaluate(best, args.cpus, deterministic=False, seed=eval_seed)
        # A deterministic ladder run depends only on its random frames, so without idle frames
        # between rounds there are just 31 distinct runs (reset noops 0-30) to sample from.
        ladder = evaluate(best, args.cpus, episode="game", episodes=48, states="states/stage01_guile.state",
                          seed=eval_seed, round_noops=30)
        added, have = harvest(best, args.cpus, phase)

        det = results[best_v]
        full_rate = ladder.get("full_clears", 0) / max(len(ladder.get("stages", [])), 1)
        rep = {"phase": phase, "best_variant": best_v, "best_model": best,
               "population": {v: r["round_win_rate"] for v, r in results.items()},
               "deterministic": det, "sampled": sampled, "ladder": ladder,
               "harvested": added, "states_per_opponent": have, "time": dt.datetime.now().isoformat()}
        with open(os.path.join(OUT, f"phase{phase}.json"), "w") as f:
            json.dump(rep, f, indent=2)
        with open(os.path.join(OUT, "report.md"), "a") as f:
            f.write(f"\n## Phase {phase} ({dt.datetime.now():%Y-%m-%d %H:%M}), best variant {best_v}\n")
            f.write("population det. win-rate: " +
                    ", ".join(f"{v}={r['round_win_rate']:.0%}" for v, r in results.items()) + "\n")
            f.write(f"best: deterministic {det['round_win_rate']:.1%}, sampled {sampled['round_win_rate']:.1%}\n")
            for o, d in sorted(det["per_opponent"].items(), key=lambda kv: kv[1]["rate"]):
                f.write(f"  {o:<10} {d['wins']}/{d['rounds']} = {d['rate']:.0%}\n")
            f.write(f"ladder: stages {sorted(ladder.get('stages', []))}, mean {ladder.get('mean_stages', 0):.2f}, "
                    f"full clears {ladder.get('full_clears', 0)}/{len(ladder.get('stages', []))}\n")
            f.write(f"harvested {len(added)} states; start states per opponent {dict(sorted(have.items()))}\n")
        log(f"phase {phase} done; report in runs/campaign/report.md")

        if (all(o["rate"] >= TARGET_OPP for o in det["per_opponent"].values())
                and len(det["per_opponent"]) >= 12 and full_rate >= TARGET_LADDER):
            log("TARGET MET")
            break
        phase, resume = phase + 1, best


if __name__ == "__main__":
    main()

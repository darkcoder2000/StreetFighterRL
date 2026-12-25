"""Gymnasium environment for Street Fighter II' SCE (Genesis) on stable-retro.

What is different from the original tutorial environment, and why:

1. **No uint8 frame-delta.** ``obs - previous_frame`` on uint8 arrays wraps
   around (10 - 20 = 246), so the network was mostly looking at noise.
   We feed the real frames and let ``VecFrameStack`` give it motion.
2. **Frame skip.** The agent decides every 4 frames (15 decisions / second)
   instead of every frame. Credit assignment becomes ~4x easier and training
   ~4x cheaper. The observation is the max of the last two frames so sprites
   that flicker are not lost.
3. **Reward = damage dealt - damage taken (+ round win / loss bonus).**
   The old reward was the change in game score, which only rewards landing
   hits and never punishes getting hit, so the agent learned to mash.
4. **Episodes end when a round ends** (default for training). The old setup
   played the whole game including continue screens and cut-scenes, which
   gives very long, noisy episodes.
5. **Meaningful discrete actions** (see ``actions.py``); START can no longer
   pause the game.
6. **Several start states** can be sampled every reset (different opponents),
   plus a few random no-op frames so the agent doesn't memorise one sequence.
"""
from __future__ import annotations

import gzip
import os
import random
from typing import Sequence

import cv2
import gymnasium as gym
import numpy as np

try:
    import stable_retro as retro
except ImportError:  # older installs
    import retro  # type: ignore

from .actions import build_action_table, buttons_to_array

ATTACK_MASK = buttons_to_array(["X", "Y", "Z", "A", "B", "C"])

GAME = "StreetFighterIISpecialChampionEdition-Genesis-v0"
MAX_HEALTH = 176


def default_state_path() -> str:
    return retro.data.get_file_path(GAME, "Champion.Level1.RyuVsGuile.state")


def find_states(paths: Sequence[str] | None) -> list[str]:
    """Expand a list of files/directories into a sorted list of .state files."""
    if not paths:
        return [default_state_path()]
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += [os.path.join(p, f) for f in os.listdir(p) if f.endswith(".state")]
        else:
            out.append(p)
    if not out:
        raise FileNotFoundError(f"No .state files found in {paths}")
    return sorted(out)


class SF2Env(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        states: Sequence[str] | None = None,
        episode: str = "round",          # "round" | "match" | "game"
        frame_skip: int = 4,
        obs_size: tuple[int, int] = (100, 128),  # (height, width) = half res
        grayscale: bool = True,
        use_specials: bool = True,
        release_attacks: bool = True,
        random_noops: int = 30,
        round_noops: int = 0,            # random idle frames (0..n) after every round that does not end the episode
        win_bonus: float = 1.0,
        damage_taken_weight: float = 1.0,
        distance_penalty: float = 0.0,   # per step, times (|dx| - 80 px) / 256 when farther apart
        max_episode_steps: int | None = None,
        seed: int | None = None,
        balance_opponents: bool = True,
        opponent_weights: dict[str, float] | None = None,
        vector_obs: bool = False,        # Dict obs {"image", "vec"} with RAM features (see _vec)
    ):
        super().__init__()
        assert episode in ("round", "match", "game")
        self.state_files = find_states(states)
        self._state_cache: dict[str, bytes] = {}
        self.episode = episode
        self.frame_skip = frame_skip
        self.obs_h, self.obs_w = obs_size
        self.grayscale = grayscale
        self.release_attacks = release_attacks
        self.random_noops = random_noops
        self.round_noops = round_noops
        self.win_bonus = win_bonus
        self.damage_taken_weight = damage_taken_weight
        self.distance_penalty = distance_penalty
        if max_episode_steps is None:
            max_episode_steps = {"round": 3000, "match": 9000, "game": 200_000}[episode]
        self.max_episode_steps = max_episode_steps
        self.rng = random.Random(seed)

        self.action_names, self.macros = build_action_table(use_specials)
        self.action_space = gym.spaces.Discrete(len(self.macros))
        ch = 1 if grayscale else 3
        self.vector_obs = vector_obs
        image_space = gym.spaces.Box(0, 255, (self.obs_h, self.obs_w, ch), np.uint8)
        if vector_obs:
            self.observation_space = gym.spaces.Dict({
                "image": image_space,
                "vec": gym.spaces.Box(-4.0, 4.0, (VEC_DIM,), np.float32)})
        else:
            self.observation_space = image_space

        self.raw = retro.make(
            GAME,
            use_restricted_actions=retro.Actions.ALL,
            render_mode="rgb_array",
        )
        # Sample start states balanced per opponent (uniform opponent, then uniform state),
        # so an opponent with one state (e.g. stage-1 Guile) isn't drowned out by
        # opponents with many harvested states.
        self.state_groups = [list(self.state_files)]
        self.group_weights = None
        if balance_opponents and len(self.state_files) > 1:
            groups: dict[str, list[str]] = {}
            for f in self.state_files:
                self.raw.initial_state = self._load_state(f)
                self.raw.reset()
                groups.setdefault(self.opponent(), []).append(f)
            self.state_groups = [groups[k] for k in sorted(groups)]
            # Optional curriculum: sample opponents in proportion to a weight
            # (e.g. their loss rate); unseen opponents get the largest weight.
            if opponent_weights:
                new_w = max(opponent_weights.values())
                self.group_weights = [opponent_weights.get(k, new_w) for k in sorted(groups)]
        self.last_rgb = None  # full-resolution frame, for videos

    # ------------------------------------------------------------------ utils
    def _load_state(self, path: str) -> bytes:
        if path not in self._state_cache:
            with gzip.open(path, "rb") as f:
                self._state_cache[path] = f.read()
        return self._state_cache[path]

    def save_state(self, path: str) -> None:
        with gzip.open(path, "wb") as f:
            f.write(self.raw.em.get_state())

    def _ram(self) -> dict:
        return self.raw.data.lookup_all()

    def _preprocess(self, frame: np.ndarray):
        if self.grayscale:
            img = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            img = cv2.resize(img, (self.obs_w, self.obs_h), interpolation=cv2.INTER_AREA)[:, :, None]
        else:
            img = cv2.resize(frame, (self.obs_w, self.obs_h), interpolation=cv2.INTER_AREA)
        if self.vector_obs:
            return {"image": img, "vec": self._vec()}
        return img

    def _vec(self) -> np.ndarray:
        """Positions, distance, health and the opponent's identity (one-hot), roughly in [-1, 1]."""
        p1x, p1y, p2x, p2y = self.positions()
        r = self.raw.get_ram()
        hp = lambda a: (int(r[a]) | int(r[a + 1]) << 8) - (65536 if r[a + 1] >= 128 else 0)
        v = np.zeros(VEC_DIM, np.float32)
        v[:7] = (p1x / 400, p2x / 400, (p2x - p1x) / 256, p1y / 192, p2y / 192,
                 hp(P1_HEALTH) / MAX_HEALTH, hp(P2_HEALTH) / MAX_HEALTH)
        if not self.is_bonus_stage():
            cid = int(r[OPPONENT_ADDR])
            if cid < len(CHARACTERS):
                v[7 + cid] = 1.0
        return np.clip(v, -4.0, 4.0)

    # -------------------------------------------------------------- gym api
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        options = options or {}
        if options.get("state"):
            self.state_name = options["state"]
        else:
            group = (self.rng.choices(self.state_groups, weights=self.group_weights)[0]
                     if self.group_weights else self.rng.choice(self.state_groups))
            self.state_name = self.rng.choice(group)
        self.raw.initial_state = self._load_state(self.state_name)
        frame, _ = self.raw.reset()
        noop = np.zeros(12, np.int8)
        for _ in range(self.rng.randint(0, self.random_noops)):
            frame, *_ = self.raw.step(noop)
        self.last_rgb = frame
        self.prev = self._ram()
        self.steps = 0
        self.rounds_won = 0
        self.rounds_lost = 0
        self.matches_won = 0    # stages cleared (game mode)
        self.damage_dealt = 0
        self.damage_taken = 0
        return self._preprocess(frame), self._info()

    def _info(self, round_result=None):
        return {
            "round_result": round_result,
            "rounds_won": self.rounds_won,
            "rounds_lost": self.rounds_lost,
            "stages_cleared": self.matches_won,
            "damage_dealt": self.damage_dealt,
            "damage_taken": self.damage_taken,
            "state": os.path.basename(self.state_name),
            "opponent": self.opponent(),
        }

    def is_bonus_stage(self) -> bool:
        return int(self.raw.get_ram()[STAGE_ADDR]) >= 12

    def positions(self) -> tuple[int, int, int, int]:
        """(p1 x, p1 y, p2 x, p2 y) in pixels; y is 192 on the ground and smaller in the air."""
        r = self.raw.get_ram()
        w = lambda a: int(r[a]) | int(r[a + 1]) << 8  # stable-retro stores 68k words byte-swapped
        return w(P1_X), w(P1_Y), w(P2_X), w(P2_Y)

    def opponent(self) -> str:
        if self.is_bonus_stage():
            return "Bonus"
        cid = int(self.raw.get_ram()[OPPONENT_ADDR])
        return CHARACTERS[cid] if cid < len(CHARACTERS) else f"id{cid}"

    def _frames_for(self, action: int):
        for buttons, n in self.macros[int(action)]:
            if n:  # special-move macro: exact timing
                for _ in range(n):
                    yield buttons
                continue
            for i in range(self.frame_skip):
                # SF2 attacks fire on the button press, not while held. Releasing the
                # attack buttons on the last frame lets "same attack again" register.
                if self.release_attacks and i == self.frame_skip - 1 and self.frame_skip > 1:
                    yield buttons & ~ATTACK_MASK
                else:
                    yield buttons

    def step(self, action):
        reward = 0.0
        terminated = False
        round_result = None
        frames = []
        for buttons in self._frames_for(action):
            frame, _, game_over, _, ram = self.raw.step(buttons)
            frames.append(frame)
            p = self.prev

            # --- damage (ignore health refills between rounds) -----------
            dealt = taken = 0
            if p["enemy_health"] > 0 and ram["enemy_health"] < p["enemy_health"]:
                dealt = p["enemy_health"] - max(ram["enemy_health"], 0)
            if p["health"] > 0 and ram["health"] < p["health"]:
                taken = p["health"] - max(ram["health"], 0)
            self.damage_dealt += dealt
            self.damage_taken += taken
            reward += (dealt - self.damage_taken_weight * taken) / MAX_HEALTH

            # --- round / match bookkeeping ------------------------------
            won = ram["matches_won"] > p["matches_won"]
            lost = ram["enemy_matches_won"] > p["enemy_matches_won"]
            if won and not lost:
                round_result = "win"
                self.rounds_won += 1
                reward += self.win_bonus
                if ram["matches_won"] >= 2:
                    self.matches_won += 1
            elif lost and not won:
                round_result = "loss"
                self.rounds_lost += 1
                reward -= self.win_bonus
            elif won and lost:
                round_result = "draw"

            self.prev = ram
            if round_result is not None:
                if self.episode == "round":
                    terminated = True
                elif self.episode == "match" and (ram["matches_won"] >= 2 or ram["enemy_matches_won"] >= 2):
                    terminated = True
            if self.episode == "game" and (game_over or ram["enemy_matches_won"] >= 2):
                terminated = True  # in game mode a lost match = game over
            if terminated:
                break
            if round_result is not None and self.round_noops:
                # Shift the frame phase and the game's RNG between rounds (inputs are ignored
                # during the KO and round intro), so a deterministic policy does not replay
                # the same few ladder runs: without this a run depends only on the reset noops.
                for _ in range(self.rng.randint(0, self.round_noops)):
                    frame, _, game_over, _, ram = self.raw.step(np.zeros(12, np.int8))
                    frames.append(frame)
                self.prev = ram

        if self.distance_penalty and not terminated:
            far = abs(self.positions()[2] - self.positions()[0]) - CLOSE_RANGE
            if far > 0:
                reward -= self.distance_penalty * far / 256

        self.steps += 1
        truncated = (not terminated) and self.steps >= self.max_episode_steps
        frame = np.maximum(frames[-1], frames[-2]) if len(frames) > 1 else frames[-1]
        self.last_rgb = frames[-1]
        self.last_frames = frames  # every emulator frame of this step (for full-rate videos)
        return self._preprocess(frame), float(reward), terminated, truncated, self._info(round_result)

    def render(self):
        return self.last_rgb

    def close(self):
        self.raw.close()


# Opponent character id (P2 struct, 0xFF845A), in SF2's internal order (US names).
# On bonus stages it keeps the previous opponent, so check the stage id (0xFF96AA):
# the fighters' home stages are 0-11, bonus stages are >= 12.
OPPONENT_ADDR = 0x845A
# Fighter structs: P1 at 0xFF8000, P2 at 0xFF8280 (health at +0x42, x at +0x06, y at +0x0A).
P1_X, P1_Y, P2_X, P2_Y = 0x8006, 0x800A, 0x8286, 0x828A
CLOSE_RANGE = 80  # pixels; no distance penalty within this range
P1_HEALTH, P2_HEALTH = 0x8042, 0x82C2
VEC_DIM = 7 + 12  # positions/distance/health + opponent one-hot


def obs_options_for(model) -> dict:
    """SF2Env kwargs (grayscale, vector_obs) matching a loaded SB3 model's observation space."""
    space = model.observation_space
    vector_obs = isinstance(space, gym.spaces.Dict)
    img = space["image"] if vector_obs else space
    # 4 stacked frames: 3 channels each for color; SB3 may store images channel-first.
    color = 12 in (img.shape[0], img.shape[-1])
    return {"grayscale": not color, "vector_obs": vector_obs}
STAGE_ADDR = 0x96AA
CHARACTERS = ["Ryu", "E.Honda", "Blanka", "Guile", "Ken", "Chun-Li",
              "Zangief", "Dhalsim", "M.Bison", "Sagat", "Balrog", "Vega"]


def make_env(rank: int = 0, seed: int = 0, **kwargs):
    """Factory for SubprocVecEnv / DummyVecEnv."""
    def _init():
        env = SF2Env(seed=seed + rank, **kwargs)
        return env
    return _init

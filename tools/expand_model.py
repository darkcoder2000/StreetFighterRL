"""Turn a pixel-only CnnPolicy model into a MultiInputPolicy model that also sees the
RAM feature vector (SF2Env(vector_obs=True)), without changing what it plays.

The image branch gets the old CNN weights. The action and value heads get the old
weights for the CNN features and zeros for the new vector features, so the expanded
model starts out with exactly the old policy and value function, and training can
then learn to use the new inputs.

usage: python tools/expand_model.py runs/campaign/best_p12.zip runs/campaign/best_p12v.zip
"""
import os
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sf2rl.env import SF2Env, obs_options_for  # noqa: E402

CUSTOM = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}


def main(src, dst, state=os.path.join(ROOT, "states", "stage01_guile.state")):
    old = PPO.load(src, device="cpu", custom_objects=CUSTOM)
    opts = obs_options_for(old)
    assert not opts["vector_obs"], "model already has vector observations"
    env = SF2Env(states=[state], grayscale=opts["grayscale"], vector_obs=True)
    venv = VecFrameStack(DummyVecEnv([lambda: env]), 4, channels_order="last")
    new = PPO("MultiInputPolicy", venv, policy_kwargs={"net_arch": [], "features_extractor_kwargs": {"cnn_output_dim": 512}}, device="cpu",
              n_steps=old.n_steps, batch_size=old.batch_size, n_epochs=old.n_epochs, gamma=old.gamma,
              gae_lambda=old.gae_lambda, ent_coef=old.ent_coef, vf_coef=old.vf_coef,
              max_grad_norm=old.max_grad_norm, learning_rate=2.5e-4, clip_range=0.1)

    op, np_ = old.policy, new.policy
    np_.features_extractor.extractors["image"].load_state_dict(op.features_extractor.state_dict())
    n_img = op.features_extractor.features_dim
    with torch.no_grad():
        for name in ("action_net", "value_net"):
            o, n = getattr(op, name), getattr(np_, name)
            assert n.in_features > n_img
            n.weight.zero_()
            n.weight[:, :n_img] = o.weight
            n.bias.copy_(o.bias)

    # Check: same action distribution and value on real observations.
    obs = venv.reset()
    for step in range(200):
        a, _ = new.predict(obs, deterministic=True)
        img = obs["image"]
        with torch.no_grad():
            po = op.get_distribution(op.obs_to_tensor(img)[0]).distribution.probs
            pn = np_.get_distribution(np_.obs_to_tensor(obs)[0]).distribution.probs
            vo = op.predict_values(op.obs_to_tensor(img)[0])
            vn = np_.predict_values(np_.obs_to_tensor(obs)[0])
        assert torch.allclose(po, pn, atol=1e-5) and torch.allclose(vo, vn, atol=1e-4), step
        obs, *_ = venv.step(a)
    assert np.abs(obs["vec"]).sum() > 0
    new.save(dst)
    print(f"expanded {src} -> {dst}; policy and value identical on 200 steps")


if __name__ == "__main__":
    main(*sys.argv[1:])

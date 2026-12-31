"""Published defensive baseline for YAWNING TITAN: PPO with the repository's own network, reward and hyperparameters.

python scripts/train_ppo_yt.py SHAPE NODES ORDER SEED TIMESTEPS      (inside the YT environment)
Only the experiment tracking (Weights & Biases) of the original runner is left out.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dtom" / "ext"))
from yt_env import ROOT as YT, make  # noqa: E402

sys.path.insert(0, str(YT / "yawning_titan_training" / "Training"))


def gt(model, env, seeds):
    out = []
    for s in seeds:
        random.seed(s)
        o, done, g = env.reset(), False, 0
        while not done:
            o, _, done, n = env.step(int(model.predict(o, deterministic=True)[0]))
            g -= max(sum(n["mid_step_info"]["mid_step"]["mid_state_compromised"].values()), sum(n["end_state"].values()))
        out.append(g)
    return sum(out) / len(out)


def main():
    import torch
    from hyperparams import REWARD_TO_HYPERPARAMS
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    shape, n, order, seed, steps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    h = REWARD_TO_HYPERPARAMS["simple_positive"]
    random.seed(seed)
    env, ev = make(shape, n, order), make(shape, n, order)
    out = ROOT / "models" / "yt"
    out.mkdir(parents=True, exist_ok=True)
    name, curve = f"{shape}{n}_{order}_s{seed}", []

    class Curve(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 50000 == 0:
                st = random.getstate()
                curve.append((self.num_timesteps, gt(self.model, ev, range(900000, 900020))))
                random.setstate(st)
                print(name, *curve[-1], flush=True)
                (out / f"{name}.json").write_text(json.dumps(curve))
                self.model.save(out / name)
            return True
    m = PPO("MlpPolicy", env, seed=seed, learning_rate=h["learning_rate"], gae_lambda=h["gae_lambda"], clip_range=h["clip_range"], gamma=h["gamma"],
            vf_coef=h["vf_coef"], n_epochs=h["n_epochs"], n_steps=2048, ent_coef=0.0, batch_size=64,
            policy_kwargs=dict(net_arch=[h["hidden_layer_size"]] * h["n_hidden_layers"]))
    random.seed(seed)
    m.learn(steps, callback=Curve())
    m.save(out / name)


if __name__ == "__main__":
    main()

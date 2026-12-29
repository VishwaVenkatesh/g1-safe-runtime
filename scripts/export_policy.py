"""Exports a Brax PPO checkpoint (normaliser + MLP) to a small binary file for the C++ runtime,
plus reference input/output pairs computed by Brax for the C++ test.

    python3 scripts/export_policy.py <checkpoint_dir> policies/<name>
"""
import functools, json, struct, sys
from pathlib import Path
import jax, numpy as np
import orbax.checkpoint as ocp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks

ckpt, out = Path(sys.argv[1]).resolve(), sys.argv[2]
cfg = json.loads((ckpt / "ppo_network_config.json").read_text())
sizes = {k: tuple(v["shape"]) for k, v in cfg["observation_size"].items()}
kw = cfg["network_factory_kwargs"]
tree = ocp.PyTreeCheckpointer().restore(ckpt, restore_args=None)
norm, policy = tree[0], tree[1]
get = lambda t, k: t[k] if isinstance(t, dict) else getattr(t, k)
mean = np.asarray(get(norm, "mean")["state"], np.float32)
std = np.asarray(get(norm, "std")["state"], np.float32)
layers = policy["params"]
names = sorted((n for n in layers if n.startswith("hidden_")), key=lambda n: int(n.split("_")[1]))
print("layers", [(n, np.asarray(layers[n]["kernel"]).shape) for n in names])

def brax_action(obs):
    net = networks.make_ppo_networks(
        sizes, cfg["action_size"], preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=kw["policy_hidden_layer_sizes"], value_hidden_layer_sizes=kw["value_hidden_layer_sizes"],
        policy_obs_key=kw["policy_obs_key"], value_obs_key=kw["value_obs_key"])
    act = networks.make_inference_fn(net)
    state = running_statistics.RunningStatisticsState(
        **{k: get(norm, k) for k in running_statistics.RunningStatisticsState.__dataclass_fields__ if (k in norm if isinstance(norm, dict) else hasattr(norm, k))})
    fn = act((state, policy, None), deterministic=True)
    full = {"state": obs, "privileged_state": np.zeros((len(obs),) + sizes["privileged_state"], np.float32)}
    return np.asarray(fn(full, jax.random.PRNGKey(0))[0], np.float32)

with open(out + ".bin", "wb") as f:
    f.write(struct.pack("<4sii", b"G1P1", len(mean), len(names)))
    f.write(mean.tobytes()); f.write(std.tobytes())
    for n in names:
        k, b = np.asarray(layers[n]["kernel"], np.float32), np.asarray(layers[n]["bias"], np.float32)
        f.write(struct.pack("<ii", *k.shape)); f.write(k.T.tobytes()); f.write(b.tobytes())
rng = np.random.default_rng(0)
obs = (mean + std * rng.normal(size=(32, len(mean)))).astype(np.float32)
act = brax_action(obs)
with open(out + "_reference.bin", "wb") as f:
    f.write(struct.pack("<iii", len(obs), obs.shape[1], act.shape[1]))
    for o, a in zip(obs, act):
        f.write(o.tobytes()); f.write(a.tobytes())
print("exported", out, "action range", act.min(), act.max())

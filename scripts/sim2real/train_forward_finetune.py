"""Forward-focused warm-start fine-tuning for the Open Duck Mini v2.

Starts from an existing Brax PPO .pkl checkpoint. Keeps the official MuJoCo/MJX
joystick environment, imitation reward, motor speed limits, pushes and domain
randomization. Only narrows the command distribution to prioritize stable
forward walking while retaining small lateral/yaw variation.

This is a new experiment: it never writes into the source checkpoint directory.
"""
import argparse
import os
import pathlib
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("repo", help="path to Open_Duck_Playground checkout")
ap.add_argument("out_dir", help="new output directory; must not be an existing run")
ap.add_argument("--restore", required=True, help="existing Brax .pkl checkpoint")
ap.add_argument("--restore_value", action="store_true", help="also restore critic/value parameters")
ap.add_argument("--step_offset", type=int, default=0, help="cumulative step count for checkpoint labels")
ap.add_argument("--devices", type=int, default=6)
ap.add_argument("--envs_per_dev", type=int, default=256)
ap.add_argument("--num_timesteps", type=int, default=12_000_000)
ap.add_argument("--num_evals", type=int, default=6)
ap.add_argument("--num_minibatches", type=int, default=32)
ap.add_argument("--seed", type=int, default=17)
ap.add_argument("--learning_rate", type=float, default=1.0e-4)
ap.add_argument("--force_rand", type=float, nargs=2, default=[1.4, 1.9])
ap.add_argument("--forward_min", type=float, default=0.08)
ap.add_argument("--forward_max", type=float, default=0.20)
ap.add_argument("--lateral_limit", type=float, default=0.04)
ap.add_argument("--yaw_limit", type=float, default=0.25)
args = ap.parse_args()

if args.forward_min < 0 or args.forward_max <= args.forward_min:
    ap.error("forward range must satisfy 0 <= forward_min < forward_max")
if args.lateral_limit < 0 or args.yaw_limit < 0:
    ap.error("lateral_limit and yaw_limit must be non-negative")

# Resolve paths and expose the playground package before any project imports.
REPO = pathlib.Path(args.repo).expanduser().resolve()
OUT = pathlib.Path(args.out_dir).expanduser().resolve()
RESTORE = pathlib.Path(args.restore).expanduser().resolve()
sys.path.insert(0, str(REPO))
os.chdir(REPO)
if not REPO.is_dir():
    ap.error(f"repo directory does not exist: {REPO}")
if not RESTORE.is_file():
    ap.error(f"restore checkpoint does not exist: {RESTORE}")
if OUT.exists() and any(OUT.iterdir()):
    ap.error(f"output directory is not empty; refusing to overwrite: {OUT}")
OUT.mkdir(parents=True, exist_ok=True)
CKDIR = OUT / "ckpt"
CKDIR.mkdir()
HERE = pathlib.Path(__file__).resolve().parent

os.environ["XLA_FLAGS"] = (
    f"--xla_force_host_platform_device_count={args.devices} "
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import csv
import functools
import json
import pickle
import time

import numpy as np
import jax
import jax.numpy as jp
from brax.training import logger as brax_logger
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).expanduser().resolve()))
from playground.common import randomize
from playground.open_duck_mini_v2 import joystick

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import onnx_export

T0 = time.time()
NUM_ENVS = args.devices * args.envs_per_dev
STATE = {"episodes": 0}

_orig_update = brax_logger.EpisodeMetricsLogger.update_episode_metrics
def _counting_update(self, metrics, dones):
    STATE["episodes"] += int(np.sum(np.asarray(dones)))
    return _orig_update(self, metrics, dones)
brax_logger.EpisodeMetricsLogger.update_episode_metrics = _counting_update

LOG = OUT / "train_log_raw.csv"
CK = OUT / "checkpoints.csv"
TRAIN_KEYS = [
    "sum_reward", "length", "reward/tracking_lin_vel", "reward/tracking_ang_vel",
    "reward/alive", "reward/imitation", "reward/action_rate", "reward/torques",
    "reward/stand_still",
]

def write_row(path, row, header):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)

def progress(num_steps, metrics):
    elapsed = time.time() - T0
    step = int(num_steps) + args.step_offset
    if "episode/sum_reward" in metrics:
        vals = [float(metrics.get(f"episode/{k}", float("nan"))) for k in TRAIN_KEYS]
        write_row(
            LOG,
            [time.strftime("%H:%M:%S"), round(elapsed, 1), step, NUM_ENVS, STATE["episodes"]] + vals,
            ["clock", "wall_s", "env_steps", "num_envs", "episodes_total"]
            + ["ep_" + k.replace("/", "_") for k in TRAIN_KEYS],
        )
        print(
            f"[{elapsed/60:6.1f} min] steps={step:,} episodes={STATE['episodes']:,} "
            f"R={vals[0]:.2f} len={vals[1]:.0f}",
            flush=True,
        )
    else:
        with open(OUT / "train_metrics.jsonl", "a") as f:
            f.write(json.dumps({
                "wall_s": round(elapsed, 1), "env_steps": step,
                **{k: float(v) for k, v in metrics.items()},
            }) + "\n")

def randomization_fn(model, rng):
    model, in_axes = randomize.domain_randomize(model, rng)
    lo, hi = args.force_rand
    @jax.vmap
    def rand_force(key):
        lim = jax.random.uniform(
            jax.random.fold_in(key, 1862), (model.nu,), minval=lo, maxval=hi
        )
        return jp.stack([-lim, lim], axis=-1)
    model = model.tree_replace({"actuator_forcerange": rand_force(rng)})
    in_axes = in_axes.tree_replace({"actuator_forcerange": 0})
    return model, in_axes

# Same observation/action structure and reward implementation as the pretrained policy.
# Bias commands toward forward walking; retain a little lateral/yaw variation so the
# policy does not become a purely straight-line specialist.
env_config = joystick.default_config()
env_config.lin_vel_x = [args.forward_min, args.forward_max]
env_config.lin_vel_y = [-args.lateral_limit, args.lateral_limit]
env_config.ang_vel_yaw = [-args.yaw_limit, args.yaw_limit]

env = joystick.Joystick(task="flat_terrain", config=env_config)
eval_env = joystick.Joystick(task="flat_terrain", config=env_config)
ACT = env.action_size

ppo_params = dict(locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain"))
nf = ppo_params.pop("network_factory")
network_factory = functools.partial(ppo_networks.make_ppo_networks, **nf)
ppo_params.update(
    num_timesteps=args.num_timesteps,
    num_evals=args.num_evals,
    num_envs=NUM_ENVS,
    batch_size=NUM_ENVS // args.num_minibatches,
    num_minibatches=args.num_minibatches,
    learning_rate=args.learning_rate,
    run_evals=False,
    log_training_metrics=True,
    training_metrics_steps=1_000_000,
    seed=args.seed,
)

def policy_params_fn(current_step, make_policy, params):
    elapsed = time.time() - T0
    total_step = int(current_step) + args.step_offset
    tag = f"ckpt_{total_step:09d}"
    onnx_path = CKDIR / f"{tag}.onnx"
    onnx_export.from_brax_params(params, ACT, str(onnx_path))
    numpy_params = jax.tree_util.tree_map(lambda x: np.asarray(x), params)
    with open(CKDIR / f"{tag}.pkl", "wb") as f:
        pickle.dump(numpy_params, f)
    write_row(
        CK,
        [time.strftime("%H:%M:%S"), round(elapsed, 1), total_step, NUM_ENVS,
         STATE["episodes"], str(onnx_path)],
        ["clock", "wall_s", "env_steps", "num_envs", "episodes_total", "onnx"],
    )
    print(f"[{elapsed/60:6.1f} min] CHECKPOINT {tag}", flush=True)

config = {
    "experiment": "forward_focused_warm_start",
    "restore": str(RESTORE),
    "restore_value": args.restore_value,
    "step_offset": args.step_offset,
    "devices": args.devices,
    "envs_per_dev": args.envs_per_dev,
    "num_envs": NUM_ENVS,
    "num_timesteps_this_run": args.num_timesteps,
    "num_evals": args.num_evals,
    "learning_rate": args.learning_rate,
    "force_rand": args.force_rand,
    "command_ranges": {
        "lin_vel_x": env_config.lin_vel_x,
        "lin_vel_y": env_config.lin_vel_y,
        "ang_vel_yaw": env_config.ang_vel_yaw,
    },
    "reward_scales": dict(env_config.reward_config.scales),
    "start": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open(OUT / "run_config.json", "w") as f:
    json.dump(config | {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                        for k, v in ppo_params.items()}, f, indent=2)

print("Forward fine-tune config:", json.dumps(config, indent=2), flush=True)
print("PPO params:", ppo_params, "local devices:", jax.local_device_count(), flush=True)

with open(RESTORE, "rb") as f:
    restored_params = pickle.load(f)

ppo.train(
    environment=env,
    eval_env=eval_env,
    wrap_env_fn=wrapper.wrap_for_brax_training,
    network_factory=network_factory,
    randomization_fn=randomization_fn,
    progress_fn=progress,
    policy_params_fn=policy_params_fn,
    restore_params=restored_params,
    restore_value_fn=args.restore_value,
    **ppo_params,
)
print(f"DONE in {(time.time()-T0)/3600:.2f} h; episodes={STATE['episodes']:,}", flush=True)

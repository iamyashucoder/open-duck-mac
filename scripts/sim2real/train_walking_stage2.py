"""Stage 2 walking-quality fine-tuning for Open Duck Mini v2.

Warm-starts from the Stage-1 Brax PPO checkpoint and keeps the existing
MuJoCo/MJX joystick task, imitation reward, motor speed limits, pushes, and
domain randomization. Adds two small, explicit gait rewards at runtime:
  * foot_clearance: reward a swing foot near 18 mm above the floor;
  * step_airtime: reward a real swing-to-contact step with useful airtime.

No upstream source file is edited. All outputs go into a new run directory.
"""
import argparse
import functools
import json
import os
import pathlib
import pickle
import sys
import time
import csv

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("repo", help="path to Open_Duck_Playground checkout")
ap.add_argument("out_dir", help="new output directory; must not be a non-empty existing run")
ap.add_argument("--restore", required=True, help="Stage-1 Brax .pkl checkpoint")
ap.add_argument("--restore_value", action="store_true", help="also restore critic/value parameters")
ap.add_argument("--step_offset", type=int, default=149944320)
ap.add_argument("--devices", type=int, default=6)
ap.add_argument("--envs_per_dev", type=int, default=256)
ap.add_argument("--num_timesteps", type=int, default=8_000_000)
ap.add_argument("--num_evals", type=int, default=4)
ap.add_argument("--num_minibatches", type=int, default=32)
ap.add_argument("--seed", type=int, default=23)
ap.add_argument("--learning_rate", type=float, default=5.0e-5)
ap.add_argument("--force_rand", type=float, nargs=2, default=[1.4, 1.9])
ap.add_argument("--forward_min", type=float, default=0.10)
ap.add_argument("--forward_max", type=float, default=0.20)
ap.add_argument("--lateral_limit", type=float, default=0.025)
ap.add_argument("--yaw_limit", type=float, default=0.15)
ap.add_argument("--clearance_target", type=float, default=0.018, help="target swing-foot height in metres")
ap.add_argument("--clearance_sigma", type=float, default=0.009, help="clearance reward width in metres")
ap.add_argument("--smoke_test", action="store_true", help="JIT one MuJoCo step and verify Stage-2 reward terms; do not train")
args = ap.parse_args()

if args.devices < 1 or args.envs_per_dev < 1:
    ap.error("devices and envs_per_dev must be positive")
if args.forward_min < 0 or args.forward_max <= args.forward_min:
    ap.error("forward range must satisfy 0 <= forward_min < forward_max")
if args.lateral_limit < 0 or args.yaw_limit < 0:
    ap.error("lateral_limit and yaw_limit must be non-negative")
if args.clearance_target <= 0 or args.clearance_sigma <= 0:
    ap.error("clearance target and sigma must be positive")

REPO = pathlib.Path(args.repo).expanduser().resolve()
OUT = pathlib.Path(args.out_dir).expanduser().resolve()
RESTORE = pathlib.Path(args.restore).expanduser().resolve()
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

# Set CPU device topology before importing JAX.
os.environ["XLA_FLAGS"] = (
    f"--xla_force_host_platform_device_count={args.devices} "
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
# -I ignores PYTHONPATH, so explicitly add the checkout and script directories.
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.chdir(REPO)

import numpy as np
import jax
import jax.numpy as jp
from brax.training import logger as brax_logger
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
from playground.common import randomize
from playground.open_duck_mini_v2 import joystick
import onnx_export

# Patch only this process's environment class. The checked-out upstream files
# remain unchanged; all original rewards are retained and two terms are added.
_original_get_reward = joystick.Joystick._get_reward

def _stage2_get_reward(self, data, action, info, metrics, done, first_contact, contact):
    rewards = _original_get_reward(self, data, action, info, metrics, done, first_contact, contact)

    # Site z is in world coordinates; the flat floor is at z=0. Contacting feet
    # are masked out, so the term shapes the swing phase rather than stance.
    foot_pos = data.site_xpos[self._feet_site_id]
    foot_z = foot_pos[..., 2]
    swing = (~contact).astype(jp.float32)
    target = args.clearance_target
    sigma = args.clearance_sigma
    height_score = jp.exp(-0.5 * jp.square((foot_z - target) / sigma))
    swing_count = jp.maximum(jp.sum(swing), 1.0)
    rewards["foot_clearance"] = jp.sum(height_score * swing) / swing_count

    # Reward a completed swing only after a modest airborne interval. This
    # discourages tiny contact flicker from being counted as a useful step.
    airtime = jp.clip(info["feet_air_time"] - 0.08, 0.0, 0.18)
    forward_active = (info["command"][0] > 0.05).astype(jp.float32)
    rewards["step_airtime"] = jp.sum(airtime * first_contact.astype(jp.float32)) * forward_active
    return rewards

joystick.Joystick._get_reward = _stage2_get_reward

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
    "reward/stand_still", "reward/foot_clearance", "reward/step_airtime",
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
            f"R={vals[0]:.2f} len={vals[1]:.0f} "
            f"clear={vals[-2]:.3f} airtime={vals[-1]:.3f}",
            flush=True,
        )
    else:
        with open(OUT / "train_metrics.jsonl", "a") as f:
            f.write(json.dumps({"wall_s": round(elapsed, 1), "env_steps": step,
                                **{k: float(v) for k, v in metrics.items()}}) + "\n")

def randomization_fn(model, rng):
    model, in_axes = randomize.domain_randomize(model, rng)
    lo, hi = args.force_rand
    @jax.vmap
    def rand_force(key):
        lim = jax.random.uniform(jax.random.fold_in(key, 1862), (model.nu,), minval=lo, maxval=hi)
        return jp.stack([-lim, lim], axis=-1)
    model = model.tree_replace({"actuator_forcerange": rand_force(rng)})
    in_axes = in_axes.tree_replace({"actuator_forcerange": 0})
    return model, in_axes

# Preserve the Stage-1 forward bias, while retaining small lateral/yaw commands.
env_config = joystick.default_config()
env_config.lin_vel_x = [args.forward_min, args.forward_max]
env_config.lin_vel_y = [-args.lateral_limit, args.lateral_limit]
env_config.ang_vel_yaw = [-args.yaw_limit, args.yaw_limit]
env_config.reward_config.scales["foot_clearance"] = 1.25
env_config.reward_config.scales["step_airtime"] = 0.50

env = joystick.Joystick(task="flat_terrain", config=env_config)
eval_env = joystick.Joystick(task="flat_terrain", config=env_config)
ACT = env.action_size

if args.smoke_test:
    print("Running Stage-2 one-step MuJoCo/JAX smoke test (no PPO training)...", flush=True)
    state = env.reset(jax.random.PRNGKey(args.seed))
    action = jp.zeros((ACT,), dtype=jp.float32)
    state = jax.jit(env.step)(state, action)
    jax.block_until_ready(state.reward)
    required = ("reward/foot_clearance", "reward/step_airtime")
    missing = [key for key in required if key not in state.metrics]
    if missing:
        raise RuntimeError(f"Stage-2 reward metrics missing after one step: {missing}")
    reward_value = float(np.asarray(state.reward))
    added = {key: float(np.asarray(state.metrics[key])) for key in required}
    if not np.isfinite(reward_value) or not all(np.isfinite(v) for v in added.values()):
        raise RuntimeError(f"Non-finite smoke-test values: reward={reward_value}, terms={added}")
    print(json.dumps({"smoke_test": "PASS", "jax_devices": jax.local_device_count(),
                      "action_size": ACT, "reward": reward_value,
                      "stage2_reward_metrics": added}, indent=2), flush=True)
    print("Smoke test passed. PPO training was NOT started.", flush=True)
    raise SystemExit(0)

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
    write_row(CK, [time.strftime("%H:%M:%S"), round(elapsed, 1), total_step,
                   NUM_ENVS, STATE["episodes"], str(onnx_path)],
              ["clock", "wall_s", "env_steps", "num_envs", "episodes_total", "onnx"])
    print(f"[{elapsed/60:6.1f} min] CHECKPOINT {tag}", flush=True)

config = {
    "experiment": "stage2_walking_quality",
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
    "command_ranges": {"lin_vel_x": env_config.lin_vel_x,
                        "lin_vel_y": env_config.lin_vel_y,
                        "ang_vel_yaw": env_config.ang_vel_yaw},
    "reward_scales": dict(env_config.reward_config.scales),
    "added_rewards": {"foot_clearance_target_m": args.clearance_target,
                       "foot_clearance_sigma_m": args.clearance_sigma,
                       "foot_clearance_scale": 1.25,
                       "step_airtime_scale": 0.50,
                       "step_airtime_min_s": 0.08,
                       "step_airtime_cap_s": 0.18},
    "start": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open(OUT / "run_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("Stage-2 walking config:", json.dumps(config, indent=2), flush=True)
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

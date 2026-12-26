Open Duck Mini v2 — forward-walking fine-tune patch

Files:
  scripts/sim2real/train_forward_finetune.py

Purpose:
  Warm-start from the existing 137,809,920-step Brax PPO checkpoint and fine-tune
  for forward locomotion. It keeps the existing joystick env, MJX physics,
  imitation reward, motor speed limits, pushes, and [1.4, 1.9] N m actuator
  force randomization. It narrows commands to vx=[0.08,0.20] m/s,
  vy=[-0.04,0.04] m/s, yaw=[-0.25,0.25] rad/s and uses a conservative
  learning rate of 1e-4 for 12M additional environment steps.

IMPORTANT:
  - Run from the repository root.
  - The script refuses to overwrite a non-empty output directory.
  - It does not modify or overwrite the source checkpoint.
  - This is a proposed fine-tuning experiment, not a claim that the gait is
    already improved. Compare its checkpoints against the 137.8M baseline
    using the same deterministic eval and 9-seed stochastic suite.
  - Verify the checkpoint .pkl and dependencies are present before running.

Command (from repo root):
  .venv/bin/python -I scripts/sim2real/train_forward_finetune.py \
    external/Open_Duck_Playground runs/forward-finetune-137m \
    --restore results/2026-10-27-sim2real/scratch_rand_cont/params/ckpt_137809920.pkl \
    --restore_value --step_offset 137809920 \
    --force_rand 1.4 1.9 --devices 6 --envs_per_dev 256 \
    --num_timesteps 12000000 --num_evals 6 --learning_rate 0.0001

Expected outputs:
  runs/forward-finetune-137m/ckpt/ckpt_*.{pkl,onnx}
  runs/forward-finetune-137m/train_log_raw.csv
  runs/forward-finetune-137m/run_config.json

No training is launched by installing this patch.

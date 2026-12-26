OPEN DUCK MINI V2 — STAGE 2 WALKING-QUALITY FINE-TUNING

What this adds
- scripts/sim2real/train_walking_stage2.py
- Reuses the official Open Duck Mini v2 joystick/MuJoCo-MJX environment and the Stage-1 Brax PPO checkpoint.
- Adds two small reward terms at runtime (does not edit upstream environment files):
  1) foot_clearance: shapes swing-foot height around an 18 mm target.
  2) step_airtime: rewards a completed swing-to-contact step after at least 80 ms airborne.
- Keeps original imitation, velocity tracking, torque/action costs, pushes and domain randomization.
- Uses a new run directory and refuses to overwrite a non-empty one.

INSTALL
1. Unzip this patch in the root of your open-duck-mac repository (merge folders).
2. Run commands below from the repository root.

STAGE-2 SMOKE TEST (REQUIRED BEFORE TRAINING)
This compiles and runs one MuJoCo/JAX environment step, verifies that both new reward metrics are present and finite, and exits WITHOUT starting PPO training.

.venv/bin/python -I scripts/sim2real/train_walking_stage2.py \
  external/Open_Duck_Playground \
  /tmp/open-duck-stage2-smoke \
  --restore runs/forward-finetune-137m-retry1/ckpt/ckpt_149944320.pkl \
  --step_offset 149944320 \
  --devices 1 --envs_per_dev 1 \
  --smoke_test

Expected final line: "Smoke test passed. PPO training was NOT started."

FULL TRAINING (ONLY AFTER SMOKE TEST PASSES)

.venv/bin/python -I scripts/sim2real/train_walking_stage2.py \
  external/Open_Duck_Playground \
  runs/walking-stage2-149m \
  --restore runs/forward-finetune-137m-retry1/ckpt/ckpt_149944320.pkl \
  --restore_value \
  --step_offset 149944320 \
  --devices 6 --envs_per_dev 256 \
  --num_timesteps 8000000 --num_evals 4 \
  --learning_rate 0.00005

Expected outputs
runs/walking-stage2-149m/ckpt/*.onnx
runs/walking-stage2-149m/ckpt/*.pkl
runs/walking-stage2-149m/train_log_raw.csv
runs/walking-stage2-149m/checkpoints.csv
runs/walking-stage2-149m/run_config.json

VALIDATE AFTER TRAINING
Use the highest-step ONNX checkpoint produced by the run:

.venv/bin/python -I scripts/eval_grid.py \
  external/Open_Duck_Playground \
  runs/walking-stage2-149m/ckpt/HIGHEST_STEP_CHECKPOINT.onnx \
  runs/walking-stage2-149m/eval/stage2_grid.mp4 \
  --secs 5 --vx 0.15 --no_video

Then calculate per-seed gait metrics:

.venv/bin/python scripts/sim2real/gait.py \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s0.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s1.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s2.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s3.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s4.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s5.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s6.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s7.json \
  runs/walking-stage2-149m/eval/stage2_grid_tiles/s8.json

IMPORTANT
- This is an experiment, not a guaranteed improvement.
- Compare the new model against ckpt_149944320.onnx on the same seeds and command settings before promoting it.
- Keep the Stage-1 ONNX/PKL files unchanged.

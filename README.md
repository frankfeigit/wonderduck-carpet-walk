# WonderDuck Carpet-Robust Walking Policy (`v6_2250`)

A drop-in **ONNX walking policy** and **`mjlab` / MuJoCo RL training recipe** for the **Hiwonder WonderDuck** bipedal robot, trained to walk stably both **forward and backward on thick residential cut-pile carpet** without degrading hardwood performance.

Built on top of [`Hiwonder/wonderduck_rl`](https://github.com/Hiwonder/wonderduck_rl) and [`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl).

---

## Quick Deploy (WonderDuck Studio)

1. Download [`models/wonderduck_carpet_v6_2250.onnx`](models/wonderduck_carpet_v6_2250.onnx) (`795 KB`).
2. Open **WonderDuck Studio** (`http://<robot-ip>:8090`) → **Model Management (`模型管理`)**.
3. Upload `wonderduck_carpet_v6_2250.onnx` to the **`walk`** slot and apply the update.

### Verified Policy Contract
| Field | Value |
| :--- | :--- |
| Input / Output | `obs [1, 61]` → `actions [1, 14]` (standard WonderDuck velocity contract) |
| Collision profile | `walk` |
| `default_joint_pos` / `policy_joint_reference` | Bit-for-bit identical to official `walking.onnx` |
| Tested `robotd` runtime settings | Default `legs_lowpass = 0.7`, `head_lowpass = 0.5`, `action_scale = 1.0` (also verified at `0.9` and unfiltered `1.0`) |

> **Safety note:** Carpet pile depth, battery voltage, and servo wear vary across robots. Test in a clear, soft area first and keep a hand nearby during initial runs.

---

## Why the Stock Policy Fell Backward on Carpet (Root Causes)

The stock walking policy works cleanly on rigid hardwood but tips backward on thick carpet. Frame-by-frame video review, MJCF geometry analysis, live GPU contact inspection, and CPU MuJoCo reproduction identified four coupled causes:

1. **Rearward stability geometry + soft ground**: The head + neck account for **36%** of WonderDuck's mass (`0.283 kg / 0.780 kg`), while the foot sole extends **32.5 mm** ahead of the ankle and only **18.3 mm** behind it. Pitching the head up ~35° shifts the center of mass near the heel edge; on plush carpet, the smaller heel sinks deeper than the forefoot and that margin vanishes.
2. **Hidden rigid floor shelf in naive soft-ground randomization**: Each foot in `robot.xml` has *two* collision meshes — `left/right_foot_collision` (sole, `priority=1`) and `left/right_foot_upper_collision` (upper shell ~15 mm above, `priority=0`). Softening only the sole meshes caused the upper shell to contact the rigid floor at `-15 mm` (`solref=[0.02, 1.0]`), creating an artificial hard stop in training.
3. **World-`z` clearance reward trap**: Measuring foot clearance from world `z = 0` while the stance foot sank `-15 mm` inflated a `32 mm` target into a `47 mm` lift relative to the stance foot, causing PPO to march in place with wide-splayed legs (`+25°` hip roll) and a low-speed deadzone.
4. **Runtime action-filtering mismatch**: The physical daemon (`robotd`) applies first-order EMA low-pass filtering (`α = 0.7` legs, `α = 0.5` head) by default, whereas stock training runs unfiltered (`α = 1.0`).

---

## Key Changes in `carpet_v6`

Implemented in [`src/wonderduck_carpet_env_cfg.py`](src/wonderduck_carpet_env_cfg.py) (`Mjlab-Velocity-Carpet-V6-Wonderduck`):

- **True un-bottomed soft-carpet DR**: Sets `priority = 1` and applies calibrated compliant `geom_solref`/`geom_solimp` across **all four** foot collision meshes (`left/right_foot_collision` + `left/right_foot_upper_collision`), spanning `3–14 mm` standing sinkage (`tc = 0.035–0.068 s`, friction `0.4–2.0`) while retaining **30% rigid hardwood** environments.
- **Stance-relative foot clearance**: Replaces world-`z` clearance with `RelativeSafeFootMotionCost` & `RelativeMotionSwingClearanceCost` (`z_rel = z_sole - min(z_L, z_R).clamp_max(0)`, `25 mm` target) and strengthens `track_linear_velocity` (`2.6`) / `speed_progress` (`2.4`) to eliminate the low-speed deadzone and hip-roll splay.
- **500 Hz carpet-pile drag + body-frame rearward heel-sink bias**: Models viscous + Coulomb horizontal yarn drag (`8–16 mm` pile depth) and a `0.03–0.09 Nm` rearward stance pitch torque on soft carpet, alongside `±12%` head+neck mass DR, `±10°` tilted resets, rearward-biased pushes (`-0.45 m/s`), and full `±63°` head commands.
- **Split `robotd` action low-pass DR**: `SplitLowpassJointPositionAction` randomizes per-episode target smoothing (`α_legs ∈ [0.65, 1.0]`, `α_head ∈ [0.45, 1.0]`) while keeping `actions` observations strictly unfiltered (`raw_action_history` contract).

---

## Independent CPU MuJoCo Sim-to-Sim Validation

Every exported `.onnx` checkpoint was evaluated outside GPU training in native single-env CPU MuJoCo (`VelocitySimulation`) with `ground` `priority = 2` (true un-bottomed compliant ground), `robotd` smoothing (`α = 0.7 / 0.5`), and head-up + rearward heel-sink stress tests:

| Test Scenario | Stock `walking.onnx` | Earlier `v5_2250` | **`v6_2250` (Released)** |
| :--- | :--- | :--- | :--- |
| Hardwood `0.10 m/s` (slow) | `+0.094 m/s` | `+0.001 m/s` (deadzone) | **`+0.091 m/s`**, `HR max 4.6°` |
| Hardwood `0.18 m/s` | `+0.158 m/s` | `+0.069 m/s`, `knee 53°` | **`+0.159 m/s`**, `HR max 4.1°` |
| Hardwood `-0.18 m/s` (back) | `-0.182 m/s` | `-0.130 m/s` | **`-0.131 m/s`**, `HR max 3.6°` |
| Soft carpet (`7 mm` sink), `0.18 m/s` | **falls (1.46 s)** | `+0.042 m/s`, `HR 18.7°`, `knee 74°` | **`+0.127 m/s`**, `lift 30 mm`, `HR 6.2°` |
| Soft carpet (`7 mm`) + head-up + `0.08 Nm` heel torque | **falls (0.82 s)** | `-0.016 m/s` (pushed back) | **`+0.086 m/s`**, `rollRMS 2.2°`, `HR 3.5°` |
| Deep carpet (`12 mm` sink), `0.18 m/s` | **falls (1.36 s)** | `+0.041 m/s`, `HR 27.2°`, `knee 76°` | **`+0.163 m/s`**, `rollRMS 2.5°`, `HR 12.7°` |
| Deep carpet (`12 mm`) + head-up + `0.08 Nm` heel torque | **falls (0.82 s)** | **falls (0.82 s)** | **Survives** (`rollRMS 2.2°`, `HR 3.7°`) |

*Note:* All curricula complete by iteration `1300–1500`. Checkpoint `2250` (~50 minutes on a single RTX 5090 across 4,096 envs) sits in the sweet spot after ~800 full-difficulty iterations and just before late refinement penalties over-stiffen the gait.

---

## Reproducing Training

1. Clone and set up [`Hiwonder/wonderduck_rl`](https://github.com/Hiwonder/wonderduck_rl) following its README (`uv sync`).
2. Copy [`src/wonderduck_carpet_env_cfg.py`](src/wonderduck_carpet_env_cfg.py) into:
   ```text
   src/mjlab_microduck/wonderduck/tasks/wonderduck_carpet_env_cfg.py
   ```
3. Register `Mjlab-Velocity-Carpet-V6-Wonderduck` in `src/mjlab_microduck/wonderduck/tasks/__init__.py`:
   ```python
   from .wonderduck_carpet_env_cfg import make_carpet_v6_config

   _carpet_v6_env, _carpet_v6_agent = make_carpet_v6_config()
   _carpet_v6_play_env, _ = make_carpet_v6_config(play=True)
   register_mjlab_task(
       task_id="Mjlab-Velocity-Carpet-V6-Wonderduck",
       env_cfg=_carpet_v6_env,
       play_env_cfg=_carpet_v6_play_env,
       rl_cfg=_carpet_v6_agent,
       runner_cls=VelocityRunner,
   )
   ```
4. Train on GPU:
   ```bash
   uv run train Mjlab-Velocity-Carpet-V6-Wonderduck --agent.max-iterations 2500 --agent.save-interval 250
   ```

---

## License & Attribution

- Code and trained ONNX policy weights in this repository are released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- This work builds on [`Hiwonder/wonderduck_rl`](https://github.com/Hiwonder/wonderduck_rl) (Apache 2.0) and [`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl) (Apache 2.0). No upstream 3D mesh assets (`.stl`/`.obj`/`.glb`) are redistributed here.

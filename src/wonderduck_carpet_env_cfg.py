"""Carpet-robust bipedal walking RL task for Hiwonder WonderDuck (v6).

Drop into `src/mjlab_microduck/wonderduck/tasks/wonderduck_carpet_env_cfg.py`
inside `Hiwonder/wonderduck_rl` and register `Mjlab-Velocity-Carpet-V6-Wonderduck`
in `src/mjlab_microduck/wonderduck/tasks/__init__.py`.

Key fixes over naive soft-ground randomization:
  1. True un-bottomed soft carpet: priority=1 and soft solref/solimp on ALL 4
     foot collision meshes (left/right sole + left/right upper foot shell),
     preventing upper_foot_collision from creating a rigid floor shelf at -15 mm.
  2. Stance-relative foot clearance: measured relative to the compressed stance
     surface (not world z=0), preventing excessive 47 mm forced lifts, hip-roll
     splay, and low-speed marching-in-place deadzones.
  3. 500 Hz carpet-pile yarn drag + body-frame rearward heel-sink pitch bias
     (models the 18.3 mm short rear heel vs. 32.5 mm forefoot on plush pile).
  4. Explicit backward-recovery DR: ±12% head+neck mass DR, ±10° pitch / ±5°
     roll tilted starts, rearward pushes (-0.45 m/s), and ±63° head commands.
  5. Split robotd action low-pass DR: legs alpha in [0.65, 1.0] (covers 0.7),
     head alpha in [0.45, 1.0] (covers 0.5), preserving unfiltered raw actions
     in observations.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import torch
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.wonderduck.robot.wonderduck_constants import get_wonderduck_walk_spec

from .geometry import HEAD_BODY_NAMES
from .motion_tracking import refinement_fraction, refinement_steps
from .velocity.clearance import MotionSwingClearanceCost, SafeFootMotionCost, excessive_sole_tilt, stopped_request
from .velocity.common import contact_support_vertices
from .wonderduck_velocity_env_cfg import make_velocity_config


V6_ALL_FOOT_GEOMS = (
    "left_foot_collision",
    "right_foot_collision",
    "left_foot_upper_collision",
    "right_foot_upper_collision",
)


def get_wonderduck_carpet_walk_spec():
    """Walk spec with priority=1 on BOTH sole and upper-foot collision meshes."""
    spec = get_wonderduck_walk_spec()
    for name in ("left_foot_upper_collision", "right_foot_upper_collision"):
        spec.geom(name).priority = 1
    return spec


# Match training_contact_profile() so ONNX auto-export records collision_profile="walk".
get_wonderduck_carpet_walk_spec.__name__ = "get_wonderduck_walk_spec"


class SplitLowpassJointPositionAction(JointPositionAction):
    """Per-episode randomized first-order low-pass matching robotd (legs 0.7, head 0.5).

    Keeps self._raw_actions strictly unfiltered so the `actions` observation
    preserves the exact raw_action_history contract used by robotd.
    """

    def __init__(self, cfg: SplitLowpassJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._head_indices = tuple(
            i for i, name in enumerate(self._target_names)
            if name in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
        )
        if len(self._head_indices) != 4:
            raise ValueError(f"Expected 4 head joints, got {self._head_indices} from {self._target_names}")
        self._is_head = torch.zeros(self.action_dim, dtype=torch.bool, device=self.device)
        self._is_head[list(self._head_indices)] = True
        self._alpha = torch.ones((self.num_envs, self.action_dim), device=self.device)
        self._previous_target = torch.zeros_like(self._processed_actions)
        self._filter_initialized = torch.zeros((self.num_envs, 1), dtype=torch.bool, device=self.device)
        self.reset()

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        target = self._raw_actions * self._scale + self._offset
        filtered = self._alpha * target + (1.0 - self._alpha) * self._previous_target
        self._previous_target.copy_(torch.where(self._filter_initialized, filtered, target))
        self._filter_initialized.fill_(True)
        self._processed_actions = self._previous_target.clone()
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        n = len(env_ids)
        if n == 0:
            return
        h_lo, h_hi = self.cfg.head_alpha_range
        l_lo, l_hi = self.cfg.legs_alpha_range
        a_head = h_lo + torch.rand((n, 1), device=self.device) * (h_hi - h_lo)
        a_legs = l_lo + torch.rand((n, 1), device=self.device) * (l_hi - l_lo)
        self._alpha[env_ids] = torch.where(self._is_head[None, :], a_head, a_legs)
        self._filter_initialized[env_ids] = False
        self._previous_target[env_ids] = 0.0


@dataclass(kw_only=True)
class SplitLowpassJointPositionActionCfg(JointPositionActionCfg):
    head_alpha_range: tuple[float, float] = (0.45, 1.0)
    legs_alpha_range: tuple[float, float] = (0.65, 1.0)

    def build(self, env):
        return SplitLowpassJointPositionAction(self, env)


def _relative_sole_clearances(raw: torch.Tensor) -> torch.Tensor:
    """Measure foot height relative to the compressed carpet surface (not world z=0)."""
    ground_sink = raw.amin(dim=1, keepdim=True).clamp_max(0.0)
    return raw - ground_sink


class RelativeSafeFootMotionCost(SafeFootMotionCost):
    """SafeFootMotionCost measured relative to the compressed carpet surface."""

    def clearances(self, env):
        return _relative_sole_clearances(super().clearances(env))

    def __call__(self, env, target_height, asset_cfg, command_name, command_threshold,
                 edge_safe_height, edge_speed_scale, edge_cost_scale, tilt_cost_scale,
                 refinement_start_step, refinement_end_step):
        original = super(SafeFootMotionCost, self).__call__(
            env, target_height, asset_cfg, command_name, command_threshold
        )
        phase = refinement_fraction(env, refinement_start_step, refinement_end_step)
        if phase == 0.0:
            env.extras["log"].update({
                "Metrics/low_edge_added_cost": original.new_zeros(()),
                "Metrics/sole_tilt_added_cost": original.new_zeros(()),
            })
            return original
        robot = env.scene[asset_cfg.name]
        data = robot.data
        sites = asset_cfg.site_ids
        raw = super().clearances(env)
        sink_offset = raw.amin(dim=1).clamp_max(0.0)
        edge = self._edge_cost(
            self._edge_vertices,
            env.sim.data.geom_xmat[:, self._edge_geoms].reshape(-1, 4, 3, 3),
            env.sim.data.geom_xpos[:, self._edge_geoms],
            data.site_pos_w[:, sites],
            data.site_lin_vel_w[:, sites],
            data.site_ang_vel_w[:, sites],
            env.scene.env_origins[:, 2] + sink_offset,
            edge_safe_height,
            edge_speed_scale,
        )
        normal = quat_apply(data.site_quat_w[:, sites], self._sole_normals.expand(env.num_envs, -1, -1))
        tilt = excessive_sole_tilt(normal[:, :, 2])
        command = env.command_manager.get_command(command_name)
        moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > command_threshold
        active = moving & ~stopped_request(env, command_name)
        edge_added = phase * edge_cost_scale * edge * active
        tilt_added = phase * tilt_cost_scale * tilt * active
        env.extras["log"].update({
            "Metrics/low_edge_added_cost": edge_added.mean(),
            "Metrics/sole_tilt_added_cost": tilt_added.mean(),
        })
        return original + edge_added + tilt_added


class RelativeMotionSwingClearanceCost(MotionSwingClearanceCost):
    """MotionSwingClearanceCost measured relative to the compressed carpet surface."""

    def clearances(self, env):
        return _relative_sole_clearances(super().clearances(env))


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_carpet_contact_v6(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    hard_floor_prob: float = 1.0,
    tc_range: tuple[float, float] = (0.02, 0.02),
    damping_range: tuple[float, float] = (1.0, 1.35),
    asymmetry_frac: float = 0.08,
    pile_height_range: tuple[float, float] = (0.0, 0.0),
    pile_visc_range: tuple[float, float] = (0.0, 0.0),
    pile_coul_range: tuple[float, float] = (0.0, 0.0),
    heel_torque_range: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Calibrated true soft-carpet compliance across BOTH sole and upper foot geoms.

    Calibrated standing sinkage on true un-bottomed carpet (all 4 foot geoms soft):
      tc=0.020, dmin=0.90, w=0.001 ->  1.5 mm (rigid hardwood)
      tc=0.035, dmin=0.82, w=0.004 ->  4.3 mm (low-pile rug)
      tc=0.050, dmin=0.75, w=0.006 ->  7.2 mm (thick residential carpet)
      tc=0.068, dmin=0.66, w=0.009 -> 13.8 mm (deep plush carpet)
    """
    asset = env.scene[asset_cfg.name]
    geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].to(device=env.device, dtype=torch.long)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return

    n = len(env_ids)
    g = len(geom_ids)
    device = env.device

    is_hard = torch.rand(n, device=device) < hard_floor_prob
    softness = torch.rand(n, device=device)

    tc_lo, tc_hi = tc_range
    tc_base = torch.where(
        is_hard,
        torch.full((n,), 0.02, device=device),
        tc_lo + softness * (tc_hi - tc_lo),
    )
    lr_asym = 1.0 + (2.0 * torch.rand(n, 2, device=device) - 1.0) * asymmetry_frac * (~is_hard)[:, None]
    asym = torch.cat((lr_asym, lr_asym), dim=1) if g == 4 else lr_asym[:, :g]
    tc = (tc_base[:, None] * asym).clamp(0.02, max(0.02, tc_hi * 1.08))

    lr_damp = torch.where(
        is_hard[:, None],
        torch.ones(n, 2, device=device),
        damping_range[0] + torch.rand(n, 2, device=device) * (damping_range[1] - damping_range[0]),
    )
    damp = torch.cat((lr_damp, lr_damp), dim=1) if g == 4 else lr_damp[:, :g]

    plush_frac = ((tc_base - 0.02) / 0.048).clamp(0.0, 1.0)
    dmin = torch.where(is_hard, torch.full((n,), 0.90, device=device), 0.90 - 0.24 * plush_frac)
    dmax = torch.where(is_hard, torch.full((n,), 0.95, device=device), 0.95 - 0.02 * plush_frac)
    width = torch.where(is_hard, torch.full((n,), 0.001, device=device), 0.001 + 0.008 * plush_frac)
    solimp = torch.stack(
        (
            dmin,
            dmax,
            width,
            torch.full((n,), 0.5, device=device),
            torch.full((n,), 2.0, device=device),
        ),
        dim=-1,
    )[:, None, :].expand(n, g, 5)

    env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
    env.sim.model.geom_solref[env_grid, geom_grid, 0] = tc
    env.sim.model.geom_solref[env_grid, geom_grid, 1] = damp
    env.sim.model.geom_solimp[env_grid, geom_grid] = solimp

    if not hasattr(env, "_carpet_pile_height"):
        env._carpet_pile_height = torch.zeros(env.num_envs, device=device)
        env._carpet_pile_visc = torch.zeros(env.num_envs, device=device)
        env._carpet_pile_coul = torch.zeros(env.num_envs, device=device)
        env._carpet_heel_torque = torch.zeros(env.num_envs, device=device)

    hp_lo, hp_hi = pile_height_range
    cv_lo, cv_hi = pile_visc_range
    fc_lo, fc_hi = pile_coul_range
    ht_lo, ht_hi = heel_torque_range
    pile_mix = (0.7 * softness + 0.3 * torch.rand(n, device=device)).clamp(0.0, 1.0)
    env._carpet_pile_height[env_ids] = torch.where(
        is_hard, torch.zeros(n, device=device), hp_lo + pile_mix * (hp_hi - hp_lo)
    )
    env._carpet_pile_visc[env_ids] = torch.where(
        is_hard, torch.zeros(n, device=device), cv_lo + pile_mix * (cv_hi - cv_lo)
    )
    env._carpet_pile_coul[env_ids] = torch.where(
        is_hard, torch.zeros(n, device=device), fc_lo + pile_mix * (fc_hi - fc_lo)
    )
    env._carpet_heel_torque[env_ids] = torch.where(
        is_hard, torch.zeros(n, device=device), ht_lo + pile_mix * (ht_hi - ht_lo)
    )


class CarpetPileAndHeelSinkForce(ManagerTermBase):
    """500 Hz relative-height carpet pile drag + body-frame rearward heel-sink pitch bias."""

    def __init__(self, cfg, env):
        super().__init__(env)
        selector = cfg.params["asset_cfg"]
        robot = env.scene[selector.name]
        self._geom_ids = robot.indexing.geom_ids[selector.geom_ids].cpu().tolist()
        self._site_ids = selector.site_ids
        self._body_ids = torch.tensor(
            [int(env.sim.mj_model.geom_bodyid[g]) for g in self._geom_ids],
            device=env.device,
            dtype=torch.long,
        )
        self._vertices = [
            torch.as_tensor(contact_support_vertices(env.sim.mj_model, [g])[0], device=env.device, dtype=torch.float32)
            for g in self._geom_ids
        ]
        self._last_drag_mag = torch.zeros(env.num_envs, device=env.device)
        self._in_contact_prev = torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.bool)
        self._foam_torque_xy = torch.zeros(env.num_envs, 2, 2, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self._env.sim.data.xfrc_applied[:, self._body_ids, :] = 0.0
            self._last_drag_mag.zero_()
            self._in_contact_prev.zero_()
            self._foam_torque_xy.zero_()
        else:
            ids = env_ids.to(device=self._env.device, dtype=torch.long)
            eg, bg = torch.meshgrid(ids, self._body_ids, indexing="ij")
            self._env.sim.data.xfrc_applied[eg, bg, :] = 0.0
            self._last_drag_mag[ids] = 0.0
            self._in_contact_prev[ids] = False
            self._foam_torque_xy[ids] = 0.0

    def _sole_clearances(self, env) -> torch.Tensor:
        heights = []
        for geom, vertices in zip(self._geom_ids, self._vertices, strict=True):
            up = env.sim.data.geom_xmat[:, geom].reshape(-1, 3, 3)[:, 2]
            heights.append(
                (up @ vertices.T).amin(dim=1)
                + env.sim.data.geom_xpos[:, geom, 2]
                - env.scene.env_origins[:, 2]
            )
        return torch.stack(heights, dim=1)

    def __call__(
        self,
        env,
        asset_cfg,
        yaw_drag_coeff: float = 0.08,
        sole_lever_m: float = 0.012,
        roll_jitter_nm: float = 0.025,
    ):
        del asset_cfg
        h_pile = getattr(env, "_carpet_pile_height", None)
        if h_pile is None or float(h_pile.max()) <= 0.0:
            env.sim.data.xfrc_applied[:, self._body_ids, :] = 0.0
            return self._last_drag_mag.zero_()

        c_visc = env._carpet_pile_visc[:, None]
        f_coul = env._carpet_pile_coul[:, None]
        safe_h = h_pile[:, None].clamp_min(1e-4)

        sole_z_raw = self._sole_clearances(env)
        sole_z = _relative_sole_clearances(sole_z_raw)
        active_pile = (h_pile > 0.0)[:, None]
        immersion = ((safe_h - sole_z) / safe_h).clamp(0.0, 1.0) * active_pile
        alpha = immersion * torch.sqrt(immersion + 1e-8)

        robot = env.scene["robot"]
        v_xy = robot.data.site_lin_vel_w[:, self._site_ids, :2]
        speed = v_xy.norm(dim=-1, keepdim=True)
        dir_xy = v_xy / (speed + 1e-6)
        coul_gate = torch.tanh(speed / 0.04)

        f_xy = -alpha[..., None] * (c_visc[..., None] * v_xy + f_coul[..., None] * coul_gate * dir_xy)
        f_xy = f_xy.clamp(-4.5, 4.5)

        tau_x = f_xy[..., 1] * sole_lever_m
        tau_y = -f_xy[..., 0] * sole_lever_m

        heel_nm = getattr(env, "_carpet_heel_torque", None)
        if heel_nm is not None:
            in_contact = active_pile & (sole_z < 0.004)
            new_contact = in_contact & ~self._in_contact_prev
            if new_contact.any():
                rx = (2.0 * torch.rand_like(sole_z) - 1.0) * roll_jitter_nm
                self._foam_torque_xy[..., 0] = torch.where(new_contact, rx, self._foam_torque_xy[..., 0])
            self._in_contact_prev = in_contact
            tau_b = torch.zeros(env.num_envs, 2, 3, device=env.device)
            tau_b[..., 0] = self._foam_torque_xy[..., 0] * in_contact
            tau_b[..., 1] = -heel_nm[:, None] * in_contact
            root_q = robot.data.root_link_quat_w[:, None, :].expand(-1, 2, -1)
            tau_w = quat_apply(root_q, tau_b)
            tau_x = tau_x + tau_w[..., 0]
            tau_y = tau_y + tau_w[..., 1]

        wz = robot.data.site_ang_vel_w[:, self._site_ids, 2]
        tau_z = -alpha * yaw_drag_coeff * wz

        wrench = torch.zeros(env.num_envs, 2, 6, device=env.device)
        wrench[..., 0] = f_xy[..., 0]
        wrench[..., 1] = f_xy[..., 1]
        wrench[..., 3] = tau_x
        wrench[..., 4] = tau_y
        wrench[..., 5] = tau_z
        env.sim.data.xfrc_applied[:, self._body_ids, :] = wrench

        self._last_drag_mag = f_xy.norm(dim=-1).mean(dim=-1)
        return self._last_drag_mag


def carpet_surface_v6_curriculum(env, env_ids, event_name: str, stages: list[dict]) -> torch.Tensor:
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = stages[0]
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            current = stage
    for key in (
        "hard_floor_prob",
        "tc_range",
        "pile_height_range",
        "pile_visc_range",
        "pile_coul_range",
        "heel_torque_range",
    ):
        event_cfg.params[key] = current[key]
    return torch.tensor(current["tc_range"][1], device=env.device, dtype=torch.float32)


def carpet_friction_curriculum(env, env_ids, event_name: str, stages: list[dict]) -> torch.Tensor:
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = stages[0]["ranges"]
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["ranges"]
    event_cfg.params["ranges"] = current
    return torch.tensor(current[1], device=env.device, dtype=torch.float32)


def foot_clearance_target_curriculum(env, env_ids, reward_name: str, stages: list[dict]) -> torch.Tensor:
    del env_ids
    reward_cfg = env.reward_manager.get_term_cfg(reward_name)
    current = stages[0]["target_height"]
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["target_height"]
    reward_cfg.params["target_height"] = current
    return torch.tensor(current, device=env.device, dtype=torch.float32)


def base_tilt_curriculum(env, env_ids, event_name: str, stages: list[dict]) -> torch.Tensor:
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = stages[0]
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            current = stage
    event_cfg.params["max_pitch_deg"] = current["max_pitch_deg"]
    event_cfg.params["max_roll_deg"] = current["max_roll_deg"]
    return torch.tensor(current["max_pitch_deg"], device=env.device, dtype=torch.float32)


def rearward_push_curriculum(env, env_ids, event_name: str, stages: list[dict]) -> torch.Tensor:
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = stages[0]["velocity_range"]
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["velocity_range"]
    event_cfg.params["velocity_range"] = current
    return torch.tensor(-current["x"][0], device=env.device, dtype=torch.float32)


def make_carpet_v6_config(*, play: bool = False):
    """Build the V6 carpet-robust walking environment and PPO configuration."""
    cfg, agent = make_velocity_config(play=play)

    cfg.scene.entities["robot"].spec_fn = get_wonderduck_carpet_walk_spec

    prev_action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = SplitLowpassJointPositionActionCfg(
        **{f.name: getattr(prev_action, f.name) for f in fields(prev_action) if f.init},
        head_alpha_range=(0.5, 0.5) if play else (0.45, 1.0),
        legs_alpha_range=(0.7, 0.7) if play else (0.65, 1.0),
    )

    cfg.events["carpet_contact_compliance"] = EventTermCfg(
        func=randomize_carpet_contact_v6,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=list(V6_ALL_FOOT_GEOMS), preserve_order=True),
            "hard_floor_prob": 0.30 if play else 1.0,
            "tc_range": (0.035, 0.068) if play else (0.02, 0.02),
            "damping_range": (1.0, 1.35),
            "asymmetry_frac": 0.08,
            "pile_height_range": (0.008, 0.016) if play else (0.0, 0.0),
            "pile_visc_range": (1.2, 3.2) if play else (0.0, 0.0),
            "pile_coul_range": (0.25, 0.75) if play else (0.0, 0.0),
            "heel_torque_range": (0.03, 0.09) if play else (0.0, 0.0),
        },
    )

    cfg.metrics["carpet_pile_drag_n"] = MetricsTermCfg(
        func=CarpetPileAndHeelSinkForce,
        per_substep=True,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                geom_names=["left_foot_collision", "right_foot_collision"],
                site_names=["left_foot", "right_foot"],
                preserve_order=True,
            ),
            "yaw_drag_coeff": 0.08,
            "sole_lever_m": 0.012,
            "roll_jitter_nm": 0.025,
        },
    )

    cfg.events["randomize_head_mass_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
            "alpha_range": (math.log(0.88) / 2.0, math.log(1.12) / 2.0),
        },
    )
    cfg.events["randomize_base_orientation"] = EventTermCfg(
        func=microduck_mdp.randomize_base_orientation,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "max_pitch_deg": 10.0 if play else 0.0,
            "max_roll_deg": 5.0 if play else 0.0,
        },
    )
    cfg.events["push_robot"].params["velocity_range"] = (
        {"x": (-0.45, 0.30), "y": (-0.30, 0.30)}
        if play
        else {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}
    )
    if play:
        cfg.events["foot_friction"].params["ranges"] = (0.4, 2.0)

    cfg.rewards["track_linear_velocity"].weight = 2.6
    cfg.rewards["speed_progress"].weight = 2.4
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["foot_slip"].weight = -0.1

    refinement = refinement_steps(play=play, default_start_iteration=2200, duration_iterations=1800)
    start = 2200 if play else refinement["refinement_start_step"] // 24

    cfg.rewards["foot_clearance"].func = RelativeSafeFootMotionCost
    cfg.rewards["foot_clearance"].weight = -1.2
    cfg.rewards["foot_clearance"].params.update(
        target_height=0.025 if play else 0.020,
        edge_safe_height=0.008,
        edge_cost_scale=0.020,
        **refinement,
    )
    cfg.rewards["foot_swing_height"].func = RelativeMotionSwingClearanceCost
    cfg.rewards["foot_swing_height"].weight = -0.35
    cfg.rewards["foot_swing_height"].params.update(
        target_height=0.026,
        tolerance=0.016,
        minimum_training_height=0.019,
        **refinement,
    )
    cfg.rewards["action_rate_l2"].params.update(**refinement)
    cfg.metrics["standing_self_collision_samples"].params.update(**refinement)

    cfg.rewards["air_time"].params.update(
        fade_start_step=1_000_000_000,
        fade_end_step=1_000_000_001,
    )
    cfg.rewards["head_pose_tracking"].params.update(
        fade_start_step=0 if play else refinement["refinement_start_step"],
        fade_end_step=1 if play else refinement["refinement_end_step"],
    )

    if not play:
        cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
            {"step": 0, "weight": -0.10},
            {"step": 500 * 24, "weight": -0.25},
            {"step": 1000 * 24, "weight": -0.40},
            {"step": 1500 * 24, "weight": -0.50},
        ]

        if "standing_envs" in cfg.curriculum:
            cfg.curriculum["standing_envs"].params["standing_stages"] = [
                {"step": 0, "rel_standing_envs": 0.02},
                {"step": 600 * 24, "rel_standing_envs": 0.08},
                {"step": 1200 * 24, "rel_standing_envs": 0.15},
            ]

        cfg.curriculum["head_pose_range"].params["range_stages"] = [
            {"step": 0, "ranges": ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))},
            {"step": 350 * 24, "ranges": ((-0.25, 0.25), (-0.25, 0.25), (-0.30, 0.30), (-0.07, 0.07))},
            {"step": 750 * 24, "ranges": ((-0.60, 0.60), (-0.60, 0.60), (-0.75, 0.75), (-0.16, 0.16))},
            {"step": 1100 * 24, "ranges": ((-0.90, 0.90), (-0.90, 0.90), (-1.15, 1.15), (-0.25, 0.25))},
            {"step": 1400 * 24, "ranges": ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))},
        ]

        cfg.curriculum["carpet_surface"] = CurriculumTermCfg(
            func=carpet_surface_v6_curriculum,
            params={
                "event_name": "carpet_contact_compliance",
                "stages": [
                    {
                        "step": 0,
                        "hard_floor_prob": 1.0,
                        "tc_range": (0.02, 0.02),
                        "pile_height_range": (0.0, 0.0),
                        "pile_visc_range": (0.0, 0.0),
                        "pile_coul_range": (0.0, 0.0),
                        "heel_torque_range": (0.0, 0.0),
                    },
                    {
                        "step": 350 * 24,
                        "hard_floor_prob": 0.50,
                        "tc_range": (0.028, 0.045),
                        "pile_height_range": (0.005, 0.009),
                        "pile_visc_range": (0.6, 1.6),
                        "pile_coul_range": (0.12, 0.35),
                        "heel_torque_range": (0.02, 0.04),
                    },
                    {
                        "step": 800 * 24,
                        "hard_floor_prob": 0.35,
                        "tc_range": (0.032, 0.056),
                        "pile_height_range": (0.007, 0.013),
                        "pile_visc_range": (0.9, 2.4),
                        "pile_coul_range": (0.20, 0.55),
                        "heel_torque_range": (0.03, 0.07),
                    },
                    {
                        "step": 1300 * 24,
                        "hard_floor_prob": 0.30,
                        "tc_range": (0.035, 0.068),
                        "pile_height_range": (0.008, 0.016),
                        "pile_visc_range": (1.2, 3.2),
                        "pile_coul_range": (0.25, 0.75),
                        "heel_torque_range": (0.03, 0.09),
                    },
                ],
            },
        )

        cfg.curriculum["carpet_friction"] = CurriculumTermCfg(
            func=carpet_friction_curriculum,
            params={
                "event_name": "foot_friction",
                "stages": [
                    {"step": 0, "ranges": (0.4, 1.5)},
                    {"step": 750 * 24, "ranges": (0.4, 1.8)},
                    {"step": 1300 * 24, "ranges": (0.4, 2.0)},
                ],
            },
        )

        cfg.curriculum["carpet_clearance_target"] = CurriculumTermCfg(
            func=foot_clearance_target_curriculum,
            params={
                "reward_name": "foot_clearance",
                "stages": [
                    {"step": 0, "target_height": 0.020},
                    {"step": 600 * 24, "target_height": 0.023},
                    {"step": 1200 * 24, "target_height": 0.025},
                ],
            },
        )

        cfg.curriculum["v6_base_tilt"] = CurriculumTermCfg(
            func=base_tilt_curriculum,
            params={
                "event_name": "randomize_base_orientation",
                "stages": [
                    {"step": 0, "max_pitch_deg": 0.0, "max_roll_deg": 0.0},
                    {"step": 450 * 24, "max_pitch_deg": 5.0, "max_roll_deg": 2.5},
                    {"step": 900 * 24, "max_pitch_deg": 8.0, "max_roll_deg": 4.0},
                    {"step": 1300 * 24, "max_pitch_deg": 10.0, "max_roll_deg": 5.0},
                ],
            },
        )

        cfg.curriculum["v6_rearward_pushes"] = CurriculumTermCfg(
            func=rearward_push_curriculum,
            params={
                "event_name": "push_robot",
                "stages": [
                    {"step": 0, "velocity_range": {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}},
                    {"step": 750 * 24, "velocity_range": {"x": (-0.38, 0.30), "y": (-0.30, 0.30)}},
                    {"step": 1300 * 24, "velocity_range": {"x": (-0.45, 0.30), "y": (-0.30, 0.30)}},
                ],
            },
        )

        cfg.curriculum["straight_yaw_bias_weight"].params["weight_stages"] = [
            {"step": iteration * 24, "weight": weight}
            for iteration, weight in (
                (0, 0.0),
                (start, -0.05),
                (start + 900, -0.10),
                (start + 1800, -0.15),
            )
        ]
        if "feet_heading_weight" in cfg.curriculum:
            cfg.curriculum["feet_heading_weight"].params["weight_stages"] = [
                {"step": iteration * 24, "weight": weight}
                for iteration, weight in (
                    (0, 0.0),
                    (start, -0.025),
                    (start + 900, -0.05),
                    (start + 1800, -0.08),
                )
            ]

    agent.max_iterations = 4000
    agent.save_interval = 250
    agent.experiment_name = "wonderduck_velocity_carpet"
    agent.run_name = "carpet_v6"
    return cfg, agent

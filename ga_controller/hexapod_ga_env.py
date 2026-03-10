#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import euler_xyz_from_quat

from hexapod_ga_env_cfg import HexapodGAEnvCfg

from controller.oscillator import HopfParams, DualHopf
from controller.action_adapter import GaitGenome, ActionAdapter
from controller.mapper2 import MapParams, Mapper
from controller.cpg_skew import PhaseSkewer
from controller.polar_skew import leg_phase_offset


class HexapodGAEnv(DirectRLEnv):
    cfg: HexapodGAEnvCfg

    def __init__(self, cfg: HexapodGAEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene.articulations[self.cfg.robot_name]
        self.base_contact_sensor = self.scene.sensors["base_contact"]

        self.leg_joint_ids = {}
        self.all_joint_ids = []
        for leg_id, names in self.cfg.leg_joint_names.items():
            ids = []
            for joint_name in names:
                joint_ids, _ = self.robot.find_joints(joint_name)
                if len(joint_ids) != 1:
                    raise RuntimeError(f"No se pudo resolver exactamente 1 joint para: {joint_name}")
                ids.append(int(joint_ids[0]))
            self.leg_joint_ids[leg_id] = tuple(ids)
            self.all_joint_ids.extend(ids)

        self.all_joint_ids = torch.tensor(self.all_joint_ids, dtype=torch.long, device=self.device)

        base_body_ids, _ = self.robot.find_bodies(self.cfg.base_body_name)
        if len(base_body_ids) != 1:
            raise RuntimeError(f"No se pudo resolver exactamente 1 body para: {self.cfg.base_body_name}")
        self.base_body_idx = int(base_body_ids[0])

        self.actions = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

        self._joint_targets = torch.zeros_like(self.robot.data.joint_pos)
        self._prev_joint_targets = torch.zeros_like(self.robot.data.joint_pos)

        self._goal = torch.tensor(self.cfg.default_goal, dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        self._cmd_default = torch.tensor(self.cfg.default_command, dtype=torch.float32, device=self.device)
        self._hl_prev = self._cmd_default.repeat(self.num_envs, 1).clone()
        self._max_d_cmd = torch.tensor(self.cfg.max_d_cmd, dtype=torch.float32, device=self.device).view(1, 3)

        self._prev_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._prev_dn = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._offband_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._episode_reward_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._final_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._done_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._last_reward = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._last_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._h_band_tol_steps = int(self.cfg.base_height_band_timeout_s / (self.cfg.sim.dt * self.cfg.decimation))
        self._phase_skewer = PhaseSkewer()

        self._genome_dim = 13
        self._genomes = torch.zeros((self.num_envs, self._genome_dim), dtype=torch.float32, device=self.device)
        self._set_default_genomes()

        self._hopf = [None for _ in range(self.num_envs)]
        self._mapper_A = [None for _ in range(self.num_envs)]
        self._mapper_B = [None for _ in range(self.num_envs)]
        self._adapters = [None for _ in range(self.num_envs)]

        self._ctrl_dt = self.cfg.sim.dt * self.cfg.decimation

    def set_genomes(self, genomes: torch.Tensor):
        if genomes.shape != (self.num_envs, self._genome_dim):
            raise ValueError(f"Se esperaba shape {(self.num_envs, self._genome_dim)} y llegó {tuple(genomes.shape)}")
        self._genomes[:] = genomes.to(self.device, dtype=torch.float32)

    def evaluate_genomes(
        self,
        genomes: torch.Tensor,
        g: float = 0.5,
        tau: float = 0.0,
        lift: float = 0.25,
        steps: int = 2000,
        debug: bool = False,
    ) -> dict:
        print("[DEBUG][env] entrando a evaluate_genomes") if debug else None
        self.set_genomes(genomes)
        print("[DEBUG][env] genomes seteados") if debug else None
        self.reset()
        print("[DEBUG][env] reset ok") if debug else None

        cmd = torch.tensor([g, tau, lift], dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        for _ in range(steps):

            _, reward, terminated, truncated, _ = self.step(cmd)

            done = terminated | truncated

            self._episode_reward_sum += reward * alive.float()
            newly_done = done & alive
            alive = alive & (~done)

            pos_local = self.robot.data.root_pos_w - self.scene.env_origins
            self._final_x[newly_done] = pos_local[newly_done, 0]
            
            self._done_once[newly_done] = True

            if not torch.any(alive):
                break

        still_alive = ~self._done_once
        pos_local = self.robot.data.root_pos_w - self.scene.env_origins
        self._final_x[still_alive] = pos_local[still_alive, 0]

        score = self._episode_reward_sum + 2.0 * self._final_x

        return {
            "score": score.detach().cpu(),
            "reward_sum": self._episode_reward_sum.detach().cpu(),
            "final_x": self._final_x.detach().cpu(),
            "done": self._done_once.detach().cpu(),
        }

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.scene.robot)

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        self.scene.articulations[self.cfg.robot_name] = self.robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = actions.to(self.device, dtype=torch.float32)
        actions[:, 0] = torch.clamp(actions[:, 0], 0.0, 1.0)
        actions[:, 1] = torch.clamp(actions[:, 1], -1.0, 1.0)
        actions[:, 2] = torch.clamp(actions[:, 2], 0.0, 1.0)

        delta = torch.clamp(actions - self._hl_prev, -self._max_d_cmd, self._max_d_cmd)
        actions = self._hl_prev + delta
        self._hl_prev = actions.clone()
        self.actions = actions

        self._compute_joint_targets_from_cpg(self.actions)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._joint_targets)

    def _get_observations(self) -> dict:
        joint_pos = self.robot.data.joint_pos[:, self.all_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self.all_joint_ids]

        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        proj_gravity = self.robot.data.projected_gravity_b

        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        roll_pitch = torch.stack([roll, pitch], dim=-1)

        body_z = (self.robot.data.root_pos_w - self.scene.env_origins)[:, 2:3]

        obs = torch.cat(
            [
                joint_pos,
                joint_vel,
                root_lin_vel_b,
                root_ang_vel_b,
                proj_gravity,
                self._genomes,
                body_z,
                roll_pitch,
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        pos_w = self.robot.data.root_pos_w
        pos = pos_w - self.scene.env_origins

        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        x = pos[:, 0]
        y = pos[:, 1]
        z = pos[:, 2]

        dx = x - self._prev_x

        r_fwd = self.cfg.rew_forward * torch.clamp(dx, min=0.0)
        r_tilt = -self.cfg.rew_tilt * (torch.abs(roll) + torch.abs(pitch))
        r_lat = -self.cfg.rew_lateral * torch.abs(y)

        h_lo, h_hi = self.cfg.base_height_band
        under = torch.clamp(h_lo - z, min=0.0)
        over = torch.clamp(z - h_hi, min=0.0)
        r_zband = -self.cfg.rew_height_band * (under + over)

        hard_fall = self._compute_hard_fall_mask(z, roll, pitch)
        r_hard = -self.cfg.rew_hard_fall * hard_fall.float()

        reward = r_fwd + r_tilt + r_lat + r_zband + r_hard

        self._last_reward = reward
        self._prev_x = x.clone()
        return reward
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w = self.robot.data.root_pos_w
        pos = pos_w - self.scene.env_origins

        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        x = pos[:, 0]
        y = pos[:, 1]
        z = pos[:, 2]

        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > self.cfg.roll_limit) | (torch.abs(pitch) > self.cfg.pitch_limit)
        too_lateral = torch.abs(y) > self.cfg.max_lateral

        h_lo, h_hi = self.cfg.base_height_band
        offband_now = (z < h_lo) | (z > h_hi)
        self._offband_count = torch.where(
            offband_now,
            self._offband_count + 1,
            torch.zeros_like(self._offband_count),
        )
        offband_too_long = self._offband_count >= self._h_band_tol_steps

        terminated = base_contact | too_low | bad_orientation | too_lateral | offband_too_long
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        just_done = terminated | time_out
        self._last_done = just_done.clone()

        self._final_x[just_done & (~self._done_once)] = x[just_done & (~self._done_once)]
        self._done_once[just_done] = True

        if torch.any(terminated):
            idx = int(torch.nonzero(terminated, as_tuple=False)[0, 0].item())
            print(
                "[DONE DEBUG]",
                f"env={idx}",
                f"x={float(x[idx]):.4f}",
                f"y={float(y[idx]):.4f}",
                f"z={float(z[idx]):.4f}",
                f"base_contact={bool(base_contact[idx].item())}",
                f"too_low={bool(too_low[idx].item())}",
                f"bad_orientation={bool(bad_orientation[idx].item())}",
                f"too_lateral={bool(too_lateral[idx].item())}",
                f"offband_too_long={bool(offband_too_long[idx].item())}",
            )

        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)
        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        default_root_state = self.robot.data.default_root_state[env_ids_t].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids_t]

        # usar tu altura inicial real
        default_root_state[:, 0] = self.scene.env_origins[env_ids_t, 0] + self.cfg.spawn_x
        default_root_state[:, 1] = self.scene.env_origins[env_ids_t, 1] + self.cfg.spawn_y
        default_root_state[:, 2] = self.cfg.spawn_z

        joint_pos = self.robot.data.default_joint_pos[env_ids_t].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids_t].clone()

        for local_i, env_id in enumerate(env_ids_t.tolist()):
            g = self._tensor_to_genome(self._genomes[env_id])
            self._build_env_controllers(env_id, g)

            for leg_id in range(1, 7):
                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]
                joint_pos[local_i, hip_j] = g.hip_spread + g.hip0
                joint_pos[local_i, knee_j] = g.knee0
                joint_pos[local_i, ankle_j] = g.ankle0

                self._prev_joint_targets[env_id, hip_j] = joint_pos[local_i, hip_j]
                self._prev_joint_targets[env_id, knee_j] = joint_pos[local_i, knee_j]
                self._prev_joint_targets[env_id, ankle_j] = joint_pos[local_i, ankle_j]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids_t)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_t)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_t)

        pos = default_root_state[:, :3]
        goal_xy = self._goal[env_ids_t, :2]
        dn = torch.linalg.norm(goal_xy - pos[:, :2], dim=-1)

        pos_local = torch.zeros_like(default_root_state[:, :3])
        pos_local[:, 0] = self.cfg.spawn_x
        pos_local[:, 1] = self.cfg.spawn_y
        pos_local[:, 2] = self.cfg.spawn_z

        goal_xy = self._goal[env_ids_t, :2]
        dn = torch.linalg.norm(goal_xy - pos_local[:, :2], dim=-1)

        self._prev_x[env_ids_t] = pos_local[:, 0]


        self._prev_dn[env_ids_t] = dn
        self._offband_count[env_ids_t] = 0
        self._episode_reward_sum[env_ids_t] = 0.0
        self._final_x[env_ids_t] = 0.0
        self._done_once[env_ids_t] = False
        self._hl_prev[env_ids_t] = self._cmd_default
    def _set_default_genomes(self):
        self._genomes[:] = torch.tensor(
            [
                0.22,    # A1_base  -> hip/base visible
                0.55,    # A2_base  -> knee/shoulder dominante
                0.08,    # A3_base  -> ankle pequeño
                -0.075,  # hip0
                -0.291,  # knee0
                -1.372,  # ankle0
                0.0,     # hip_spread
                2.4,     # omega_min
                3.6,     # omega_max
                0.10,    # k_stride
                0.02,    # k_turn
                0.22,    # k_lift
                0.00,    # phi_skew_max
            ],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1)   
    def _tensor_to_genome(self, x: torch.Tensor) -> GaitGenome:
        v = x.detach().cpu().tolist()
        return GaitGenome(
            alpha=30.0,
            mu=1.0,
            delta=0.5,
            theta=math.pi,
            A1_base=float(v[0]),
            A2_base=float(v[1]),
            A3_base=float(v[2]),
            hip0=float(v[3]),
            knee0=float(v[4]),
            ankle0=float(v[5]),
            hip_spread=float(v[6]),
            omega_min=float(v[7]),
            omega_max=float(v[8]),
            k_stride=float(v[9]),
            k_turn=float(v[10]),
            k_lift=float(v[11]),
            phi_skew_max=float(v[12]),
        )

    def _build_env_controllers(self, env_id: int, genome: GaitGenome):
        self._adapters[env_id] = ActionAdapter(genome)  # type: ignore

        self._hopf[env_id] = DualHopf(# type: ignore
            HopfParams(
                alpha=genome.alpha,
                mu=genome.mu,
                delta=genome.delta,
                theta=genome.theta,
            ),
            dt=self._ctrl_dt,
        )

        self._mapper_A[env_id] = {# type: ignore
            leg: Mapper(
                MapParams(),
                dt=self._ctrl_dt,
                hip0=genome.hip0,
                knee0=genome.knee0,
                ankle0=genome.ankle0,
            )
            for leg in self.cfg.tripod_A
        }

        self._mapper_B[env_id] = {# type: ignore
            leg: Mapper(
                MapParams(),
                dt=self._ctrl_dt,
                hip0=genome.hip0,
                knee0=genome.knee0,
                ankle0=genome.ankle0,
            )
            for leg in self.cfg.tripod_B
        }

    def _compute_joint_targets_from_cpg(self, actions: torch.Tensor):
        beta = float(self.cfg.ema_beta)
        max_step = float(self.cfg.max_joint_step)
        self._joint_targets[:] = self._prev_joint_targets

        for env_id in range(self.num_envs):
            genome = self._tensor_to_genome(self._genomes[env_id])

            if self._adapters[env_id] is None or self._hopf[env_id] is None:
                self._build_env_controllers(env_id, genome)

            adapter = self._adapters[env_id]
            hopf = self._hopf[env_id]
            mapper_A = self._mapper_A[env_id]
            mapper_B = self._mapper_B[env_id]

            g = float(actions[env_id, 0].item())
            tau = float(actions[env_id, 1].item())
            lift = float(actions[env_id, 2].item())

            cmd = adapter.map_highlevel(g=g, tau=tau, lift=lift)# type: ignore

            omega = float(min(max(cmd["omega"], genome.omega_min), min(genome.omega_max, self.cfg.omega_cap)))
            A1 = float(cmd["A1"])
            A2 = float(cmd["A2"])
            A3 = float(cmd["A3"])
            phi_skew = float(cmd["phi_skew"])

            yA, yB = hopf.step(omega)# type: ignore
            xA = float(hopf.x[0])# type: ignore
            xB = float(hopf.x[1])# type: ignore

            

            def per_leg(leg_id: int, y_val: float, x_val: float, mapper_dict):
                dphi = leg_phase_offset(leg_id, phi_skew)
                y_eff = self._phase_skewer.apply(y_val, x_val, dphi) if dphi != 0.0 else y_val

                hip, knee, ankle = mapper_dict[leg_id].map(
                    x=x_val,
                    y=y_eff,
                    A1=A1,
                    A2=A2,
                    A3=A3,
                )

                hip += genome.hip_spread

                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]

                hip_t = beta * hip + (1.0 - beta) * float(self._prev_joint_targets[env_id, hip_j].item())
                knee_t = beta * knee + (1.0 - beta) * float(self._prev_joint_targets[env_id, knee_j].item())
                ankle_t = beta * ankle + (1.0 - beta) * float(self._prev_joint_targets[env_id, ankle_j].item())

                hip_prev = float(self._prev_joint_targets[env_id, hip_j].item())
                knee_prev = float(self._prev_joint_targets[env_id, knee_j].item())
                ankle_prev = float(self._prev_joint_targets[env_id, ankle_j].item())

                hip_t = hip_prev + max(-max_step, min(max_step, hip_t - hip_prev))
                knee_t = knee_prev + max(-max_step, min(max_step, knee_t - knee_prev))
                ankle_t = ankle_prev + max(-max_step, min(max_step, ankle_t - ankle_prev))

                self._joint_targets[env_id, hip_j] = hip_t
                self._joint_targets[env_id, knee_j] = knee_t
                self._joint_targets[env_id, ankle_j] = ankle_t

            for leg_id in self.cfg.tripod_A:
                per_leg(leg_id, yA, xA, mapper_A)

            for leg_id in self.cfg.tripod_B:
                per_leg(leg_id, yB, xB, mapper_B)


        self._prev_joint_targets[:] = self._joint_targets


    def _compute_base_contact_mask(self) -> torch.Tensor:
        if not self.cfg.terminate_on_base_contact:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        forces = self.base_contact_sensor.data.net_forces_w
        force_norm = torch.linalg.norm(forces, dim=-1)

        if force_norm.ndim == 2:
            max_force = force_norm.max(dim=1).values
        else:
            max_force = force_norm.view(self.num_envs, -1).max(dim=1).values

        return max_force > self.cfg.base_contact_force_threshold

    def _compute_hard_fall_mask(self, z: torch.Tensor, roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > self.cfg.roll_limit) | (torch.abs(pitch) > self.cfg.pitch_limit)
        return base_contact | too_low | bad_orientation
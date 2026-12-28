//! Airborne wall-kick controller: wall-approach foot readiness, square foot-plant contact
//! against a vertical wall (hands clear), and explosive foot push-off into a rebound or flip.
//!
//! Extracted from `src/physics.rs` to encapsulate wall-kick state and phase queries.

use rapier3d::prelude::*;

use crate::move_edits::Move;
use crate::physics::{BodyPart, LimbInput, ParkourWorld, PhysicsTelemetry, TakeoffDrive};
use crate::push_off::PushPhase;

/// High-level phase of an airborne wall-kick sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WallKickPhase {
    #[default]
    Idle,
    /// Airborne jump approaching a tall vertical wall; lead foot rises toward the brick.
    Approach,
    /// Brief foot-plant contact window pressing the shoe onto the wall face.
    Planting,
    /// Post-plant explosive leg extension pushing away from the wall.
    Extending,
}

/// Complete state of the airborne wall-kick controller.
#[derive(Debug, Clone, Copy)]
pub struct WallKickState {
    pub(crate) cooldown: f32,
    /// Brief foot-plant contact phase against a vertical wall before leg push-off.
    pub plant_timer: f32,
    /// Explosive leg-extension & knee-drive phase pushing off the wall into a wall-kick flip.
    pub extend_timer: f32,
    /// Saved outward wall normal `[nx, 0, nz]` for the active wall-kick sequence.
    pub(crate) normal: [f32; 3],
    /// Saved wall-tangent velocity for the active wall-kick sequence.
    pub(crate) vel_tangent: [f32; 3],
    /// Saved `[torso_pitch, torso_roll, head_turn]` at wall-kick trigger.
    pub(crate) input: [f32; 3],
    /// Smooth airborne wall-approach foot-plant readiness `[0..1]`.
    pub(crate) foot_prep: f32,
}

impl Default for WallKickState {
    fn default() -> Self {
        Self {
            cooldown: 0.0,
            plant_timer: 0.0,
            extend_timer: 0.0,
            normal: [0.0, 0.0, 1.0],
            vel_tangent: [0.0, 0.0, 0.0],
            input: [0.0, 0.0, 0.0],
            foot_prep: 0.0,
        }
    }
}

impl WallKickState {
    /// Current phase of the wall-kick controller (matches `pose_phase` precedence).
    pub fn phase(&self) -> WallKickPhase {
        if self.extend_timer > 0.0 {
            WallKickPhase::Extending
        } else if self.plant_timer > 0.0 {
            WallKickPhase::Planting
        } else if self.foot_prep > 0.02 {
            WallKickPhase::Approach
        } else {
            WallKickPhase::Idle
        }
    }

    /// True while actively planting on or pushing off the wall.
    pub fn in_sequence(&self) -> bool {
        self.plant_timer > 0.0 || self.extend_timer > 0.0
    }

    /// True when wall-kick readiness or active execution should suppress palm wall-bracing.
    pub fn suppresses_hand_brace(&self) -> bool {
        self.in_sequence() || self.foot_prep > 0.05 || self.cooldown > 0.20
    }

    /// Encoded phase passed into `PoseContext::wall_kick_phase` for subconscious leg/arm posture.
    pub fn pose_phase(&self) -> f32 {
        if self.extend_timer > 0.0 {
            -(self.extend_timer / 0.065).clamp(0.25, 1.0)
        } else if self.plant_timer > 0.0 {
            1.0
        } else if self.foot_prep > 0.02 {
            (self.foot_prep * 0.45).clamp(0.0, 0.45)
        } else {
            0.0
        }
    }

    /// Advances the cooldown timer once per physics substep.
    pub(crate) fn tick_cooldown(&mut self, dt: f32) {
        self.cooldown = (self.cooldown - dt).max(0.0);
    }
}

impl ParkourWorld {
    /// Updates airborne wall-approach foot-plant readiness so an airborne jumper raises their
    /// lead foot toward a tall wall ahead instead of palm-bracing it.
    pub(crate) fn update_wall_kick_prep(
        &mut self,
        dt: f32,
        input: &LimbInput,
        telem: &PhysicsTelemetry,
        pelvis_pos: Vector<Real>,
        heading_fwd: Vector<Real>,
    ) {
        let jump_toward_wall = self.push.phase != PushPhase::Idle
            || self.push.launched
            || (!telem.feet_grounded && self.fall.air_time > 0.13);
        let wall_ahead_dist = if !telem.hands_grounded
            && !telem.low_obstacle_ahead
            && !telem.obstacle_vault_ready
            && !self.vault.is_active()
            && !self.fall.vaulted
            && self.fall.phase == crate::falling::FallPhase::None
            && !input.arm_tuck
            && self.wall_kick.cooldown <= 0.0
            && jump_toward_wall
        {
            self.wall_ahead_for_kick(pelvis_pos, heading_fwd, telem.ground_y)
        } else {
            None
        };
        let wants_wall_foot_prep = wall_ahead_dist.is_some();
        let prep_target = if self.wall_kick.plant_timer > 0.0 || wants_wall_foot_prep {
            1.0
        } else {
            0.0
        };
        self.wall_kick.foot_prep +=
            (prep_target - self.wall_kick.foot_prep) * (dt * 36.0).clamp(0.0, 1.0);
        if self.wall_kick.extend_timer > 0.0
            || (telem.feet_grounded && self.push.phase == PushPhase::Idle)
        {
            self.wall_kick.foot_prep = 0.0;
        }
    }

    /// Steps airborne wall-kick trigger, foot-plant contact alignment, and explosive foot push-off.
    pub(crate) fn step_wall_kick(
        &mut self,
        dt: f32,
        input: LimbInput,
        telem: &PhysicsTelemetry,
        wall_n: Vector<Real>,
    ) {
        let pelvis_h = self.part_handle(BodyPart::Pelvis);
        let torso_h = self.part_handle(BodyPart::Torso);
        let pelvis_iso = *self.rigid_body_set[pelvis_h].position();
        let pelvis_linvel = *self.rigid_body_set[pelvis_h].linvel();

        if self.wall_kick.extend_timer > 0.0 {
            self.wall_kick.extend_timer = (self.wall_kick.extend_timer - dt).max(0.0);
        }
        if !telem.feet_grounded
            && !telem.hands_grounded
            && telem.wall_contact
            && !telem.low_obstacle_ahead
            && wall_n.norm_squared() > 0.5
            && input.push_off
            && !self.prev_push_off
            && self.wall_kick.cooldown <= 0.0
            && self.wall_kick.plant_timer <= 0.0
        {
            let tangent = pelvis_linvel - wall_n * pelvis_linvel.dot(&wall_n);
            self.move_clock.begin(Move::WallKick);
            self.wall_kick.normal = [wall_n.x, 0.0, wall_n.z];
            self.wall_kick.vel_tangent = [tangent.x, 0.0, tangent.z];
            self.wall_kick.input = [input.torso_pitch, input.torso_roll, input.head_turn];
            self.wall_kick.plant_timer = 0.090;
            self.wall_kick.foot_prep = 1.0;
            // Face the wall squarely as the planting foot contacts the brick face!
            self.facing_yaw = wall_n.x.atan2(wall_n.z);
            self.step_wall_kicked = true;
            self.wall_kick.cooldown = 0.55;
        }
        if self.wall_kick.plant_timer > 0.0 {
            self.wall_kick.plant_timer = (self.wall_kick.plant_timer - dt).max(0.0);
            let wn = vector![
                self.wall_kick.normal[0],
                0.0,
                self.wall_kick.normal[2]
            ];
            let wn = if wn.norm_squared() > 0.5 {
                wn.normalize()
            } else {
                wall_n
            };
            // Capture any fresh flip input pressed during the brief foot-plant contact window.
            if input.torso_pitch.abs() > self.wall_kick.input[0].abs() {
                self.wall_kick.input[0] = input.torso_pitch;
            }
            if input.torso_roll.abs() > self.wall_kick.input[1].abs() {
                self.wall_kick.input[1] = input.torso_roll;
            }
            if input.head_turn.abs() > self.wall_kick.input[2].abs() {
                self.wall_kick.input[2] = input.head_turn;
            }
            // Keep body cleanly facing the wall at foot-plant distance while shoe grips the brick
            // and upward step momentum carries the athlete up the wall (zero hand-palm contact!).
            self.facing_yaw = wn.x.atan2(wn.z);
            let into_speed = -pelvis_linvel.dot(&wn);
            if into_speed > 0.1 {
                let arrest = wn * (into_speed * 560.0).min(1150.0);
                self.rigid_body_set[pelvis_h].add_force(arrest * 0.65, true);
                self.rigid_body_set[torso_h].add_force(arrest * 0.35, true);
            }
            // Sustain vertical climb, pitch slightly BACK away from the wall so the raised foot
            // (not chest or hands) presses squarely onto the brick face, and smoothly square the
            // whole body to face the wall (-wn) without whipping arms forward!
            let climb_f = ((1.8 - pelvis_linvel.y).max(0.0) * 520.0).min(950.0);
            self.rigid_body_set[pelvis_h].add_force(vector![0.0, climb_f * 0.6, 0.0], true);
            self.rigid_body_set[torso_h].add_force(vector![0.0, climb_f * 0.4, 0.0], true);
            let wall_fwd = -wn;
            let plant_up = (Vector::y() + wn * 0.28).normalize();
            let p_up = pelvis_iso.rotation * Vector::y();
            let p_fwd = pelvis_iso.rotation * (-Vector::z());
            let p_fxz = vector![p_fwd.x, 0.0, p_fwd.z];
            let p_ye = if p_fxz.norm_squared() > 1e-4 {
                let u = p_fxz.normalize();
                u.cross(&wall_fwd).y.atan2(u.dot(&wall_fwd))
            } else {
                0.0
            };
            let w_align = (p_up.cross(&plant_up) * 10.5
                + vector![0.0, (p_ye * 14.0).clamp(-10.5, 10.5), 0.0])
            .cap_magnitude(12.0);
            let alpha = (dt * 24.0).clamp(0.0, 0.35);
            let p_pos = pelvis_iso.translation.vector;
            let p_vel = *self.rigid_body_set[pelvis_h].linvel();
            for &part in &BodyPart::ALL {
                let h = self.part_handle(part);
                let rb = &mut self.rigid_body_set[h];
                let r = rb.position().translation.vector - p_pos;
                let w = *rb.angvel();
                let next_w = w + (w_align - w) * alpha;
                rb.set_angvel(next_w, true);
                let v = *rb.linvel();
                let target_rot_v = p_vel + next_w.cross(&r);
                let cur_rot_v = p_vel + w.cross(&r);
                rb.set_linvel(v + (target_rot_v - cur_rot_v) * 0.65, true);
            }

            // Plant finished -> EXPLOSIVE FOOT PUSH-OFF THE WALL!
            if self.wall_kick.plant_timer <= 0.0 {
                let effort = self.push_effort();
                let tangent = vector![
                    self.wall_kick.vel_tangent[0],
                    0.0,
                    self.wall_kick.vel_tangent[2]
                ];
                let [wk_pitch, wk_roll, wk_turn] = self.wall_kick.input;
                let is_flip = wk_pitch.abs() > 0.2 || wk_roll.abs() > 0.2 || wk_turn.abs() > 0.2;
                let (away_speed, up_speed) = if is_flip { (1.35, 5.55) } else { (4.35, 5.65) };
                let target_v =
                    wn * (away_speed * effort) + tangent * 0.45 + Vector::y() * (up_speed * effort);
                // Facing the wall (-wn), body-right is (-wn) x Y so negative torso_pitch (arch back)
                // flips BACKWARD away from the wall (head arching into open space, feet kicking over top)!
                let body_right = (-wn).cross(&Vector::y());
                let wall_ang = if is_flip {
                    body_right * (-wk_pitch * 5.35)
                        + Vector::y() * (-wk_turn * 6.4)
                        + (-wn) * (-wk_roll * 6.4)
                } else {
                    Vector::zeros()
                };
                self.takeoff_drive = TakeoffDrive {
                    remaining: 0.085,
                    target_vel: [target_v.x, target_v.y, target_v.z],
                    target_angvel: [wall_ang.x, wall_ang.y, wall_ang.z],
                    drive_angvel: wall_ang.norm() > 0.2,
                };
                self.wall_kick.extend_timer = 0.065;
                self.trick_flight = is_flip;
                // Keep facing the wall through a wall backflip/frontflip (no twist), or face away on plain bounce.
                self.facing_yaw = if is_flip && wk_turn.abs() < 0.2 {
                    wn.x.atan2(wn.z)
                } else {
                    (-wn.x).atan2(-wn.z)
                };
            }
        }
    }

    /// Returns `(distance, outward_normal)` when a tall vertical wall is within 1.65 m ahead
    /// along `heading_fwd`, so an airborne jumper raises their planting foot toward the wall
    /// (and keeps hands off the wall) instead of palm-bracing it.
    fn wall_ahead_for_kick(
        &self,
        pelvis_pos: Vector<Real>,
        heading_fwd: Vector<Real>,
        ground_y: f32,
    ) -> Option<(f32, Vector<Real>)> {
        let dir = vector![heading_fwd.x, 0.0, heading_fwd.z];
        let dir = if dir.norm_squared() > 1e-4 {
            dir.normalize()
        } else {
            return None;
        };
        let filter = Self::env_query_filter();
        let ray = Ray::new(point![pelvis_pos.x, pelvis_pos.y + 0.05, pelvis_pos.z], dir);
        let (_, hit) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            1.65,
            true,
            filter,
        )?;
        if hit.normal.y.abs() >= 0.35 || hit.normal.dot(&dir) > -0.50 {
            return None;
        }
        // Confirm this is genuinely a tall vertical wall (>= 1.95 m high), never a thin vault
        // rail, plinth, or crate whose top can be missed by a single downward probe.
        let high_ray = Ray::new(point![pelvis_pos.x, ground_y + 1.95, pelvis_pos.z], dir);
        let (_, high_hit) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &high_ray,
            hit.time_of_impact + 0.15,
            true,
            filter,
        )?;
        if high_hit.normal.y.abs() >= 0.35 || high_hit.normal.dot(&dir) > -0.50 {
            return None;
        }
        let n = vector![hit.normal.x, 0.0, hit.normal.z];
        (n.norm_squared() > 1e-4).then(|| (hit.time_of_impact, n.normalize()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_kick_phases_and_pose_phase() {
        let mut wk = WallKickState::default();
        assert_eq!(wk.phase(), WallKickPhase::Idle);
        assert_eq!(wk.pose_phase(), 0.0);

        wk.foot_prep = 0.8;
        assert_eq!(wk.phase(), WallKickPhase::Approach);
        assert!(wk.pose_phase() > 0.0 && wk.pose_phase() <= 0.45);
        assert!(wk.suppresses_hand_brace());

        wk.plant_timer = 0.09;
        assert_eq!(wk.phase(), WallKickPhase::Planting);
        assert_eq!(wk.pose_phase(), 1.0);
        assert!(wk.in_sequence());

        wk.extend_timer = 0.065;
        assert_eq!(wk.phase(), WallKickPhase::Extending);
        assert!((wk.pose_phase() + 1.0).abs() < 1e-5);

        wk.plant_timer = 0.0;
        assert_eq!(wk.phase(), WallKickPhase::Extending);
        assert!((wk.pose_phase() + 1.0).abs() < 1e-5);
    }
}

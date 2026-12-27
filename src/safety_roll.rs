//! Physics-aware Parkour Forward Safety Roll controller: eligibility checks (requiring Bend +
//! Tuck, forward travel, non-backward lean, and non-backward angular momentum), touchdown
//! triggering, hand-catch -> back-contact roll -> squat roll-up momentum flow.
//!
//! Extracted from `src/physics.rs` to encapsulate safety-roll state and physics control.

use rapier3d::prelude::*;

use crate::move_edits::Move;
use crate::physics::{BodyPart, LimbInput, ParkourWorld, PhysicsTelemetry};

/// Duration (seconds) of a full Parkour Forward Safety Roll.
pub const PARKOUR_ROLL_DURATION: f32 = 0.85;

/// Complete state of the Parkour Safety Shoulder Roll controller.
#[derive(Debug, Clone, Copy, Default)]
pub struct SafetyRollState {
    /// Active Parkour Safety Shoulder Roll timer (seconds remaining).
    pub timer: f32,
    /// Cooldown preventing involuntary back-to-back safety rolls from brief post-roll stride hops.
    pub cooldown: f32,
    /// Forward horizontal speed (m/s) carried into the active Parkour Safety Roll from real momentum.
    pub speed: f32,
}

impl SafetyRollState {
    /// True while a Parkour Safety Roll is actively running.
    pub fn is_active(&self) -> bool {
        self.timer > 0.0
    }

    /// True immediately after a roll finishes while the post-roll cooldown is still ticking.
    pub fn just_exited(&self) -> bool {
        self.cooldown > 0.0 && self.timer <= 0.0
    }

    /// Normalized progress `[0.0, 1.0]` through an active roll (`0.0` when inactive).
    pub fn progress(&self) -> f32 {
        if self.timer > 0.0 {
            (1.0 - self.timer / PARKOUR_ROLL_DURATION).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Posture blending envelope `[0.0, 1.0]` (full tuck through arms-by-ears finish, fading over
    /// the final 12%).
    pub fn envelope(&self) -> f32 {
        if self.timer > 0.0 {
            let fade = ((self.progress() - 0.88) / 0.12).clamp(0.0, 1.0);
            1.0 - fade * fade * (3.0 - 2.0 * fade)
        } else {
            0.0
        }
    }

    /// Advances the active timer and post-roll cooldown by `dt`.
    pub fn tick(&mut self, dt: f32) {
        self.timer = (self.timer - dt).max(0.0);
        self.cooldown = (self.cooldown - dt).max(0.0);
    }

    /// Aborts an active roll (e.g. when a fall takes over).
    pub fn cancel(&mut self) {
        self.timer = 0.0;
    }
}

impl ParkourWorld {
    /// Normalized progress `[0.0, 1.0]` through an active Parkour Safety Roll (`0.0` when inactive).
    pub(crate) fn parkour_roll_progress(&self) -> f32 {
        self.safety_roll.progress()
    }

    /// Evaluates touchdown landing shock absorption and triggers a Parkour Safety Roll when
    /// Bend + Tuck are held into a physically eligible forward landing or dive-roll entry.
    pub(crate) fn update_landing_and_roll_triggers(
        &mut self,
        input: &LimbInput,
        telem: &PhysicsTelemetry,
        pelvis_linvel_y: f32,
        roll_v_fwd: f32,
    ) {
        let can_roll = self.can_safety_roll(input, telem, true);
        if !self.prev_feet_grounded && telem.feet_grounded && pelvis_linvel_y < -1.8 {
            let impact_speed = -pelvis_linvel_y;
            let impact = ((impact_speed - 1.5) / 8.0).clamp(0.22, 1.0);
            // At a run the next stride takes up the impact, so the legs don't stop to squat.
            let runs_on = self.fall.is_running_on();
            let squat = if runs_on {
                impact.min(crate::falling::RUNNING_CROUCH)
            } else {
                impact
            };
            self.landing_crouch = self.landing_crouch.max(squat);
            self.step_landed_speed = self.step_landed_speed.max(impact_speed);
            if impact_speed > 2.2
                && impact_speed <= 12.0
                && can_roll
                && !self.safety_roll.is_active()
                && self.safety_roll.cooldown <= 0.0
            {
                self.start_safety_roll(roll_v_fwd, impact_speed);
            }
            // (A safety roll that starts here counts as a vault from the next step on.)
            if runs_on && (!self.fall.vaulted || self.fall.crossed) && !self.safety_roll.is_active()
            {
                self.carry_on_the_stride(telem);
            }
        } else if telem.feet_grounded
            && self.landing_crouch > 0.22
            && can_roll
            && roll_v_fwd > 2.2
            && !self.safety_roll.is_active()
            && self.safety_roll.cooldown <= 0.0
        {
            self.start_safety_roll(roll_v_fwd, 0.0);
        } else if !telem.feet_grounded
            && telem.hands_grounded
            && pelvis_linvel_y < -2.0
            && -pelvis_linvel_y <= 11.5
            && telem.height_above_ground < 0.85
            && can_roll
            && roll_v_fwd >= 1.8
            && !self.safety_roll.is_active()
            && self.safety_roll.cooldown <= 0.0
        {
            // Forward dive-roll entry where hands reach the floor just ahead of the feet
            self.start_safety_roll(roll_v_fwd, -pelvis_linvel_y);
        }
    }

    /// True when BOTH Bend (`I`) and Tuck (`Shift`) are held AND the body's real physical state
    /// (genuine forward travel, non-backward trunk lean, non-backward pitch rotation, upright
    /// enough, not blocked by a wall) can execute a forward Parkour Safety Shoulder Roll without
    /// magically pulling the character forward out of a backward fall or standstill.
    pub(crate) fn can_safety_roll(
        &self,
        input: &LimbInput,
        telem: &PhysicsTelemetry,
        allow_carryover: bool,
    ) -> bool {
        let phase_ok = match self.fall.phase {
            crate::falling::FallPhase::None => true,
            crate::falling::FallPhase::Recovering => !self.trunk_on_floor() && !self.is_kneeling(),
            crate::falling::FallPhase::Bracing => {
                !self.fall.toppling
                    && !self.collisions.tripped()
                    && !self.floor_contact_except_shins()
            }
            _ => false,
        };
        if !phase_ok || self.collisions.thrown {
            return false;
        }
        let wants_hand_plant =
            input.arm_raise < -0.25 && (input.torso_pitch > 0.35 || input.torso_roll.abs() > 0.35);
        let wants_bend =
            input.torso_pitch > 0.35 || (allow_carryover && self.momentum.bend_fwd_energy > 0.35);
        let wants_tuck = input.arm_tuck || (allow_carryover && self.momentum.tuck_energy > 0.35);
        // Both Bend and Tuck are required: rolling with straight legs (Bend alone) fails!
        if wants_hand_plant || !wants_bend || !wants_tuck {
            return false;
        }

        let heading_fwd = vector![-self.facing_yaw.sin(), 0.0, -self.facing_yaw.cos()];
        let heading_right = vector![self.facing_yaw.cos(), 0.0, -self.facing_yaw.sin()];

        // Never start a forward roll directly into a vertical wall ahead.
        let wall_n = vector![telem.wall_normal[0], 0.0, telem.wall_normal[2]];
        if telem.wall_contact && wall_n.norm_squared() > 0.5 && heading_fwd.dot(&wall_n) < -0.55 {
            return false;
        }

        // 1. Real forward horizontal momentum (never stationary, sideways, or moving backward!).
        let (_, com_vel) = self.compute_com_state();
        let v_fwd = com_vel.x * heading_fwd.x + com_vel.z * heading_fwd.z;
        let v_lat = (com_vel.x * heading_right.x + com_vel.z * heading_right.z).abs();
        if v_fwd < 1.25 || v_fwd < v_lat * 1.15 {
            return false;
        }

        // 2. Trunk orientation: upright or leaning forward — never leaning backward or sideways!
        let pelvis_up = self.rigid_body_set[self.part_handle(BodyPart::Pelvis)]
            .position()
            .rotation
            * Vector::y();
        let torso_up = self.rigid_body_set[self.part_handle(BodyPart::Torso)]
            .position()
            .rotation
            * Vector::y();
        let trunk_up = (pelvis_up + torso_up).normalize();
        if telem.torso_up_dot <= 0.15 || trunk_up.y <= 0.25 {
            return false;
        }
        let trunk_fwd_lean = trunk_up.dot(&heading_fwd);
        let torso_fwd_lean = torso_up.dot(&heading_fwd);
        let trunk_side_lean = trunk_up.dot(&heading_right).abs();
        if trunk_fwd_lean < -0.18 || torso_fwd_lean < -0.12 || trunk_side_lean > 0.55 {
            return false;
        }

        // 3. Whole-body conserved angular momentum: never rotating backward (e.g. under-rotated
        //    backflip or falling backward) or tumbling sideways!
        let l_com = self.compute_angular_momentum_com();
        if l_com.dot(&heading_right) > 5.5 || l_com.dot(&heading_fwd).abs() > 14.0 {
            return false;
        }

        true
    }

    pub(crate) fn start_safety_roll(&mut self, v_fwd: f32, impact_speed: f32) {
        if self.fall.phase != crate::falling::FallPhase::None {
            self.end_fall();
        }
        self.safety_roll.timer = PARKOUR_ROLL_DURATION;
        self.safety_roll.cooldown = 1.05;
        // Redirect downward landing energy into smooth forward roll travel so linear COM speed
        // matches rolling circumference (v ≈ ω * R) instead of spinning in place or overshooting!
        let redirected = (v_fwd * v_fwd + (0.40 * impact_speed.max(0.0)).powi(2)).sqrt();
        self.safety_roll.speed = redirected.max(v_fwd * 0.96).clamp(4.0, 5.4);
        self.move_clock.begin(Move::SafetyRoll);
        self.landing_crouch = 0.0;
        self.momentum.bend_fwd_energy = 0.0;
        self.momentum.tuck_energy = 0.0;
        self.visual.ground_hands = [None; 2];
        self.visual.ground_hand_released = [false; 2];
        self.step_rolled = true;
    }

    /// Steps the active straight-forward, hand-supported, no-slip 360° Parkour Safety Roll flow.
    pub(crate) fn step_safety_roll(
        &mut self,
        telem: &PhysicsTelemetry,
        heading_fwd: Vector<Real>,
        heading_right: Vector<Real>,
        wall_n: Vector<Real>,
        moving_into_wall: f32,
        parkour_roll_phase: f32,
    ) {
        if !self.safety_roll.is_active() {
            return;
        }

        let pelvis_h = self.part_handle(BodyPart::Pelvis);
        let torso_h = self.part_handle(BodyPart::Torso);
        let pelvis_iso = *self.rigid_body_set[pelvis_h].position();
        let pelvis_linvel = *self.rigid_body_set[pelvis_h].linvel();
        let pelvis_angvel = *self.rigid_body_set[pelvis_h].angvel();
        let torso_iso = *self.rigid_body_set[torso_h].position();
        let torso_linvel = *self.rigid_body_set[torso_h].linvel();
        let torso_up_w = torso_iso.rotation * Vector::y();

        let roll_speed = self.safety_roll.speed.clamp(4.0, 5.4);
        let mut desired_roll_vel = heading_fwd * roll_speed;
        let mut roll_blocked = false;
        if telem.wall_contact && wall_n.norm_squared() > 0.5 {
            let into = desired_roll_vel.dot(&wall_n);
            if into < -1.2 {
                desired_roll_vel -= wall_n * into;
                // Never shove torso into a wall or shipping container during a roll — pop smoothly upright!
                if moving_into_wall > 0.55 || heading_fwd.dot(&wall_n) < -0.55 {
                    roll_blocked = true;
                }
            }
        }
        if roll_blocked {
            self.safety_roll.timer = self.safety_roll.timer.min(0.12);
        }

        let (_, roll_com_v) = self.compute_com_state();
        let vel_err = vector![
            desired_roll_vel.x - roll_com_v.x,
            0.0,
            desired_roll_vel.z - roll_com_v.z
        ];
        let fwd_push = vector![
            (vel_err.x * 320.0).clamp(-420.0, 560.0),
            0.0,
            (vel_err.z * 320.0).clamp(-420.0, 560.0)
        ];
        let pelvis_h_above = pelvis_iso.translation.vector.y - telem.ground_y;
        let avg_vy = pelvis_linvel.y * 0.6 + torso_linvel.y * 0.4;
        // Pure straight-forward pitch roll axis (zero diagonal twist!) so torso & head stay facing
        // straight forward from beginning through exit!
        let roll_axis = -heading_right;
        let local_up = pelvis_iso.rotation * Vector::y();
        let pelvis_right = pelvis_iso.rotation * Vector::x();
        let torso_right = torso_iso.rotation * Vector::x();
        let torso_angvel = *self.rigid_body_set[torso_h].angvel();
        let cur_w = pelvis_angvel.dot(&roll_axis);

        // Active straight-forward yaw & lateral-roll alignment keeps torso facing straight forward
        // throughout the entire 360° roll (zero drifting or turning to the left!).
        let align_p = pelvis_right.cross(&heading_right) * 440.0;
        let align_t = torso_right.cross(&heading_right) * 360.0;
        let w_off_p = pelvis_angvel - roll_axis * cur_w;
        let w_off_t = torso_angvel - roll_axis * torso_angvel.dot(&roll_axis);

        // Keep rolling until the trunk has rolled across the back and come back near upright,
        // and stop forward roll torque as soon as a full 360° completes so it never over-rotates!
        let finished_360 = parkour_roll_phase > 0.56
            && local_up.y > 0.72
            && local_up.dot(&heading_fwd) >= -0.25;
        let needs_roll_completion = !roll_blocked
            && (local_up.y < 0.45 || (local_up.y < 0.72 && local_up.dot(&heading_fwd) < -0.45));

        if (parkour_roll_phase < 0.76 && !finished_360) || needs_roll_completion {
            // Smooth, natural ~0.85 s forward roll: spin rate matched to forward COM travel
            // so the athlete clearly plants hands, rolls across upper/mid/lower back, then rises!
            let base_w = (roll_speed / 0.50).clamp(7.8, 9.6);
            let desired_w = if parkour_roll_phase < 0.16 {
                base_w * 0.96
            } else if parkour_roll_phase < 0.68 {
                base_w * 1.02
            } else {
                8.8_f32
            };
            let roll_tq = roll_axis * ((desired_w - cur_w) * 215.0).clamp(-560.0, 560.0);
            // Height profile of a true gymnastic / parkour forward roll (NO handspring hop!):
            // 1. Hands catch & protect head (!on_back_side)
            // 2. Back touches and rolls directly along the ground (on_back_side, u < 0.64)
            // 3. Squat & roll-up onto feet (u >= 0.64)
            let torso_inv = (-torso_up_w.y).clamp(0.0, 1.0);
            let torso_h_above = torso_iso.translation.vector.y - telem.ground_y;
            let head_clear = telem.head_pos[1] - telem.ground_y;
            let on_back_side = parkour_roll_phase >= 0.23 && torso_up_w.dot(&heading_fwd) < -0.15;
            let in_back_roll = on_back_side && parkour_roll_phase < 0.64;

            let (roll_sup, tor_share) = if !in_back_roll && parkour_roll_phase < 0.34 {
                let base_h = 0.79 + 0.05 * torso_inv;
                let head_lift = if torso_up_w.y < -0.25 {
                    (0.33 - head_clear).clamp(0.0, 0.18)
                } else {
                    0.0
                };
                let target_h = base_h + head_lift;
                let vy_damp = if avg_vy < 0.0 {
                    -avg_vy * 920.0
                } else {
                    -avg_vy * 720.0
                };
                let sup =
                    (875.0 + (target_h - pelvis_h_above) * 3200.0 + vy_damp).clamp(0.0, 4200.0);
                let ts = if head_lift > 0.01 || torso_inv > 0.25 {
                    0.62
                } else {
                    0.48
                };
                (sup, ts)
            } else if in_back_roll {
                // Seat the rounded upper -> mid -> lower back directly onto the concrete floor!
                let back_h = if torso_up_w.y < 0.35 {
                    torso_h_above.min(pelvis_h_above)
                } else {
                    pelvis_h_above
                };
                let target_h = if parkour_roll_phase < 0.54 {
                    0.24
                } else {
                    let t = ((parkour_roll_phase - 0.54) / 0.10).clamp(0.0, 1.0);
                    0.24 + 0.12 * t
                };
                let h_err = target_h - back_h;
                let grav_comp = if h_err < -0.05 { 0.0 } else { 875.0 };
                let min_sup = if head_clear > 0.24 && back_h > 0.25 {
                    -2300.0
                } else {
                    0.0
                };
                let vy_damp = if back_h > 0.30 && avg_vy < 0.0 {
                    -avg_vy * 260.0
                } else {
                    -avg_vy * 820.0
                };
                let sup = (grav_comp + h_err * 3800.0 + vy_damp).clamp(min_sup, 3200.0);
                let ts = if sup < 0.0 && torso_up_w.dot(&heading_fwd) < -0.35 {
                    0.66
                } else if sup < 0.0 {
                    0.32
                } else {
                    0.45
                };
                (sup, ts)
            } else {
                let t = ((parkour_roll_phase - 0.64) / 0.16).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                let target_h =
                    0.36 * (1.0 - s) + (0.78 + 0.14 * local_up.y.clamp(0.0, 1.0)) * s;
                let sup =
                    (875.0 + (target_h - pelvis_h_above) * 2900.0 - avg_vy * 680.0).clamp(0.0, 3600.0);
                (sup, 0.44)
            };
            let pel_share = 1.0 - tor_share;
            self.rigid_body_set[pelvis_h].add_force(
                vector![fwd_push.x * 0.55, roll_sup * pel_share, fwd_push.z * 0.55],
                true,
            );
            self.rigid_body_set[torso_h].add_force(
                vector![fwd_push.x * 0.45, roll_sup * tor_share, fwd_push.z * 0.45],
                true,
            );
            // Split roll torque 45% pelvis / 55% torso (torso+head+arms has larger inertia) so
            // the spine stays tightly curled forward instead of being pushed open by the pelvis!
            self.rigid_body_set[pelvis_h]
                .add_torque(roll_tq * 0.45 + align_p - w_off_p * 54.0, true);
            self.rigid_body_set[torso_h]
                .add_torque(roll_tq * 0.55 + align_t - w_off_t * 44.0, true);
        } else {
            // Smooth athletic roll-up: push cleanly off planted feet to full upright standing height!
            let target_h = 0.78 + 0.15 * local_up.y.clamp(0.0, 1.0);
            let lift =
                (875.0 + (target_h - pelvis_h_above) * 2900.0 - avg_vy * 680.0).clamp(0.0, 3200.0);
            let righting_p = local_up.cross(&Vector::y()) * 580.0 + align_p - pelvis_angvel * 74.0;
            let righting_t =
                torso_up_w.cross(&Vector::y()) * 500.0 + align_t - torso_angvel * 64.0;
            self.rigid_body_set[pelvis_h].add_force(
                vector![fwd_push.x * 0.6, lift * 0.6, fwd_push.z * 0.6],
                true,
            );
            self.rigid_body_set[torso_h].add_force(
                vector![fwd_push.x * 0.4, lift * 0.4, fwd_push.z * 0.4],
                true,
            );
            self.rigid_body_set[pelvis_h].add_torque(righting_p, true);
            self.rigid_body_set[torso_h].add_torque(righting_t, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_roll_progress_and_envelope() {
        let mut sr = SafetyRollState::default();
        assert!(!sr.is_active());
        assert_eq!(sr.progress(), 0.0);
        assert_eq!(sr.envelope(), 0.0);

        sr.timer = PARKOUR_ROLL_DURATION;
        sr.cooldown = 1.05;
        assert!(sr.is_active());
        assert_eq!(sr.progress(), 0.0);
        assert_eq!(sr.envelope(), 1.0);

        sr.tick(PARKOUR_ROLL_DURATION * 0.5);
        assert!((sr.progress() - 0.5).abs() < 1e-5);
        assert_eq!(sr.envelope(), 1.0);

        sr.tick(PARKOUR_ROLL_DURATION * 0.44);
        assert!(sr.envelope() > 0.0 && sr.envelope() < 1.0);

        sr.tick(PARKOUR_ROLL_DURATION * 0.10);
        assert!(!sr.is_active());
        assert!(sr.just_exited());

        sr.tick(0.30);
        assert!(!sr.just_exited());
    }
}

//! Hand edits to the motion, kept in `assets/motion/run_edits.csv`: here to walking and running,
//! which repeat with every stride. Those to motions that happen once are in `move_edits.rs`.
//!
//! The jog and the sprint come from code (`subconscious.rs`, `foot_lock.rs`) and a mocap cycle.
//! This layer adds offsets on top of what they produce, so the motion can be shaped by hand
//! without touching that code: curves over the gait cycle (how far the heel lifts, how the trunk
//! leans, ...) and a few numbers (how long a foot stays down, how fast the steps come, ...).
//!
//! The motion editor (`cargo motion-editor`, see `docs/MOTION_EDITOR.md`) shows the result beside
//! recorded runners and writes the file. Every edited point is one line, so `git diff` shows
//! exactly what changed. With no lines the motion is what the code makes it.
//!
//! ```text
//! key,<gait>,<channel>,<phase>,<offset>
//! number,<gait>,<name>,<offset>
//! joint,... and number,<move>,...    (see `move_edits.rs`)
//! ```
//!
//! Phase 0 is the moment that side's foot lands and 1 is its next landing. Points sit every
//! [`PHASE_STEP`]; points that aren't in the file are 0, and a smooth curve runs through them.
//! Between the speeds of the walk, the jog and the sprint the neighbouring sets blend.

use std::fmt::Write as _;
use std::sync::OnceLock;

use bevy::math::{Quat, Vec3};

use crate::character::{spine_thirds, RigBone};
use crate::get_up::BonePose;
use crate::move_edits::{Move, MoveEdits};

/// Points per gait cycle (two steps) on every curve.
pub const SLOTS: usize = 20;
pub const PHASE_STEP: f32 = 1.0 / SLOTS as f32;

/// The edits shipped with the game.
pub const RUN_EDITS_CSV: &str = include_str!("../assets/motion/run_edits.csv");

/// The gaits that can be edited, from slow to fast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    Walk,
    Jog,
    Sprint,
}

impl Gait {
    pub const ALL: [Gait; 3] = [Gait::Walk, Gait::Jog, Gait::Sprint];

    pub fn name(self) -> &'static str {
        match self {
            Gait::Walk => "walk",
            Gait::Jog => "jog",
            Gait::Sprint => "sprint",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|g| g.name() == s)
    }

    /// Speed (m/s) at which this gait's edits apply in full. Slower than the walk they stay the
    /// walk's, faster than the sprint they stay the sprint's.
    pub fn speed(self) -> f32 {
        match self {
            Gait::Walk => 1.1,
            Gait::Jog => 1.8,
            Gait::Sprint => 5.8,
        }
    }

    /// Thumbstick / key input (0 to 1) that runs at that speed.
    pub fn input(self) -> f32 {
        match self {
            Gait::Walk => 0.18,
            Gait::Jog => 0.32,
            Gait::Sprint => 1.0,
        }
    }
}

/// How a curve covers both halves of the cycle, which keeps an edited run even on both sides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sides {
    /// Both steps are alike: the curve covers one step (phase 0 to 0.5) and repeats.
    EachStep,
    /// The second step mirrors the first (a turn to the left becomes one to the right).
    Mirrored,
    /// Each arm or leg follows the whole curve, counted from its own side's landing.
    EachLimb,
}

macro_rules! channels {
    ($($id:ident $name:literal $unit:literal $sides:ident $label:literal $plus:literal;)*) => {
        /// Something that can be edited over the gait cycle.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Channel { $($id),* }

        impl Channel {
            pub const ALL: &'static [Channel] = &[$(Channel::$id),*];
            pub fn name(self) -> &'static str { match self { $(Channel::$id => $name),* } }
            /// `deg` or `cm`.
            pub fn unit(self) -> &'static str { match self { $(Channel::$id => $unit),* } }
            pub fn sides(self) -> Sides { match self { $(Channel::$id => Sides::$sides),* } }
            pub fn label(self) -> &'static str { match self { $(Channel::$id => $label),* } }
            /// Which way a positive offset goes.
            pub fn plus(self) -> &'static str { match self { $(Channel::$id => $plus),* } }
        }
    };
}

channels! {
    HipHeight "hip_height" "cm" EachStep "Hip height" "up";
    TrunkLean "trunk_lean" "deg" EachStep "Whole back, lean" "forward";
    BackLow "back_low" "deg" EachStep "Lower back" "leaning forward";
    BackMid "back_mid" "deg" EachStep "Middle back" "leaning forward";
    BackTop "back_top" "deg" EachStep "Upper back" "leaning forward";
    HeadPitch "head_pitch" "deg" EachStep "Head nod" "forward";
    ChestTurn "chest_turn" "deg" Mirrored "Chest turn" "left";
    PelvisTurn "pelvis_turn" "deg" Mirrored "Hip turn" "left";
    ShoulderSwing "shoulder_swing" "deg" EachLimb "Arm swing" "forward";
    ShoulderOut "shoulder_out" "deg" EachLimb "Arm, away from the body" "outward";
    ElbowBend "elbow_bend" "deg" EachLimb "Elbow" "more bent";
    FootForward "foot_forward" "cm" EachLimb "Swinging foot, forward" "forward of the hip";
    FootHeight "foot_height" "cm" EachLimb "Swinging foot, height" "up";
    FootPitch "foot_pitch" "deg" EachLimb "Swinging foot, tilt" "toes up";
}
const CHANNELS: usize = Channel::ALL.len();

/// A single value edited for a gait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Number {
    ContactTime,
    StepRate,
    LandingAhead,
    StepWidth,
    /// How far the body leans into a turn, and how quickly it can turn.
    TurnLean,
    TurnRate,
}

impl Number {
    pub const ALL: [Number; 6] = [
        Number::ContactTime,
        Number::StepRate,
        Number::LandingAhead,
        Number::StepWidth,
        Number::TurnLean,
        Number::TurnRate,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Number::ContactTime => "contact_time",
            Number::StepRate => "step_rate",
            Number::LandingAhead => "landing_ahead",
            Number::StepWidth => "step_width",
            Number::TurnLean => "turn_lean",
            Number::TurnRate => "turn_rate",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Number::ContactTime => "s",
            Number::StepRate => "steps/s",
            Number::LandingAhead | Number::StepWidth => "cm",
            Number::TurnLean | Number::TurnRate => "%",
        }
    }

    /// The most an edit may add or take away.
    pub fn limit(self) -> f32 {
        match self {
            Number::ContactTime => 0.2,
            Number::StepRate => 1.5,
            Number::LandingAhead | Number::StepWidth => 40.0,
            Number::TurnLean => 100.0,
            Number::TurnRate => 50.0,
        }
    }
}

/// The most a curve point may add or take away (degrees or cm).
pub const CURVE_LIMIT: f32 = 120.0;

/// How a curve interpolates between consecutive keyframes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CurveMode {
    /// Smooth spline passing through every point (Catmull-Rom on equal spacing).
    #[default]
    Smooth,
    /// Straight line segments between consecutive points.
    Linear,
    /// Disjoint linear segments formed by consecutive point pairs `(p0→p1, gap, p2→p3, ...)`.
    Segments,
    /// Cubic ease-in-out (smoothstep) between consecutive points.
    Ease,
    /// Holds each point's value until the next point.
    Step,
}

impl CurveMode {
    pub const ALL: [CurveMode; 5] = [
        CurveMode::Smooth,
        CurveMode::Linear,
        CurveMode::Segments,
        CurveMode::Ease,
        CurveMode::Step,
    ];

    pub fn name(self) -> &'static str {
        match self {
            CurveMode::Smooth => "smooth",
            CurveMode::Linear => "linear",
            CurveMode::Segments => "segments",
            CurveMode::Ease => "ease",
            CurveMode::Step => "step",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CurveMode::Smooth => "Smooth (Catmull-Rom)",
            CurveMode::Linear => "Linear",
            CurveMode::Segments => "Linear segments (pairs)",
            CurveMode::Ease => "Ease (cubic)",
            CurveMode::Step => "Step (hold)",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == s)
    }
}

/// One point on an edit curve: `x` is gait phase `[0, 1)` or seconds since a move began,
/// `y` is the offset in degrees or cm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyPoint {
    pub x: f32,
    pub y: f32,
}

/// An edit curve over a single channel or joint: either legacy sparse offsets on a uniform grid
/// (`explicit == false`, where omitted grid points default to 0) or an arbitrary sorted list of
/// user-authored keyframes (`explicit == true`), evaluated with `mode`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Curve {
    pub mode: CurveMode,
    pub explicit: bool,
    pub points: Vec<KeyPoint>,
}

/// Evaluates disjoint linear segments formed by consecutive pairs `(p0, p1), (p2, p3), ...`.
/// Returns `0.0` outside any pair (in gaps between pairs or past an odd trailing point).
fn eval_segments(pts: &[KeyPoint], x: f32) -> f32 {
    for pair in pts.chunks_exact(2) {
        let (a, b) = (pair[0], pair[1]);
        if x >= a.x && x <= b.x {
            let dt = (b.x - a.x).max(1e-6);
            let u = ((x - a.x) / dt).clamp(0.0, 1.0);
            return a.y + (b.y - a.y) * u;
        }
    }
    0.0
}

/// Evaluates one segment `p1 -> p2` with optional neighbors `p0` and `p3` at `x ∈ [p1.x, p2.x]`.
fn eval_segment(mode: CurveMode, p0: KeyPoint, p1: KeyPoint, p2: KeyPoint, p3: KeyPoint, x: f32) -> f32 {
    let dt = (p2.x - p1.x).max(1e-6);
    let u = ((x - p1.x) / dt).clamp(0.0, 1.0);
    match mode {
        CurveMode::Step => {
            if x >= p2.x { p2.y } else { p1.y }
        }
        CurveMode::Linear | CurveMode::Segments => p1.y + (p2.y - p1.y) * u,
        CurveMode::Ease => {
            let s = u * u * (3.0 - 2.0 * u);
            p1.y + (p2.y - p1.y) * s
        }
        CurveMode::Smooth => {
            // Chord-scaled Catmull-Rom / cubic Hermite: reduces identically to standard Catmull-Rom
            // on uniform grids and stays bounded without overshoot on unequal spacing.
            let m1 = if p1.x - p0.x > 1e-5 { (p2.y - p0.y) / (p2.x - p0.x) } else { 0.5 * (p2.y - p1.y) / dt };
            let m2 = if p3.x - p2.x > 1e-5 { (p3.y - p1.y) / (p3.x - p1.x) } else { 0.5 * (p2.y - p1.y) / dt };
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h10 = u3 - 2.0 * u2 + u;
            let h01 = -2.0 * u3 + 3.0 * u2;
            let h11 = u3 - u2;
            h00 * p1.y + h10 * (m1 * dt) + h01 * p2.y + h11 * (m2 * dt)
        }
    }
}

impl Curve {
    pub fn is_empty_edit(&self) -> bool {
        !self.explicit && self.mode == CurveMode::Smooth && self.points.iter().all(|p| p.y == 0.0)
    }

    pub fn sort_and_dedup(&mut self) {
        self.points.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut out: Vec<KeyPoint> = Vec::with_capacity(self.points.len());
        for p in self.points.drain(..) {
            if let Some(last) = out.last_mut().filter(|q| (q.x - p.x).abs() < 1e-4) {
                *last = p;
            } else {
                out.push(p);
            }
        }
        self.points = out;
    }

    pub fn set_point(&mut self, x: f32, y: f32) {
        if let Some(p) = self.points.iter_mut().find(|p| (p.x - x).abs() < 1e-4) {
            p.x = x;
            p.y = y;
        } else {
            self.points.push(KeyPoint { x, y });
            self.sort_and_dedup();
        }
    }

    /// Evaluates a non-periodic curve at `time >= 0`. When `!explicit`, missing slots of the
    /// uniform grid (`slots` points separated by `step`, or a single held value when `slots == 1`)
    /// are treated as 0.
    pub fn eval_open(&self, time: f32, slots: usize, step: f32) -> f32 {
        if self.points.is_empty() {
            return 0.0;
        }
        if !self.explicit {
            if slots == 1 {
                return self.points[0].y;
            }
            let x = (time / step).max(0.0);
            let (i, u) = (x as usize, x.fract());
            let slot_y = |s: usize| -> f32 {
                if s >= slots {
                    return 0.0;
                }
                let target = s as f32 * step;
                self.points
                    .iter()
                    .find(|p| (p.x - target).abs() < step * 0.25)
                    .map_or(0.0, |p| p.y)
            };
            let v = |d: usize| slot_y((i + d).max(1) - 1);
            let (a, b, c, d) = (v(0), v(1), v(2), v(3));
            return match self.mode {
                CurveMode::Step => b,
                CurveMode::Linear => b + (c - b) * u,
                CurveMode::Segments => if i % 2 == 0 { b + (c - b) * u } else { 0.0 },
                CurveMode::Ease => {
                    let s = u * u * (3.0 - 2.0 * u);
                    b + (c - b) * s
                }
                CurveMode::Smooth => {
                    b + 0.5 * u * (c - a + u * (2.0 * a - 5.0 * b + 4.0 * c - d + u * (3.0 * (b - c) + d - a)))
                }
            };
        }
        if self.mode == CurveMode::Segments {
            return eval_segments(&self.points, time);
        }
        let pts = &self.points;
        if pts.len() == 1 {
            return pts[0].y;
        }
        if time <= pts[0].x {
            return pts[0].y;
        }
        let last = pts.len() - 1;
        if time >= pts[last].x {
            return pts[last].y;
        }
        let i = pts.partition_point(|p| p.x <= time).saturating_sub(1).min(last - 1);
        let p0 = if i > 0 { pts[i - 1] } else { pts[0] };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 <= last { pts[i + 2] } else { pts[last] };
        eval_segment(self.mode, p0, p1, p2, p3, time)
    }

    /// Evaluates a periodic gait curve over phase `[0, 1)` respecting `sides`.
    pub fn eval_periodic(&self, phase: f32, sides: Sides) -> f32 {
        if self.points.is_empty() {
            return 0.0;
        }
        let phase = phase.rem_euclid(1.0);
        if !self.explicit {
            let mut grid = [0.0f32; SLOTS];
            let half = SLOTS / 2;
            for p in &self.points {
                let s = (p.x * SLOTS as f32).round() as usize;
                match sides {
                    Sides::EachLimb if s < SLOTS => grid[s] = p.y,
                    Sides::EachStep if s < half => (grid[s], grid[s + half]) = (p.y, p.y),
                    Sides::Mirrored if s < half => (grid[s], grid[s + half]) = (p.y, -p.y),
                    _ => {}
                }
            }
            let x = phase * SLOTS as f32;
            let i = x.floor() as usize % SLOTS;
            let u = x - x.floor();
            let v = |d: usize| grid[(i + SLOTS + d - 1) % SLOTS];
            let (a, b, c, d) = (v(0), v(1), v(2), v(3));
            return match self.mode {
                CurveMode::Step => b,
                CurveMode::Linear => b + (c - b) * u,
                CurveMode::Segments => if i % 2 == 0 { b + (c - b) * u } else { 0.0 },
                CurveMode::Ease => {
                    let s = u * u * (3.0 - 2.0 * u);
                    b + (c - b) * s
                }
                CurveMode::Smooth => {
                    b + 0.5 * u * (c - a + u * (2.0 * a - 5.0 * b + 4.0 * c - d + u * (3.0 * (b - c) + d - a)))
                }
            };
        }
        if self.mode == CurveMode::Segments {
            for pair in self.points.chunks_exact(2) {
                let (a, b) = (pair[0], pair[1]);
                if phase >= a.x && phase <= b.x {
                    let dt = (b.x - a.x).max(1e-6);
                    let u = ((phase - a.x) / dt).clamp(0.0, 1.0);
                    return a.y + (b.y - a.y) * u;
                }
                match sides {
                    Sides::EachLimb => {}
                    Sides::EachStep | Sides::Mirrored => {
                        let sign = if sides == Sides::Mirrored { -1.0 } else { 1.0 };
                        let (ax, bx) = (a.x + 0.5, b.x + 0.5);
                        if phase >= ax && phase <= bx {
                            let dt = (bx - ax).max(1e-6);
                            let u = ((phase - ax) / dt).clamp(0.0, 1.0);
                            return sign * (a.y + (b.y - a.y) * u);
                        }
                    }
                }
            }
            return 0.0;
        }
        // Build the full [0, 1) periodic keyframe list according to symmetry.
        let mut full: Vec<KeyPoint> = Vec::with_capacity(self.points.len() * 2);
        for &p in &self.points {
            full.push(p);
        }
        match sides {
            Sides::EachLimb => {}
            Sides::EachStep => {
                for &p in &self.points {
                    full.push(KeyPoint { x: p.x + 0.5, y: p.y });
                }
            }
            Sides::Mirrored => {
                for &p in &self.points {
                    full.push(KeyPoint { x: p.x + 0.5, y: -p.y });
                }
            }
        }
        let n = full.len();
        if n == 1 {
            return full[0].y;
        }
        // Locate which cyclic segment contains `phase`.
        let (seg, x_eval) = if phase < full[0].x {
            (n - 1, phase + 1.0)
        } else {
            let idx = full.partition_point(|p| p.x <= phase).saturating_sub(1);
            (idx, phase)
        };
        let get = |k: isize| -> KeyPoint {
            let wrap = k.div_euclid(n as isize) as f32;
            let idx = k.rem_euclid(n as isize) as usize;
            KeyPoint { x: full[idx].x + wrap, y: full[idx].y }
        };
        let seg = seg as isize;
        eval_segment(self.mode, get(seg - 1), get(seg), get(seg + 1), get(seg + 2), x_eval)
    }
}

/// Formats a phase or timestamp cleanly: at least 2 decimals, up to 4 when off the 0.01 grid.
pub(crate) fn format_x(x: f32) -> String {
    let rounded2 = (x * 100.0).round() / 100.0;
    if (x - rounded2).abs() < 1e-4 {
        format!("{rounded2:.2}")
    } else {
        let s = format!("{x:.4}");
        let trimmed = s.trim_end_matches('0');
        if trimmed.ends_with('.') { format!("{trimmed}00") } else { trimmed.to_string() }
    }
}

/// One gait's edits.
#[derive(Debug, Clone, PartialEq)]
pub struct GaitEdit {
    curves: [Curve; CHANNELS],
    numbers: [f32; Number::ALL.len()],
}

impl Default for GaitEdit {
    fn default() -> Self {
        Self { curves: std::array::from_fn(|_| Curve::default()), numbers: [0.0; Number::ALL.len()] }
    }
}

impl GaitEdit {
    pub fn number(&self, n: Number) -> f32 {
        self.numbers[n as usize]
    }

    pub fn at(&self, c: Channel, phase: f32) -> f32 {
        self.curves[c as usize].eval_periodic(phase, c.sides())
    }

    fn is_zero(&self) -> bool {
        self.numbers.iter().all(|v| *v == 0.0) && self.curves.iter().all(Curve::is_empty_edit)
    }
}

/// One gait's edits, or a blend of two neighboring gaits by running speed.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunEdit {
    a: GaitEdit,
    b: Option<GaitEdit>,
    u: f32,
}

impl RunEdit {
    pub fn number(&self, n: Number) -> f32 {
        match &self.b {
            Some(b) => self.a.number(n) + (b.number(n) - self.a.number(n)) * self.u,
            None => self.a.number(n),
        }
    }

    /// Offset of a channel at `phase` (0 = landing of the foot on that side; for the body
    /// channels, of the left foot).
    pub fn at(&self, c: Channel, phase: f32) -> f32 {
        match &self.b {
            Some(b) => {
                let va = self.a.at(c, phase);
                let vb = b.at(c, phase);
                va + (vb - va) * self.u
            }
            None => self.a.at(c, phase),
        }
    }

    fn is_zero(&self) -> bool {
        self.a.is_zero() && self.b.as_ref().is_none_or(GaitEdit::is_zero)
    }

    fn blend(a: &GaitEdit, b: &GaitEdit, u: f32) -> Self {
        if u <= 0.0 {
            Self { a: a.clone(), b: None, u: 0.0 }
        } else if u >= 1.0 {
            Self { a: b.clone(), b: None, u: 0.0 }
        } else {
            Self { a: a.clone(), b: Some(b.clone()), u }
        }
    }
}

/// All edits: one set per [`Gait`] and one per [`Move`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunEdits {
    gaits: [GaitEdit; Gait::ALL.len()],
    /// No gait has an edit.
    empty: bool,
    pub moves: MoveEdits,
}

impl RunEdits {
    /// The edits shipped with the game.
    pub fn shipped() -> &'static RunEdits {
        static EDITS: OnceLock<RunEdits> = OnceLock::new();
        EDITS.get_or_init(|| RunEdits::parse(RUN_EDITS_CSV).expect("assets/motion/run_edits.csv"))
    }

    pub fn gait(&self, g: Gait) -> &GaitEdit {
        &self.gaits[g as usize]
    }

    /// The edit at running speed `v` (m/s).
    pub fn at_speed(&self, v: f32) -> RunEdit {
        if self.empty {
            return RunEdit::default();
        }
        let slow = if v < Gait::Jog.speed() { 0 } else { 1 };
        let (a, b) = (Gait::ALL[slow].speed(), Gait::ALL[slow + 1].speed());
        RunEdit::blend(&self.gaits[slow], &self.gaits[slow + 1], ((v - a) / (b - a)).clamp(0.0, 1.0))
    }

    pub fn parse(csv: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for (n, line) in csv.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |what: &str| format!("line {}: {what}: {line}", n + 1);
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            let value = |s: &str, limit: f32| -> Result<f32, String> {
                match s.parse::<f32>() {
                    Ok(v) if v.is_finite() && v.abs() <= limit => Ok(v),
                    Ok(_) => Err(bad(&format!("offset must be within {limit}"))),
                    Err(_) => Err(bad("not a number")),
                }
            };
            if f[0] == "joint" || f.get(1).is_some_and(|m| Move::from_name(m).is_some()) {
                out.moves.read_line(&f, &value).map_err(|e| if e.starts_with("line ") { e } else { bad(&e) })?;
                continue;
            }
            let gait = f.get(1).and_then(|g| Gait::from_name(g)).ok_or_else(|| bad("unknown motion"))?;
            let edit = &mut out.gaits[gait as usize];
            match (f[0], f.len()) {
                ("curve", 4) => {
                    let c = Channel::ALL.iter().copied().find(|c| c.name() == f[2]);
                    let c = c.or((f[2] == "pelvis_tilt").then_some(Channel::BackLow));
                    let c = c.ok_or_else(|| bad("unknown channel"))?;
                    let mode = CurveMode::from_name(f[3]).ok_or_else(|| bad("unknown curve mode"))?;
                    let curve = &mut edit.curves[c as usize];
                    curve.mode = mode;
                    curve.explicit = true;
                }
                ("key", 5) => {
                    let c = Channel::ALL.iter().copied().find(|c| c.name() == f[2]);
                    // (What the lower back was called at first.)
                    let c = c.or((f[2] == "pelvis_tilt").then_some(Channel::BackLow));
                    let c = c.ok_or_else(|| bad("unknown channel"))?;
                    let phase = value(f[3], 1.0)?;
                    let max_phase = if c.sides() == Sides::EachLimb { 1.0 } else { 0.5 };
                    if phase < 0.0 || phase >= max_phase {
                        let msg = if c.sides() == Sides::EachLimb {
                            "phase must be from 0 to below 1"
                        } else {
                            "this channel's phase runs from 0 to below 0.5"
                        };
                        return Err(bad(msg));
                    }
                    let v = value(f[4], CURVE_LIMIT)?;
                    let curve = &mut edit.curves[c as usize];
                    let x = phase * SLOTS as f32;
                    if (x - x.round()).abs() > 0.01 {
                        curve.explicit = true;
                    }
                    curve.set_point(phase, v);
                }
                ("number", 4) => {
                    let num = Number::ALL.into_iter().find(|c| c.name() == f[2]);
                    let num = num.ok_or_else(|| bad("unknown number"))?;
                    edit.numbers[num as usize] = value(f[3], num.limit())?;
                }
                _ => return Err(bad("expected key,gait,channel,phase,offset, curve,gait,channel,mode, or number,gait,name,offset")),
            }
        }
        for g in &mut out.gaits {
            for curve in &mut g.curves {
                if !curve.explicit {
                    curve.points.retain(|p| p.y != 0.0);
                }
                curve.sort_and_dedup();
            }
        }
        out.empty = out.gaits.iter().all(GaitEdit::is_zero);
        out.moves.tidy();
        Ok(out)
    }

    /// The file's text: always in the same order, zeros left out on default grids, so diffs stay small.
    pub fn to_csv(&self) -> String {
        let mut s = String::from(
            "# Hand edits to the motion, added on top of what the code produces.\n\
             # Written by the motion editor (cargo motion-editor), see docs/MOTION_EDITOR.md.\n\
             # key,gait,channel,phase,offset (deg or cm)   number,gait or move,name,offset\n\
             # joint,move,channel,seconds,offset (deg or cm)\n",
        );
        for g in Gait::ALL {
            let e = self.gait(g);
            for n in Number::ALL {
                if e.number(n) != 0.0 {
                    let _ = writeln!(s, "number,{},{},{}", g.name(), n.name(), e.number(n));
                }
            }
            for &c in Channel::ALL {
                let curve = &e.curves[c as usize];
                if curve.explicit {
                    let _ = writeln!(s, "curve,{},{},{}", g.name(), c.name(), curve.mode.name());
                    for p in &curve.points {
                        let _ = writeln!(s, "key,{},{},{},{}", g.name(), c.name(), format_x(p.x), p.y);
                    }
                } else {
                    for p in &curve.points {
                        if p.y != 0.0 {
                            let _ = writeln!(s, "key,{},{},{},{}", g.name(), c.name(), format_x(p.x), p.y);
                        }
                    }
                }
            }
        }
        self.moves.write_lines(&mut s);
        s
    }
}

fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Share of a swinging foot's edit that applies at gait phase `p` when the foot is down for
/// `duty` of the cycle: none while it is planted, so an edit never makes a planted foot slide.
pub fn swing_window(p: f32, duty: f32) -> f32 {
    let s = (p.rem_euclid(1.0) - duty) / (1.0 - duty).max(1e-3);
    if s <= 0.0 {
        return 0.0;
    }
    smoothstep(s / 0.12) * (1.0 - smoothstep((s - 0.88) / 0.12))
}

/// Where the runner is in the gait cycle, for [`apply_to_pose`].
#[derive(Debug, Clone, Copy)]
pub struct RunMoment {
    /// Cycle phase of the visible feet, 0 = the left foot lands.
    pub phase: f32,
    /// Share of the cycle each foot is planted.
    pub duty: f32,
    /// How much running the visible pose shows `[0, 1]`.
    pub weight: f32,
    /// Horizontal unit vector the character faces.
    pub forward: Vec3,
    /// Height of the floor (m).
    pub ground_y: f32,
}

/// Height of the ankle joint over the floor when the foot is flat on it (m).
const FLAT_ANKLE: f32 = 0.08;

/// Adds the curves to the visible pose. (The hips' height and the numbers are added in
/// `foot_lock.rs` and `physics.rs`, where the steps are planned.) Planted ankles stay where they
/// are: the legs are bent again to reach them from the edited pelvis.
pub(crate) fn apply_to_pose(edit: &RunEdit, m: RunMoment, pose: &mut BonePose) {
    if m.weight <= 0.0 || edit.is_zero() {
        return;
    }
    use RigBone as B;
    let right = m.forward.cross(Vec3::Y).normalize_or(Vec3::X);
    // Offset in radians at this moment, for the body or for one side (0 = left, 1 = right).
    let body = |c: Channel| edit.at(c, m.phase).to_radians() * m.weight;
    let limb = |c: Channel, side: usize| edit.at(c, m.phase + 0.5 * side as f32).to_radians() * m.weight;
    let turn = |pose: &mut BonePose, q: Quat, bones: &[RigBone]| {
        for &b in bones {
            pose.rot[b as usize] = (q * pose.rot[b as usize]).normalize();
        }
    };

    let before = pose.joints();
    turn(pose, Quat::from_rotation_y(body(Channel::PelvisTurn)), &[B::Pelvis]);

    let about_right = |a: f32| Quat::from_axis_angle(right, a);
    // The whole trunk leans as one; on top of that each third of the back takes its own lean,
    // which sets how the back curves. The thirds don't end at the joints, so close in on them.
    let whole = body(Channel::TrunkLean);
    let thirds = [Channel::BackLow, Channel::BackMid, Channel::BackTop].map(|c| whole + body(c));
    if thirds.iter().any(|v| *v != 0.0) {
        let lean = |d: Vec3| d.dot(m.forward).atan2(d.y);
        let start = spine_thirds(&pose.joints(), lean);
        for _ in 0..5 {
            let now = spine_thirds(&pose.joints(), lean);
            let left = |k: usize| start[k] + thirds[k] - now[k];
            let (low, mid, top) = (left(0), left(1), left(2));
            turn(pose, about_right(-low), &[B::Pelvis]);
            turn(pose, about_right(-mid), &[B::Spine]);
            turn(pose, about_right(-top), &[B::Chest, B::LeftClavicle, B::RightClavicle]);
        }
    }
    let chest = body(Channel::ChestTurn);
    turn(pose, Quat::from_rotation_y(0.5 * chest), &[B::Spine]);
    turn(
        pose,
        Quat::from_rotation_y(chest),
        &[
            B::Chest,
            B::LeftClavicle,
            B::RightClavicle,
            B::LeftUpperArm,
            B::LeftForearm,
            B::LeftHand,
            B::RightUpperArm,
            B::RightForearm,
            B::RightHand,
        ],
    );
    let nod = body(Channel::HeadPitch);
    turn(pose, about_right(-nod), &[B::Neck, B::Head]);

    let arms = [
        [B::LeftUpperArm, B::LeftForearm, B::LeftHand],
        [B::RightUpperArm, B::RightForearm, B::RightHand],
    ];
    let legs = [
        [B::LeftThigh, B::LeftShin, B::LeftFoot, B::LeftToe],
        [B::RightThigh, B::RightShin, B::RightFoot, B::RightToe],
    ];
    for side in 0..2 {
        let out = if side == 0 { 1.0 } else { -1.0 };
        let arm = arms[side];
        let swing = about_right(limb(Channel::ShoulderSwing, side))
            * Quat::from_axis_angle(m.forward, out * limb(Channel::ShoulderOut, side));
        turn(pose, swing, &arm);
        // The elbow bends about the upper arm's own sideways axis.
        let hinge = pose.rot[arm[0] as usize] * Vec3::X;
        turn(pose, Quat::from_axis_angle(hinge, limb(Channel::ElbowBend, side)), &arm[1..]);

        let leg = legs[side];
        let [thigh, shin, foot, toe] = leg.map(|b| b as usize);
        let p = m.phase + 0.5 * side as f32;
        let swinging = swing_window(p, m.duty);
        let cm = |c: Channel| 0.01 * edit.at(c, p) * m.weight * swinging;
        let mut ankle = before[foot] + m.forward * cm(Channel::FootForward);
        // An edit may bring the foot down to the floor, not through it.
        ankle.y = (ankle.y + cm(Channel::FootHeight)).max(ankle.y.min(m.ground_y + FLAT_ANKLE));
        pose.reach(thigh, shin, foot, before[shin], ankle);
        let pitch = limb(Channel::FootPitch, side) * swinging;
        turn(pose, about_right(pitch), &[RigBone::ALL[foot], RigBone::ALL[toe]]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{LimbInput, ParkourWorld};

    const SAMPLE: &str = "key,sprint,foot_height,0.60,12.5\nkey,jog,trunk_lean,0.10,-3\n\
                          key,jog,chest_turn,0.20,4\nnumber,sprint,contact_time,0.05\n";

    #[test]
    fn shipped_file_is_valid_and_written_the_way_the_editor_writes_it() {
        let shipped = RunEdits::shipped();
        assert_eq!(shipped.to_csv(), RUN_EDITS_CSV.replace("\r\n", "\n"));
    }

    #[test]
    fn edits_survive_writing_and_reading() {
        let e = RunEdits::parse(SAMPLE).unwrap();
        assert_eq!(RunEdits::parse(&e.to_csv()).unwrap(), e);
        assert_eq!(e.to_csv().lines().filter(|l| !l.starts_with('#')).count(), 4);
        let sprint = e.at_speed(6.0);
        assert!((sprint.at(Channel::FootHeight, 0.6) - 12.5).abs() < 1e-4);
        assert_eq!(sprint.at(Channel::FootHeight, 0.2), 0.0);
        assert!((sprint.number(Number::ContactTime) - 0.05).abs() < 1e-6);
        let jog = e.at_speed(1.5);
        assert!((jog.at(Channel::TrunkLean, 0.1) - jog.at(Channel::TrunkLean, 0.6)).abs() < 1e-6);
        assert!((jog.at(Channel::ChestTurn, 0.2) + jog.at(Channel::ChestTurn, 0.7)).abs() < 1e-6);
        // Halfway in speed, half of each.
        let half = e.at_speed(0.5 * (Gait::Jog.speed() + Gait::Sprint.speed()));
        assert!((half.at(Channel::FootHeight, 0.6) - 6.25).abs() < 1e-3);
    }

    #[test]
    fn bad_lines_are_refused_with_their_line_number() {
        for bad in [
            "key,crawl,foot_height,0.6,1",
            "joint,front-flip,l_knee,-0.1,1",
            "joint,front-flip,l_knee,12.0,1",
            "joint,front-flip,nose,0.5,1",
            "curve,front-flip,l_knee,zigzag",
            "curve,jog,foot_height,zigzag",
            "number,stand,push_strength,5",
            "key,jog,nose,0.6,1",
            "key,jog,foot_height,-0.1,1",
            "key,jog,foot_height,1.0,1",
            "key,jog,trunk_lean,0.6,1",
            "key,jog,foot_height,0.6,NaN",
            "key,jog,foot_height,0.6,500",
            "number,jog,contact_time,3",
            "jog",
        ] {
            let e = RunEdits::parse(&format!("# note\n{bad}\n")).unwrap_err();
            assert!(e.starts_with("line 2"), "{e}");
        }
    }

    #[test]
    fn curve_modes_and_arbitrary_keyframes_round_trip() {
        let csv = "\
curve,front-flip,l_knee,linear
joint,front-flip,l_knee,0.00,0
joint,front-flip,l_knee,0.325,40
joint,front-flip,l_knee,0.80,0
curve,front-flip,r_knee,step
joint,front-flip,r_knee,0.10,10
joint,front-flip,r_knee,0.50,50
curve,front-flip,bend,ease
joint,front-flip,bend,0.00,0
joint,front-flip,bend,1.00,40
curve,jog,foot_height,linear
key,jog,foot_height,0.125,0
key,jog,foot_height,0.625,20
curve,jog,chest_turn,step
key,jog,chest_turn,0.10,8
key,jog,chest_turn,0.30,-4
";
        let e = RunEdits::parse(csv).unwrap();
        assert_eq!(RunEdits::parse(&e.to_csv()).unwrap(), e);
        // Linear on arbitrary off-grid points: halfway from 0 to 0.325 is 20.
        assert!((e.moves.at(Move::FrontFlip, crate::move_edits::Joint::LeftKnee, 0.1625) - 20.0).abs() < 1e-3);
        // Step holds 10 until 0.50, then jumps to 50.
        assert!((e.moves.at(Move::FrontFlip, crate::move_edits::Joint::RightKnee, 0.49) - 10.0).abs() < 1e-4);
        assert!((e.moves.at(Move::FrontFlip, crate::move_edits::Joint::RightKnee, 0.50) - 50.0).abs() < 1e-4);
        // Ease (smoothstep): at u=0.25 -> 3*(0.25)^2 - 2*(0.25)^3 = 0.15625 * 40 = 6.25.
        assert!((e.moves.at(Move::FrontFlip, crate::move_edits::Joint::Bend, 0.25) - 6.25).abs() < 1e-3);
        // Periodic linear gait: halfway between 0.125 (0) and 0.625 (20) is 10.
        let jog = e.at_speed(Gait::Jog.speed());
        assert!((jog.at(Channel::FootHeight, 0.375) - 10.0).abs() < 1e-3);
        // Periodic mirrored step gait: [0.10..0.30) = +8, [0.60..0.80) = -8.
        assert!((jog.at(Channel::ChestTurn, 0.20) - 8.0).abs() < 1e-4);
        assert!((jog.at(Channel::ChestTurn, 0.70) - -8.0).abs() < 1e-4);
    }

    #[test]
    fn linear_segments_connect_pairs_with_zero_gaps_and_round_trip() {
        let csv = "\
curve,front-flip,l_knee,segments
joint,front-flip,l_knee,0.10,10
joint,front-flip,l_knee,0.30,30
joint,front-flip,l_knee,0.50,40
joint,front-flip,l_knee,0.70,0
joint,front-flip,l_knee,0.90,25
curve,jog,foot_height,segments
key,jog,foot_height,0.10,10
key,jog,foot_height,0.30,20
key,jog,foot_height,0.60,-10
key,jog,foot_height,0.80,10
curve,jog,chest_turn,segments
key,jog,chest_turn,0.05,10
key,jog,chest_turn,0.25,20
key,jog,chest_turn,0.40,15
";
        let e = RunEdits::parse(csv).unwrap();
        assert_eq!(RunEdits::parse(&e.to_csv()).unwrap(), e);
        let at_move = |t| e.moves.at(Move::FrontFlip, crate::move_edits::Joint::LeftKnee, t);
        // Before first pair -> 0
        assert!((at_move(0.05) - 0.0).abs() < 1e-4);
        // Inside pair 1 [0.10, 0.30]: linear 10 -> 30
        assert!((at_move(0.10) - 10.0).abs() < 1e-4);
        assert!((at_move(0.20) - 20.0).abs() < 1e-4);
        assert!((at_move(0.30) - 30.0).abs() < 1e-4);
        // Gap between pair 1 and pair 2 -> 0 (non-continuous!)
        assert!((at_move(0.40) - 0.0).abs() < 1e-4);
        // Inside pair 2 [0.50, 0.70]: linear 40 -> 0
        assert!((at_move(0.60) - 20.0).abs() < 1e-4);
        // After pair 2 (including trailing unpaired point at 0.90) -> 0
        assert!((at_move(0.80) - 0.0).abs() < 1e-4);
        assert!((at_move(0.95) - 0.0).abs() < 1e-4);

        let jog = e.at_speed(Gait::Jog.speed());
        // EachLimb gait: pair 1 [0.10, 0.30] -> 15 at 0.20, gap at 0.45 -> 0, pair 2 [0.60, 0.80] -> 0 at 0.70, no wrap at 0.95 -> 0
        assert!((jog.at(Channel::FootHeight, 0.20) - 15.0).abs() < 1e-3);
        assert!((jog.at(Channel::FootHeight, 0.45) - 0.0).abs() < 1e-3);
        assert!((jog.at(Channel::FootHeight, 0.70) - 0.0).abs() < 1e-3);
        assert!((jog.at(Channel::FootHeight, 0.95) - 0.0).abs() < 1e-3);
        // Mirrored gait: pair 1 [0.05, 0.25] -> +15 at 0.15, mirrored [0.55, 0.75] -> -15 at 0.65,
        // and trailing unpaired point at 0.40 must not pair across the half-cycle.
        assert!((jog.at(Channel::ChestTurn, 0.15) - 15.0).abs() < 1e-3);
        assert!((jog.at(Channel::ChestTurn, 0.45) - 0.0).abs() < 1e-3);
        assert!((jog.at(Channel::ChestTurn, 0.65) - -15.0).abs() < 1e-3);
    }

    /// Visible ankle height range and mean trunk lean of a steady run with these edits.
    fn run(edits: &str, gait: Gait) -> (f32, f32) {
        let mut w = ParkourWorld::new_runway_at(rapier3d::na::Vector3::new(0.0, 0.94, 0.0));
        w.run_edits = RunEdits::parse(edits).unwrap();
        let input = LimbInput { move_dir: [0.0, gait.input()], ..Default::default() };
        let (mut top, mut lean, mut n) = (0.0f32, 0.0, 0);
        for i in 0..420 {
            w.step(1.0 / 60.0, input);
            if i >= 240 {
                let j = w.rendered_bones().joints();
                top = top.max(j[RigBone::LeftFoot as usize].y);
                let t = j[RigBone::Neck as usize] - j[RigBone::Pelvis as usize];
                lean += (-t.z).atan2(t.y).to_degrees();
                n += 1;
            }
        }
        (top, lean / n as f32)
    }

    #[test]
    fn an_edit_changes_the_visible_run() {
        let lift: String = (8..18).map(|i| format!("key,sprint,foot_height,{:.2},15\n", i as f32 * 0.05)).collect();
        let lean: String = (0..10).map(|i| format!("key,sprint,trunk_lean,{:.2},8\n", i as f32 * 0.05)).collect();
        let (top0, lean0) = run("", Gait::Sprint);
        let (top1, lean1) = run(&(lift + &lean), Gait::Sprint);
        assert!((0.12..0.18).contains(&(top1 - top0)), "ankle lifts {top0} -> {top1} m");
        assert!((6.0..10.0).contains(&(lean1 - lean0)), "trunk leans {lean0} -> {lean1} deg");
        // Each third of the back takes its own offset.
        let thirds = |edits: &str| {
            let mut w = ParkourWorld::new_runway_at(rapier3d::na::Vector3::new(0.0, 0.94, 0.0));
            w.run_edits = RunEdits::parse(edits).unwrap();
            let input = LimbInput { move_dir: [0.0, 0.32], ..Default::default() };
            for _ in 0..300 {
                w.step(1.0 / 60.0, input);
            }
            spine_thirds(&w.rendered_bones().joints(), |d| (-d.z).atan2(d.y).to_degrees())
        };
        let curl: String = (0..10)
            .map(|i| format!("key,jog,back_low,{0:.2},-6\nkey,jog,back_top,{0:.2},10\n", i as f32 * 0.05))
            .collect();
        let (a, b) = (thirds(""), thirds(&curl));
        for (k, want) in [(0, -6.0), (1, 0.0), (2, 10.0)] {
            assert!((b[k] - a[k] - want).abs() < 0.7, "third {k}: {} -> {}, wanted {want}", a[k], b[k]);
        }
        // The sprint's edits leave the jog alone.
        let only_sprint = run("key,sprint,foot_height,0.60,15\n", Gait::Jog);
        let plain = run("", Gait::Jog);
        assert!((only_sprint.0 - plain.0).abs() < 0.005, "{only_sprint:?} {plain:?}");
    }
}

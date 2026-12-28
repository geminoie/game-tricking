use std::path::Path;

use game_tricking::trick_program::TrickProgram;

fn load_trick(name: &str) -> TrickProgram {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/tricks")
        .join(format!("{name}.trick"));
    let text = std::fs::read_to_string(&path).expect("read starter trick");
    TrickProgram::parse(&text).expect("parse starter trick")
}

#[test]
fn starter_tricks_load_roundtrip_and_execute_cleanly() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/tricks");
    let tricks = TrickProgram::load_dir(&dir).expect("load assets/tricks");
    assert!(tricks.len() >= 3, "expected at least 3 starter tricks");
    for t in &tricks {
        let reparsed = TrickProgram::parse(&t.to_text()).expect("roundtrip parse");
        assert_eq!(reparsed.id, t.id);
        assert_eq!(reparsed.phases.len(), t.phases.len());
    }
}

#[test]
fn webster_executes_one_foot_front_flip_and_sticks_landing() {
    let prog = load_trick("webster");
    let sim = prog.simulate();
    let m = sim.metrics;
    println!("webster: {m:?}");
    assert_eq!(m.push_blocked_count, 0);
    assert!(m.air_time >= 0.45, "webster air_time={:.2}", m.air_time);
    assert!(
        m.total_flip_deg >= 290.0,
        "webster flip_deg={:.1}",
        m.total_flip_deg
    );
    assert!(
        m.min_head_clearance >= 0.25,
        "webster min_head_clearance={:.2}",
        m.min_head_clearance
    );
    assert!(
        m.landed_on_feet,
        "webster did not stick landing (fell={}, torso_up={:.2}, flip={:.1})",
        m.fell, m.final_torso_up, m.total_flip_deg
    );
}

#[test]
fn aerial_executes_no_hands_cartwheel_and_sticks_landing() {
    let prog = load_trick("aerial");
    let sim = prog.simulate();
    let m = sim.metrics;
    println!("aerial: {m:?}");
    assert_eq!(m.push_blocked_count, 0);
    assert!(m.air_time >= 0.40, "aerial air_time={:.2}", m.air_time);
    assert!(
        m.total_roll_deg.abs() >= 280.0,
        "aerial roll_deg={:.1}",
        m.total_roll_deg
    );
    assert!(
        !m.hand_touched,
        "aerial must stay no-hands (hand_touched=true)"
    );
    assert!(
        m.landed_on_feet,
        "aerial did not stick landing (fell={}, torso_up={:.2}, roll={:.1})",
        m.fell, m.final_torso_up, m.total_roll_deg
    );
}

#[test]
fn gainer_flash_executes_running_backflip_and_sticks_landing() {
    let prog = load_trick("gainer_flash");
    let sim = prog.simulate();
    let m = sim.metrics;
    println!("gainer_flash: {m:?}");
    assert_eq!(m.push_blocked_count, 0);
    assert!(m.air_time >= 0.45, "gainer air_time={:.2}", m.air_time);
    assert!(
        m.total_flip_deg <= -280.0,
        "gainer flip_deg={:.1}",
        m.total_flip_deg
    );
    assert!(
        m.landed_on_feet,
        "gainer did not stick landing (fell={}, torso_up={:.2}, flip={:.1})",
        m.fell, m.final_torso_up, m.total_flip_deg
    );
}

#[test]
fn auto_tune_recovers_mistuned_front_flip_to_stick_landing() {
    let mut bad = load_trick("webster");
    // Deliberately under-rotate and under-jump so it fails to land
    bad.phases[1].push.as_mut().unwrap().up = 4.0;
    bad.phases[1].push.as_mut().unwrap().flip = 4.6;
    let before = bad.simulate().metrics;
    let (tuned, after) = bad.auto_tune();
    println!("auto_tune before={before:?}\nafter={after:?}\ntuned:\n{}", tuned.to_text());
    assert!(
        after.landed_on_feet && after.total_flip_deg >= 290.0,
        "auto_tune should land cleanly (before_land={}, after={after:?})",
        before.landed_on_feet
    );
}

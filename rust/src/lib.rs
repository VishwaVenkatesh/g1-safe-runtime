//! Safety guard between a learned policy and the motors.
//! Same behaviour and same C ABI as `src/guard.cpp`.

pub const MAX_JOINTS: usize = 64;

pub const NONFINITE: u32 = 1;
pub const POSITION: u32 = 2;
pub const RATE: u32 = 4;
pub const TORQUE: u32 = 8;
pub const STALE: u32 = 16;
pub const TILT: u32 = 32;

pub const OK: i32 = 0;
pub const HOLD: i32 = 1;
pub const DAMP: i32 = 2;

#[repr(C)]
#[derive(Clone)]
pub struct Config {
    pub n: i32,
    pub dt: f64,
    pub q_min: [f64; MAX_JOINTS],
    pub q_max: [f64; MAX_JOINTS],
    pub tau_max: [f64; MAX_JOINTS],
    pub kp: [f64; MAX_JOINTS],
    pub kd: [f64; MAX_JOINTS],
    pub q_margin: f64,
    pub rate_max: f64,
    pub tau_fraction: f64,
    pub stale_after: f64,
    pub tilt_max: f64,
}

#[repr(C)]
#[derive(Clone)]
pub struct State {
    pub last: [f64; MAX_JOINTS],
    pub mode: i32,
    pub initialised: i32,
}

impl Default for State {
    fn default() -> Self {
        State { last: [0.0; MAX_JOINTS], mode: OK, initialised: 0 }
    }
}

/// `f64::clamp` panics if `lo > hi`; a control loop must not panic.
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Safe core. All slices must have at least `c.n` elements.
#[allow(clippy::too_many_arguments)]
pub fn step(
    c: &Config,
    s: &mut State,
    target: &[f64],
    q: &[f64],
    qd: &[f64],
    command_age: f64,
    tilt: f64,
    out: &mut [f64],
) -> u32 {
    let n = c.n as usize;
    let mut why = 0;
    if s.initialised == 0 {
        s.last[..n].copy_from_slice(&q[..n]);
        s.mode = OK;
        s.initialised = 1;
    }

    // `contains` is false for NaN, so a broken sensor value also counts as a fault.
    if !(0.0..=c.tilt_max).contains(&tilt.abs()) {
        s.mode = DAMP;
        why |= TILT;
    }
    let stale = !(f64::NEG_INFINITY..=c.stale_after).contains(&command_age);
    if stale {
        why |= STALE;
    }
    if s.mode != DAMP {
        s.mode = if stale { HOLD } else { OK };
    }

    for i in 0..n {
        if s.mode == DAMP {
            s.last[i] = q[i];
            out[i] = q[i];
            continue;
        }
        let mut t = if s.mode == HOLD { s.last[i] } else { target[i] };
        if !t.is_finite() {
            t = s.last[i];
            why |= NONFINITE;
        }

        let p = clamp(t, c.q_min[i] + c.q_margin, c.q_max[i] - c.q_margin);
        if p != t {
            why |= POSITION;
        }

        let max_step = c.rate_max * c.dt;
        let r = clamp(p, s.last[i] - max_step, s.last[i] + max_step);
        if r != p {
            why |= RATE;
        }

        let tau = c.tau_fraction * c.tau_max[i];
        let damp = c.kd[i] * qd[i];
        let u = clamp(r, q[i] + (damp - tau) / c.kp[i], q[i] + (damp + tau) / c.kp[i]);
        if u != r {
            why |= TORQUE;
        }
        s.last[i] = u;
        out[i] = u;
    }
    why
}

/// C entry point used by the C++ runtime.
///
/// # Safety
/// `c` and `s` must be valid, `c.n` must be in `0..=64`, and every array must hold `c.n` values.
/// `out` must not overlap the inputs.
#[no_mangle]
pub unsafe extern "C" fn g1_guard_step_rust(
    c: *const Config,
    s: *mut State,
    target: *const f64,
    q: *const f64,
    qd: *const f64,
    command_age: f64,
    tilt: f64,
    out: *mut f64,
) -> u32 {
    let c = &*c;
    let n = c.n as usize;
    step(
        c,
        &mut *s,
        std::slice::from_raw_parts(target, n),
        std::slice::from_raw_parts(q, n),
        std::slice::from_raw_parts(qd, n),
        command_age,
        tilt,
        std::slice::from_raw_parts_mut(out, n),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            n: 1,
            dt: 0.002,
            q_min: [-1.0; MAX_JOINTS],
            q_max: [1.0; MAX_JOINTS],
            tau_max: [50.0; MAX_JOINTS],
            kp: [100.0; MAX_JOINTS],
            kd: [2.0; MAX_JOINTS],
            q_margin: 0.05,
            rate_max: 10.0,
            tau_fraction: 0.9,
            stale_after: 0.05,
            tilt_max: 0.6,
        }
    }

    fn run(s: &mut State, target: f64, q: f64, qd: f64, age: f64, tilt: f64) -> (f64, u32) {
        let mut out = [0.0];
        let why = step(&config(), s, &[target], &[q], &[qd], age, tilt, &mut out);
        (out[0], why)
    }

    #[test]
    fn normal_command_passes_through() {
        assert_eq!(run(&mut State::default(), 0.01, 0.0, 0.0, 0.0, 0.0), (0.01, 0));
    }

    #[test]
    fn jump_is_rate_limited() {
        let (u, why) = run(&mut State::default(), 0.5, 0.0, 0.0, 0.0, 0.0);
        assert!((u - 0.02).abs() < 1e-12);
        assert_eq!(why, RATE);
    }

    #[test]
    fn target_stays_inside_joint_range() {
        let mut s = State::default();
        let mut u = 0.0;
        for _ in 0..1000 {
            u = run(&mut s, 5.0, u, 0.0, 0.0, 0.0).0;
        }
        assert!((u - 0.95).abs() < 1e-9);
    }

    #[test]
    fn torque_stays_inside_limit() {
        let mut s = State::default();
        let mut u = 0.0;
        for _ in 0..1000 {
            u = run(&mut s, 0.9, 0.0, -3.0, 0.0, 0.0).0; // joint is blocked at q = 0
        }
        let tau = 100.0 * u - 2.0 * -3.0;
        assert!(tau <= 45.0 + 1e-9);
    }

    #[test]
    fn nan_command_holds_last_target() {
        let mut s = State::default();
        run(&mut s, 0.01, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(run(&mut s, f64::NAN, 0.0, 0.0, 0.0, 0.0), (0.01, NONFINITE));
    }

    #[test]
    fn stale_command_holds_then_recovers() {
        let mut s = State::default();
        assert_eq!(run(&mut s, 0.01, 0.0, 0.0, 0.2, 0.0).1, STALE);
        assert_eq!(s.mode, HOLD);
        run(&mut s, 0.01, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(s.mode, OK);
    }

    #[test]
    fn tilt_latches_damping() {
        let mut s = State::default();
        run(&mut s, 0.0, 0.3, 0.0, 0.0, 1.0);
        assert_eq!(run(&mut s, 0.0, 0.3, 0.0, 0.0, 0.0).0, 0.3);
        assert_eq!(s.mode, DAMP);
    }

    #[test]
    fn nan_tilt_is_a_fault() {
        let mut s = State::default();
        run(&mut s, 0.0, 0.0, 0.0, 0.0, f64::NAN);
        assert_eq!(s.mode, DAMP);
    }
}

// Experiments with a trained walking policy. Prints CSV to stdout.
//   g1_experiments <model.mjb> <policy.bin> guard|force|compliance|sensors|timing|record [rate_limit] [first_seed]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "g1rt/compliance.h"
#include "g1rt/estimator.h"
#include "g1rt/guard.h"
#include "g1rt/observer.h"
#include "g1rt/policy.h"

using namespace g1rt;
using Step = decltype(&g1_guard_step_cpp);
constexpr int kPolicyEvery = 10;  // 500 Hz control loop, 50 Hz policy
constexpr int kRightArmDof = 28, kArmDofs = 7;
constexpr double kContactThreshold = 10.0;  // [N]
const double kPalm[3] = {0.08, 0, 0};

static double tilt_of(const mjData* d) { return std::acos(std::clamp(d->xmat[9 + 8], -1.0, 1.0)); }
static bool fallen(const mjData* d) { return d->qpos[2] < 0.45 || tilt_of(d) > 1.0; }

static G1GuardConfig make_config(const mjModel* m, double rate_max) {
  G1GuardConfig c{};
  c.n = m->nu;
  c.dt = m->opt.timestep;
  for (int i = 0; i < m->nu; ++i) {
    const int j = m->actuator_trnid[2 * i];
    c.q_min[i] = m->jnt_range[2 * j];
    c.q_max[i] = m->jnt_range[2 * j + 1];
    c.tau_max[i] = m->jnt_actfrcrange[2 * j + 1];
    c.kp[i] = m->actuator_gainprm[mjNGAIN * i];
    c.kd[i] = -m->actuator_biasprm[mjNBIAS * i + 2];
  }
  c.q_margin = 0.02;
  c.rate_max = rate_max;
  c.tau_fraction = 0.95;
  c.stale_after = 0.06;
  c.tilt_max = 0.8;
  return c;
}

static void start(const mjModel* m, mjData* d, WalkingPolicy& policy, std::mt19937& rng) {
  std::uniform_real_distribution<double> u(0, 1);
  mj_resetDataKeyframe(m, d, mj_name2id(m, mjOBJ_KEY, "knees_bent"));
  for (int i = 0; i < m->nu; ++i) d->qpos[7 + i] *= 0.8 + 0.4 * u(rng);
  mj_forward(m, d);
  policy.reset(1.25 + 0.25 * u(rng));
}

// ---------------------------------------------------------------- guard experiment
static void guard_experiment(const mjModel* m, mjData* d, WalkingPolicy& policy, double rate, unsigned first) {
  std::puts("fault,guard,seed,fell,distance_m,over_torque_pct,changed_pct,nonfinite_commands");
  const std::pair<const char*, Step> guards[] = {{"off", nullptr}, {"cpp", g1_guard_step_cpp}, {"rust", g1_guard_step_rust}};
  const G1GuardConfig c = make_config(m, rate);
  const int n = m->nu, steps = int(10.0 / m->opt.timestep);
  for (const std::string fault : {"none", "nan", "spike", "long_spike", "noise", "frozen"})
    for (auto& [name, step] : guards)
      for (unsigned seed = first; seed < first + 50; ++seed) {
        std::mt19937 rng(seed), fault_rng(seed + 100000);  // same noise with and without the guard
        std::uniform_real_distribution<double> u(0, 1);
        std::normal_distribution<double> gauss(0, 1);
        start(m, d, policy, rng);
        G1GuardState s{};
        double target[G1_MAX_JOINTS], sent[G1_MAX_JOINTS], out[G1_MAX_JOINTS];
        const int phase = int(u(fault_rng) * 25);
        long bad_tau = 0, changed = 0, nonfinite = 0, total = 0;
        double age = 0;
        bool fell = false;
        for (int k = 0; k < steps && !fell; ++k) {
          if (k % kPolicyEvery == 0) {
            policy.observe(m, d, &rng);
            policy.act(target);
            const int tick = k / kPolicyEvery + phase;
            const bool active = d->time > 2.0 && d->time < 8.0;
            const bool freeze = active && fault == "frozen" && tick % 50 < 10;  // 0.2 s gap every second
            if (!freeze) { std::memcpy(sent, target, n * sizeof(double)); age = 0; }
            auto wild = [&] { for (int i = 0; i < n; ++i) sent[i] = c.q_min[i] + u(fault_rng) * (c.q_max[i] - c.q_min[i]); };
            if (active && fault == "spike" && tick % 25 == 0) wild();
            if (active && fault == "long_spike" && tick % 50 < 5) wild();
            if (active && fault == "nan" && tick % 25 == 0) sent[int(u(fault_rng) * n)] = NAN;
            if (active && fault == "noise") for (int i = 0; i < n; ++i) sent[i] += 0.15 * gauss(fault_rng);
          } else {
            age += c.dt;
          }
          if (step) { changed += step(&c, &s, sent, d->qpos + 7, d->qvel + 6, age, tilt_of(d), out) != 0; }
          else std::memcpy(out, sent, n * sizeof(double));
          for (int i = 0; i < n; ++i) {
            if (!std::isfinite(out[i])) { ++nonfinite; out[i] = 0; }  // MuJoCo would zero it too
            const double in_range = std::clamp(out[i], c.q_min[i], c.q_max[i]);
            bad_tau += std::fabs(c.kp[i] * (in_range - d->qpos[7 + i])) > c.tau_max[i];
            d->ctrl[i] = out[i];
          }
          ++total;
          mj_step(m, d);
          fell = fallen(d);
        }
        std::printf("%s,%s,%u,%d,%.3f,%.4f,%.3f,%ld\n", fault.c_str(), name, seed, fell,
                    std::hypot(d->qpos[0], d->qpos[1]), 100.0 * bad_tau / (double(total) * n), 100.0 * changed / total, nonfinite);
      }
}

// ---------------------------------------------------------------- force experiment
static void force_experiment(const mjModel* m, mjData* d, WalkingPolicy& policy) {
  std::puts("model,push_N,seed,mean_error_N,angle_error_deg,detect_ms,max_force_without_push_N,fell");
  const int hand = mj_name2id(m, mjOBJ_BODY, "right_wrist_yaw_link");
  for (const std::string kind : {"exact", "mismatch"})
    for (double push : {10.0, 20.0, 30.0})
      for (unsigned seed = 0; seed < 30; ++seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> unit(-1, 1);
        std::normal_distribution<double> gauss(0, 1);
        const bool noisy = kind == "mismatch";
        mjModel* nominal = mj_copyModel(nullptr, m);
        if (noisy)  // the estimator believes link masses that are up to 5% wrong
          for (int b = 1; b < m->nbody; ++b) {
            const double k = 1 + 0.05 * unit(rng);
            nominal->body_mass[b] *= k;
            for (int a = 0; a < 3; ++a) nominal->body_inertia[3 * b + a] *= k;
          }
        double dir[3] = {gauss(rng), gauss(rng), gauss(rng)};
        mju_normalize3(dir);
        start(m, d, policy, rng);
        MomentumObserver obs(nominal, 30.0, hand, kPalm, kRightArmDof, kArmDofs);
        std::vector<double> qpos(m->nq), qvel(m->nv), tau(m->nv);
        double err = 0, free_max = 0, sum[3] = {0, 0, 0}, detect = -1;
        int count = 0;
        bool fell = false;
        for (int k = 0; k < int(6.0 / m->opt.timestep) && !fell; ++k) {
          if (k % kPolicyEvery == 0) { policy.observe(m, d, &rng); policy.act(d->ctrl); }
          const bool pushing = d->time >= 4.0 && d->time < 5.0;
          mju_zero(d->qfrc_applied, m->nv);
          if (pushing) {
            double f[3], p[3];
            const double zero[3] = {0, 0, 0};
            mju_scl3(f, dir, push);
            mju_mulMatVec3(p, d->xmat + 9 * hand, kPalm);
            mju_addTo3(p, d->xpos + 3 * hand);
            mj_applyFT(m, d, f, zero, p, hand, d->qfrc_applied);
          }
          mju_copy(qpos.data(), d->qpos, m->nq);
          mju_copy(qvel.data(), d->qvel, m->nv);
          mj_step(m, d);
          for (int i = 0; i < m->nv; ++i) tau[i] = d->qfrc_actuator[i];
          if (noisy)
            for (int i = 6; i < m->nv; ++i) {
              tau[i] += 0.1 * gauss(rng);    // [Nm]
              qvel[i] += 0.01 * gauss(rng);  // [rad/s]
            }
          obs.update(qpos.data(), qvel.data(), tau.data());
          const double* f = obs.force();
          if (d->time > 2.0 && d->time < 4.0) free_max = std::max(free_max, mju_norm3(f));
          if (pushing && detect < 0 && mju_norm3(f) > kContactThreshold) detect = 1000 * (d->time - 4.0);
          if (d->time > 4.3 && d->time < 5.0) {
            double e[3], truth[3];
            mju_scl3(truth, dir, push);
            mju_sub3(e, f, truth);
            err += mju_norm3(e);
            mju_addTo3(sum, f);
            ++count;
          }
          fell = fallen(d);
        }
        mju_normalize3(sum);
        const double angle = std::acos(std::clamp(mju_dot3(sum, dir), -1.0, 1.0)) * 180 / mjPI;
        std::printf("%s,%.0f,%u,%.3f,%.2f,%.0f,%.3f,%d\n", kind.c_str(), push, seed, count ? err / count : NAN, angle, detect, free_max, fell);
        mj_deleteModel(nominal);
      }
}

// ---------------------------------------------------------------- compliance experiment
// Same pushes with and without the two reactions. The guard is active in all runs.
static void compliance_experiment(const mjModel* m, mjData* d, WalkingPolicy& policy, double rate, unsigned first) {
  std::puts("push_N,arm_gain,step_gain,seed,fell,arm_motion_deg,distance_m");
  const int hand = mj_name2id(m, mjOBJ_BODY, "right_wrist_yaw_link");
  const G1GuardConfig c = make_config(m, rate);
  const float wanted[2] = {policy.command[0], policy.command[1]};
  const std::pair<double, double> modes[] = {{0, 0}, {2, 0}, {0, 0.04}, {2, 0.04}};
  for (double push : {0.0, 10.0, 20.0, 30.0})
    for (auto [gain, step_gain] : modes)
      for (unsigned seed = first; seed < first + 200; ++seed) {
        std::mt19937 rng(seed), push_rng(seed + 200000);
        std::normal_distribution<double> gauss(0, 1);
        double dir[3] = {gauss(push_rng), gauss(push_rng), gauss(push_rng)};
        mju_normalize3(dir);
        start(m, d, policy, rng);
        MomentumObserver obs(m, 30.0, hand, kPalm, kRightArmDof, kArmDofs);
        ArmCompliance soft(gain, m->opt.timestep);
        StepAgainstPush stepping(step_gain, m->opt.timestep);
        G1GuardState s{};
        double target[G1_MAX_JOINTS], command[G1_MAX_JOINTS], before[4] = {0, 0, 0, 0}, moved = 0;
        std::vector<double> qpos(m->nq), qvel(m->nv);
        bool fell = false;
        const int arm = kRightArmDof - 6;
        for (int k = 0; k < int(8.0 / m->opt.timestep) && !fell; ++k) {
          stepping.update(obs.force(), d->xmat + 9);
          if (k % kPolicyEvery == 0) {
            stepping.command(wanted, policy.command);
            policy.observe(m, d, &rng);
            policy.act(target);
          }
          std::memcpy(command, target, m->nu * sizeof(double));
          soft.apply(&obs.residual()[kRightArmDof], &c.kp[arm], mju_norm3(obs.force()), command + arm);
          g1_guard_step_cpp(&c, &s, command, d->qpos + 7, d->qvel + 6, 0.0, tilt_of(d), d->ctrl);
          mju_zero(d->qfrc_applied, m->nv);
          if (d->time >= 4.0 && d->time < 5.0) {
            double f[3], p[3];
            const double zero[3] = {0, 0, 0};
            mju_scl3(f, dir, push);
            mju_mulMatVec3(p, d->xmat + 9 * hand, kPalm);
            mju_addTo3(p, d->xpos + 3 * hand);
            mj_applyFT(m, d, f, zero, p, hand, d->qfrc_applied);
            for (int i = 0; i < 4; ++i) moved = std::max(moved, std::fabs(d->qpos[7 + arm + i] - before[i]));
          } else if (d->time < 4.0) {
            for (int i = 0; i < 4; ++i) before[i] = d->qpos[7 + arm + i];
          }
          mju_copy(qpos.data(), d->qpos, m->nq);
          mju_copy(qvel.data(), d->qvel, m->nv);
          mj_step(m, d);
          obs.update(qpos.data(), qvel.data(), d->qfrc_actuator);
          fell = fallen(d);
        }
        std::printf("%.0f,%.0f,%.2f,%u,%d,%.2f,%.3f\n", push, gain, step_gain, seed, fell, moved * 180 / mjPI, std::hypot(d->qpos[0], d->qpos[1]));
      }
  std::copy(wanted, wanted + 2, policy.command);
}

// ---------------------------------------------------------------- sensors experiment
// The full stack (policy, force estimate, push reaction, guard) with the simulator's perfect state,
// and with only noisy sensors plus the base estimator.
static void sensors_experiment(const mjModel* m, mjData* d, WalkingPolicy& policy, double rate, unsigned first) {
  std::puts("test,state,seed,fell,velocity_error_mps,tilt_error_deg,distance_m");
  const int hand = mj_name2id(m, mjOBJ_BODY, "right_wrist_yaw_link");
  const int gyro = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "gyro_pelvis")];
  const int accel = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "accelerometer_pelvis")];
  const int linvel = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "local_linvel_pelvis")];
  const G1GuardConfig c = make_config(m, rate);
  const int n = m->nu, arm = kRightArmDof - 6;
  const float wanted[2] = {policy.command[0], policy.command[1]};
  for (const std::string test : {"walk", "spike", "push_20N"})
    for (const std::string state : {"perfect", "estimated"})
      for (unsigned seed = first; seed < first + 200; ++seed) {
        const bool real = state == "estimated";
        std::mt19937 rng(seed), fault_rng(seed + 100000), noise(seed + 300000);
        std::uniform_real_distribution<double> u(0, 1);
        std::normal_distribution<double> gauss(0, 1);
        double dir[3] = {gauss(fault_rng), gauss(fault_rng), gauss(fault_rng)}, gyro_bias[3], accel_bias[3];
        mju_normalize3(dir);
        for (int i = 0; i < 3; ++i) { gyro_bias[i] = 0.01 * gauss(noise); accel_bias[i] = 0.05 * gauss(noise); }
        start(m, d, policy, rng);
        Sensors s;
        s.q.resize(n);
        s.qd.resize(n);
        auto measure = [&] {
          for (int i = 0; i < 3; ++i) {
            s.gyro[i] = d->sensordata[gyro + i] + gyro_bias[i] + 0.02 * gauss(noise);
            s.accel[i] = d->sensordata[accel + i] + accel_bias[i] + 0.1 * gauss(noise);
          }
          for (int i = 0; i < n; ++i) {
            s.q[i] = d->qpos[7 + i] + 0.002 * gauss(noise);
            s.qd[i] = d->qvel[6 + i] + 0.1 * gauss(noise);
          }
        };
        BaseEstimator estimator(m);
        // One second of standing still: the average of 500 noisy readings.
        for (int i = 0; i < 3; ++i) {
          s.gyro[i] = gyro_bias[i] + 0.02 * gauss(noise) / std::sqrt(500.0);
          s.accel[i] = (i == 2 ? 9.81 : 0.0) + accel_bias[i] + 0.1 * gauss(noise) / std::sqrt(500.0);
        }
        for (int i = 0; i < n; ++i) { s.q[i] = d->qpos[7 + i]; s.qd[i] = 0; }
        estimator.reset(s);
        MomentumObserver obs(m, 30.0, hand, kPalm, kRightArmDof, kArmDofs);
        ArmCompliance soft(2.0, m->opt.timestep);
        StepAgainstPush stepping(0.04, m->opt.timestep);
        G1GuardState g{};
        double target[G1_MAX_JOINTS], command[G1_MAX_JOINTS], v_err = 0, tilt_err = 0;
        std::vector<double> tau(m->nv);
        long count = 0;
        bool fell = false;
        for (int k = 0; k < int(10.0 / m->opt.timestep) && !fell; ++k) {
          const mjData* b = real ? estimator.belief() : d;  // what the controller gets to see
          stepping.update(obs.force(), b->xmat + 9);
          if (k % kPolicyEvery == 0) {
            stepping.command(wanted, policy.command);
            policy.observe(m, b, real ? nullptr : &rng);
            policy.act(target);
            if (test == "spike" && d->time > 2.0 && d->time < 8.0 && (k / kPolicyEvery) % 25 == 0)
              for (int i = 0; i < n; ++i) target[i] = c.q_min[i] + u(fault_rng) * (c.q_max[i] - c.q_min[i]);
          }
          std::memcpy(command, target, n * sizeof(double));
          soft.apply(&obs.residual()[kRightArmDof], &c.kp[arm], mju_norm3(obs.force()), command + arm);
          g1_guard_step_cpp(&c, &g, command, b->qpos + 7, b->qvel + 6, 0.0, tilt_of(b), d->ctrl);
          mju_zero(d->qfrc_applied, m->nv);
          if (test == "push_20N" && d->time >= 4.0 && d->time < 5.0) {
            double f[3], p[3];
            const double zero[3] = {0, 0, 0};
            mju_scl3(f, dir, 20.0);
            mju_mulMatVec3(p, d->xmat + 9 * hand, kPalm);
            mju_addTo3(p, d->xpos + 3 * hand);
            mj_applyFT(m, d, f, zero, p, hand, d->qfrc_applied);
          }
          mj_step(m, d);
          for (int i = 0; i < m->nv; ++i) tau[i] = d->qfrc_actuator[i] + (real && i >= 6 ? 0.1 * gauss(noise) : 0.0);
          if (real) { measure(); estimator.update(s); }
          obs.update(b->qpos, b->qvel, tau.data());
          fell = fallen(d);
          if (real && !fell) {
            double e[3];
            mju_sub3(e, b->sensordata + linvel, d->sensordata + linvel);
            v_err += mju_dot3(e, e);
            tilt_err += std::acos(std::clamp(b->xmat[15] * d->xmat[15] + b->xmat[16] * d->xmat[16] + b->xmat[17] * d->xmat[17], -1.0, 1.0));
            ++count;
          }
        }
        std::printf("%s,%s,%u,%d,%.4f,%.3f,%.3f\n", test.c_str(), state.c_str(), seed, fell, count ? std::sqrt(v_err / count) : 0.0,
                    count ? tilt_err / count * 180 / mjPI : 0.0, std::hypot(d->qpos[0], d->qpos[1]));
      }
  std::copy(wanted, wanted + 2, policy.command);
}

// ---------------------------------------------------------------- timing experiment
static void timing_experiment(const mjModel* m, mjData* d, WalkingPolicy& policy, double rate) {
  std::puts("guard,p50_us,p99_us,p999_us,max_us,over_2ms,cycles");
  for (auto& [name, step] : {std::pair<const char*, Step>{"cpp", g1_guard_step_cpp}, {"rust", g1_guard_step_rust}}) {
    std::mt19937 rng(0);
    start(m, d, policy, rng);
    const G1GuardConfig c = make_config(m, rate);
    G1GuardState s{};
    MomentumObserver obs(m, 30.0, mj_name2id(m, mjOBJ_BODY, "right_wrist_yaw_link"), kPalm, kRightArmDof, kArmDofs);
    double target[G1_MAX_JOINTS];
    Sensors sensors{};
    sensors.q.resize(m->nu);
    sensors.qd.resize(m->nu);
    sensors.accel[2] = 9.81;
    BaseEstimator estimator(m);
    const int gyro = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "gyro_pelvis")];
    const int accel = m->sensor_adr[mj_name2id(m, mjOBJ_SENSOR, "accelerometer_pelvis")];
    auto measure = [&] {
      mju_copy3(sensors.gyro, d->sensordata + gyro);
      mju_copy3(sensors.accel, d->sensordata + accel);
      std::copy(d->qpos + 7, d->qpos + 7 + m->nu, sensors.q.begin());
      std::copy(d->qvel + 6, d->qvel + 6 + m->nu, sensors.qd.begin());
    };
    std::copy(d->qpos + 7, d->qpos + 7 + m->nu, sensors.q.begin());
    estimator.reset(sensors);
    std::vector<double> us(50000);
    for (size_t k = 0; k < us.size(); ++k) {
      if (fallen(d)) throw std::runtime_error("the robot fell during the timing run");
      if (k > 0) measure();
      const auto t0 = std::chrono::steady_clock::now();
      if (k > 0) estimator.update(sensors);
      const mjData* b = estimator.belief();
      if (k % kPolicyEvery == 0) { policy.observe(m, b, nullptr); policy.act(target); }
      obs.update(b->qpos, b->qvel, d->qfrc_actuator);
      step(&c, &s, target, b->qpos + 7, b->qvel + 6, 0.0, tilt_of(b), d->ctrl);
      us[k] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      mj_step(m, d);  // the simulator is not part of the control cost
    }
    std::sort(us.begin(), us.end());
    const size_t n = us.size();
    std::printf("%s,%.1f,%.1f,%.1f,%.1f,%ld,%zu\n", name, us[n / 2], us[n * 99 / 100], us[n * 999 / 1000], us.back(),
                long(us.end() - std::lower_bound(us.begin(), us.end(), 2000.0)), n);
  }
}

// ---------------------------------------------------------------- poses for the README video
static void record(const mjModel* m, mjData* d, WalkingPolicy& policy, double rate, unsigned seed) {
  const G1GuardConfig c = make_config(m, rate);
  for (Step step : {Step(nullptr), Step(g1_guard_step_cpp)}) {
    std::mt19937 rng(seed), fault_rng(seed + 100000);
    std::uniform_real_distribution<double> u(0, 1);
    start(m, d, policy, rng);
    G1GuardState s{};
    double target[G1_MAX_JOINTS];
    for (int k = 0; k < int(7.0 / m->opt.timestep); ++k) {
      if (k % kPolicyEvery == 0) {
        policy.observe(m, d, &rng);
        policy.act(target);
        if (d->time > 2.0 && (k / kPolicyEvery) % 25 == 0)
          for (int i = 0; i < c.n; ++i) target[i] = c.q_min[i] + u(fault_rng) * (c.q_max[i] - c.q_min[i]);
      }
      if (step) step(&c, &s, target, d->qpos + 7, d->qvel + 6, 0.0, tilt_of(d), d->ctrl);
      else std::memcpy(d->ctrl, target, c.n * sizeof(double));
      if (!fallen(d)) mj_step(m, d);  // only the feet touch the floor in this model, so stop at a fall
      if (k % 25 == 0) {
        std::printf("%d", step != nullptr);
        for (int i = 0; i < m->nq; ++i) std::printf(",%.5f", d->qpos[i]);
        std::puts("");
      }
    }
  }
}

int main(int argc, char** argv) try {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <model.mjb> <policy.bin> guard|force|compliance|sensors|timing|record [rate_limit] [first_seed]\n", argv[0]);
    return 2;
  }
  mjModel* m = mj_loadModel(argv[1], nullptr);
  if (!m) throw std::runtime_error(std::string("cannot load ") + argv[1]);
  mjData* d = mj_makeData(m);
  WalkingPolicy policy(m, argv[2]);
  const std::string mode = argv[3];
  const double rate = argc > 4 ? std::stod(argv[4]) : 20.0;
  const unsigned first = argc > 5 ? unsigned(std::stoul(argv[5])) : 0;
  if (mode == "guard") guard_experiment(m, d, policy, rate, first);
  else if (mode == "force") force_experiment(m, d, policy);
  else if (mode == "compliance") compliance_experiment(m, d, policy, rate, first);
  else if (mode == "sensors") sensors_experiment(m, d, policy, rate, first);
  else if (mode == "timing") timing_experiment(m, d, policy, rate);
  else if (mode == "record") record(m, d, policy, rate, first);
  else throw std::runtime_error("unknown experiment: " + mode);
  mj_deleteData(d);
  mj_deleteModel(m);
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}

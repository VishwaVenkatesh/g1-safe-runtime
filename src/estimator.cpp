#include "g1rt/estimator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace g1rt {

// Corners of the sole in the ankle frame [m].
constexpr double kSole[4][3] = {{-0.05, 0.03, -0.037}, {-0.05, -0.03, -0.037}, {0.13, 0.03, -0.037}, {0.13, -0.03, -0.037}};
constexpr double kTiltGain = 0.1;  // pull towards the accelerometer [1/s]
constexpr double kLegNoise = 0.3;  // [m/s]
constexpr double kAccNoise = 0.5;  // [m/s^1.5]

constexpr double kGate = 0.3;  // speed at which a foot stops counting as standing [m/s]

static int need(const mjModel* m, int type, const char* name) {
  const int id = mj_name2id(m, type, name);
  if (id < 0) throw std::runtime_error(std::string("model has no ") + name);
  return id;
}

BaseEstimator::BaseEstimator(const mjModel* m)
    : m_(m), d_(mj_makeData(m)), imu_(need(m, mjOBJ_SITE, "imu_in_pelvis")),
      foot_{need(m, mjOBJ_SITE, "left_foot"), need(m, mjOBJ_SITE, "right_foot")},
      linvel_(m->sensor_adr[need(m, mjOBJ_SENSOR, "local_linvel_pelvis")]),
      gyro_(m->sensor_adr[need(m, mjOBJ_SENSOR, "gyro_pelvis")]),
      quat_{1, 0, 0, 0}, v_{0, 0, 0}, P_{0.01, 0.01, 0.01}, gyro_offset_{0, 0, 0}, jac_imu_(3 * m->nv), jac_foot_(3 * m->nv) {}

BaseEstimator::~BaseEstimator() { mj_deleteData(d_); }

void BaseEstimator::reset(const Sensors& s) {
  // Standing still, the accelerometer points up. Heading cannot be sensed, so it starts at 0.
  double up[3] = {s.accel[0], s.accel[1], s.accel[2]};
  mju_normalize3(up);
  const double z[3] = {0, 0, 1};
  double axis[3];
  mju_cross(axis, up, z);
  const double angle = std::atan2(mju_normalize3(axis), up[2]);
  mju_axisAngle2Quat(quat_, axis, angle);
  mju_copy3(gyro_offset_, s.gyro);
  mju_zero3(v_);
  std::fill(P_, P_ + 3, 0.01);
  write_belief(s);
}

void BaseEstimator::write_belief(const Sensors& s) {
  mju_zero3(d_->qpos);
  mju_copy4(d_->qpos + 3, quat_);
  std::copy(s.q.begin(), s.q.end(), d_->qpos + 7);
  mju_zero3(d_->qvel);
  mju_sub3(d_->qvel + 3, s.gyro, gyro_offset_);
  std::copy(s.qd.begin(), s.qd.end(), d_->qvel + 6);
  mj_kinematics(m_, d_);
  mj_comPos(m_, d_);
}

void BaseEstimator::update(const Sensors& s) {
  const double dt = m_->opt.timestep;

  // 1. Tilt: integrate the gyro, and pull slowly towards "accelerometer points up".
  double w[3];
  mju_sub3(w, s.gyro, gyro_offset_);
  double a[3] = {s.accel[0], s.accel[1], s.accel[2]};
  const double size = mju_normalize3(a), z[3] = {0, 0, 1};
  double conj[4], up[3], fix[3];
  mju_negQuat(conj, quat_);
  mju_rotVecQuat(up, z, conj);  // where "up" should be in the IMU frame
  mju_cross(fix, a, up);
  // Trust the accelerometer less when the robot itself is accelerating.
  const double trust = std::exp(-std::pow((size - 9.81) / 1.0, 2));
  mju_addToScl3(w, fix, kTiltGain * trust);
  mju_quatIntegrate(quat_, w, dt);
  mju_normalize4(quat_);
  write_belief(s);

  // 2. Predict the velocity from the accelerometer.
  double acc[3];
  mju_rotVecQuat(acc, s.accel, quat_);
  acc[2] -= 9.81;
  for (int i = 0; i < 3; ++i) {
    v_[i] += acc[i] * dt;
    P_[i] += kAccNoise * kAccNoise * dt;
  }

  // 3. Correct it with the legs: the part of a foot that is on the ground does not move, so the
  //    body moves opposite to how that point moves relative to it. Feet roll from heel to toe,
  //    so the lowest corner of each sole is used. The lower foot is trusted more.
  mj_jacSite(m_, d_, jac_imu_.data(), nullptr, imu_);
  double contact[2][3], lowest = mjMAXVAL;
  for (int k = 0; k < 2; ++k) {
    contact[k][2] = mjMAXVAL;
    for (const auto& corner : kSole) {
      double p[3];
      mju_mulMatVec3(p, d_->site_xmat + 9 * foot_[k], corner);
      mju_addTo3(p, d_->site_xpos + 3 * foot_[k]);
      if (p[2] < contact[k][2]) mju_copy3(contact[k], p);
    }
    lowest = std::min(lowest, contact[k][2]);
  }
  for (int k = 0; k < 2; ++k) {
    mj_jac(m_, d_, jac_foot_.data(), nullptr, contact[k], m_->site_bodyid[foot_[k]]);
    double error[3] = {-v_[0], -v_[1], -v_[2]};
    for (int i = 0; i < 3; ++i)
      for (int j = 3; j < m_->nv; ++j) error[i] -= (jac_foot_[i * m_->nv + j] - jac_imu_[i * m_->nv + j]) * d_->qvel[j];
    // Trust a foot less when it is higher than the other one, or disagrees strongly with the
    // current estimate (a swinging foot moves at 1-3 m/s, a standing foot hardly at all).
    double sigma = kLegNoise * std::exp(std::min((contact[k][2] - lowest) / 0.01, 5.0));  // [m/s]
    sigma *= 1 + std::pow(mju_norm3(error) / kGate, 2);
    for (int i = 0; i < 3; ++i) {
      const double K = P_[i] / (P_[i] + sigma * sigma);
      v_[i] += K * error[i];
      P_[i] *= 1 - K;
    }
  }

  // 4. Fill in the velocity: at the IMU for the policy, at the pelvis origin for the dynamics.
  mju_negQuat(conj, quat_);
  mju_rotVecQuat(d_->sensordata + linvel_, v_, conj);
  mju_copy3(d_->sensordata + gyro_, d_->qvel + 3);
  for (int i = 0; i < 3; ++i) {
    double from_rotation = 0;
    for (int j = 3; j < 6; ++j) from_rotation += jac_imu_[i * m_->nv + j] * d_->qvel[j];
    d_->qvel[i] = v_[i] - from_rotation;
  }
}

}  // namespace g1rt

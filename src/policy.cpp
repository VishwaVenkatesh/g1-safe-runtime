#include "g1rt/policy.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace g1rt {

template <class T>
static void read(std::ifstream& f, T* p, size_t n) {
  f.read(reinterpret_cast<char*>(p), std::streamsize(n * sizeof(T)));
  if (!f) throw std::runtime_error("policy file is missing or truncated");
}

Mlp::Mlp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  char magic[4];
  int32_t n = 0, count = 0;
  read(f, magic, 4);
  if (std::memcmp(magic, "G1P1", 4)) throw std::runtime_error("not a policy file: " + path);
  read(f, &n, 1);
  read(f, &count, 1);
  if (n <= 0 || n > 4096 || count <= 0 || count > 16) throw std::runtime_error("bad policy header");
  mean_.resize(n);
  std_.resize(n);
  read(f, mean_.data(), n);
  read(f, std_.data(), n);
  int prev = n, widest = n;
  for (int i = 0; i < count; ++i) {
    int32_t shape[2];
    read(f, shape, 2);
    if (shape[0] != prev || shape[1] <= 0 || shape[1] > 4096) throw std::runtime_error("bad layer shape");
    Layer l{shape[0], shape[1], {}, {}};
    l.w.resize(size_t(l.in) * l.out);
    l.b.resize(l.out);
    read(f, l.w.data(), l.w.size());
    read(f, l.b.data(), l.b.size());
    prev = l.out;
    widest = std::max(widest, prev);
    layers_.push_back(std::move(l));
  }
  x_.resize(widest);
  y_.resize(widest);
}

void Mlp::forward(const float* obs, float* action) {
  for (size_t i = 0; i < mean_.size(); ++i) x_[i] = (obs[i] - mean_[i]) / std_[i];
  for (size_t k = 0; k < layers_.size(); ++k) {
    const Layer& l = layers_[k];
    for (int r = 0; r < l.out; ++r) {
      const float* w = &l.w[size_t(r) * l.in];
      float s = l.b[r];
      for (int c = 0; c < l.in; ++c) s += w[c] * x_[c];
      y_[r] = k + 1 < layers_.size() ? s / (1.0f + std::exp(-s)) : s;  // swish
    }
    std::swap(x_, y_);
  }
  for (int i = 0; i < outputs(); ++i) action[i] = std::tanh(x_[i]);
}

static int find(const mjModel* m, int type, const char* name) {
  const int id = mj_name2id(m, type, name);
  if (id < 0) throw std::runtime_error(std::string("model has no ") + name);
  return id;
}

WalkingPolicy::WalkingPolicy(const mjModel* m, const std::string& path)
    : net_(path), pelvis_(find(m, mjOBJ_SITE, "imu_in_pelvis")), palm_(find(m, mjOBJ_SITE, "right_palm")),
      linvel_(m->sensor_adr[find(m, mjOBJ_SENSOR, "local_linvel_pelvis")]),
      gyro_(m->sensor_adr[find(m, mjOBJ_SENSOR, "gyro_pelvis")]),
      default_pose_(m->nu), obs_(net_.inputs()), action_(m->nu) {
  if (net_.outputs() != m->nu || net_.inputs() != 22 + 3 * m->nu) throw std::runtime_error("policy does not fit this robot");
  const int key = find(m, mjOBJ_KEY, "knees_bent");
  for (int i = 0; i < m->nu; ++i) default_pose_[i] = m->key_qpos[key * m->nq + 7 + i];
  reset(1.375);
}

void WalkingPolicy::reset(double gait_hz) {
  phase_[0] = 0;
  phase_[1] = mjPI;
  phase_step_ = 2 * mjPI * 0.02 * gait_hz;
  std::fill(action_.begin(), action_.end(), 0.0f);
}

void WalkingPolicy::observe(const mjModel* m, const mjData* d, std::mt19937* rng) {
  std::uniform_real_distribution<double> u(-1, 1);
  auto noise = [&](double scale) { return rng ? scale * u(*rng) : 0.0; };
  const double* R = d->site_xmat + 9 * pelvis_;
  float* o = obs_.data();
  for (int i = 0; i < 3; ++i) *o++ = float(d->sensordata[linvel_ + i] + noise(0.1));
  for (int i = 0; i < 3; ++i) *o++ = float(d->sensordata[gyro_ + i] + noise(0.2));
  for (int i = 0; i < 3; ++i) *o++ = float(-R[6 + i] + noise(0.05));  // gravity direction in the pelvis frame
  for (float c : command) *o++ = c;
  for (int i = 0; i < m->nu; ++i) *o++ = float(d->qpos[7 + i] + noise(0.03) - default_pose_[i]);
  for (int i = 0; i < m->nu; ++i) *o++ = float(d->qvel[6 + i] + noise(1.5));
  for (int i = 0; i < m->nu; ++i) *o++ = action_[i];
  for (double p : phase_) *o++ = float(std::cos(p));
  for (double p : phase_) *o++ = float(std::sin(p));
  for (float t : hand_target) *o++ = t;
  double rel[3], local[3];
  mju_sub3(rel, d->site_xpos + 3 * palm_, d->site_xpos + 3 * pelvis_);
  mju_mulMatTVec3(local, R, rel);
  for (int i = 0; i < 3; ++i) *o++ = float(local[i] - hand_target[i]);
}

void WalkingPolicy::act(double* target) {
  net_.forward(obs_.data(), action_.data());
  for (size_t i = 0; i < action_.size(); ++i) target[i] = default_pose_[i] + 0.5 * action_[i];
  for (double& p : phase_) p = std::fmod(p + phase_step_ + mjPI, 2 * mjPI) - mjPI;
}

}  // namespace g1rt

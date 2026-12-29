// 1) C++ and Rust guards agree  2) guard output is always safe
// 3) observer recovers a known force  4) policy and estimator do not allocate memory
// 5) the C++ policy gives the same actions as Brax
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <vector>
#include "g1rt/guard.h"
#include "g1rt/observer.h"
#include "g1rt/policy.h"

static long g_allocs = 0;
void* operator new(std::size_t n) { ++g_allocs; if (void* p = std::malloc(n)) return p; throw std::bad_alloc(); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

#define CHECK(x) do { if (!(x)) { std::printf("FAILED %s:%d  %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

static int test_parity_and_safety() {
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(-1, 1);
  G1GuardConfig c{};
  c.n = 29; c.dt = 0.002; c.q_margin = 0.02; c.rate_max = 6; c.tau_fraction = 0.9;
  c.stale_after = 0.06; c.tilt_max = 0.7;
  for (int i = 0; i < c.n; ++i) {
    c.q_min[i] = -2 + u(rng); c.q_max[i] = 2 + u(rng);
    c.tau_max[i] = 50 + 40 * u(rng); c.kp[i] = 100 + 50 * u(rng); c.kd[i] = 5 + 3 * u(rng);
  }
  G1GuardState a{}, b{};
  double t[64], q[64], v[64], x[64], y[64];
  for (int k = 0; k < 200000; ++k) {
    if (k % 100 == 0) a = b = G1GuardState{};
    for (int i = 0; i < c.n; ++i) { t[i] = 4 * u(rng); q[i] = 2 * u(rng); v[i] = 10 * u(rng); }
    if (k % 7 == 0) t[k % c.n] = NAN;
    if (k % 11 == 0) t[k % c.n] = INFINITY;
    const double age = k % 13 == 0 ? 0.1 : 0.0;
    const double tilt = k % 97 == 0 ? (k % 2 ? 1.0 : NAN) : 0.1;
    const uint32_t ra = g1_guard_step_cpp(&c, &a, t, q, v, age, tilt, x);
    const uint32_t rb = g1_guard_step_rust(&c, &b, t, q, v, age, tilt, y);
    CHECK(ra == rb && a.mode == b.mode);
    for (int i = 0; i < c.n; ++i) {
      CHECK(x[i] == y[i]);
      CHECK(std::isfinite(x[i]));
      if (a.mode != G1_DAMP)
        CHECK(std::fabs(c.kp[i] * (x[i] - q[i]) - c.kd[i] * v[i]) <= c.tau_fraction * c.tau_max[i] + 1e-6);
    }
  }
  return 0;
}

static int test_observer(const char* scene) {
  mjModel* m = mj_loadModel(scene, nullptr);
  CHECK(m);
  mjData* d = mj_makeData(m);
  const int key = mj_name2id(m, mjOBJ_KEY, "knees_bent");
  mj_resetDataKeyframe(m, d, key);
  mju_copy(d->ctrl, m->key_qpos + key * m->nq + 7, m->nu);
  for (int i = 0; i < m->nv; ++i) m->dof_frictionloss[i] = 0;  // friction is tested in the experiments
  const int hand = mj_name2id(m, mjOBJ_BODY, "right_wrist_yaw_link");
  const double point[3] = {0.08, 0, 0}, force[3] = {6, -5, 8};
  g1rt::MomentumObserver obs(m, 50, hand, point, 28, 7);
  std::vector<double> qpos(m->nq), qvel(m->nv);
  long allocs = 0;
  for (int k = 0; k < 400; ++k) {  // short: the robot is not balancing here
    mj_forward(m, d);
    mju_zero(d->qfrc_applied, m->nv);
    if (k >= 50) {
      const double zero[3] = {0, 0, 0};
      double p[3];
      mju_mulMatVec3(p, d->xmat + 9 * hand, point);
      mju_addTo3(p, d->xpos + 3 * hand);
      mj_applyFT(m, d, force, zero, p, hand, d->qfrc_applied);
    }
    mju_copy(qpos.data(), d->qpos, m->nq);
    mju_copy(qvel.data(), d->qvel, m->nv);
    mj_step(m, d);
    const long before = g_allocs;
    obs.update(qpos.data(), qvel.data(), d->qfrc_actuator);
    allocs += g_allocs - before;
  }
  double e[3];
  mju_sub3(e, obs.force(), force);
  std::printf("observer error for an 11.2 N push: %.2f N\n", mju_norm3(e));
  CHECK(mju_norm3(e) < 1.0);
  CHECK(allocs == 0);
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}

static int test_policy(const std::string& name) {
  g1rt::Mlp net(name + ".bin");
  std::ifstream f(name + "_reference.bin", std::ios::binary);
  int32_t h[3] = {0, 0, 0};
  f.read(reinterpret_cast<char*>(h), sizeof h);
  CHECK(f && h[0] > 0 && h[1] == net.inputs() && h[2] == net.outputs());
  std::vector<float> obs(h[1]), want(h[2]), got(h[2]);
  float worst = 0;
  for (int k = 0; k < h[0]; ++k) {
    f.read(reinterpret_cast<char*>(obs.data()), obs.size() * 4);
    f.read(reinterpret_cast<char*>(want.data()), want.size() * 4);
    CHECK(f);
    const long before = g_allocs;
    net.forward(obs.data(), got.data());
    CHECK(g_allocs == before);
    for (int i = 0; i < h[2]; ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
  }
  std::printf("%s: largest difference to Brax %.1e\n", name.c_str(), worst);
  CHECK(worst < 1e-4f);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::puts("usage: g1_tests <model.mjb> [policy_without_extension ...]"); return 2; }
  if (test_parity_and_safety()) return 1;
  if (test_observer(argv[1])) return 1;
  for (int i = 2; i < argc; ++i) if (test_policy(argv[i])) return 1;
  std::puts("all tests passed");
}

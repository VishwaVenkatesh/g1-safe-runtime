// Runs a trained G1 walking policy (Brax PPO, exported by scripts/export_policy.py).
#pragma once
#include <mujoco/mujoco.h>
#include <random>
#include <string>
#include <vector>

namespace g1rt {

// Observation normaliser + MLP with swish activations. Output is tanh of the mean action.
class Mlp {
 public:
  explicit Mlp(const std::string& path);
  void forward(const float* obs, float* action);  // does not allocate memory
  int inputs() const { return int(mean_.size()); }
  int outputs() const { return layers_.back().out / 2; }  // the other half is the training noise scale

 private:
  struct Layer { int in, out; std::vector<float> w, b; };
  std::vector<float> mean_, std_, x_, y_;
  std::vector<Layer> layers_;
};

// Builds the 109-value observation and turns actions into joint position targets,
// matching the training environment (MuJoCo Playground G1 joystick + right-hand target).
class WalkingPolicy {
 public:
  WalkingPolicy(const mjModel* model, const std::string& path);
  void reset(double gait_hz);
  void observe(const mjModel*, const mjData*, std::mt19937* noise);
  void act(double* target);  // call once every 20 ms, after observe()

  float command[3] = {0.5f, 0, 0};            // forward, sideways, turning speed
  float hand_target[3] = {0.30f, -0.15f, 0.15f};  // right-hand target in the pelvis frame [m]
  const std::vector<float>& observation() const { return obs_; }

 private:
  Mlp net_;
  int pelvis_, palm_, linvel_, gyro_;
  double phase_[2], phase_step_;
  std::vector<double> default_pose_;
  std::vector<float> obs_, action_;
};

}  // namespace g1rt

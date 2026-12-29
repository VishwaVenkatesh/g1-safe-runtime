// Makes the arm give way to a push, using the estimated external joint torques.
#pragma once
#include <algorithm>
#include <cmath>

namespace g1rt {

// A position-controlled joint with gain kp deflects by tau/kp under an external torque tau.
// Moving the target by gain*tau/kp in the same direction makes the joint behave as if its
// stiffness were kp/(1 + gain). gain = 0 is the normal stiff arm.
class ArmCompliance {
 public:
  static constexpr int kJoints = 4;  // shoulder pitch, roll, yaw and elbow

  ArmCompliance(double gain, double dt) : gain_(gain), blend_(dt / (dt + 0.05)) {}  // 50 ms filter

  // tau: external torque on the four joints [Nm]. force: size of the hand force [N].
  // Adds the offset to `target`, which points at the first of the four joint targets.
  void apply(const double* tau, const double* kp, double force, double* target) {
    // Fades in from 4 N to 8 N, so estimation errors do not move the arm.
    const double active = std::clamp((force - 4.0) / 4.0, 0.0, 1.0);
    for (int i = 0; i < kJoints; ++i) {
      const double goal = std::clamp(active * gain_ * tau[i] / kp[i], -0.8, 0.8);
      offset_[i] += blend_ * (goal - offset_[i]);
      target[i] += offset_[i];
    }
  }

 private:
  double gain_, blend_;
  double offset_[kJoints] = {0, 0, 0, 0};
};

// Walks against a push, like leaning into the wind: the horizontal hand force changes the walking
// command, v = v_wanted - gain * force. Limits are those the policy was trained with.
// Walking with the push (the opposite sign) was also tried and caused more falls.
class StepAgainstPush {
 public:
  StepAgainstPush(double gain, double dt) : gain_(gain), blend_(dt / (dt + 0.05)) {}  // 50 ms filter

  // force: estimated hand force, world frame [N]. pelvis: 3x3 pelvis rotation, row-major.
  void update(const double* force, const double* pelvis) {
    const double size = std::sqrt(force[0] * force[0] + force[1] * force[1] + force[2] * force[2]);
    const double active = std::clamp((size - 4.0) / 4.0, 0.0, 1.0);
    for (int i = 0; i < 2; ++i) {
      const double local = pelvis[i] * force[0] + pelvis[3 + i] * force[1] + pelvis[6 + i] * force[2];
      velocity_[i] += blend_ * (-active * gain_ * local - velocity_[i]);
    }
  }
  void command(const float wanted[2], float out[2]) const {
    out[0] = float(std::clamp(wanted[0] + velocity_[0], -1.0, 1.0));
    out[1] = float(std::clamp(wanted[1] + velocity_[1], -0.5, 0.5));
  }

 private:
  double gain_, blend_;
  double velocity_[2] = {0, 0};
};

}  // namespace g1rt

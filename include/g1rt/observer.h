// Estimates the external force on a hand without a force sensor, using joint torques
// and a generalised-momentum observer (De Luca et al., "Collision detection and safe
// reaction with the DLR-III lightweight manipulator arm", IROS 2006).
#pragma once
#include <mujoco/mujoco.h>
#include <vector>

namespace g1rt {

class MomentumObserver {
 public:
  // `model` is the controller's own (possibly imperfect) model of the robot.
  MomentumObserver(const mjModel* model, double gain, int hand_body,
                   const double hand_point[3], int first_arm_dof, int arm_dofs);
  ~MomentumObserver();
  MomentumObserver(const MomentumObserver&) = delete;
  MomentumObserver& operator=(const MomentumObserver&) = delete;

  void reset();
  // qpos/qvel: measured state. tau: joint torque per dof (zero on the floating base).
  // Does not allocate memory.
  void update(const double* qpos, const double* qvel, const double* tau);

  const double* force() const { return force_; }                     // world frame [N]
  const std::vector<double>& residual() const { return residual_; }  // [Nm]

 private:
  void solve_force();

  const mjModel* m_;
  mjData* d_;
  double gain_;
  int body_, dof0_, ndof_;
  double local_[3];
  bool started_ = false;
  std::vector<double> M_, M_prev_, bias_, integral_, residual_, jacp_;
  double force_[3] = {0, 0, 0};
};

}  // namespace g1rt

#include "g1rt/observer.h"
#include <algorithm>
#include <cmath>

namespace g1rt {

MomentumObserver::MomentumObserver(const mjModel* model, double gain, int hand_body,
                                   const double hand_point[3], int first_arm_dof, int arm_dofs)
    : m_(model), d_(mj_makeData(model)), gain_(gain), body_(hand_body),
      dof0_(first_arm_dof), ndof_(arm_dofs),
      local_{hand_point[0], hand_point[1], hand_point[2]},
      M_(model->nv * model->nv), M_prev_(M_.size()), bias_(model->nv),
      integral_(model->nv), residual_(model->nv), jacp_(3 * model->nv) {}

MomentumObserver::~MomentumObserver() { mj_deleteData(d_); }

void MomentumObserver::reset() {
  started_ = false;
  std::fill(residual_.begin(), residual_.end(), 0.0);
  std::fill(force_, force_ + 3, 0.0);
}

void MomentumObserver::update(const double* qpos, const double* qvel, const double* tau) {
  const int nv = m_->nv;
  const double dt = m_->opt.timestep;
  mju_copy(d_->qpos, qpos, m_->nq);
  mju_copy(d_->qvel, qvel, nv);
  mj_kinematics(m_, d_);
  mj_comPos(m_, d_);
  mj_makeM(m_, d_);
  mj_comVel(m_, d_);
  mj_passive(m_, d_);
  mj_rne(m_, d_, 0, bias_.data());  // Coriolis + gravity
  mj_fullM(m_, d_, M_.data());

  // Momentum p = M*v obeys  dp/dt = tau + passive + dM/dt*v - bias + tau_external.
  // Whatever the known terms cannot explain is the external torque.
  if (!started_) {
    for (int i = 0; i < nv; ++i) {
      double p = 0;
      for (int j = 0; j < nv; ++j) p += M_[i * nv + j] * qvel[j];
      integral_[i] = p;
      residual_[i] = 0;
    }
    started_ = true;
  } else {
    for (int i = 0; i < nv; ++i) {
      double p = 0, mdot_v = 0;
      for (int j = 0; j < nv; ++j) {
        p += M_[i * nv + j] * qvel[j];
        mdot_v += (M_[i * nv + j] - M_prev_[i * nv + j]) / dt * qvel[j];
      }
      integral_[i] += dt * (tau[i] + d_->qfrc_passive[i] + mdot_v - bias_[i] + residual_[i]);
      residual_[i] = gain_ * (p - integral_[i]);
    }
  }
  std::swap(M_, M_prev_);
  solve_force();
}

// Foot contacts act on the legs and base only, so the arm rows of the residual see just
// the hand force: J_arm^T * f = residual_arm. Solved as damped least squares.
void MomentumObserver::solve_force() {
  const int nv = m_->nv;
  double point[3];
  mju_mulMatVec3(point, d_->xmat + 9 * body_, local_);
  mju_addTo3(point, d_->xpos + 3 * body_);
  mj_jac(m_, d_, jacp_.data(), nullptr, point, body_);

  double A[9] = {1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4}, b[3] = {0, 0, 0};
  for (int r = 0; r < 3; ++r)
    for (int k = dof0_; k < dof0_ + ndof_; ++k) {
      b[r] += jacp_[r * nv + k] * residual_[k];
      for (int c = 0; c < 3; ++c) A[3 * r + c] += jacp_[r * nv + k] * jacp_[c * nv + k];
    }
  mju_cholFactor(A, 3, 0);
  mju_cholSolve(force_, A, b, 3);
}

}  // namespace g1rt

#include "g1rt/guard.h"
#include <cmath>

static double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

uint32_t g1_guard_step_cpp(const G1GuardConfig* c, G1GuardState* s, const double* target,
                           const double* q, const double* qd, double command_age,
                           double tilt, double* out) {
  uint32_t why = 0;
  if (!s->initialised) {
    for (int i = 0; i < c->n; ++i) s->last[i] = q[i];
    s->mode = G1_OK;
    s->initialised = 1;
  }

  // Written as !(x <= limit) so that a NaN sensor value also counts as a fault.
  if (!(std::fabs(tilt) <= c->tilt_max)) { s->mode = G1_DAMP; why |= G1_R_TILT; }
  const bool stale = !(command_age <= c->stale_after);
  if (stale) why |= G1_R_STALE;
  if (s->mode != G1_DAMP) s->mode = stale ? G1_HOLD : G1_OK;

  for (int i = 0; i < c->n; ++i) {
    if (s->mode == G1_DAMP) {        // target = q leaves only the -kd*qd damping torque
      out[i] = s->last[i] = q[i];
      continue;
    }
    double t = s->mode == G1_HOLD ? s->last[i] : target[i];
    if (!std::isfinite(t)) { t = s->last[i]; why |= G1_R_NONFINITE; }

    const double p = clamp(t, c->q_min[i] + c->q_margin, c->q_max[i] - c->q_margin);
    if (p != t) why |= G1_R_POSITION;

    const double step = c->rate_max * c->dt;
    const double r = clamp(p, s->last[i] - step, s->last[i] + step);
    if (r != p) why |= G1_R_RATE;

    // Motor torque is kp*(target - q) - kd*qd. Solve for the targets that respect the limit.
    const double tau = c->tau_fraction * c->tau_max[i];
    const double damp = c->kd[i] * qd[i];
    const double u = clamp(r, q[i] + (damp - tau) / c->kp[i], q[i] + (damp + tau) / c->kp[i]);
    if (u != r) why |= G1_R_TORQUE;
    out[i] = s->last[i] = u;
  }
  return why;
}

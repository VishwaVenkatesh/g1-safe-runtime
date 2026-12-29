// C ABI shared by the C++ guard (src/guard.cpp) and the Rust guard (rust/src/lib.rs).
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define G1_MAX_JOINTS 64

enum { G1_OK = 0, G1_HOLD = 1, G1_DAMP = 2 };            // guard mode
enum {                                                   // why a command was changed
  G1_R_NONFINITE = 1, G1_R_POSITION = 2, G1_R_RATE = 4,
  G1_R_TORQUE = 8, G1_R_STALE = 16, G1_R_TILT = 32
};

typedef struct {
  int32_t n;                       // number of joints
  double dt;                       // control period [s]
  double q_min[G1_MAX_JOINTS], q_max[G1_MAX_JOINTS];
  double tau_max[G1_MAX_JOINTS];   // actuator limit [Nm]
  double kp[G1_MAX_JOINTS], kd[G1_MAX_JOINTS];
  double q_margin;                 // stay this far inside the joint range [rad]
  double rate_max;                 // maximum speed of the target [rad/s]
  double tau_fraction;             // use at most this share of tau_max
  double stale_after;              // no new policy command for this long -> HOLD [s]
  double tilt_max;                 // base tilt that triggers DAMP [rad]
} G1GuardConfig;

typedef struct {
  double last[G1_MAX_JOINTS];      // last target sent to the motors
  int32_t mode;
  int32_t initialised;
} G1GuardState;

// Filters position targets. Returns a bitmask of G1_R_* reasons.
// DAMP is latched: only re-initialising the state clears it.
uint32_t g1_guard_step_cpp(const G1GuardConfig*, G1GuardState*, const double* target,
                           const double* q, const double* qd, double command_age,
                           double tilt, double* out);
uint32_t g1_guard_step_rust(const G1GuardConfig*, G1GuardState*, const double* target,
                            const double* q, const double* qd, double command_age,
                            double tilt, double* out);
#ifdef __cplusplus
}
#endif

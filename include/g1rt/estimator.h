// Works out base tilt and velocity from sensors a real G1 has: gyroscope, accelerometer
// and joint encoders. Nothing here reads the simulator's true base state.
#pragma once
#include <mujoco/mujoco.h>
#include <vector>

namespace g1rt {

struct Sensors {
  double gyro[3], accel[3];     // pelvis IMU frame [rad/s], [m/s^2]
  std::vector<double> q, qd;    // joint positions and velocities
};

class BaseEstimator {
 public:
  explicit BaseEstimator(const mjModel* model);
  ~BaseEstimator();
  BaseEstimator(const BaseEstimator&) = delete;
  BaseEstimator& operator=(const BaseEstimator&) = delete;

  // `still` is the average of about a second of readings while the robot stands still.
  // It gives the starting tilt and the gyro offset.
  void reset(const Sensors& still);
  void update(const Sensors& s);  // call every control step; does not allocate memory

  // The robot as the controller believes it to be: qpos, qvel, kinematics and the pelvis
  // velocity and gyro entries of sensordata. The base position is not estimated (it stays 0).
  const mjData* belief() const { return d_; }

 private:
  void write_belief(const Sensors& s);

  const mjModel* m_;
  mjData* d_;
  int imu_, foot_[2], linvel_, gyro_;
  double quat_[4], v_[3], P_[3];  // orientation, IMU velocity in the world frame, its variance
  double gyro_offset_[3];
  std::vector<double> jac_imu_, jac_foot_;
};

}  // namespace g1rt

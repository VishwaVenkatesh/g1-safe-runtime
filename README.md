# g1-safe-runtime

[![tests](https://github.com/VishwaVenkatesh/g1-safe-runtime/actions/workflows/tests.yml/badge.svg)](https://github.com/VishwaVenkatesh/g1-safe-runtime/actions/workflows/tests.yml)

Runs a trained walking policy for the Unitree G1 in C++, with four layers around it:

- **State estimate:** works out tilt and walking speed from the gyroscope, accelerometer and joint encoders.
- **Safety guard:** checks every joint command before it reaches the motors. Written in C++ and Rust behind one C interface.
- **Force estimate:** works out how hard something pushes on the hand from joint torques, with no force sensor.
- **Push reaction:** uses that estimate to let the arm give way and to walk against the push.

![Same command spikes, without and with the guard](docs/guard.gif)

**Status: simulation only (MuJoCo).** The policies come from my [Nemotron Reward Engineer](https://github.com/VishwaVenkatesh/nemotron-reward-engineer) project and were fine-tuned from my MSc thesis policy.

```
IMU + joint encoders -> state estimate -> policy (50 Hz) -> push reaction -> guard (500 Hz) -> G1 in MuJoCo
                              |                                  ^                              |
                              +-------> hand force estimate -----+<------- joint torques -------+
```

## Results

### Whole stack on noisy sensors

The controller sees no true base state from the simulator, only a noisy IMU, joint encoders and joint torques. 10 s walks, 200 random seeds per cell. All layers are on.

| Policy | Test | Falls, perfect state | Falls, sensors only | Speed error (RMS) | Tilt error (mean) |
|---|---|---|---|---|---|
| wave | walk | 0/200 | **0/200** | 0.05 m/s | 0.5 deg |
| wave | command spikes | 0/200 | **0/200** | 0.06 m/s | 0.6 deg |
| wave | 20 N push on the hand | 86/200 | 74/200 | 0.07 m/s | 0.5 deg |
| half-squat | walk | 0/200 | **0/200** | 0.05 m/s | 0.5 deg |
| half-squat | command spikes | 6/200 | 1/200 | 0.05 m/s | 0.5 deg |
| half-squat | 20 N push on the hand | 0/200 | 0/200 | 0.05 m/s | 0.5 deg |

How it works: the gyro gives fast tilt changes and the accelerometer slowly corrects them. The accelerometer also predicts speed, and the standing foot corrects it: a foot on the ground does not move, so the body must be moving relative to it. The gyro offset is measured while the robot stands still for one second.

Assumed sensor noise (standard deviation): gyro 0.02 rad/s plus a fixed offset of 0.01, accelerometer 0.1 m/s² plus 0.05, joint position 0.002 rad, joint velocity 0.1 rad/s, joint torque 0.1 Nm. Settings were tuned on the wave policy with different seeds. With perfect state, the policy still gets the noise it was trained with, so the two columns are not a strict like-for-like comparison.

### Guard: falls when bad commands are injected

The robot walks forward for 10 s with sensor noise. Faults are active from 2 s to 8 s. 50 random seeds per cell.
The guard's speed limit (20 rad/s) was tuned on the wave policy with different seeds from the ones reported here.

**Wave policy**

| Fault | Falls, no guard | Falls, C++ guard | Falls, Rust guard | Torque demand over limit, no guard -> guard |
|---|---|---|---|---|
| none | 0/50 | 0/50 | 0/50 | 0.05% -> 0.00% |
| nan | 0/50 | 0/50 | 0/50 | 0.07% -> 0.00% |
| spike | 48/50 | 0/50 | 0/50 | 1.12% -> 0.00% |
| long_spike | 50/50 | 50/50 | 50/50 | 1.71% -> 0.00% |
| noise | 12/50 | 21/50 | 21/50 | 0.95% -> 0.00% |
| frozen | 20/50 | 32/50 | 32/50 | 0.11% -> 0.00% |

**Half-squat policy**

| Fault | Falls, no guard | Falls, C++ guard | Falls, Rust guard | Torque demand over limit, no guard -> guard |
|---|---|---|---|---|
| none | 0/50 | 0/50 | 0/50 | 0.01% -> 0.00% |
| nan | 0/50 | 0/50 | 0/50 | 0.02% -> 0.00% |
| spike | 24/50 | 0/50 | 0/50 | 1.22% -> 0.00% |
| long_spike | 50/50 | 50/50 | 50/50 | 1.60% -> 0.00% |
| noise | 0/50 | 3/50 | 3/50 | 1.32% -> 0.00% |
| frozen | 33/50 | 33/50 | 33/50 | 0.08% -> 0.00% |

**Carry-box policy**

| Fault | Falls, no guard | Falls, C++ guard | Falls, Rust guard | Torque demand over limit, no guard -> guard |
|---|---|---|---|---|
| none | 0/50 | 0/50 | 0/50 | 0.03% -> 0.00% |
| nan | 0/50 | 0/50 | 0/50 | 0.03% -> 0.00% |
| spike | 31/50 | 0/50 | 0/50 | 1.26% -> 0.00% |
| long_spike | 50/50 | 49/50 | 49/50 | 1.93% -> 0.00% |
| noise | 1/50 | 2/50 | 2/50 | 1.25% -> 0.00% |
| frozen | 32/50 | 32/50 | 32/50 | 0.23% -> 0.00% |

- The video stops each side when the robot falls.
- `spike`: random targets for 20 ms, twice a second. `long_spike`: random targets for 100 ms, once a second.
- `nan`: one NaN target, twice a second. `noise`: 0.15 rad Gaussian noise on every target. `frozen`: no new policy output for 200 ms, once a second.
- The three policies are walking with their trained skill. The table measures falls, not how well the skill is done.

**Where it helps:** short command spikes.

**Where it does not:** long spikes still make the robot fall. With the wave policy, the guard causes *more* falls under `noise` and `frozen` commands, because limiting how fast targets move also slows down balance corrections. Limiting single commands is not the same as keeping balance.

### Force estimate: 1 s push on the right hand while walking

30 random directions per row, wave policy. `mismatch` gives the estimator link masses up to 5% wrong, plus torque and joint velocity noise. A push counts as detected above 10 N. Errors leave out runs that fell before the measurement.

| Estimator model | Push | Mean error | Direction error | Detected | Median detection time | Runs with a false alarm | Falls |
|---|---|---|---|---|---|---|---|
| exact | 10 N | 0.6 N | 1 deg | 30/30 | 214 ms | 0/30 | 0/30 |
| exact | 20 N | 1.3 N | 2 deg | 30/30 | 28 ms | 0/30 | 18/30 |
| exact | 30 N | 2.2 N | 2 deg | 30/30 | 18 ms | 0/30 | 19/30 |
| mismatch | 10 N | 0.8 N | 2 deg | 30/30 | 162 ms | 0/30 | 1/30 |
| mismatch | 20 N | 1.5 N | 2 deg | 30/30 | 28 ms | 0/30 | 14/30 |
| mismatch | 30 N | 2.5 N | 2 deg | 30/30 | 18 ms | 0/30 | 22/30 |

Pushes of 20 N and more often make the robot fall.

### Push reaction: 1 s push on the right hand while walking

The policy itself is unchanged. `arm gives way` lowers the effective stiffness of four arm joints to a third. `step` changes the walking command by 0.04 m/s per newton, against the push. The guard is on in every run. 200 random pushes per cell; the settings were tuned on the wave policy with different seeds.

| Policy | Push | Falls, no reaction | Arm gives way | Step | Both | Arm movement, no reaction -> both |
|---|---|---|---|---|---|---|
| wave | 10 N | 8/200 | 7/200 | 4/200 | 4/200 | 5.0 -> 7.0 deg |
| wave | 20 N | 116/200 | 116/200 | 86/200 | 87/200 | 7.8 -> 12.1 deg |
| wave | 30 N | 162/200 | 163/200 | 145/200 | 143/200 | 10.0 -> 16.1 deg |
| half-squat | 20 N | 0/200 | 0/200 | 0/200 | 0/200 | 11.9 -> 16.2 deg |
| half-squat | 30 N | 4/200 | 14/200 | 3/200 | 10/200 | 14.2 -> 21.8 deg |

- With no push, nothing changes: 0/200 falls in every case.
- **Stepping helps the wave policy.** Letting the arm give way makes contact softer but does not prevent falls, and at 30 N it makes the half-squat policy fall more.
- Walking *with* the push was also tried on the tuning seeds and caused more falls.
- The wave policy still falls often at 20 N and above.

### Compute time

    guard,p50_us,p99_us,p999_us,max_us,over_2ms,cycles
    cpp,8.0,38.4,63.7,214.4,0,50000
    rust,8.0,52.2,87.1,797.5,0,50000

State estimate, policy, force estimate and guard together, in microseconds, on a 2-core cloud machine running normal Linux. The control period is 2000 microseconds.

## Build and run

Needs a C++20 compiler, CMake, Rust and Python. Tested with MuJoCo 4.2.0 on x86-64 Ubuntu 24.04.

```bash
pip install mujoco numpy pillow
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
pip download --no-deps playground==0.2.0 && unzip -q playground-0.2.0-*.whl -d playground
python3 scripts/export_model.py playground/mujoco_playground mujoco_menagerie g1_walk.mjb

cmake -B build && cmake --build build
./build/g1_tests g1_walk.mjb policies/wave policies/half_squat policies/carry_box
(cd rust && cargo test)

for p in wave half_squat carry_box; do ./build/g1_experiments g1_walk.mjb policies/$p.bin guard > results/guard_$p.csv; done
./build/g1_experiments g1_walk.mjb policies/wave.bin force > results/force.csv
./build/g1_experiments g1_walk.mjb policies/wave.bin compliance > results/compliance.csv
./build/g1_experiments g1_walk.mjb policies/half_squat.bin compliance > results/compliance_half_squat.csv
./build/g1_experiments g1_walk.mjb policies/wave.bin sensors > results/sensors.csv
./build/g1_experiments g1_walk.mjb policies/half_squat.bin sensors > results/sensors_half_squat.csv
./build/g1_experiments g1_walk.mjb policies/wave.bin timing > results/timing.csv
python3 scripts/summarise.py
```

The tests check that the C++ and Rust guards agree on 200,000 random inputs, that commands respect the torque limit, that the force estimate recovers a known push, that the push reactions go in the right direction, that the state estimate finds a known tilt, that the C++ policy matches Brax to within 1e-4, and that the policy network and both estimators allocate no memory while running.

`scripts/export_policy.py` converts a Brax checkpoint. It also needs `brax` and `orbax-checkpoint`.

## Credits

G1 walking environment: [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground). G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Both keep their own licences.
Momentum observer: A. De Luca et al., "Collision detection and safe reaction with the DLR-III lightweight manipulator arm", IROS 2006.
Parts of this code were written with AI assistance.

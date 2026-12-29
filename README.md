# g1-safe-runtime

Runs a trained walking policy for the Unitree G1 in C++, with three layers around it:

- **Safety guard:** checks every joint command before it reaches the motors. Written in C++ and Rust behind one C interface.
- **Force estimate:** works out how hard something pushes on the hand from joint torques, with no force sensor.
- **Push reaction:** uses that estimate to let the arm give way and to walk against the push.

![Same command spikes, without and with the guard](docs/guard.gif)

**Status: simulation only (MuJoCo).** The policies come from my [Nemotron Reward Engineer](https://github.com/VishwaVenkatesh/nemotron-reward-engineer) project and were fine-tuned from my MSc thesis policy.

```
policy (50 Hz) -> guard (500 Hz) -> joint position targets -> G1 in MuJoCo
                                                                 |
                     hand force estimate (500 Hz) <- q, qd, torque
```

## Results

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
    cpp,5.4,50.8,80.2,279.0,0,50000
    rust,5.5,50.1,74.5,157.0,0,50000

Policy, force estimate and guard together, in microseconds, on a 2-core cloud machine. The control period is 2000 microseconds. This is compute time on a normal Linux system, not a hard real-time guarantee.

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
./build/g1_experiments g1_walk.mjb policies/wave.bin timing > results/timing.csv
python3 scripts/summarise.py
```

The tests check that the C++ and Rust guards agree on 200,000 random inputs, that commands respect the torque limit, that the force estimate recovers a known push, that the push reactions go in the right direction, that the C++ policy matches Brax to within 1e-4, and that the policy network and estimator allocate no memory while running.

`scripts/export_policy.py` converts a Brax checkpoint. It also needs `brax` and `orbax-checkpoint`.

## Limitations

- The policy and the force estimator use the simulator's base velocity. A real robot needs a state estimator for this.
- Torques come from the simulator. Real torque readings will be noisier.
- The guard uses fixed limits. It is not a control barrier function and gives no stability guarantee.

## Next

1. Fix the `frozen` and `noise` cases, for example with separate limits for legs and arms.
2. Train a policy that receives the force estimate as an input, instead of adding the reaction afterwards.
3. Test on real hardware.

## Credits

G1 walking environment: [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground). G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Both keep their own licences.
Momentum observer: A. De Luca et al., "Collision detection and safe reaction with the DLR-III lightweight manipulator arm", IROS 2006.
Parts of this code were written with AI assistance.

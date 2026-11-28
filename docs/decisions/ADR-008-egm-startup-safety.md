# ADR-008: EGM start-up safety after the 2026-11-28 unexpected motion

## Status
Accepted — 2026-11-28

## Incident
The first EGM test on the hackathon GoFa: RobotWare 7.21.6, manual reduced speed, enabling device held. `make real` was running, then `CtrlWeldEGM_run` was started on the pendant. The moment the driver activated, the robot drove from (18.1, 26.8, −14.0, −174.8, −66.1, 169.5)° to **all-zero joints**, limited by RAPID's `\MaxSpeedDeviation` (20°/s). No goal had been sent. The robot was stopped at zero and nobody was hurt.

The controller's event log and the module text rule out the cell program `prc_project`/`main`: it has no EGM, and its targets are not all-zero.

## Root cause (reproduced offline)
1. `abb_hardware_interface::on_activate` waits for the first EGM message, calls `EGMManager::read`, and copies the joint **states** into the joint **commands**.
2. `EGMManager::Channel::read` treats a message whose sequence number equals the previous one (initially 0) as missed. The channel is then inactive and the states are not updated. So the first read after connecting can leave the states at their default, **0 rad**, and the commands became 0.
3. On the next cycles the channel is active, and `write()` streamed the zero commands.
4. `joint_trajectory_controller` (Jazzy, `set_last_command_interface_value_as_state_on_activation: true` by default) then held that last command, 0, as its start pose.

The fake controller first sent sequence number 1, so the earlier fake test passed. With sequence number 0 first and the driver started before the stream, `egm_safety_test.sh` scenario 1 reproduced the motion exactly: 174.8° on j4, down to zero.

While testing the fix a second hazard showed up. A driver that keeps running across an EGM stream stop and restart keeps writing its stored command. If the robot was moved in between, for example jogged, the driver drives it back.

## Decision: four independent layers
1. **Driver patch** (`docker/patches/abb_hardware_interface-valid-state.patch`, applied in the image):
   - Activate only after 5 consecutive valid EGM reads, and log the initial state.
   - Never write before that.
   - Stop the hardware interface (error) if the EGM session drops or restarts after activation.
   - Refuse any command more than `max_command_state_diff` from the measured state: 5°, against about 1° of normal tracking lag.
2. **Trajectory controller:**
   - `set_last_command_interface_value_as_state_on_activation: false`, so it holds the measured pose.
   - `open_loop_control: false`.
3. **Activation gate** (`gate:=rws`, default for `hardware:=abb`): the trajectory controller is spawned inactive. `activation_gate` activates it only if `/joint_states` matches the joints the controller reports over RWS: raw values, no angle wrapping, within 0.5°, twice, with the robot still. On mismatch it stays inactive.
4. **Offline regression test** `make egm-safety-test`, on port 16511 (refuses 6511), four scenarios:

   | Scenario | Result |
   |---|---|
   | 1 start-up hold | 0.000° |
   | 2 session restart | driver stops, 0.000° |
   | 3 gate agrees | activates, 5° jog reached |
   | 4 gate disagrees | refuses, 0.000° |

   All passed on 2026-11-28 with the patched image.

## Consequences
- After any EGM interruption (RAPID stopped, controller restart, network), restart `make real`. The driver will not resume by itself.
- Trajectories must stay within the RAPID speed cap (`egm_max_speed_dev`, lowered to 10°/s for the first auto-mode tests). Otherwise the tracking lag exceeds 5° and the driver stops, which is safe but stops the run.
- RAPID's `EGMRunJoint` needs a huge `\CondTime` (2000000). With 5 s, the session ended after 5 s on target and restarted, and the driver stopped (seen on the robot).
- A real-robot run requires `make egm-safety-test` to pass on the current image first.
- Order on the robot: start `make real`, then Play `CtrlWeldEGM_run`, holding the enabling device in manual mode (auto mode is the default since 2026-11-28, docs/real_robot.md). Check the `GATE … ACTIVATED` line before sending any motion.

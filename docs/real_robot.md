# Real robot: ABB GoFa CRB 15000-12/1.27 over EGM

How the ROS 2 stack drives the real arm (ADR-006). The interface is the same as the sim (ADR-004): `/joint_states` plus the FollowJointTrajectory action at `/joint_trajectory_controller/follow_joint_trajectory`. MoveIt, the planner and the twin don't change.

```
MoveIt / planner / jog_joint
  → FollowJointTrajectory → joint_trajectory_controller (ros2_control, 250 Hz)
  → abb_hardware_interface (abb_ros2, configure_via_rws=false)
  → abb_libegm: UDP 6511 on this PC  ⇄  OmniCore: CtrlWeldEGM.mod (EGMRunJoint)
```

The controller is the UDP client: it sends `EgmRobot` messages (joint feedback, 4 ms period) to this PC, and the driver replies with joint references. RWS is not used.

## 1. Controller setup (once, RobotStudio or FlexPendant)
1. **Option:** check that RobotWare has **Externally Guided Motion**. The option number differs between RobotWare 6 (689-1) and 7, so search by name. Without it, use the RAPID export fallback.
2. **Network:** connect the laptop to the OmniCore **MGMT** port (controller 192.168.125.1). Give the laptop a **fixed** IP on that subnet, for example `sudo nmcli con mod <con> ipv4.method manual ipv4.addresses 192.168.125.50/24`. Check with `ping 192.168.125.1`.
3. **UDP device** (RobotWare 7: Configuration > Communication > UDP Unicast Device, RWS `cfg/SIO/UDPUC_HOST`; older docs call it Transmission Protocol). Add:
   - Name: `ROB_1`
   - Type: `UDPUC`
   - Remote Address: the laptop IP (for example 192.168.125.50)
   - Remote port: `6511`
   - Local port: `0`

   Restart the controller when asked.
4. **RAPID:** load `ros2_ws/src/ctrl_weld_bringup/rapid/CtrlWeldEGM.mod` into task `T_ROB1`. Don't load abb_ros2's `TRob1Main.mod`: it moves to a home pose at v200 first. Our module starts EGM at the current pose. It caps speed with `egm_max_speed_dev` (20 deg/s, controller-enforced) and stops on loss of communication.
5. **Firewall on the laptop:** if ufw is on, run `sudo ufw allow 6511/udp`. The container uses host networking.

## 2. Test without the robot (laptop only)
```bash
make real-mock                                   # mock hardware, controllers active
make egm-fake          # terminal 1: fake controller streams EGM to 127.0.0.1:6511
make real              # terminal 2: the real driver connects to the fake
make jog CONFIRM=1     # terminal 3: joint_6 +5 deg and back at 5 deg/s
```
Measured on 2026-11-27: the driver connects at once, with about 250 EGM replies per second. The jog returns `Goal successfully reached!` with 0.001 deg final error.

## 3. Run on the robot
> On 2026-11-28 the unpatched driver drove the robot to all-zero joints the moment it activated (ADR-008). The image now carries a driver patch, the trajectory controller holds the measured pose, and an RWS activation gate is in place. Follow these steps in order.

Two people: one on the FlexPendant with a hand on the emergency stop, one on the laptop.

**Operating mode:** the default is **Auto** (allowed by the organizers). No enabling device is held, and the program runs after motors on + Play. The only stops are the pendant's **emergency stop** and Stop, so the pendant operator keeps a hand on the emergency stop during every run. Auto mode drops the 250 mm/s limit of manual reduced speed, and ABB normally sets the speed override to 100% there. The remaining caps are RAPID's `egm_max_speed_dev` (20°/s), the driver's 5° divergence guard and the GoFa's collision detection. Manual reduced speed also works: then hold the enabling device during the whole run. The gate logs the mode (`GATE: controller mode auto, speed override …`), and `make robot-state` prints it. Clear the cell. Keep the cage out of the robot's reach for the first moves.

0. **Offline safety test on the current image:** `make egm-safety-test`. All four scenarios must PASS. It uses port 16511, so it can't reach the robot, but it does read the robot's joints over RWS.
1. Make sure the program pointer is **not** in the cell program's `main`, which runs the organizers' demo at v500. Set "PP to Routine" `CtrlWeldEGM_run`.
2. Start ROS: `make real` (add `REAL_ARGS="twin:=true"` for the browser twin). It waits about 100 s for the first EGM message.
3. On the FlexPendant: motors on, then Play (in manual mode, hold the enabling device). The log must show:
   - `Initial state joint_N = …`, the robot's real joints, **not 0**
   - `successfully started`
   - `GATE: … agree`, then `GATE: … ACTIVATED`

   If the gate says MISMATCH, the trajectory controller stays inactive: stop RAPID and investigate. Nothing can move the robot in that state.
4. **Read only:** `make robot-state` (RWS) and `/joint_states` (`make shell`, then `ros2 topic echo --once /joint_states`) must agree.
5. **First motion:** `make jog JOINT=joint_6 DELTA=5 CONFIRM=1`. Then the other joints, one at a time, with small deltas.
6. **After any interruption**, the driver stops itself and must be restarted with `make real`. Interruptions include RAPID stopped, the emergency stop or (manual mode) the enabling device released, a controller restart, or the robot jogged by hand.
7. MoveIt and the twin start by default with `make real` and `make real-mock` (`REAL_ARGS="moveit:=false twin:=false"` to skip them; run `xhost +local:` on the host once for RViz). This starts `move_group` and RViz with the MotionPlanning panel. Drag the ball at the TCP, then **Plan**, look at the preview, then **Execute**. MoveIt caps every joint at `real.max_joint_velocity` / `max_joint_acceleration` in the robot YAML (18°/s, 20°/s²), below the RAPID cap running on the controller (20°/s; the repo module says 40°/s, see the robot YAML before raising), whatever the RViz sliders say. Faster trajectories would lag more than 5° and stop the driver. The planning scene holds only the robot, the gun, the camera and the stand; **the cage and other real objects are not in it**, so MoveIt can plan through them. Dry run without the robot: `make real-mock REAL_ARGS="moveit:=true"`.

## Speed and safety
- `real.launch.py` refuses to start without `robot:=real`. It starts nothing that moves by itself.
- Speed caps:
  - `jog_joint`: at most 15 deg per move, at most 10 deg/s.
  - MoveIt: `motion.velocity_scaling` in the robot config.
  - RAPID: `\MaxSpeedDeviation` = `egm_max_speed_dev` deg/s, enforced by the controller.
  - The GoFa's own collaborative safety limits.
- `joint_trajectory_controller` aborts a goal if any joint lags its reference by more than 0.1 rad.
- If the robot lags behind ROS (RAPID speed cap lower than the trajectory speed), goals abort with a path-tolerance error. Raise `egm_max_speed_dev` deliberately, never the tolerance.

## Troubleshooting
| Symptom | Check |
|---|---|
| `GATE: … MISMATCH` | The driver's joint state differs from the robot's. Stop RAPID, don't force it, check the ROS log `Initial state` lines (ADR-008). |
| `EGM session dropped/restarted after activation` | Expected after any interruption; restart `make real`. |
| `Not connected to robot...` repeating | RAPID is not running; the Transmission Protocol remote address is not this PC's IP; firewall; wrong subnet. `sudo tcpdump -ni any udp port 6511` must show packets from 192.168.125.1. |
| RAPID: `EGM communication timed out` | ROS isn't running or isn't replying. Start `make real` and RAPID retries by itself. |
| Joint values disagree with the FlexPendant | Description zero or direction mismatch. Don't move. Compare `configs/robot/gofa_crb15000_12_127.yaml` and the xacro. |
| Goal aborted, path tolerance | The robot is slower than the trajectory (speed cap) or stopped (protective stop, enabling device released). |
| `Could not enable FIFO RT scheduling` | Harmless warning in the container. |

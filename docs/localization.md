# Cage localization and weld visits

This document explains how the robot finds the rebar cage and its crossings, and how it then goes to each crossing in the weld pose. The second half is the procedure for the operator. The design is in [`cage_localization_plan.md`](cage_localization_plan.md).

## 1. What the program does

The robot stands on a movable stand next to the cage. The program does not know where the cage is relative to the robot. You start one round with `make localize`. In one round the robot does these steps:

1. It takes three depth images of the cage from fixed poses.
2. It finds the pose of the cage model in the combined point cloud.
3. For each planned weld crossing, it takes a close-up image, measures the crossing, and moves the torch into the weld pose.
4. It writes each welded crossing to the job file and goes to the middle scan pose.

The robot cannot reach the full cage from one position. You move the robot to a second position and start the next round. The job file makes sure that the robot does not weld a crossing two times.

## 2. Terms

| Term | Meaning |
|---|---|
| Cage model | The ST1000 cage geometry from the organizers' file. Each crossing has a fixed ID. |
| Crossing | The point where a top bar lies on a bottom bar. |
| Weld crossing | A crossing that the robot welds. Workers tie the others by hand. |
| Cell preset | A file in `configs/cell/` that gives the rough cage position for one robot position. |
| Cage pose | The position and rotation of the cage relative to the robot base. |
| Job file | A JSON file that lists the welded crossings across rounds. |
| Close-up | One depth image of a single crossing, taken from about 0.37 m. |

## 3. How the program works

### 3.1 The scan

The scan poses are fixed relative to the robot base. They are the same at every robot position, so nobody teaches positions. The middle pose puts the camera 0.60 m in front of the robot base and about 0.65 m above the cage top. The camera points down with a small tilt back toward the robot, so the near end of the cage is in the image. The two side poses use the same arm joints with joint 1 turned by -34 and +34 degrees. The wrist does not turn, so the welding cable does not wind up.

At each pose the robot stops, waits 0.2 s, and takes one depth image. The program ignores depth beyond 0.70 m because the D405 depth is too noisy there. The three images become one point cloud in the robot base frame. The scan takes about 11 s.

### 3.2 The cage pose

The cell preset gives a first guess of the cage pose. The program accepts a cage that is up to 0.25 m and 30 degrees away from this guess.

The cage is a regular grid. Thus the same grid shifted by one bar spacing (about 0.10 m) also fits most of the points. For this reason the program does not use a single fit. It tries many start poses in a grid around the guess. It fits the model bars to the points from each start pose. Then it gives each result a score:

- The inlier ratio is the share of scan points that lie on a model bar.
- The empty ratio is the share of model bars that the camera must see at that pose, but where it sees no points.
- The score is the inlier ratio minus the empty ratio.

A pose that is shifted by one bar explains the points equally well. Only the empty ratio tells the two poses apart. The shifted pose has an extra bar row in front of the real cage end, where the camera sees no points. For this reason the cage end nearest the robot, and the empty space in front of it, must be in the scan.

### 3.3 The decision

The program compares the best pose with the second-best pose:

| Result | Condition | What happens |
|---|---|---|
| OK | Score at least 0.15, and margin to the second-best pose at least 0.10 | The robot goes on to the crossings. |
| AMBIGUOUS | Score or margin too low | The robot does not visit any crossing. It goes to the middle scan pose. |
| FAILED | Fewer than 200 points near the expected cage | The robot does not visit any crossing. |

The program never guesses. A wrong pose is one bar off, and the robot then welds the wrong crossing.

On the real cage, good scans had margins from 0.11 to 0.19. Scans near the limit happen when the robot is a few centimeters too far from the cage end. Run the round again in that case, or use the click described in 3.4.

### 3.4 The click (optional)

With `assist:=true` the program asks you for one click after the scan. RViz shows the scan cloud in cyan and a magenta ball. The ball marks where the preset expects the corner crossing of the top layer nearest the robot. You click that corner crossing in the cyan cloud with the Publish Point tool.

The program then searches only within 0.04 m of your click. That is less than half a bar spacing, so the shifted pose is not possible. The fit still uses all points, so the accuracy does not change. A click 3 cm off the corner gives the same pose to within 1 mm. A click on the wrong crossing gives a pose that is one bar off.

### 3.5 Which crossings the robot visits

The robot welds every other inner crossing of the top layer. Workers tie all edge crossings and the remaining inner crossings by hand. For the ST1000 cage that is 67 weld crossings.

The program removes the crossings that the job file lists as welded. It sorts the rest column by column in a snake pattern, from the corner nearest the torch. With `max_visits` set to a number above 0, it visits only that many crossings in this round.

### 3.6 One visit

For each crossing the robot does these steps:

1. It computes the weld pose from the scan. The torch axis leans 35 degrees from vertical toward one fixed quadrant (quadrant 4, torch pointing back toward the robot). The wire tip touches the top bar at the crossing.
2. It makes sure that it can reach the weld pose at all. If not, the result is "unreachable (out of reach)". This check takes about 1 s.
3. It looks for a start pose 0.18 m back along the torch axis, from which a straight move to the weld pose is possible. It tries the tool turns of 90 and 0 degrees about the wire axis. If neither works, the result is "unreachable (no straight descent)".
4. It moves to the start pose, then straight to a look pose 0.08 m back. It takes one close-up image and measures the crossing again.
5. If the close-up shows a gap, a missing bar, or a wrong bar, the result is "not welded". If the close-up sees too few points, the program uses the scan estimate.
6. It moves straight along the torch axis into the weld pose. It waits 0.5 s there. This is the mock weld.
7. It moves straight back to the start pose and writes the crossing to the job file.

A visit takes about 7 to 12 s. The nozzle is allowed to touch the two bars of the target crossing. All other bars stay in the collision model.

### 3.7 Motion limits

| Limit | Value | Where it is set |
|---|---|---|
| Joint speed | 38 deg/s | `configs/robot/gofa_crb15000_12_127.yaml` |
| Joint acceleration | 60 deg/s² | same file |
| Joint 4 and joint 6 | -90 to +90 degrees (protects the welding cable) | same file |
| Straight moves | 0.35 m/s | `line_speed` |
| Tool speed | 0.2 m/s | `max_tool_speed`. Faster moves are slowed down. |
| RAPID speed limit | 40 deg/s | `egm_max_speed_dev` on the controller |

The RAPID limit must be higher than the joint speed in MoveIt. If the robot falls more than 5 degrees behind the command, the driver stops.

### 3.8 The end of a round

After the last crossing, the robot goes to the middle scan pose. The same happens after an AMBIGUOUS scan. The report of the round is in `report.json` in the save directory, together with the scan images.

If you run `make loc-abort` during the visits, the robot finishes the current crossing and its retreat. Then it goes to the middle scan pose. If you run it during the scan, the robot stops before the next move.

## 4. Robot positions

Each robot position has a cell preset. The preset only has to be within about 0.15 m and 10 degrees of the real position. You can place the robot by eye.

| Preset | Robot position |
|---|---|
| `test_stand_short` | At a short end of the cage. The near cage end is about 0.30 m in front of the robot column. The robot is about 0.27 m in from the long edge on its right. |
| `test_stand_long` | At the long side. The near long edge is about 0.30 m in front of the robot column. The cage end on the left of the robot (seen from the robot) is about 0.30 m to the left of the column. |

Do not place the robot at the middle of the long side. From there the scan does not see a cage end, and the result is always AMBIGUOUS.

## 5. Procedure for the operator

### 5.1 Before the first round

1. Make sure that the controller is in Auto mode. In Manual mode the safety controller limits the tool to 250 mm/s and stops the robot.
2. Make sure that `egm_max_speed_dev` on the controller is 40.
3. On the FlexPendant, select PP to Routine, select `CtrlWeldEGM_run`, and press Play.
4. Place the robot at the short end of the cage as described in section 4.

### 5.2 Start the programs

Use three terminals on the PC in the repository folder.

1. In terminal 1, start the robot driver, RViz, and the Rerun twin:

   ```
   make real REAL_ARGS="cell:=test_stand_short"
   ```

2. In terminal 2, start the localize node for the short end:

   ```
   make loc-node CELL=test_stand_short LOC_NODE_ARGS="-p assist:=true -p job_file:=/ws/data/jobs/demo.json -p save_dir:=/ws/data/scans/demo"
   ```

Terminal 1 can stay open for all rounds. To start with an empty job file, use a new file name in `job_file`.

### 5.2a Operator web UI (optional)

The web UI guides you through three steps. The step bar at the top of the side panel shows which steps are done. The 3D twin is on the left.

1. Model and plan: before an upload, this step shows only the upload. Select the IFC file of the cage and push Upload. The program knows the cage geometry only after the upload. Then the step shows the model and a grid of the top-layer crossings:
   1. Tap the reference crossing. This is the crossing that you click in RViz after the scan, so that the robot knows which crossing is which. A corner crossing near the robot is the easiest to find.
   2. Tap the crossings that the robot must weld (blue). Yellow crossings are the ones that the workers tie. The buttons Default, Other checkerboard, All inner, All, and Clear give a start.
   3. Push Save plan.

   The grid is a schematic: each crossing is drawn at its row and column. In the model, some contact points are up to a bar diameter off the bar lines (doubled stirrup legs, the end bar). The robot uses the exact points.
2. Localize: push Scan and localize. The robot scans and finds the cage, but it does not weld. With `assist:=true`, click the reference crossing in RViz when terminal 2 asks for it.
3. Weld: when step 2 shows OK, push Start welding. The robot welds the planned crossings that are not welded yet. The list shows each crossing as planned, welded, not welded, or unreachable, with the reason.

Stop (top right) stops after the current crossing, as `make loc-abort`.

The plan and the model are in the job file, so they stay after a restart. If you change the plan or the model after a scan, step 4 asks you to localize again. A job file that has welded crossings for another model is not changed by an upload. Use a new job file in that case.

To run the UI, start terminal 1 and terminal 2 as in 5.2. Then, in terminal 3:

```
make ui UI_ARGS="-p job_file:=/ws/data/jobs/demo.json"
```

Open http://localhost:8090. On a tablet in the same network, use the IP address of the PC instead of `localhost`. Use the same `job_file` in terminal 2 and terminal 3.

### 5.3 Run a round

1. In terminal 3, start the round:

   ```
   make localize
   ```

2. Wait for the three scan poses.
3. If terminal 2 shows `assist: click corner crossing ...`, click the corner crossing in RViz:
   1. Select the Publish Point tool in the RViz toolbar.
   2. Find the magenta ball. Click the crossing in the cyan cloud near it. Do not click the ball.

   If you do not click within 60 s, or if you run `make loc-go`, the program uses the normal search.
4. Watch the robot. Terminal 2 shows one line for each crossing with the result.
5. The round ends when the robot is in the middle scan pose and `make localize` returns.

### 5.4 Stop early

1. In terminal 3, run `make loc-abort`. The command needs 10 to 30 s to start, so run it a little early.
2. Wait until the robot is in the middle scan pose.

If you must stop the robot at once, use the stop button or the emergency stop on the FlexPendant. Do not use `make loc-abort` for that.

### 5.5 Move the robot

1. Stop the program on the FlexPendant.
2. Move the stand to the next position as described in section 4.
3. In terminal 2, stop the localize node with Ctrl+C. Start it again with the preset of the new position and the same `job_file`:

   ```
   make loc-node CELL=test_stand_long LOC_NODE_ARGS="-p assist:=true -p job_file:=/ws/data/jobs/demo.json -p save_dir:=/ws/data/scans/demo"
   ```

4. Press Play on the FlexPendant.
5. In terminal 3, run `make localize`. The robot skips the crossings that it welded in the earlier rounds.

### 5.6 Demo: re-localize and continue the job

The demo can show that the robot finds the cage again after you move it, and that it continues the job where it stopped. The job file makes this work. Each round reads the job file, skips the welded crossings, and adds the crossings that it welds.

1. Start a round with `make localize`. Let the robot weld a few crossings.
2. In terminal 3, run `make loc-abort`. The robot finishes the current crossing and goes to the middle scan pose.
3. Stop the program on the FlexPendant.
4. Move the stand. Keep the move within about 0.15 m and 10 degrees if you stay at the same cage end. For a new cage end, use the position in section 4.
5. If you changed the cage end, restart terminal 2 with the new preset as in 5.5. Use the same `job_file`.
6. Press Play on the FlexPendant.
7. In terminal 3, run `make localize`.

The robot scans again and finds the new cage pose. Terminal 2 shows `job ...: N crossings already done, skipped`. The robot then goes on with the crossings that are not welded yet. It also tries again the crossings that were unreachable from the earlier position.

You can repeat this as many times as you want. Do not delete or rename the job file between the rounds, because then the robot starts again from the first crossing.

### 5.7 What you see

The Rerun twin is at http://localhost:9090/?url=ws://localhost:9877. It shows the robot, the localized cage, the wrist camera, and the depth image. If you open the page late, the robot appears within 10 s.

RViz shows the robot, the planned paths, the scan cloud, and the click marker. The collision geometry is hidden. To show it, select MotionPlanning, then Scene Geometry, then Show Scene Geometry.

## 6. Problems and what to do

| Message or symptom | Cause | What to do |
|---|---|---|
| `global pose AMBIGUOUS ... margin` | The scan does not separate the cage from the cage shifted by one bar. | Run the round again. Use `assist:=true` and click the corner. Move the robot a little closer to the cage end. |
| `global pose AMBIGUOUS ... score` or `FAILED` | The scan sees too little of the cage. | Make sure that the robot is at the preset position. Make sure that the preset matches the robot position. |
| `unreachable (out of reach)` | The weld pose is too far for the arm, or it needs joint 4 or 6 outside -90 to +90 degrees. | Leave it. A later round from another position welds it. |
| `unreachable (no straight descent)` | The start pose or the straight move collides or leaves the joint window. | Leave it. A later round from another position welds it. |
| `not welded (close-up ...)` | The close-up shows a gap, a missing bar, or a wrong bar. | Look at the crossing. Tie it by hand if it is wrong. |
| Safety controller: tool speed violation | The tool moved faster than the safety limit. This happens in Manual mode. | Set the controller to Auto. Restart terminal 1 and terminal 2. |
| Driver stops with a lag of more than 5 degrees | The RAPID speed limit on the controller is lower than the MoveIt limit. | Make sure that `egm_max_speed_dev` is 40 on the controller. Restart terminal 1. |
| Rerun shows the welcome page | The page opened before the twin sent its data. | Wait 10 s. If nothing appears, restart the twin as described in [`twin.md`](twin.md). |

## 7. Parameters of the localize node

You set these with `-p name:=value` in `LOC_NODE_ARGS`.

| Parameter | Default | Meaning |
|---|---|---|
| `cell` | `test_stand_short` | Cell preset for the robot position (set it with `CELL=`) |
| `pose` | `weld` | `weld` = tilted weld pose, `hover` = torch 10 mm above the crossing, top-down |
| `assist` | `false` | Ask for a click on the corner crossing after the scan |
| `assist_timeout` | 60 s | Wait time for the click |
| `job_file` | empty | JSON file with the welded crossings across rounds. Empty = no job file. |
| `save_dir` | empty | Folder for the scan images and the round report |
| `max_visits` | 0 | Maximum number of crossings in one round. 0 = all. |
| `order` | `column` | `column` or `row` = snake pattern over the grid, `nearest` = shortest path |
| `weld_rolls` | `90,0` | Tool turns about the wire axis that the robot tries, in degrees |
| `weld_standoff` | 0 m | Gap between the wire tip and the bar. 0 = the tip touches the bar. |
| `transit` | 0.18 m | Distance of the start pose back along the torch axis |
| `end_pose` | `scan` | Pose at the end of a round: `scan`, `start`, or `none` |
| `max_tool_speed` | 0.2 m/s | Limit for the tool speed in every move |

The scan poses and the score limits are in `configs/localization/default.yaml`. The cell presets are in `configs/cell/`.

## 8. Safety

- Start the localize node only on the real stack that `make real` started with `robot:=real`.
- Keep the controller in Auto mode with the reduced speeds of section 3.7.
- Stay out of the robot area while a round runs. The robot moves without asking between the crossings.
- Do not move the stand while the program on the FlexPendant runs.
- Do not raise the speed limits or remove collision objects to make a crossing reachable.

# Hand-eye calibration of the wrist D405

Goal: the pose of the camera on the flange, `tool0 → camera_color_optical_frame`. This is the eye-in-hand case: the camera moves with the robot and the checkerboard stays fixed. The result goes into `configs/camera/d405.yaml` (`mount`), which the cell URDF, sim, twin and perception all read.

## 1. Board
Set the real board in `configs/calib/checkerboard.yaml`:
- **`squares`:** the printed squares per side, `[cols, rows]`. The default board has 7 × 8 squares; the detector uses the inner corners, 6 × 7. The two counts must differ.
- **`square_size`:** in m. Measure the printed squares with calipers over several squares and divide; don't trust the print scale.

Mount the board flat and rigid (glue it to a plate), fixed in place (for example on the cage or a sawhorse). It must not move during the session.

Check the config on one image: `make camera-snap`, then `make calib-detect IMAGE=data/camera/<time>/color.png`. This writes `*_corners.png` with the detected corners drawn.

## 2. Capture (10–20 views)
```bash
make calib-capture SESSION=s1      # Rerun preview: http://localhost:9090/?url=ws://localhost:9877
```
For each view:
1. Jog the robot until the whole board is in view. The preview shows green corners and the board distance.
2. Press Enter.
3. Type the robot pose from the FlexPendant, with tool **tool0** and work object **wobj0** selected:
   - `p x y z q1 q2 q3 q4`: the Base-coordinates position in mm and the quaternion (q1 = w). Preferred.
   - `j j1 j2 j3 j4 j5 j6`: joint angles in degrees. They are converted with our CRB 15000-12/1.27 model.
   - Both, separated by `;`. The tool then prints the mismatch between them, which also checks our robot model against the real robot. More than 2 mm means the URDF zeros or directions are off.

At the prompt, `u` removes the last view and `q` quits. Views are saved in `data/calib/s1/`.

**Good views make a good calibration:**
- **Distance:** about 25–45 cm from board to camera. The default board is 210 × 240 mm, and the D405 sees about 87° × 56°, so the whole board fits from about 25 cm. Stay under 50 cm, the D405's best range.
- **Rotations:** rotate the flange about **different axes** between views, ideally 20–40° tilts and roll changes. Pure translations carry no information about the camera rotation.
- **Coverage:** put the board in different parts of the image (centre, corners), not always in the centre.
- **Stillness:** wait for the robot to stop before pressing Enter.
- **Orientation:** don't turn the board's printed pattern upside down relative to the camera. The solver handles the 180° corner-order ambiguity, but extreme rolls make it harder.

## 3. Solve
```bash
make calib-solve SESSION=s1           # report + data/calib/s1/result.yaml
make calib-solve SESSION=s1 APPLY=1   # also write the mount into configs/camera/d405.yaml
```
Report fields:

| Number | Good | Meaning |
|---|---|---|
| reprojection RMS | < 0.5 px | Corners vs. the model over all views, after joint refinement |
| board pose spread in base | < 2 mm, < 0.3° | The fixed board seen through each view; large values mean bad robot poses or a moving board |
| closed-form methods vs refined | a few mm / < 1° | OpenCV's Tsai, Park, Horaud, Andreff and Daniilidis, compared with the refined result |
| per-view RMS | flagged if > 3× the mean | A wrong pose was typed for that view: fix the JSON or recapture |

`APPLY=1` refuses with fewer than 8 views or a board spread above 5 mm.

## 4. Check
- `make urdf` and `make viz-demo` show the camera frustum at the new mount.
- Point the camera at the board from a new pose, then compare the board position from the camera with `T_base_board` in `result.yaml`.

## How it works
`ctrl_weld.calib`:
- `board.py`: corners with `findChessboardCornersSB`, pose with IPPE + LM.
- `handeye.py`:
  - Resolves the corner-order ambiguity per view, using AX = XB's equal rotation angles.
  - Gets the closed-form methods' X estimates.
  - Least-squares refines `X` and `T_base_board` on all corner reprojections.
- `poses.py`: FlexPendant input.
- `cli.py`: capture, solve, apply.

The camera intrinsics are the factory values read from the camera at capture time.

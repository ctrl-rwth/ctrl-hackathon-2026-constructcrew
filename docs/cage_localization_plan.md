# Cage localization plan: model prior, measured crossings

Goal for the demo: the operator moves the cage (or the robot stand) a few centimetres, presses "run", and the torch still goes exactly to every reachable open crossing. Status: plan, nothing implemented yet. Units: mm and deg in prose, m and rad in code and config.

## 1. Summary (the decision)
- **The model is a prior, the measurement is the truth.** The ST1000 model (later IFC) says which crossings exist and roughly where. Every torch target comes from a local measurement of the two real bars at that crossing. The model is used only for search windows, IDs, completeness and visibility prediction.
- **Primary global step: a model-to-cloud registration that knows about the grid.**
  1. Fuse a survey scan (8–12 D405 views at about 0.35 m) in `world` (base frame).
  2. Fit the top plane: z, roll, pitch.
  3. Find the dominant bar directions: yaw modulo 90°.
  4. Run a **hypothesis search over whole grid shifts** (k × 100 mm) and the remaining yaw candidates. Each hypothesis is refined by robust **point-to-axis ICP** (distance to the bar cylinder surface).
  5. Pick the winner with a score that **also penalizes free space**: model bars that should be visible but have no points.
- **Fallback global step: fiducial bootstrap.** Use the existing checkerboard detector (`ctrl_weld.calib.board`) with the board at a marked spot on the cage. It gives `T_world_cage` to about ±5 mm / 1°, which is enough to choose the grid hypothesis. Then run the same ICP. We use the fallback when the primary is ambiguous (score margin too small) or when no cage edge is in view.
- **Local step: per crossing, fit the two bars in a window around the predicted crossing.** Fit two short cylinders with a fixed radius, one on each bar, using the arms on both sides of the crossing and leaving out the central ±15 mm (ties, wire, the other bar). Compute the actual crossing point, frame, gap and deviation, then apply quality gates: OK / REVIEW / SKIP. The window comes from the model and the global pose; nothing else from the model enters the result.
- **Rejected as primary:**
  - FPFH + RANSAC global registration. Thin periodic bars give near-identical descriptors everywhere.
  - Plain ICP to the model. It locks onto the wrong bar once the prior is more than about half the 100 mm pitch away.
  - Checkerboard-only. The board lies loose on the cage, so its pose says nothing about the bars to within millimetres.
  - Model-free detection only (perception v0). It has no IDs, cannot tell you what is missing, and its recall is not measurable on the real cage. It stays as a cross-check that reports unexpected crossings.

**Accuracy target (jury criterion "positional accuracy at the crossing"):** wire tip to the real crossing ≤ **3 mm** (95th percentile, 3D) and torch axis ≤ **5°** from the planned direction. Stretch goal: 2 mm.
- **Why 3 mm:** nothing is welded at the event (dummy torch), so the team's acceptance value is 3 mm from the crossing. About 3 mm (half a bar radius) is also where a real arc would start to land on one bar only; a production weld may need a tighter value from nesseler.
- **Global pose target:** only ≤ 10 mm / 1°. It must stay well inside the ±50 mm half-pitch, because the local window does the rest.

## 2. What we are dealing with
**ST1000** (from `ST1000.pxml`): 11 closed loops along the long side (y = 100…1100 mm) and 17 closed loops across (x = 100…1700 mm). All bars are Ø12 B500B with bend radius 30 mm. The two loop families cross only on the **top and bottom faces**: 11 × 17 × 2 = 374 crossings, on a **100 × 100 mm grid** per face. The long loops are outer (340 mm tall), the cross loops inner (316 mm). The side faces carry no crossings.

Consequences:
- **Periodicity is the main failure mode of global registration.** A 100 mm shift aligns most bars too. In the experiment below, an aliased pose still had 69–83% inliers.
- **The cage outline breaks the periodicity:** the loop end legs, the bends, the last bar.
- **The bottom face (187 crossings) cannot be reached from above.** In production the cage is turned over for the other layer (workers tie a few underside crossings so it holds its shape); the robot always works on the top face. On the cage in the photo the robot stands at one end: with 1.27 m reach and a 0.36 m tool, the top crossings within about 1.0 m horizontal of the base are reachable, roughly 80–100 of the 187. The reachability map (§6) gives the real number per cage pose.
- **The camera looks along tool0 z, and the TCP lies almost on the optical axis:** tGun TCP at (−25, 1.6, 361) mm in tool0, camera at z = 81 mm, so the wire tip is about 0.28 m in front of the lens, 6° off axis. Two consequences:
  - Looking straight at a surface needs **≥ 0.33 m camera standoff** (0.28 m plus 50 mm clearance), or an aim offset. The scan planner in `feature/perception-node` already handles this with `aim_offsets_deg`.
  - **The torch is in every depth image.** Mask it, using a static mask rendered from the URDF plus a near-depth gate at < 0.30 m. It also hides a strip near the image centre, so neighbouring views must overlap by about half a footprint.
  - It also rules out a "look again from the pre-weld pose" check: the nozzle sits in front of the crossing in the image.
- **D405 at the standoff we can use:**

  | Item | Value at 0.35 m | Source |
  |---|---|---|
  | Depth noise σ per pixel | ≈ 1.4 mm (model a + b z², `configs/camera/d405.yaml`) | Must be measured (M0) |
  | Absolute depth bias | Up to about ±1–2% | Datasheet: ±2% at 0.5 m |
  | Footprint | 0.66 × 0.37 m, usable inner part about 0.45 × 0.25 m (≈ 4 × 2–3 crossings) | |

  A bar-arm fit over a few hundred points brings the random part below 0.2 mm, so **systematic errors dominate** (§5).

**Quick check of the aliasing claim:** throwaway 2D experiment on the ST1000 top grid, with:
- view limited to 1 m around the base,
- ±4 mm hand-placement noise per bar,
- one bar missing,
- 1.5 mm noise,
- 300 clutter points.

Results:
- **ICP within reach:** from a 20–45 mm prior error it converges to 1.5 mm.
- **ICP outside reach:** from 60–110 mm it stays on a wrong minimum, either the neighbouring bar (≈ 100 mm off) or a stuck pose.
- **Score at the aliases (the score is inlier ratio minus empty ratio):**

  | Pose | Inliers | Empty | Score |
  |---|---|---|---|
  | Truth | 0.89 | 0.03 | 0.85 |
  | Aliases | 0.69–0.83 | 0.10–0.21 | ≤ 0.65 |

  The inlier ratio alone does not separate them; inliers minus free space does.
- **Hypothesis search:** a 5 × 5 search from a prior that was (80, −70) mm off picked the right hypothesis.

## 3. Pipeline
```
prior T_world_cage (last run in data/localization/last_pose.yaml, else the nominal cell config)
   │
A  survey scan: fixed raster over the prior envelope ± 0.20 m, 8–12 views @ ~0.35 m, stop-and-shoot
   │   frames → fuse in world (existing perception.fusion, torch mask, crop below the top layer)
B  global pose (§3.1)  → T_world_cage, score, margin, covariance   ── ambiguous? → fiducial fallback
   │
C  per-crossing refinement (§3.2) on the survey cloud
   │   status OK / REVIEW / SKIP per model crossing
D  re-shots for REVIEW crossings only: views planned from the localized model, oblique, ~0.33 m
   │   refine again; still REVIEW → SKIP (not welded, reported)
E  outputs: measured crossings (CrossingArray), as-built bars (CageModel, collision scene),
           cage pose (tf world→cage), report JSON → planner (feature/weld-planning) + twin
```

### 3.1 Global pose (primary)
Input: the fused cloud (voxel 2 mm, with view directions as in `FusedCloud`) and the model `Cage` (bars in the cage frame).

1. **Top plane.**
   - Run RANSAC on points within the prior envelope (`fusion.fit_support_plane`, or a plane RANSAC on the topmost layer). This sets z, roll and pitch.
   - Keep the points from −30 to +15 mm about the plane. The top face is the measurable layer; the bottom layer, sawhorses and floor are dropped.
   - Also keep the points of the end legs, the vertical part of each loop, which is visible at the cage edge in oblique views.
2. **In-plane directions.**
   - `bars.dominant_directions` on the top-layer points gives two near-orthogonal directions, θ mod 90°.
   - Candidate yaws: θ + k·90° within ±45° of the prior.
   - ST1000 is symmetric under 180° rotation, so the 180° pair is equivalent for crossing positions. Report the symmetric match, and keep IDs by choosing the hypothesis nearest to the prior.
3. **Hypotheses.** For each yaw: in-plane shifts t₀ + (i·p_x, j·p_y), with i, j ∈ [−3, 3] and p the grid pitch from the model (100 mm). That is 49 × 1–2 hypotheses, which covers ±300 mm of prior error.
4. **Robust point-to-axis ICP** per hypothesis, 6-DOF Gauss-Newton.
   - Residual: (distance from the point to the nearest model bar axis) − r_bar, with r free in [5.5, 7.5] mm for the ribs.
   - Use only correspondences where the point's normal or view direction fits a cylinder surface.
   - Huber loss (δ = 2 mm), then trimmed to the best 80%.
   - Model bars are sampled every 5 mm. A KD-tree on the samples is fine at 20–50 k points, a few ms per iteration.
5. **Score** = inlier ratio (|residual| < 3 mm) − **empty ratio**.
   - Empty ratio: the share of model axis samples that the views *should* have seen, but where no point lies within 8 mm.
   - "Should have seen" means inside the frustum and range of some survey view, and not occluded by other model bars. Use a ray cast with the existing Open3D `RaycastingScene` from `perception/synthetic.py`.
   - This term makes a shifted grid lose: it predicts a bar beyond the real outline, or misses the real end leg.
6. **Decision.**
   - Accept the best hypothesis if score ≥ 0.6 **and** margin to the runner-up ≥ 0.10.
   - Otherwise `AMBIGUOUS` → fiducial fallback, or ask for one more survey view that includes a cage corner. The view planner targets the predicted corners of both top hypotheses.
   - Never guess.
7. **Covariance** from the ICP Hessian at the optimum. It is logged and used to size the local windows (3σ, at least 10 mm).

Requirement this creates: **the survey must see at least one cage corner** (two non-parallel outline edges). Otherwise the grid shift cannot be observed. The survey raster includes the nearest predicted corner by construction.

### 3.1b Global pose (fallback: fiducial bootstrap)
- **Board placement:** put the checkerboard (`configs/calib/checkerboard.yaml`) on the cage with one board corner against a marked crossing and one edge along a bar, so T_cage_board is known to ±5 mm / 2°. Mark the spot on the cage with paint.
- **Pose:** the existing `calib.board.detect` + `board_pose` and the hand-eye mount give T_world_board from one view at 0.3–0.4 m. Then T_world_cage = T_world_board · T_cage_board⁻¹.
- **Use:** it only selects the grid hypothesis. ICP from §3.1 step 4 then runs as usual, and the board points are excluded from the cloud by its known rectangle.
- **ArUco variant:** two ArUco markers zip-tied to the cage at known crossings work the same way, are more robust to partial occlusion, and stay on the cage. It is a later option, not needed for the demo.

### 3.2 Per-crossing refinement
For each model crossing c (after the global pose):

1. **Prior:** p₀ = T_world_cage · c.point, together with d_a, d_b and n.
2. **Window:** cloud points within ±60 mm along each bar direction, ±(3σ_global + 20 mm) across, and ±25 mm along n. The 20 mm allows for hand placement and bent bars.
3. **Fit each bar arm separately.**
   - Arm points: within 15 mm of the prior axis (re-centred once on the median of the window points), 15–60 mm from p₀ along the bar. The central ±15 mm holds ties, wire and the other bar.
   - Fit a cylinder (`bars.fit_cylinder`): direction initialized from the prior, radius fixed to the bar radius (or free in [5.5, 7.5] mm), Huber loss.
   - Use both arms of a bar when both are seen, because the straight-line fit over 120 mm is then interpolating. Use one arm if only one is seen, and flag `one_sided`.
   - A bar with 15 mm sag over 1.7 m deviates from a straight line by < 0.1 mm over 120 mm, so a local straight line is enough.
4. **Crossing point:**
   - Closest points of the two fitted axes; the point is their midpoint, which matches the `Crossing.point` convention.
   - **gap** = axis distance − r_a − r_b.
   - Normal = d_a × d_b, oriented toward the camera side.
   - The planner turns this frame into the torch target in the groove (the cone sampler in `feature/weld-planning`).
5. **Quality gates** (config, `configs/localization/default.yaml`):

   | Check | OK | REVIEW → re-shot | SKIP (not welded, reported) |
   |---|---|---|---|
   | Points per arm, arms seen | ≥ 80 points, ≥ 3 arms of 4 | ≥ 30 points or 2 arms | Fewer |
   | Cylinder RMS | ≤ 1.0 mm | ≤ 2.0 mm | More |
   | Direction vs prior | ≤ 8° | ≤ 15° | More |
   | Angle between bars | 75–105° | 60–120° | Outside |
   | Shift ‖p − p₀‖ (in-plane) | ≤ 10 mm | 10–25 mm (hand-placed bar, accepted if the fit is good) | > 25 mm (wrong bar likely) |
   | Gap | ≤ `gap_limit` (config; the real weldable limit is unknown, to be set with nesseler) | | > `gap_limit`: "gap too large" (every gap is logged, so the limit can be changed afterwards) |
   | Bar missing (no points where the model has a bar that should be visible) | | | SKIP "bar missing" |

   Tied or welded state is a separate question. The central ±15 mm residual that we exclude here is exactly the feature `perception.crossings.classify` uses, so the classifier runs on the same window for free.
6. **Neighbour consistency.**
   - Along one bar, the fitted axes of neighbouring crossings must agree within 3 mm laterally and 3° in direction.
   - An outlier among consistent neighbours drops to REVIEW. This catches a fit that locked onto a tie wire or onto the bottom layer.
7. **Unexpected geometry.**
   - Bars that perception v0 finds in the cloud and that no model bar explains are reported as **extra bars** and are added to the collision scene.
   - v0 crossings with no model match are reported as **unexpected crossings**: not welded in the demo, shown in the twin.

### 3.3 Trust rules
- **What is measured:** positions, directions, gap and bar presence are measured. The model never overrides a good measurement, and a model crossing without a good measurement is never welded.
- **Collision scene:** MoveIt and the sim contact monitor use **the as-built bars**. These are the fitted cylinders (top layer) plus the model bars at the localized pose where nothing was measured (bottom layer, sides), all inflated by the configured margin. Today `docs/real_robot.md` notes that the cage is not in the planning scene; this plan closes that gap.
- **Pose prior for the next run:** each run writes `data/localization/last_pose.yaml` (gitignored) with the pose, score and timestamp.

## 4. Scan poses and time
- **Survey (A):**
  - Cage-independent raster over the reachable part of the prior envelope ± 0.20 m.
  - Camera 0.33–0.38 m above the top face, optical axis 0–20° from vertical, with the torch tip kept ≥ 50 mm above the bars.
  - Footprint overlap ≥ 50%, for the torch blind strip and two views per crossing.
  - 8–12 views for a 1.0 × 1.2 m reachable patch, plus 1–2 oblique views (45° elevation) toward the nearest cage corner for the end legs and the outline.
  - Reuse `planning/scan.py` from `feature/perception-node` (IK, capsule collision checks, set cover, NN + 2-opt ordering). Add a "top-face raster" candidate mode and a "must see corner" constraint.
- **Re-shots (D):** for each REVIEW crossing, cluster nearby ones and take one oblique view from the side opposite the occluder, at about 0.33 m. Expect 0–5 views.
- **Capture:**
  - Stop, settle 0.5 s, then average 5 depth frames (the D405 runs at 30 Hz).
  - Use the joint state at the middle of the capture.
  - Do not capture while moving: at 8°/s a 10 ms time-sync error is already about 1.4 mm.
- **Time at the current speed caps** (MoveIt 8°/s, 20°/s²; a typical 15–30° move takes 3–5 s):

  | Stage | Estimate |
  |---|---|
  | Survey, 10 views × (4 s move + 0.5 s settle + 0.2 s capture) | ≈ 50 s |
  | Global + local compute (Open3D/numpy, 50 k points, 100 crossings) | ≈ 3–6 s |
  | Re-shots, 0–5 views | ≈ 0–25 s |
  | **Total, ~90 reachable crossings** | **≈ 1–1.5 min, ≈ 0.7–1 s per crossing** |

  The weld motions at the same caps take about 10 s per crossing, so localization is not the bottleneck. For the live demo patch of 12–20 crossings, the survey drops to 3–4 views (≈ 20 s).

## 5. Accuracy budget
Error of the wire tip relative to the true crossing, per crossing, after local refinement. Values are 1σ per axis. "Now" means the current calibration; "target" means after the M0 corrections.

| Source | Now | Target | How we measure it | How we reduce it |
|---|---|---|---|---|
| Hand-eye `tool0 → camera` | s1/s2 agree to 3.6 mm / 0.34° (≈ 1.5–2 mm at 0.35 m) | 0.7 mm | Board spread and leave-one-out in `make calib-solve`. **Closure test** (below). | 15–20 views, 25–35 cm, larger tilts, board glued flat. Optionally a translation correction from the closure test. |
| D405 depth bias (scale or offset; RGB-only hand-eye does not see it) | ≤ 1–2% → up to 3–7 mm along the view axis at 0.35 m | 0.5 mm | Compare the board plane from depth with the board plane from PnP at 0.25 / 0.35 / 0.45 m (ten frames each) | On-chip self-calibration / tare (realsense-viewer). Otherwise a fitted `depth_scale` and offset in `configs/camera/d405.yaml`, applied in fusion. |
| D405 random noise after the arm fit | 0.2 mm | 0.2 mm | Per-crossing fit covariance; localization repeated 5 times on a static cage | More points, frame averaging |
| Robot: scan pose vs weld pose (URDF FK vs real) | Unknown; GoFa repeatability 0.02 mm, absolute accuracy roughly 1 mm class | 0.5 mm | `calib-capture` with `p` and `j` input on the same view (FK mismatch); closure test at several orientations | Scan from arm configurations close to the weld configuration (same elbow, same wrist side). Common-mode FK errors then largely cancel. |
| TCP (tGun tooldata vs the real wire tip) | Unknown, probably about 1 mm | 0.5 mm | Reorientation test: hold the tip on a fixed point (a cone tip) and rotate ±30° in tGun; the drift shows the TCP error | ABB 4-point TCP calibration on the FlexPendant; check the stick-out length |
| Crossing definition (ribs ±0.8 mm, ovality) | 0.5 mm | 0.5 mm | Gap and residual statistics on the real cage | Free radius in [5.5, 7.5] mm |
| EGM tracking at the target (robot settled) | < 0.1 mm | < 0.1 mm | `/joint_states` vs the command after settling | Dwell until the error is < 0.05° |
| **Total, RSS** | **≈ 3–7 mm (95%), dominated by depth bias and hand-eye** | **≈ 1.3 mm 1σ → ≈ 2 mm (95%), inside the 3 mm target** | Hover test (M5) | |

**Closure test** (the most valuable measurement; it checks the whole camera-to-TCP chain at once):
1. With the board fixed, `make calib-solve` already gives `T_base_board`, the board seen through the camera.
2. On the FlexPendant, in tGun / wobj0, jog the wire tip **by hand, slowly** onto 4 board corners spread over the board, with a sheet of paper as feeler. Read the robtarget each time.
3. The difference between the tip positions and the corners from `T_base_board` is the full chain error: hand-eye, TCP, FK and colour intrinsics.
4. The mean difference is a bias we can correct; the spread is what remains.
5. Do it again at 2 orientations.

Our code never moves the robot here: all of it is pendant jogging, as in calibration capture. The same test with depth instead of colour, using the board plane from the depth cloud, adds the depth bias.

## 6. How it fits the repo
Pure core (no ROS), new package `python/ctrl_weld/localization/`:

| File | Content |
|---|---|
| `__init__.py` | |
| `params.py` | `LocalizationParams.load("default")` from `configs/localization/default.yaml`: windows, gates, hypothesis grid, Huber δ, thresholds |
| `model_prior.py` | Axis samples of the model bars (cage frame), top-layer selection, outline/corner features, visibility prediction for a set of views (Open3D ray cast, shared with `perception/synthetic.py`) |
| `global_pose.py` | `estimate_global_pose(cloud, cage, prior, views, params) -> GlobalPose` (pose, score, margin, runner-up, covariance, status OK/AMBIGUOUS): plane, directions, hypotheses, robust point-to-axis ICP, free-space score |
| `fiducial.py` | `pose_from_board(detection, T_world_cam, T_cage_board)`, a thin wrapper around `calib.board` |
| `refine.py` | `refine_crossings(cloud, cage, T_world_cage, params) -> list[RefinedCrossing]`: model id, measured `Crossing`, gap, shift, rms, points, arms, status, reason. Reuses `perception.bars.fit_cylinder`, `perception.crossings.crossing_frame` / `classify`. |
| `pipeline.py` | `localize(frames, cage, prior, params) -> Localization` with timings. `Localization.as_cage()` returns a `Cage` with the measured crossings, `T_world_cage` set, and per-crossing status, gap and model ids in `meta` (as perception v0 does, so the `cage.model` dataclasses stay unchanged, rule 7). |

Changes to existing code:

| Path | Change |
|---|---|
| `python/ctrl_weld/cage/` | The **ST1000 importer and configurable cage pose** from the parallel agent. On top of it, `cage/as_built.py` (new): a seeded perturbation of a model into a ground-truth "as-built" cage. Perturbations: a global pose offset; per-bar placement noise ±5–10 mm; bar sag or bend of 5–20 mm; 0–3 missing bars, 0–2 extra bars, gaps of 0–5 mm; ties (`cage/ties.py`). Localization always gets the **unperturbed** model; the perturbed one is ground truth (rule 3). Later `cage/ifc.py` (ifcopenshell, `IfcReinforcingBar` swept-disk directrix → `Bar`) produces the same contract. |
| `python/ctrl_weld/planning/scan.py` (from `feature/perception-node`) | Top-face raster mode, the "see a corner" constraint, re-shot views for a list of crossings, and an arm-configuration preference (same elbow and wrist as the weld poses) |
| `python/ctrl_weld/eval/localization.py` (new) and `eval/run.py` | Metrics (below). `make eval-loc CAGE=st1000 SEEDS=0-19` on synthetic raycast scans (`perception/synthetic.py` with the D405 noise model). |
| `python/ctrl_weld/viz/` | Twin layers: the model ghost at the prior pose (grey) and at the localized pose; measured crossings coloured by status; deviation arrows p₀ → p; skipped crossings with their reason as a label |
| `configs/localization/default.yaml` (new) | All parameters above, with units and frames commented |
| `configs/scan/survey.yaml`, `configs/scan/reshot.yaml` (new) | Scan settings |
| `configs/camera/d405.yaml` | `depth_correction: {scale, offset_m}` from M0 |
| Cell config | Cage model name and nominal pose, as delivered by the parallel agent. This is the prior, not truth. |
| `ros2_ws/src/ctrl_weld_perception` (from `feature/perception-node`) | `localize_node`: service `/ctrl_weld/localize` (`std_srvs/Trigger`, like `/ctrl_weld/scan`). It moves through the survey via FJT, captures, localizes, does re-shots and publishes. Move and capture are shared with `scan_node` in one helper. |
| `ros2_ws/src/ctrl_weld_interfaces` | `Crossing.msg` gains `uint32 model_id`, `uint8 quality` (OK / REVIEW / SKIP), `float32 gap`, `float32 shift`. This is a deliberate interface change; update the converters and tests. |
| `ros2_ws/src/ctrl_weld_planner` (from `feature/weld-planning`) | Consumes `/ctrl_weld/crossings`, filters `quality == OK and state == OPEN`, and builds the collision scene from `/ctrl_weld/cage_model` (as-built bars) |
| `Makefile` | `make localize` (calls the service; sim or real), `make eval-loc`, `make loc-smoke` (sim, headless: perturbed cage → localize → metrics) |

`configs/topics.yaml` additions (`pipeline:`):
```yaml
  localize: /ctrl_weld/localize              # std_srvs/Trigger: survey + localize (+ re-shots); response = JSON summary
  cage_pose: /ctrl_weld/cage_pose            # geometry_msgs/PoseStamped, world frame, latched; also tf world -> cage
  localize_report: /ctrl_weld/localize_report  # std_msgs/String JSON: pose, score, margin, per-crossing status, timings (latched)
```
The node publishes the existing `crossings` (measured) and `cage_model` (as-built bars) topics.

**RAPID fallback** (if EGM is not allowed in the demo; the organizers say RAPID only):
- **Survey:** the survey poses are exported as a RAPID module. At each stop the joints are read over RWS (`make robot-state`) while the camera captures from the laptop.
- **Targets:** the result goes out as a **work object** `wobjCage` (= T_world_cage) plus per-crossing robtargets in that wobj. This is the industrial pattern: the plan is in the wobj, the measured offsets are in the targets.

### Tests
- **Unit (synthetic, fast, `tests/unit/test_localization_*.py`):**
  - Global: recovers the pose within 2 mm / 0.2° for prior errors up to ±250 mm / ±20°.
  - Aliasing: with the prior 60–90 mm off, the correct hypothesis wins.
  - Partial view (one corner only) works. With no edge visible, the result is `AMBIGUOUS`, never a wrong pose.
  - Robustness: 10% missing bars, one extra bar, tie clutter.
  - The 180° symmetric case is handled.
  - Refine: hand-placed bar 15 mm off → OK with the right shift; sag 15 mm → OK; gap 2 mm → OK + logged; gap 5 mm → SKIP; bar missing → SKIP; tie wire on one arm → still OK, or REVIEW, never a wrong point; neighbour consistency rejects a planted outlier.
  - Fiducial: board pose → cage pose round trip.
  - Small hand-made fixtures: a 3 × 3 grid, not the whole cage.
- **Eval (`make eval-loc`):** perturbed ST1000 as-built cages from `perception/synthetic.py` raycast scans of the survey views, 20 seeds, numbers into RUNS.md.
- **Sim (`make loc-smoke`, MuJoCo):**
  1. ST1000 in the cell at nominal pose ⊕ a seeded offset (`SIM_ARGS="cage_offset:=..."`, ground truth on `/sim/gt/cage` only).
  2. Run the localize service.
  3. Run the planner hover visit: TCP 10 mm above each OK crossing along the approach.
  4. Measure TCP vs ground-truth crossing from `/sim/gt/*`.
  5. "Move the cage": reset with a new offset, run again, and require the same metrics.

### Metrics for `data/runs/RUNS.md`
| Metric | Definition | Target (sim / real) |
|---|---|---|
| Global pose error | Translation in mm, rotation in deg, vs ground truth (sim) or vs the known displacement (real move test) | ≤ 3 mm / 0.3° (not critical) |
| Ambiguity margin | Best − runner-up score | ≥ 0.10 |
| Per-crossing error | ‖p_measured − p_gt‖, median / p95 / max, over OK crossings | p95 ≤ 1 mm sim, ≤ 3 mm real |
| Frame error | Bar direction / normal error, deg | ≤ 2° |
| OK recall | OK ÷ (ground-truth crossings that are reachable, visible and weldable) | ≥ 0.95 |
| False OK | OK crossings with error > 3 mm, or the wrong bar | **0**, hard requirement |
| Correct SKIP | SKIP with the right reason for planted gap, missing and deviated cases | 100% on synthetic plants |
| Repeatability (real) | Std of p over 5 localizations of a static cage | ≤ 0.5 mm |
| Hover error (real) | Wire tip vs crossing, measured with a feeler gauge / ruler on 10 crossings | ≤ 3 mm |
| Time | Survey s, compute s, re-shot s, s per crossing | ≤ 1.5 min per ~90 crossings |

## 7. Milestones (smallest working demo first)
Each milestone is a commit-sized chunk for review.

- **M0 – Measure, no new robot code.** The robot is moved on the FlexPendant only.
  - Snap the real cage with `make camera-snap` at 0.30 / 0.35 / 0.45 m and record the robtargets.
  - Look at: depth noise and fill on rebar, how ties look, and where the torch appears in the image (mask).
  - Depth bias test on the board.
  - Closure test (§5) and TCP reorientation test.
  - Done when the numbers in RUNS.md replace the "now" column of §5.
- **M1 – Global pose on synthetic data.** `localization/{params,model_prior,global_pose}.py`, `cage/as_built.py`, unit tests, `make eval-loc` for the global part. Needs the ST1000 importer.
  - Done when: 20 seeds, correct hypothesis every time, ≤ 3 mm / 0.3°, AMBIGUOUS instead of wrong when there is no corner.
- **M2 – Per-crossing refinement on synthetic data.** `refine.py`, `pipeline.py`, gates, neighbour check, metrics.
  - Done when: p95 ≤ 1 mm, false OK = 0, the plants are skipped for the right reason.
- **M3 – Offline on real scans (first real result, still no robot code).**
  - Capture 6–10 survey views on the pendant: save the frames plus pose, using the existing `calib-capture` pose prompt. A small `scan-capture` variant writes `data/scans/<session>/`.
  - Run `localize` offline and view it in the twin (`make viz-demo`-style replay).
  - Then move the cage about 50 mm along a straightedge, rescan and compare the pose delta.
  - Done when: repeatability ≤ 0.5 mm, move delta within 2 mm, the hover predictions look right on the twin.
- **M4 – Sim end to end.** `localize_node`, topics, `Crossing.msg` fields, planner consumes measured crossings, `make loc-smoke` with two cage offsets.
  - Done when: hover error p95 ≤ 1 mm in sim, zero collisions, timings logged.
- **M5 – Real robot, hover only.** `make real REAL_ARGS="moveit:=true"` with `robot:=real` and the speed caps unchanged (after `make egm-safety-test` passes).
  - The survey runs via the service.
  - The TCP **hovers 10 mm above** 5, then 20, OK crossings, in a Pilz LIN approach.
  - Measure the miss with a feeler gauge.
  - **Demo v0** = this milestone with one 3 × 4 crossing patch.
- **M6 – Demo hardening.**
  - The full approach to the crossing (contact distance per the jury, still no contact force).
  - Re-shots.
  - The fiducial fallback wired in.
  - The twin layers.
  - A rehearsal of the demo script, three times in a row, with timings in RUNS.md.

## 8. Demo script: "move the cage, it still works"
1. **Start.** Twin in the browser. The cage on the sawhorses at the marked position. The robot at `scan_start`.
2. **Run 1.**
   - Run `make localize`. The robot does the survey (about 20 s for the demo patch).
   - The twin shows the fused cloud, the grey model ghost snapping onto it, and the crossings turning green (OK), yellow (re-shot) or red (SKIP, with a reason such as "gap 4 mm").
   - The robot hovers or approaches the open crossings of the patch.
3. **Disturb.**
   - A team member slides the cage about 5–10 cm and turns it a few degrees by hand.
   - For the second variant, roll the robot stand instead.
   - Optionally, pull one bar visibly out of line, or slip a 5 mm spacer under one bar.
4. **Run 2.**
   - Run `make localize` again. The twin shows the old pose ghost, the new pose and the delta as text ("moved 74 mm, 3.1°").
   - The moved crossings are found again. The pulled bar shows a deviation arrow; the spacer crossing shows "gap too large, skipped".
   - The torch goes to the crossings again.
5. **Proof.**
   - Hold a feeler gauge or ruler at two crossings while the tip hovers, on camera.
   - The report on screen: per-crossing error statistics, skips with reasons, s per crossing.

## 9. Risks and mitigations
| Risk | Effect | Mitigation |
|---|---|---|
| D405 depth on dark, ribbed, shiny rebar is sparse or biased | Few points per arm, bias | M0 first. Average 5 frames. Use the D405 high-accuracy preset. Set exposure for steel. Free radius. Bias correction from the board. |
| Grid aliasing with no corner in view | Pose off by 100 mm, so every crossing is wrong | Free-space score, margin test, corner-forcing survey view, fiducial fallback. AMBIGUOUS stops the run; it never welds. |
| Torch occludes the image centre | Blind strip, missed arms | URDF-rendered mask + depth gate; 50% overlap; re-shots |
| Torch tip too close to the bars when scanning straight down (TCP 0.28 m in front of the lens) | Collision during the scan | Standoff ≥ 0.33 m, aim offset, as-built collision scene in MoveIt, sim contact check before real |
| Hand-eye or depth bias larger than budgeted | Systematic miss of 3–5 mm | Closure test, then a bias correction; scan with arm configurations near the weld configurations |
| Tie wire or a neighbouring bar captured in an arm fit | Wrong point | Central ±15 mm excluded, tube gating, neighbour consistency, RMS and direction gates |
| Real cage differs from ST1000 (other spacing or size) | Prior wrong | Ask the organizers for the real model; pitch and outline come from the model, nothing is hard-coded. Model-free v0 reports unexpected crossings. |
| Reach: only part of the top face reachable | Fewer crossings | Reachability map in the report; demo patch chosen inside it; moving the stand is part of the story |
| Bottom face unreachable | 187 crossings out of scope | State it in the pitch; turning the cage over is the plant process |
| Slow robot (8°/s) | Long survey | Patch-sized demo survey; survey ≪ weld time anyway; raise the caps only deliberately, never past the safety rules |
| EGM or ROS not allowed at the event | No live survey | RAPID survey module + RWS joints + `wobjCage` export (§6) |
| Time sync between frame and joints | mm errors | Stop-and-shoot only, joints sampled during the still capture |

## 10. Open questions
1. Is the lab cage exactly ST1000? If not, can we get its PXML or IFC before the event? The README says it "may differ".
2. What tolerance will the jury use for "positional accuracy", and do they want the tip touching, at contact distance (about 15 mm stick-out), or hovering?
3. Is moving the stand allowed during the run (the cage is turned over for the bottom layer, so only the top face is in scope)?
4. May we mark the cage (paint, ArUco on two bars) and leave the checkerboard on it during the demo?
5. Will EGM be allowed for the demo, or must the final motion be RAPID? This decides the M5/M6 path.
6. How far will the cage be moved in the demo (cm, degrees)? It sets the survey margin; ±0.20 m / ±20° is planned.

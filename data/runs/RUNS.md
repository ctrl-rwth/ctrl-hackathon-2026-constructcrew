# Run log

One line per measured run: date, git commit, command, seed(s), result.

| Date | Commit | Command | Seeds | Result |
|---|---|---|---|---|
| 2026-11-26 | 8dfb380 | `make sim-smoke` (CAGE=beam, d405 848x480 @ 30 Hz, noise on) | 0 | PASS. RTF (/clock vs wall) 1.000, joint_states 200 Hz, camera 30.0 Hz, FJT current->+0.15 rad (j1,j4,j6)->current in 3.0 s: SUCCESSFUL, max feedback error 0.22 mrad, final error 0.006 mrad; INVALID_JOINTS goal -> -2 |
| 2026-11-26 | 8dfb380 | `ros2 launch ctrl_weld_bringup sim.launch.py cage:=beam` 25 s, camera default 30 Hz full res | 0 | RTF 1.00 (0 s dropped), 299 frames / 10 s; in-node per frame: render 11.5-14 ms (RGB + depth pass, contended), noise 16-18 ms, publish 0.5 ms. Start pose auto-lifted 0.30 m (home TCP is inside the 0.4 m beam) |
| 2026-11-26 | 8dfb380 | same, `cage:=mat` (+ `twin:=true`) | 0 | RTF 1.00, ~29 fps; render 11-12 ms, noise 19-22 ms; twin mirrored joints, camera, cloud, gt cage + contacts |
| 2026-11-26 | 8dfb380 | standalone `WristCamera.render`, d405 848x480, mat s0 at home, 20 frames, idle GPU | 0 | render (RGB + depth) median 3.7 ms, depth noise 14.6 ms; decimation 2 (424x240): 7.8 / 3.5 ms. Physics: mj_step 22 us (mat, 950 geoms) / 45 us (beam, 1381 geoms, in contact) -> ~40x real time without camera |
| 2026-11-26 | 8dfb380 | `pytest tests/unit/test_sim_cell.py::test_tracking_error` (SimRunner, feed-forward on) | - | 3-point trajectory, up to 0.5 rad in 1.5 s: max joint tracking error 0.30 mrad (< 2 mrad test bound), SUCCEEDED |
| 2026-11-26 | 2257f34 | `make eval CAGE=beam SEEDS=0-19` (8 views, D405-like 1280x720, stride 2) | 0-19 | 840 GT crossings (676 seen), 641 detected, 0 unmatched. OPEN recall 0.848 (seen: 0.970), precision 0.832; without needs_review: recall 0.578, precision 0.861. State acc. (matched) 0.877; confusion gt open/tied/welded -> det open/tied/welded/missed: [390 0 0 70] [36 147 0 117] [43 0 25 12]. Pos. error mean 0.66 / median 0.25 / p95 5.71 mm; normal median 0.7 deg, p95 42.6 deg. 5.1 s/scene detect (bars 4.7) + 2.5 s scan |
| 2026-11-26 | 2257f34 | `make eval CAGE=mat SEEDS=0-19` (8 views, D405-like 1280x720, stride 2) | 0-19 | 680 GT crossings (680 seen), 631 detected, 0 unmatched. OPEN recall 0.979, precision 0.861; without needs_review: recall 0.929, precision 0.878. State acc. (matched) 0.891; confusion: [372 0 8 0] [26 164 1 49] [34 0 26 0]. Pos. error mean 0.72 / median 0.23 / p95 1.80 mm; normal median 0.7 deg, p95 7.3 deg (19 flipped). 3.7 s/scene detect (bars 3.4) + 2.2 s scan |

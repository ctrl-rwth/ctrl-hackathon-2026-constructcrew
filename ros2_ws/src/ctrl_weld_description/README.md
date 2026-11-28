# ctrl_weld_description

Cell description: world + stand + robot (from config) + parametric weld head
+ wrist camera. Frames, margins and inertia assumptions: `docs/decisions/ADR-005`.

| File | Contents |
|---|---|
| `urdf/cell.urdf.xacro` | Top level. Args are generated from `configs/{robot,camera,weld_head,cell}/*.yaml`; defaults equal the default configs. |
| `urdf/weld_head.xacro` | Macro `ctrl_weld_weld_head`: adapter, torch body, bent neck, nozzle, `weld_tcp`, cable box, clamp bracket, camera bracket (primitives; collision inflated by `margin`; no inertials). |
| `urdf/wrist_camera.xacro` | Macro `ctrl_weld_wrist_camera`: body box, `camera_link`, `camera_color_optical_frame`, `camera_depth_optical_frame`. |
| `launch/view.launch.py` | robot_state_publisher + joint_state_publisher (home pose) + optional RViz. |
| `config/view.rviz` | RobotModel + TF, fixed frame `world`. |

## Usage (inside the Docker image)
```bash
make urdf ROBOT=gofa_crb15000_12_127 CAMERA=d405     # -> data/urdf/cell.urdf
python3 -m ctrl_weld.description --camera d405 --out /tmp/cell.urdf
ros2 launch ctrl_weld_description view.launch.py robot:=gofa_crb15000_12_127 camera:=d405 weld_head:=dummy_torch rviz:=true
```
Always generate the URDF through `ctrl_weld.description.build_cell_urdf()` (the
launch file does): it adds the robot link inertials (the ABB macro lacks them),
the weld-head payload inertial (tooldata `load` on `weld_adapter`) and the stand,
sawhorse geometry from `configs/cell` (`ctrl_weld.cell`). Bare
`xacro urdf/cell.urdf.xacro` gives an empty `stand` frame and no inertials.

Tests: `make test-ros` (the robot and camera configs process, expected links and
joints exist, all moving links have inertials, tool chain hangs off `tool0`).

# ctrl_weld_description

Cell description: world + table + robot (selected by config) + parametric weld head
+ wrist camera. Frames, margins and inertia assumptions: `docs/decisions/ADR-005`.

| File | Contents |
|---|---|
| `urdf/cell.urdf.xacro` | Top level. Args are generated from `configs/{robot,camera,weld_head,cell}/*.yaml`; defaults equal the default configs. |
| `urdf/weld_head.xacro` | Macro `ctrl_weld_weld_head`: adapter, torch body, bent neck, nozzle, `weld_tcp`, cable box, camera bracket (primitives; collision inflated by `margin`). |
| `urdf/wrist_camera.xacro` | Macro `ctrl_weld_wrist_camera`: body box, `camera_link`, `camera_color_optical_frame`, `camera_depth_optical_frame`. |
| `urdf/inertia.xacro` | Solid cylinder / box inertial macros. |
| `launch/view.launch.py` | robot_state_publisher + joint_state_publisher (home pose) + optional RViz. |
| `config/view.rviz` | RobotModel + TF, fixed frame `world`. |

## Usage (inside the Docker image)
```bash
make urdf ROBOT=gofa_crb15000_12_127 CAMERA=d435i     # -> data/urdf/cell.urdf
python3 -m ctrl_weld.description --camera zivid2_plus_m60 --out /tmp/cell.urdf
ros2 launch ctrl_weld_description view.launch.py robot:=gofa_crb15000_12_127 camera:=d405 weld_head:=dummy_torch rviz:=true
```
Always generate the URDF through `ctrl_weld.description.build_cell_urdf()` (the
launch file does): it also adds the robot link inertials, which the ABB macro lacks.
Bare `xacro urdf/cell.urdf.xacro` gives the default cell without robot inertials.

Tests: `make test-ros` (every robot × camera config processes, expected links and
joints exist, all moving links have inertials, tool chain hangs off `tool0`).

# Contact between two bars (mirrors ctrl_weld.cage.model.Crossing).
# Frame: the enclosing message's header.frame_id. Units: metres.
uint8 STATE_OPEN = 0              # no connection yet: needs a weld
uint8 STATE_TIED = 1              # tie wire present
uint8 STATE_WELDED = 2            # weld bead present / welded by us
uint8 STATE_UNKNOWN = 3           # classifier undecided: ask the operator

uint32 id
uint32[2] bar_ids
geometry_msgs/Point point         # contact point between the bar surfaces
geometry_msgs/Vector3 dir_a       # unit tangent of bar_ids[0]
geometry_msgs/Vector3 dir_b       # unit tangent of bar_ids[1]
geometry_msgs/Vector3 normal      # unit normal of the bar plane, toward the accessible side
uint8 state
float32 confidence                # classifier confidence for `state`, [0, 1]
# Localization quality (ctrl_weld.localization.refine); UNSET for other sources.
uint8 QUALITY_UNSET = 0
uint8 QUALITY_OK = 1              # measured, all gates passed: may be visited / welded
uint8 QUALITY_REVIEW = 2          # measured, a gate is borderline: re-shoot before use
uint8 QUALITY_SKIP = 3            # not measured or failed a gate: never visited
uint8 quality
float32 gap                       # m, bar surface gap (NaN if not measured)
float32 shift                     # m, in-plane distance from the model prior (NaN if not measured)

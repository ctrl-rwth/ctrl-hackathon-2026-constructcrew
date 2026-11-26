# One rebar as a polyline centreline (mirrors ctrl_weld.cage.model.Bar).
# Frame: the enclosing message's header.frame_id. Units: metres.
uint32 id
float64 radius                    # nominal or fitted bar radius [m]
string role                       # "longitudinal", "stirrup", "grid_x", ... (free text)
geometry_msgs/Point[] points      # >= 2 centreline points

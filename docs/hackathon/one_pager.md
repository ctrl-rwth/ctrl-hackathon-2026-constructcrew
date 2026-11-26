# One-pager — draft

**Challenge:** find every open crossing on a partly tied rebar cage and reach it with an ABB cobot at a weld angle, without collisions.

**Approach:** wrist RGB-D scan → fused cloud → cylinder fit of every bar → bar pairs in contact = crossings → open/tied/welded classification → weld pose per crossing → MoveIt collision-free plan → execution with close-up refinement.

**Results:** _fill in from `data/runs/RUNS.md`._

**Open dataset:** _link._ **Repo:** _link._

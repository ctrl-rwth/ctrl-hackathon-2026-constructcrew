# The industrial problem behind "Weld the Cage"

This note explains the real production problem at nesseler, and the numbers we use to judge a solution. It is for the team, and later for the jury and the nesseler pitch.

Every statement is marked as one of three kinds:

- **[nesseler]**: told to us by nesseler, or written in their challenge README.
- **[source]**: from a standard, datasheet or study. The list is at the end.
- **[estimate]**: our own assumption or calculation. We must check it on site or with nesseler.

## 1. Today's process

1. Workers bend the bars and put them in position to make a reinforcement cage. **[nesseler]**
2. Workers tie the bar crossings by hand with wire ("rödeln"). The ties hold the bars in position during fabrication, transport and concreting. **[nesseler]**
3. The cage goes into the formwork and is concreted. **[nesseler]**

The tying step is manual, slow and repetitive. Skilled workers are hard to find. nesseler wants to replace part of the tying with welding. Welding is the connection they prefer, but it is hot and bright work, so today it is also done by hand. **[nesseler]**

nesseler makes many individually designed precast elements. Each cage is different, so a fixed welding machine (like a mesh-welding line) is of little use. A robot that finds the crossings by itself fits this better. **[nesseler]**

## 2. Scope for now

- The bars are already in their final position. The robot does not place bars. **[nesseler]**
- The cage shapes are relatively simple and mostly flat, like ST1000 (two flat layers of bars). **[nesseler]**
- We only "reach" each crossing with a dummy torch. There is no real welding at the event. **[nesseler]**

## 3. Plan versus reality

The plans come as IFC files with full 3D geometry. **[nesseler]** For ST1000 we also have PXML machine data, a Rhino model and a GLB model.

But the real cage is not the plan:

- **Positions differ.** Workers place the bars by hand, so each bar can be some millimetres to centimetres away from its planned position. **[nesseler]** The robot must use the plan only as a first guess and measure the real crossings with the camera.
- **Bars are not perfectly straight.** At some crossings the two bars do not touch. **[nesseler]**
  - With wire this does not matter: the tie pulls the bars together.
  - With welding it does matter: a weld cannot bridge a large gap.
  So the robot must measure the gap at every crossing, weld only where the gap is small enough, and flag the rest for a worker.

## 4. Tying practice and the partial-automation workflow

**Practice today:** every crossing at the edge of the cage is tied, but only every other crossing inside. **[nesseler]** We did not find this rule in a standard. It is plant practice.

**Likely workflow with a robot** (our guess, not confirmed by nesseler) **[estimate]**:

1. Workers place the bars, as today.
2. Workers tie only enough crossings to hold the bars in position.
3. The robot scans the cage, finds the open crossings, checks the gap at each one, and welds the ones it can.
4. The robot reports the crossings it rejected (gap too large, no access). A worker ties those.

**Open choice:** does the robot weld *every* remaining crossing, or only every other one, like the wire practice? Welding all of them makes a stiffer cage but costs more robot time. This is a question for nesseler.

## 5. ST1000 in numbers

### 5.1 What the model contains

ST1000 is a column-base cage, 1.80 × 1.20 × 0.40 m, 92 kg, all bars Ø12 mm B500B. **[nesseler]**

From the PXML and GLB files **[source: nesseler model files, our reading]**:

| Item | Value |
|---|---|
| Bars | 28 closed loops: 11 run along x (at y = 100 … 1100 mm), 17 run along y (at x = 100 … 1700 mm) |
| Bar pitch | 100 mm in both directions |
| Layers | 2 flat layers, crossing planes at z = 42 mm (bottom) and z = 358 mm (top), 316 mm apart |
| Crossings per layer | 17 × 11 = 187 |
| Crossings total | **374** (matches the README) |
| Vertical legs of the loops | cross nothing (they lie outside the other bar set) |

How we computed this: a throwaway Python script read the `crossings` node of `ST1000.glb`. That node holds one merged mesh of 374 small spheres (radius 10 mm). We split it into connected parts and took the bounding-box centre of each sphere. Every centre lies within 6 mm of a point on the 100 mm grid, so we snapped each one to a grid index *i* = 1 … 17 (along x) and *j* = 1 … 11 (along y), plus the layer. The ST1000 importer that is being built in parallel should reproduce these counts; they make a good unit test.

### 5.2 Edge and inner crossings

**Definition used:** a crossing is an *edge* crossing when one of its two bars is an outermost bar of its layer (*i* = 1 or 17, or *j* = 1 or 11). All other crossings are *inner* crossings.

**Every other** inner crossing means a checkerboard: we keep the inner crossings where *i* + *j* is even, so that the pattern lines up with the corners. (The other parity gives 134 instead of 136; the robot code uses that odd parity since 2026-11-29, operator choice, `weld_split(parity=1)`.)

| Group | Per layer | Both layers | Share of 374 |
|---|---:|---:|---:|
| Edge crossings | 52 | **104** | 27.8 % |
| Inner crossings | 135 | **270** | 72.2 % |
| Inner, every other (checkerboard) | 68 | **136** | 36.4 % |
| Edge, every other (checkerboard) | 26 | 52 | 13.9 % |
| Wire practice total (all edge + every other inner) | 120 | **240** | 64.2 % |

### 5.3 Who connects what: scenarios

| Scenario | Workers tie | Robot welds | Connected in total | Robot share of connected |
|---|---:|---:|---:|---:|
| A. Wire practice, split: workers tie all edges, robot does every other inner | 104 | 136 | 240 | 57 % |
| B. Workers tie all edges, robot welds all inner | 104 | 270 | 374 | 72 % |
| C. Workers tie every other edge, robot welds all the rest | 52 | 322 | 374 | 86 % |
| D. Workers tie every other edge, robot completes the wire pattern (other edges + every other inner) | 52 | 188 | 240 | 78 % |

**[estimate]** We do not know yet if every other edge crossing (C, D) holds the bars well enough for transport to the robot cell. nesseler must confirm the minimum pre-tie pattern.

### 5.4 The bottom layer: flip the cage

Half of the crossings (187) are in the bottom layer, 316 mm below the top layer. From above, the torch would have to reach them through a 100 × 100 mm mesh opening (about 88 mm clear between Ø12 bars), which is too tight for the torch and the wrist camera. So the robot only welds the top layer, and the cage is **turned over** for the other layer. **[team]** Workers probably also tie a few crossings on the underside so that the bars hold their positions when the cage is turned. **[estimate]** For one robot pass this means: 187 reachable crossings per side, two passes per cage, and the pre-ties are split over both layers.

## 6. When can a crossing be welded? (gap criterion)

**What the standards say [source]:**

- Welding of reinforcing steel is covered by **DIN EN ISO 17660**. Part 1 covers load-bearing joints. Part 2 covers *non-load-bearing* joints, also called *tack welds* ("Heftschweißungen"). Their only purpose is to hold the bars in position during fabrication, transport and concreting. The designer may not count on their strength. This is our case: the weld replaces a wire tie.
- ISO 17660-2, Table 2: for cross joints with MAG welding (processes 135, 136) the recommended bar diameter range is 6 to 50 mm, and *d*min / *d*max should be ≥ 0.4. ST1000 has Ø12 on Ø12, so the ratio is 1.0. (OK)
- The weld must not significantly reduce the load-bearing capacity or ductility of the bar, and must not embrittle it. Weld length and throat thickness follow the welding procedure specification (WPS).
- The plant needs a manufacturer qualification to ISO 17660-2 and a welding coordinator (ISB, ch. 5.4 and 7.3). This is a precondition for production, not for the hackathon.
- B500B is a weldable reinforcing steel grade (DIN 488). (OK)

**What we did not find [unverified]:** neither the ISO 17660-2 preview, nor the ISB book on welding reinforcing steel (based on ISO 17660 and DVS guideline 1708) gives a maximum gap between two crossing bars. The full text of ISO 17660-2 (Figures 2 and 3) and DVS 1708 may say more. We have not read them.

**Closest general rule [source]:** ISO 5817 (quality levels for fusion welds), imperfection 617 "incorrect root gap for fillet welds", for material thicker than 3 mm. *h* is the gap, *a* is the throat thickness of the fillet weld:

| ISO 5817 level | Allowed gap *h* | With *a* = 3 mm |
|---|---|---:|
| D (moderate) | ≤ 1 mm + 0.3 *a*, max 4 mm | 1.9 mm |
| C (intermediate) | ≤ 0.5 mm + 0.2 *a*, max 3 mm | 1.1 mm |
| B (stringent) | ≤ 0.5 mm + 0.1 *a*, max 2 mm | 0.8 mm |

ISO 5817 also notes that a larger gap can sometimes be compensated with a larger throat. The throat *a* = 3 mm for a tack weld on Ø12 is our guess, not a WPS value.

**Working criterion [open]:** we don't know the real limit, and the ISO 5817 numbers above (about 1 to 2 mm) are probably too conservative for a tack weld on rebar, where a larger throat can bridge more. Until nesseler's welding coordinator gives a value, the gap limit is a **config parameter**, not a fixed number. We measure and log the gap at every crossing, so the reject rate can be computed for any limit afterwards:

| Measured gap between bar surfaces | Action |
|---|---|
| ≤ limit (config, to be set with nesseler) | weld |
| > limit | reject: do not weld, flag for a worker (tie with wire) |

The gap is the distance between the two bar surfaces along their common normal: the distance between the two fitted bar axes minus the two radii (6 + 6 mm). Note that the ribs of B500B bars add about ±1 mm of surface variation **[estimate]**, so a gap measurement below about 1 mm is hard to trust.

## 7. Metrics

### 7.1 Detection

We classify each crossing as **open**, **tied** (wire) or **welded**, and each open crossing as **weldable** or **rejected**.

| Metric | Definition | Target [estimate] | Why |
|---|---|---|---|
| Open-crossing recall | open crossings found / open crossings in the cage | ≥ 0.99 | A missed crossing stays unconnected. That is a quality defect. |
| Open-crossing precision | crossings called open that really are open / crossings called open | ≥ 0.95 | A false "open" means a weld on a tied crossing: it wastes time and burns the wire, but is not dangerous. |
| Tied-crossing recall | tied crossings found / tied crossings | ≥ 0.95 | Same error seen from the other side. |
| Position error | distance from detected to true crossing point | ≤ 3 mm (see 7.2) | Torch accuracy. |
| Gap error | measured gap − true gap | ≤ ±0.5 mm | The reject decision depends on it. |

Our perception v0 on synthetic scans (not the real cage) reached open recall 0.97 / 0.98, open precision 0.83 / 0.86 and a median position error of 0.25 mm (see `PLAN.md` and `data/runs/RUNS.md`). **[measured, synthetic only]**

### 7.2 Positional accuracy at the torch

The weld goes into the small saddle where two Ø12 bars meet. At the event nothing is welded (dummy torch), so the target is: **the wire tip ends within 3 mm of the real crossing point**. **[team]** A real weld may need a tighter value; the welding engineer at nesseler should give it.

Error sources:

| Source | Value | Kind |
|---|---|---|
| Robot pose repeatability (GoFa CRB 15000-12/1.27) | 0.02 mm | [source] ABB datasheet |
| Robot absolute accuracy | not known for our unit; ABB's optional "Ultra Accuracy" gives 0.1 mm | [source] / [unverified] |
| D405 depth accuracy | ±2 % at 50 cm (±10 mm); ideal range 7 to 50 cm | [source] Intel datasheet |
| Hand-eye calibration | two sessions agreed within 3.6 mm / 0.34° | [measured] PLAN.md |
| Plan vs real bar position | some mm to cm | [nesseler] |

Conclusion **[estimate]**: a single far scan is not enough. The calibration error alone (3.6 mm) uses up the 3 mm budget. We need a close-up look at each crossing (camera at about 10 to 20 cm, where the D405 is far better than at 50 cm) and we should correct the torch target relative to the bars seen in that close-up view.

### 7.3 Time per crossing and per cage

**Manual tying [source]:**

| Method | Time per tie | Source |
|---|---:|---|
| Hand, with pliers | 8.9 s | Vi 2006 (CSAO field study, video timing) |
| Battery tying tool | 4.2 s | Vi 2006 |
| Hook / semi-automatic tool / tying machine | 8 to 9 s / 6 to 7 s / 4 to 5 s | Badgujar et al. 2019 (IRJET) |

These times include moving from tie to tie. Vendor claims of 0.5 to 1.5 s per tie count only the tool's own cycle.

**Robot targets [estimate]:** 10 s per crossing for the hackathon demo (move, close-up check, approach, dwell, retract), 5 s per crossing for production (on par with a tying tool). Scan time per cage is not included yet.

**Cycle time per cage** (ST1000, from section 5.3):

| Scenario | Worker tying at 8.9 s | Robot at 10 s | Robot at 5 s |
|---|---:|---:|---:|
| Baseline: all by hand, wire pattern (240 ties) | 35.6 min | – | – |
| Baseline: all by hand, tying tool at 4.2 s (240 ties) | 16.8 min | – | – |
| A (104 tied, 136 welded) | 15.4 min | 22.7 min | 11.3 min |
| B (104 tied, 270 welded) | 15.4 min | 45.0 min | 22.5 min |
| C (52 tied, 322 welded) | 7.7 min | 53.7 min | 26.8 min |
| D (52 tied, 188 welded) | 7.7 min | 31.3 min | 15.7 min |

The point: the robot does not need to be faster than a worker. It needs to free the worker. In scenario A the worker time drops from 35.6 min to 15.4 min per cage (−57 %), and in D to 7.7 min (−78 %). The robot runs while the worker prepares the next cage. **[estimate]**

### 7.4 Outcome per cage

| Metric | Definition | Target [estimate] |
|---|---|---|
| Fraction auto-completed | crossings the robot welded / crossings assigned to the robot | ≥ 0.95 |
| Rejected-crossing rate | crossings rejected (gap too large, no access) / crossings assigned to the robot | measure it; unknown today |
| Missed crossings | assigned crossings left unconnected without a flag | 0 |
| Collisions | contacts with the cage, stand or trestles | 0 |
| Worker time per cage | tying before + fixing rejects after | lower than the 35.6 min baseline |

The rejected-crossing rate is the most important unknown. It depends on how straight the bars are and how well the pre-ties pull them together. We should measure it on the real cage at the event: scan it, measure the gap at every open crossing, and record the distribution in `data/runs/RUNS.md`.

## 8. Open questions for nesseler

1. Weld every remaining crossing, or every other one like the wire practice?
2. Which crossings must workers tie so that the cage holds its shape? Is every other edge crossing enough?
3. What is the largest gap the welding coordinator accepts for a tack weld on Ø12 B500B? Is there a WPS we can use?
4. Is the cage turned over to weld the bottom layer? Which underside crossings do workers tie so that it holds its shape when turned?
5. How large are the real deviations from the IFC plan (mm)? Is there measured data?
6. What is today's labour time per cage, and the target cycle time for a robot cell?

## Sources

- nesseler, challenge README "Weld the Cage" and cage model ST1000 (PDF, PXML, 3DM, GLB), hackathon data (not in git).
- ISO 17660-2:2006, *Welding — Welding of reinforcing steel — Part 2: Non load-bearing welded joints*, clauses 5–7, Table 2 (preview): https://cdn.standards.iteh.ai/samples/41195/85091dc343e749dd807e89623b22258b/ISO-17660-2-2006.pdf ; catalogue entry: https://www.iso.org/standard/41195.html
- ISB e.V. (M. Blum), *Schweißen von Betonstahl nach DIN EN ISO 17660:2007 und DVS RiLi 1708:2009*, Ernst & Sohn, ch. 5.4, 6.5, 6.11, 8.3: https://www.isb-ev.de/wp-content/uploads/2022/11/isb_Schweissen_von_Betonstahl_web.pdf
- ISO 5817 (2003/2014/2023), imperfection 617 "incorrect root gap for fillet welds"; for example the 2003 text: http://www.scalofrios.es/soldadura/pag/pdf/iso_5817.pdf , and TWI overview: https://www.twi-global.com/technical-knowledge/job-knowledge/a-general-review-of-the-causes-and-acceptance-of-shape-imperfections-part-2-068
- Vi, P. (2006), field study of a rebar tying machine, Construction Safety Association of Ontario: https://www.maxusacorp.com/wp-content/uploads/CSAO-Safety-Report.pdf
- Oregon State University (2022), report on a stand-up rebar tying tool (reviews Vi 2006 and Badgujar et al. 2019): https://www.maxusacorp.com/wp-content/uploads/MAX-RB401T-E-OSU-Research-Report-4.1.2022.pdf
- ABB, GoFa CRB 15000 datasheet (pose repeatability 0.02 mm): https://new.abb.com/products/robotics/robots/collaborative-robots/crb-15000
- Intel RealSense D405 product page (ideal range 7–50 cm, depth accuracy ±2 % at 50 cm): https://www.intelrealsense.com/depth-camera-d405/

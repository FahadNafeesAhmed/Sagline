# Sagline

Sagline finds trees that threaten power lines while a survey drone is still
in the air. It reads the LiDAR scanner's feed as it arrives and finds:
- the ground, the wires and the poles;
- the curve each conductor hangs in, and where that conductor would hang on
  the hottest day and in a strong wind;
- the trees, and which of them are too close to a conductor or could fall on it.

A ranked list of trees comes out during the flight. After it come work orders,
GIS layers and a 3D viewer.

It was built for an airframe like Colony's Trinity: cruising at 100 km/h with
a RIEGL VUX-120, and an NVIDIA Jetson as the onboard computer. All numbers
below were measured on a laptop RTX 5060, not on a Jetson.

## Scoreboard

Measured on the 10 DALES test tiles that were never looked at during
development: 8 with power lines, 2 without. Laptop RTX 5060, not a Jetson.

| What was measured | Result |
|---|---|
| Wire points found (precision / recall against the DALES labels) | 0.94 / 0.97 |
| Conductors separated and fitted | 505 of 928 labelled conductor pieces matched (54%); 83% of fitted conductors match one |
| Sag, against a catenary fitted to the labelled wire | median error 0.9 cm; RMSE 17.8 cm on the 366 spans whose labelled wire covers at least 80% of the span (70 cm over all 383) |
| Trees truly inside 3 m of a wire, flagged P1 or P2 | 256 of 356 (72%) |
| P1/P2 flags that are truly inside 3 m | 427 of 515 (83%); 18 flags were not trees |
| Flags on the two tiles with no line | 0 |
| Speed at the simulated scan rate (0.53 M points/s) | 2.5 M points/s processed; kept up on every tile; worst lag 1.1 s |
| Speed at the VUX-120's full 2 M points/s | 2.4 M points/s overall, but 4 of 10 tiles fell behind (worst lag 4.1 s) |
| Time from scanning a tree to its alert | median 3.0 s; at most 8.4 s |

"Truly inside 3 m" uses the DALES labels: the shortest distance from the
tree's labelled vegetation points to the labelled wire. P1 and P2 are the two
top priorities, defined below.

## What it does, step by step

The flight is cut into 40 m blocks along the route. Each block is handled
once all of its points, plus a 25 m margin on each side, have arrived.

1. **Ground.** A simple morphological filter (SMRF) builds a ground model.
   Every point gets a height above ground.
2. **Classes.** Points are grouped into 0.5 m voxels. A small neural network
   (31 shape features, two hidden layers of 128) labels each voxel ground,
   vegetation, wire, pole, building or other. It runs on the GPU with CUDA, or
   on the CPU.
3. **Poles.** Tall thin columns are pole candidates. A candidate counts only
   if wire reaches its top (at least 15 wire points within 3 m). A thick
   column that is mostly vegetation is rejected. Rejected candidates are kept
   in the output with the reason.
4. **Spans and conductors.** Wire between two poles forms a span. Its
   conductors are separated and each is fitted with a catenary (the curve a
   hanging cable makes). Wire not hung between two found poles becomes a
   partial span. Bent pieces are split at the corner pole.
5. **Hot day and wind.** The conductor type cannot be seen from the air. Four
   common types are tried; a type is plausible if the fitted sag implies a
   sensible tension (3 to 35% of its breaking strength). For each plausible
   type, the IEEE 738 heat balance gives the conductor temperature. A
   sag-tension change of state then moves the conductor to two states:
   - the hot day: 35 °C, almost no wind, full current, up to 75 °C conductor;
   - blowout: 287 Pa of wind blowing it sideways.
   The worst plausible type sets each state. Each state is applied as a
   change from where the wire was seen: the hot day lowers it by the extra
   sag, and blowout swings it out to either side.
6. **Trees.** A canopy height model is split into crowns from their tops.
   Small, thin segments (under 150 points, 80% of them within 0.7 m of their
   axis) are poles the classifier called vegetation, and are dropped.
7. **Risk.** For each tree, the shortest distance to every conductor is found
   in all three states (survey, hot day, blowout). Points lying on a conductor
   (within 0.3 m) or inside a pole's column are wire or pole, not tree, and do
   not count. Priority:
   - **P1, act now:** worst-case clearance under 1 m;
   - **P2:** under the 3 m work-planning clearance;
   - **P3:** inside it within three years of growth (0.6 m a year), or tall
     enough to reach a conductor if it fell straight from its base.
8. **Wire with no fitted curve.** Some wire is never fitted: service drops,
   short pieces, wire seen only in fragments through a crown. Unfitted wire
   points still count, with their surveyed position only, if three things hold:
   - they form a straight thread;
   - no pole, roof or other object point is within 1 m;
   - a fitted conductor lies within 15 m.
   The work order says when this applies.
9. **Alerts.** A P1 or P2 tree is written to `alerts.jsonl` as soon as its
   span is final, during the flight.

After the flight, Python tools turn the run into:
- **work orders** (CSV and a printable HTML page), each P1/P2 tree with a side
  view and a cross-section of its span;
- **GeoJSON and KML** layers;
- a **3D viewer**: one HTML page with WebGL, no libraries, that shows the
  classified points, the conductors in all three states and the flagged
  trees;
- **tree vigour** from a multispectral orthomosaic (Sentera 6X bands):
  - NDVI and NDRE per crown;
  - a tree is flagged when its NDRE is far below the flight's other trees;
  - a weak tree that can fall onto a conductor is called out.

## Data and how it was tested

The tests use DALES 2: aerial LiDAR of Surrey, BC, labelled point by point
(power lines, poles, trees, buildings and more). DALES has no flight times,
so `sagline.prepare` simulates the order in which a VUX-120 on a straight
corridor flight would have measured the points. The simulated aircraft
flies at 120 m and 27.8 m/s, with three tilted scan lines (nadir, forward
and backward). The hidden labels are kept aside and used only for scoring.

- **Training:** the classifier was trained on DALES training tiles.
- **Development:** every setting marked "validation tiles" in
  `configs/dales2.cfg` was chosen on four held-out training tiles: 5095_54455,
  5110_54495, 5145_54460 and 5180_54435.
- **Test:** the 11 DALES test tiles. One of them, 5135_54435, was run once
  early on as an end-to-end check, before the validation split existed, and
  its scores were seen. The headline numbers therefore use the other 10;
  all 11 are given as well.

## Results

### Per test tile

| Tile | Labelled wire points | Conductors matched / labelled | Encroaching trees flagged | P1/P2 flags | Truly inside 3 m | Not trees |
|---|---|---|---|---|---|---|
| 5080_54400 | 0 | no line | no line | 0 | | |
| 5080_54470 | 30,440 | 131 / 192 | 41 of 50 | 114 | 93 | 4 |
| 5100_54440 | 15,278 | 86 / 172 | 47 of 54 | 107 | 96 | 1 |
| 5100_54490 | 11,190 | 67 / 209 | 46 of 82 | 84 | 71 | 5 |
| 5120_54445 | 35,456 | 45 / 70 | 29 of 36 | 47 | 33 | 1 |
| 5135_54430 | 314 | 2 / 17 | 0 of 16 | 0 | 0 | 0 |
| 5140_54390 | 8,238 | 34 / 57 | 60 of 65 | 80 | 77 | 1 |
| 5150_54325 | 32,735 | 92 / 143 | 29 of 41 | 56 | 39 | 5 |
| 5155_54335 | 0 | no line | no line | 0 | | |
| 5175_54395 | 6,646 | 48 / 68 | 4 of 12 | 27 | 18 | 1 |
| 5135_54435 (seen early) | 79,816 | 17 / 48 | 0 of 0 | 20 | 0 | 6 |

An "encroaching tree" is a DALES tree with a labelled point within 3 m of
labelled wire. It counts as flagged when one P1/P2 segment holds at least 30%
of its points.

With 5135_54435 included, 256 of 356 encroaching trees are still flagged: that
tile has no tree inside 3 m of its line. It adds 20 flags, none truly inside
3 m and 6 of them not trees, so 427 of 535 flags (80%) are truly inside 3 m.

### Where it misses

100 of the 356 encroaching trees were not flagged by that rule. For 25 of
them, a P1/P2 segment covers part of the tree, but less than 30%. Of the
other 75:
- **69** lie next to wire that was never fitted with a curve. That wire was
  recognised as wire (a median 94% of the points around each tree), but it
  was seen only in fragments: the labelled conductor pieces have a median of
  29 points. 49 of the 69 are on two tiles, 5100_54490 and 5135_54430.
- **5** were assessed, but their clearance came out too large.
- **1** is vegetation that no tree segment holds.

So the main gap is wire seen in fragments, as on development tile
5145_54460. Using unfitted wire more freely would catch some of these trees,
but on the development tiles it added far more false flags (see Limits).

### Other measures, 10 test tiles

- **Poles carrying wire:** 143 of 181 found (79%); 143 of the 154 found are
  real (93%). DALES labels many wooden poles that carry distribution wire
  "light pole", so a found pole counts if any labelled pole with wire at its
  top stands there. Against the "utility pole" class alone, precision is
  0.49: 72 of the other detections are labelled light poles.
- **Conductor fit:** the wire points sit a median 3.3 cm (in height) from
  their fitted curve.
- **Tree clearance:** on 920 trees within 10 m of a wire, our survey
  clearance is on average 0.36 m shorter than the true one (the cautious
  side), and 0.83 m off either way.
- **Tree height:** 0.18 m off on average.
- **Tree segments:** 33% overlap one DALES tree well (intersection over union
  at least 0.5).
- **Point classes:**

| Class | Precision | Recall | IoU |
|---|---|---|---|
| ground | 0.946 | 0.999 | 0.946 |
| vegetation | 0.975 | 0.910 | 0.889 |
| wire | 0.939 | 0.968 | 0.910 |
| pole | 0.403 | 0.446 | 0.269 |
| building | 0.976 | 0.908 | 0.889 |
| other | 0.647 | 0.797 | 0.555 |

Pole points are hard to label one by one. Poles are found as objects, from
the wire at their tops, which is why the pole count above is much better.

### Speed

| Replay | Scan rate | Processed | Compute time for flight time | Worst lag | Median alert delay | Kept up |
|---|---|---|---|---|---|---|
| Simulated rate | 0.53 M points/s | 2.52 M points/s | 47.9 s for 225.6 s | 1.1 s | 3.0 s | all 10 tiles |
| VUX-120 full rate | 2.00 M points/s | 2.41 M points/s | 50.0 s for 60.2 s | 4.1 s | 1.5 s | 6 of 10 tiles |

- The simulated rate comes from the DALES point density at 100 km/h. The
  current VUX-120 (the VUX-120²³) measures up to 2 M points/s, by RIEGL's
  data sheet; the first version measured up to 1.5 M. To test 2 M, the same
  feed is replayed 3.2 to 4.6 times faster. That tests the computer at that rate; a
  real 2 M points/s scan would also be denser, which this does not test.
- A run keeps up when its lag stays under two blocks of flight time.
- Each tile ran twice at each rate and the faster run is kept, because the
  laptop was in use for other work.
- At full rate, the four tiles that fell behind ran at 1.4 to 1.9 M
  points/s, so their lag grew. A long, dense corridor at full rate
  would need a faster computer or a lower scan rate.

### Development tiles, for comparison

On the four validation tiles the same program flagged 73 of 99 encroaching
trees (74%). 127 of its 214 flags (59%) were truly inside 3 m, and 32 were not
trees.

One change was made after the test runs had started, and before any test
score was seen. A development tile showed hot-day positions moved sideways
by a fitting artefact (step 5 above). After the fix, the test tiles were run
again from the start. Nothing was changed after the test scores were seen.

## Build and run

The core is C++17 with CUDA (CMake, Ninja), built here under WSL2 Ubuntu.
`SAGLINE_CUDA_ARCH` picks the GPU targets: 87 for Jetson Orin, 120 for RTX 50.

```
bash scripts/build_core.sh ~/sagline-build   # builds sagline_onboard and runs the unit tests
python -m sagline.prepare --config configs/dales2.cfg --out data/streams data/dales2/test/5135_54430.laz
~/sagline-build/sagline_onboard --stream data/streams/5135_54430.sls --config configs/dales2.cfg --out out/5135_54430
python -m sagline.evaluate --config configs/dales2.cfg --runs out --report reports/one.json 5135_54430
python -m sagline.report --run out/5135_54430 --stream data/streams/5135_54430.sls --out reports/5135_54430
python -m sagline.viewer --run out/5135_54430 --stream data/streams/5135_54430.sls --out viewer/5135_54430
python -m sagline.health --run out/5135_54430 --image ortho_6x.tif
```

`--rate-scale` replays the feed faster than it was recorded, to test a
denser scan or the scanner's full rate.

## Limits, stated plainly

- **Laptop, not Jetson.** Every timing here is from a laptop RTX 5060 and its
  CPU. The ground filter runs on the CPU, and a Jetson Orin has fewer, slower
  cores, so it will be slower. That has not been measured.
- **Simulated scan order.** DALES has no timestamps. Real VUX-120 data adds
  return numbers, scan angles and navigation error; none of that is tested.
- **Hot day and blowout cannot be checked.** DALES records one moment, so
  only the surveyed position of each conductor can be scored. The conductor
  type is unknown and the worst plausible of four types is used. On the
  development tiles this moved the conductor toward a flagged tree by a median
  of 2 cm, 0.7 m at the 90th percentile, and 2.5 m at most.
- **Weather is assumed.** The survey day is taken as 15 °C with a light wind.
  In flight, the aircraft's own air temperature should be used.
- **Trees are hard to separate.** Neighbouring crowns merge or split. On the
  development tiles only 27% of tree segments overlap one DALES tree well
  (intersection over union at least 0.5). So the encroachment score counts a
  tree as caught when one flagged segment holds at least 30% of its points.
- **Sparse lines.** Wire that no conductor fit holds is used only within
  15 m of a fitted conductor. On the development tiles, using it further out
  as well would have added 5 correct tree flags and 109 false ones.
  Where a line is too sparse to fit (development tile 5145_54460
  has 351 wire points in all), most of it is unused, and only 5 of the 15
  trees inside 3 m of it were flagged.
- **Wire seen only in part.** Where only part of a conductor was scanned,
  its curve is extrapolated over the rest of the span. On the development
  tiles, 10 of the 146 P1/P2 flags against a fitted conductor had their
  closest point more than 10 m past the scanned wire. Their work orders say
  so.
- **Clearances are planning assumptions.** 3 m for P2 and 1 m for P1 are
  stand-ins; the real figures come from the utility's vegetation standard and
  the line voltage.
- **Fall-in** assumes a straight fall from the trunk base, with no lean.
- **Tree vigour** was tested only on synthetic images: DALES has no imagery,
  and no Sentera 6X data was available.

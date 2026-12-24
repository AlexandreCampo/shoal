# The simulator in full

Controllers are written in Python (topic controllers). The formulas below show how the simulator itself writes the same things.

## 1. The robot

A disc 7 cm across (radius 3.5 cm), driven by two wheels 5.3 cm apart, top
wheel speed 12 cm/s, hence a top turn rate `wmax` of 2 × 0.12 / 0.053 ≈ 4.5
rad/s. It moves kinematically: no forces, no inertia; overlaps between robots
are removed by pushing them apart, and a robot that stands still (speed 0)
holds its ground against a moving one. Walls stop robots.

Time advances in ticks of 0.1 s. At each tick every robot senses the world
as it stands at the start of the tick (its neighbours' LEDs and messages as
they were at the end of the previous tick), runs its controller, and then all
robots move.

Each robot has its own clock: `t` is the time since the start plus an offset
drawn at random for each robot (0 to 1,000 s). Robots share no clock; only
differences of time are meaningful. By default all clocks run at the same
rate and all robots run their controller at the same instants; with
`"clock_skew": s` in the scenario, each robot's clock runs at its own rate,
between 1 − s and 1 times real time: the robot misses that share of its
control cycles (its wheels and LED keep their values meanwhile) and its `t`
counts only its own cycles, so clocks drift apart.

## 2. What a robot senses

A scenario gives its robots some of these groups of senses; a controller
that uses a sense its scenario does not give is rejected.

(Shoal: this table describes the simulator itself. A program of the workspace does not see these units: its orders and
distances go from −1 to 1, see “Controllers written in Python”.)

| Group | Names | What they are |
|---|---|---|
| (always) | `t`, `dt`, `t_state`, `type`, `vmax`, `wmax`, `speed`, `turn` | own clock (s), tick length (0.1 s), time in the current state of this machine, own type (0, 1, …, for swarms of several types), top speed (m/s), top turn rate (rad/s), the wheel commands as last set |
| (always) | `noise`, `noise2` | two random numbers in [−1, 1], new at every tick, from a stream of their own: `noise` is uniform; `noise2` is derived from it (2 × frac(9973 × (noise + 1) / 2) − 1), uniform too and nearly independent of it. A teacher that takes its random choices from them can be imitated exactly: a network reads the same two numbers as its inputs `random` and `random2` |
| proximity | `prox0` … `prox7`, `prox_x`, `prox_y`, `prox_max` | eight sensors around the body, sensor k pointing at k × 45° counterclockwise from the front (0 front, 2 left, 4 back, 6 right); each reads an intensity from 0 (nothing within the proximity range, 15 cm from the body unless the scenario says otherwise) to 1 (contact), growing linearly as the obstacle gets closer, for robots and walls alike; `prox_x`, `prox_y` are the sum of the readings as a vector in the robot's frame (x forward, y left); `prox_max` the largest reading |
| neighbours | `count`, `sum`, `mean`, `nmin`, `nmax`, `nearest`, and inside them `nb.dist`, `nb.bearing`, `nb.led`; `nb_range` | the robots within the neighbour range (50 cm unless the scenario says otherwise): distance (m), bearing (rad, relative to the robot's heading, counterclockwise positive), LED colour; see section 3 |
| neighbour_headings | `nb.heading` (inside the aggregates) | each neighbour's heading relative to the robot's own (rad, counterclockwise positive; 0 when it faces the same way). In scenarios with `"heading_lag": true` it is the heading the neighbour had one tick ago, when it set the message now received: a vector (x, y) that a neighbour broadcast in its own frame is then, in the robot's frame, (nb.dist·cos(nb.bearing) + x·cos(nb.heading) − y·sin(nb.heading), nb.dist·sin(nb.bearing) + x·sin(nb.heading) + y·cos(nb.heading)) |
| messages | `msg.NAME` (own), `nb.NAME` (a neighbour's) | each robot broadcasts up to 8 numbers, declared under `"messages"`; a neighbour's values are those it broadcast at the previous tick |
| compass | `heading` | own heading (rad, −π to π) |
| ground | `ground`, `ground_value` | the floor reading (0 outside, otherwise the area's `sensed` or its id) and the area's value. The scenario setting `"ground_sensor": "front"` puts the sensor one body radius ahead, on the rim. Omitting it or choosing `"center"` reads at the centre. This also applies to neural inputs `on_area` and `area_value`. Pickup, delivery, time spent in an area and pheromone sensing still use the centre. |
| light | `light` | light intensity where the robot stands (0 to 1): exp(-d² / (2 falloff²)) at d metres from the lamp, `falloff` being the scenario's (a very large one gives the same light everywhere); 0 in the shadow of another robot if the scenario casts shadows, and 0 where a load (below) hides the lamp |
| light_direction | `light_dir` | bearing of the light (rad, relative to heading) |
| led | `led` (to set it) | the robot's own LED: 0 (off), 1, 2 or 3 |
| gripper | `carrying` (to read), `grip` (to set) | `grip = 1` closes the gripper: on a source the robot loads an item, if it carries none; `grip = 0` opens it and releases the item: in a nest the item is delivered, anywhere else it is lost. In a scenario with objects on the floor, a closing gripper takes the nearest object under the robot's body (within 3.5 cm of its centre), if the robot holds nothing, and an opening one puts it down on the floor where the robot stands. `carrying` is 1 while the robot holds an item or an object |
| load | `load_seen`, `load_dist`, `load_bearing` | in a scenario with a load that robots push: `load_seen` is 1 when the load's centre is within the load range (1 m unless the scenario says otherwise) and it is perceived at this tick; then the distance (m) and bearing (rad, relative to the robot's heading) of its centre; all three 0 otherwise. Against the load the distance reads the load's radius plus the robot's. The proximity sensors read the load as they read a wall |
| objects | `obj_count`, `obj_dist`, `obj_bearing` | the objects lying on the floor within the object range (20 cm from the robot's centre unless the scenario says otherwise): how many there are, and the distance (m) and bearing (rad, relative to the robot's heading, counterclockwise positive) of the nearest one (both 0 when there is none). An object in a gripper is not on the floor. Objects are flat: robots drive over them, the proximity sensors do not see them, and several can lie at the same place |
| odometry | `odo_d`, `odo_dth` | what the wheel encoders measured during the previous tick: the distance moved forward (m) and the rotation (rad). The wheels slip (see noise) and robots get pushed, so a position integrated from these drifts |
| identity | `id` | the robot's own number, different for every robot; most scenarios do not give it: robots are anonymous |
| fields | `field1` … `field4` | the value of each scalar field of the scenario (see `fields` in section 5) where the robot stands, with the noise of the light (relative); 0 for fields the scenario does not have. In a scenario with `energy`, every field reads 0 while the robot does not observe (see `observe`) |
| energy | `battery`, `pad` | in a scenario with `energy` (section 5): the battery's charge as a fraction of its capacity (0 to 1, no noise); `pad` is 1 when the robot's centre is on a dock pad where no robot is docked, else 0. This group also gives the act `observe` |

The proximity sensors, seen from above (the robot moving up the page):

```
        1   0   7
      2  (robot)  6
        3   4   5
```

0 ahead, 1 front left, 2 left, 3 back left, 4 behind, 5 back right, 6 right,
7 front right: sensor k points at k × 45° counterclockwise from the front.

The light: a scenario has at most one lamp (`"light"`: its place, or a shape it
is drawn in at each trial, its `falloff`, and whether robots cast shadows).
`light_dir` is the bearing of that lamp, with the bearing noise; it is not an
average of several lights. In the shadow both `light` and `light_dir` read 0,
so `light > 0` tells whether `light_dir` means anything.

A neighbour is perceived only when its broadcast arrives: a lost message
(see noise) means that neighbour is missing from every aggregate for that
tick. Robots can always see one another's LEDs when they have the
`neighbours` sense; setting one's own LED needs `led`.

**Local messages for networks.** A scenario
with the section `"messages"` (and the sense `messages`) gives the networks
of the engine (modules and supermodules) a channel of their own, as a
range-and-bearing board would:

```
"messages": {"range": 0.5, "occlusion": true, "loss": 0.1, "bearing": false, "bits": 0}
```

- what is sent: each tick, a network with an output named `msg` sends one
  number, tanh of that output, in [−1, 1]; with `"bits": 1`, one bit (its
  sign, −1 or 1). A robot whose network has no output `msg` sends nothing; a
  dead or docked robot neither;
- what arrives: the next tick, the messages of the senders whose centre is
  within `range` (m, 0.5 by default), unless another robot's body crosses the
  line between the two centres (`occlusion`, on by default); each is lost
  with probability `loss` (a message received corrupted is rejected, as by a
  CRC: it counts as lost);
- with `"bearing": true` the receiver knows where each message came from
  (with the bearing noise of section 4);
- what a network reads (inputs named so, or supermodule inputs reading these
  sources): `msg_count` (n / (n + 5)), `msg_mean` and `msg_max` (of the values
  received; 0 when none), `msg_x`, `msg_y` (the mean of value × the unit vector
  toward each sender; with bearing only), and the raw values `msg0` … `msg7`,
  as the obstacle sensors: with bearing, the value of the nearest sender in
  each of the 8 sectors (0 ahead, counterclockwise); without, those of the 8
  nearest senders, nearest first; 0 where there is none.

This channel is separate from the language's message fields above (`msg.NAME`,
which travel with the neighbour records). Controllers
written in the language use it too, under the same names as networks: they read
`msg_count`, `msg_mean`, `msg_max`, `msg_x`, `msg_y`, `msg0` … `msg7` (and,
with the board, `msg_int0` … `msg_int7`) as senses, and send with `msg =
formula` (in [−1, 1]); a controller that assigns `msg` anywhere sends every
tick, as a network with an output `msg` does (with `silent_zero`, 0 sends
nothing).

**The range-and-bearing board.** It has 8 emitters and 8 receivers, evenly distributed around the robot. Bodies hide
messages, the intensity falls with the distance, and the stronger of two messages
that reach one receiver masks the other.
With `"board": true` in the section `"messages"`:

```
"messages": {"range": 0.15, "board": true, "occlusion": true, "loss": 0, "bits": 0}
```

- each robot carries 8 infrared transceivers at k × 45° (0 ahead,
  counterclockwise, as the proximity sensors), each covering a 45° sector;
- what is sent: `msg` on all 8 emitters, or `msg_out0` … `msg_out7` on one
  (an emitter whose own value is 0 sends `msg`); 0 is silence (`bearing` and
  `silent_zero` are implied and not written). A network sends tanh of its
  outputs `msg` and `msg_out0` … `msg_out7`;
- a copy sent by emitter j reaches the robots inside j's sector, and arrives
  at the receiver that faces the sender, the next tick, with the intensity
  (2r / d)² cos(e) cos(a): d the distance between the centres (2r = 7 cm at
  contact, intensity 1), e and a the angles off the emitter's and the
  receiver's axes (at most 22.5°). It is decoded only above the receiver's
  sensitivity, the intensity on axis at `range` ((7 / 15)² = 0.22 for 15 cm;
  off axis the reach is a little shorter, 13.9 cm at a sector's edge), and
  unless another robot's body crosses the line between the two centres
  (`occlusion`, on by default);
- masking: each receiver decodes one message per tick, the strongest; the
  others arriving there are lost. A decoded message is then lost with
  probability `loss` (a corrupted message, rejected); collisions are not
  modelled (real messages are shorter than a tick);
- what is read: `msg0` … `msg7`, the value decoded in each sector (0 where
  none); `msg_int0` … `msg_int7`, its intensity, read with the light's
  relative noise (section 4): the distance follows as 2r / √intensity, with
  errors that grow with distance; `msg_count` (n / (n + 5), n the sectors that
  decoded one), `msg_mean` and `msg_max` over them; `msg_x`, `msg_y`, the mean
  of value × the sector's direction, weighted by intensity.

Without `"board"`, every robot within range receives one value.

A scenario may also put a message into a robot: with the section `"inject": {"first": 5, "every": 10,
"value": 1, "ticks": 1}`, from `first` (s) and every `every` s, a robot drawn
at random sends `value` for `ticks` ticks in place of its own message (it needs
the section `"messages"`).

**LEDs seen by networks.** With the
section `"leds": {"range": 0.6, "occlusion": true, "colours": 3}` and the sense
`neighbours`, a network reads the LEDs of the robots whose centre is within
`range` (the neighbour range by default), unless another robot's disc crosses
the line between the two centres (`occlusion`, on by default), as they were at
the end of the previous tick: for each colour k (1 to 3), `ledk`, how many
robots it sees showing it, n / (n + 5), and `ledk_x`, `ledk_y`, the mean unit
vector toward them (0 when none). `colours`: how many colours an LED can show
(with 1, any lit LED shows colour 1: one signal). A network sets its LED with
an output `led`: colour round(1.5 + 1.5 tanh(led)). The controller language
still sees LEDs (`nb.led`) without occlusion.

**Placement at a distance.** `"robots": {"spacing": 0.12}`: the least distance
between two robots' centres when they are placed (by default their diameter +
2 mm: no overlap).

### Pheromones

Use the `pheromone` sense and a `pheromone` section together. The simulator allocates a field only for scenarios that use it. This example starts with one permanent reference trail. Copy it into a scenario that already defines the arena, robots and duration.

```json
{
  "senses": ["proximity", "pheromone"],
  "pheromone": {
    "cell": 0.005,
    "saturation": 1,
    "threshold": 0.01,
    "advantage": 0.01,
    "trail": {
      "points": [[-1.1, 0], [1.1, 0]],
      "profile": "cosine",
      "half_width": 0.06,
      "peak": 1,
      "half_life": 0,
      "clearance": 0.25,
      "random_rotation": true,
      "offset": 0.35
    }
  }
}
```

**Shape and placement.** Distances are in metres. The centreline joins successive points by straight segments, with rounded ends. Add points to approximate curves. Coordinates are relative to the centre of the arena. The simulator draws a random shift along the local y axis in `[-offset, offset]`, then rotates the whole path about the arena centre if requested. Zero offset and fixed orientation are the defaults. The whole band, including its half-width, must clear the outer walls and any central pillar by `clearance`. The placement uses its own seeded random stream.

**Varying the path between trials**

For a mixture, replace `points` in `pheromone.trail` with `shapes`. This example gives the straight path a 75% chance and the bent path a 25% chance. Each trial independently draws a length between 1.5 and 2.2 m.

```json
{
  "shapes": [
    {"name": "Straight", "weight": 3, "points": [[-1, 0], [1, 0]]},
    {"name": "Bent", "weight": 1, "points": [[-1, -0.1], [0, 0.2], [1, -0.1]]}
  ],
  "length": {"min": 1.5, "max": 2.2},
  "half_width": 0.06,
  "clearance": 0.25,
  "random_rotation": true,
  "offset": 0.35
}
```

| Value of `length` | Effect |
| --- | --- |
| Omitted | Keep each path as drawn. |
| `1.8` | Scale every path to 1.8 m. |
| `{"min": 1.5, "max": 2.2}` | Draw uniformly over the range. |
| `[{"metres": 1.5, "weight": 1}, {"metres": 2.2, "weight": 3}]` | Draw 1.5 m with probability 25% and 2.2 m with probability 75%. |

Length is the distance along the entire centreline in metres. Scaling preserves proportions and the centre of the path’s bounding box. Width and clearance stay fixed. All length options also work with a single `points` path. Lists allow 1–64 options, each weight defaults to 1, and zero disables an entry. Use nonnegative weights with a positive total and distinct shape names. Each path takes 2–256 points.

Shape, length and placement have separate random streams keyed by the trial seed. Reuse a task and seed to compare controllers on identical geometry. A small sample may have unequal counts even when weights are equal. The simulator checks enabled combinations at load time, including range endpoints. It tries up to 256 poses per trial while keeping the sampled shape and length. A failed placement reports an error. For a tight fit, reduce the maximum length, width or clearance.

In Swarm Lab, open **Edit → Pheromones** to draw paths and set the distribution. **Generate another trial** samples the next development seed. **Watch trial** on the task page replays that sample with the teacher. Neither action records an evaluation.

**Profile.** Choose `cosine` for a raised cosine that reaches zero at the edges, `gaussian` for a Gaussian cut off at the half-width, or `uniform` for a flat band. Gaussian `sigma` defaults to one third of the half-width. Concentration ranges from zero to `saturation`. A 5 mm grid is the default. Readings use bilinear interpolation, which smooths edges over about one cell. The grid is limited to four million nodes per layer.

**Sensor.** The full forward angle is set by `pheromone.aperture` in degrees (default 45°, maximum 180°). A 30° cone spans ±15° from the robot’s heading. It checks nine bearings at 5, 15 and 25 mm beyond the robot radius. For a standard robot these distances from its centre are 40, 50 and 60 mm. By default the readings are exact. With `pheromone.noise` set to 0.03, each bearing’s strongest reading is multiplied by an independent uniform factor in [0.97, 1.03] before saturation, thresholding and direction selection. Errors repeat for each seed, robot and tick, including the paired own-only audit. Empty fields stay silent. Noise is a fraction from 0 to 1.

| Input | Meaning |
| --- | --- |
| `pheromone` | Strongest reading. Below `threshold` both scalar inputs are zero. |
| `pheromone_dir` | Bearing in radians, positive left and negative right. Zero if the winning side fails to beat the other side and straight ahead by more than `advantage`. |
| `pheromone_x`, `pheromone_y` | Additional network inputs giving the forward and left components of the direction vector, scaled by the strongest reading. |
| `pheromone_ux`, `pheromone_uy` | Network inputs giving the same direction with unit length whenever detected. Both are zero when no mark reaches the threshold. |

**Drops and evaporation.** Add `"drops": {"radius": 0.025, "half_life": 30}` inside `pheromone` to enable deposits. Omitting `trail` permits a blank arena with drops only. A controller instruction such as `deposit = 0.6` requests one drop on this tick. The robot leaves it at its centre before motion. By default strength declines quadratically to zero at the radius. Robots all sense before any deposits become visible. Each pulse is consumed once. Without `drops`, deposition has no effect. A network output named `deposit` produces `max(0, tanh(output))`. The trail and deposits decay independently. A half-life of zero keeps that layer permanent. A positive half-life halves its strength every specified number of seconds. Deposits accumulate up to saturation, which also caps the combined reading.

**Robot-laid trail shape and dose.** The optional `pheromone.drops.profile` is `parabolic` by default. Choose `gaussian` for a circular Gaussian cut off at three standard deviations. The nominal radius R always denotes the equivalent parabolic radius in metres. The Gaussian uses σ = R / (2 √(1 − exp(−4.5))), about 0.503 R. This gives the two shapes the same peak and integrated dose for an isolated mark before grid sampling, clipping and saturation. A wider nominal radius increases the total deposited amount as R² at a fixed peak. Effective sensed width depends on overlap, sensor threshold and age.

The optional nonnegative `pheromone.drops.gain` defaults to 1. It multiplies each positive deposit command before the saturation cap. It changes dose per tick while the controller determines when to mark. Replay stores the scaled pulses, applied gain, nominal radius and Gaussian σ. For example, `"drops": {"radius": 0.028, "profile": "gaussian", "gain": 1, "half_life": 120}` uses σ ≈ 14.1 mm. The independent pre-drawn trail under `pheromone.trail` retains its own width and profile controls.

**Whose marks can a robot sense?** Choose **Visible marks** when running a task that has drops, or set `pheromone.drops.visibility` in the scenario. The option changes sensing only. It adds no neural input, controller weight or information about who made a mark. A pre-drawn reference trail remains visible in every mode.

| Mode | Deposits reaching the sensor |
| --- | --- |
| `shared` (default) | All robots’ marks, including the receiver’s own |
| `own` | Only this robot’s marks |
| `others` | All robots except this one |
| `none` | No deposited marks |
| `audit` | Same as shared, with a second decision to measure the effect of peers |

Filtering occurs before saturation. The three modes that require per-robot grids (`own`, `others`, `audit`) allow up to 64 million extra grid cells per simulated world. Use `shared` for routine training. Trace events are `[time, x, y, strength, robot_index]`, with a zero-based robot index. In the replay, select a robot to see the filtered field for that robot in own-only or others-only trials. An unselected arena shows the physical marks even when sensing ignores them.

Audit mode reports `responses.empty` and `responses.loaded` in each run. Each controller cycle contributes to one group. When the signal changes, a copy of the pre-decision controller repeats the decision with only self-deposits and any static trail. The copy uses the same pose, load, memory and random draws. Only the original decision affects the simulation. `motor_changed` counts changes above 10⁻⁶ in speed or turn. `peer_required` counts detections that disappear in the copy. For such detections with nonzero bearing, `toward` and `away` count changes in the turn command relative to the copy. These counts describe the immediate response. To measure changes in deliveries caused by access to other robots’ marks over the whole trial, compare shared and own-only trials with identical starting seeds.

**Automatic food transfer.** Set `"automatic_transfer": true` on a scenario with areas of kind `source` and `nest`. A source may specify the numeric ID of its `nest`. At placement and after each motion and collision step, the simulator loads one item onto an empty robot in a source that has food. Only entry into a compatible nest removes it and increments deliveries from its original source. Extra source visits while loaded and nest visits while empty have no effect. Transfer ignores grip commands and does not change wheel commands. A source without stocks never runs out. Loose objects require manual grip mode.

The `gripper` sense exposes `carrying` as 0 or 1. Leave out `ground` for blind foraging. The simulator still scores contact. Use `items_delivered` for the item count, `total_delivered_value` for the sum of their source values, and `delivery_rate` for returns per robot per minute. Set the window to the trial duration to count every delivery. Items in transit earn nothing. For a single bounded fitness case with `"optimize_mean": true`, evolution ranks controllers by the raw mean of that case across trials. Its bound is a reporting benchmark. Crossing the bound does not cap the score or stop evolution early. Add `"sources": [1]` to isolate source 1. The replay shows load, pickups and deliveries, including outstanding items at the end. Its purple overlay approximates concentration from the drops. Click a robot for its actual sensor reading.

**Starting regions and changes in food availability.** Use `robots.placements` with a nonempty array of shapes in place of `robots.placement`. Each trial samples one region for the whole swarm with equal probability. Position sampling uses the normal robot-radius margin. The trace records the chosen shape as `initial_region`. With automatic transfer, the optional `source_schedule` lists the source IDs that can supply new items before and after a single change. An empty object leaves all sources open.

```json
{"before":[1,2],"after":[2],"fraction":[0.4,0.6]}
```

This closes source 1 at a uniform fraction of the trial between 40% and 60%, rounded up to a simulation tick. Each fraction is strictly between 0 and 1. The switch and region have independent random streams, so matching seeds yield matching changes and starts. Changing availability preserves previously collected food, controller state and pheromones. The schedule supplies no controller input. The replay shows inactive sources in grey, the transition time and the active set.

**Search coverage.** `search_coverage` samples the centres of empty robots once per second outside the nest. A square grid centred at the arena origin spans the arena. Set `cell` in metres (default 0.20). Its side in cells is the full arena extent divided by the cell width, rounded up. Eligible cells have centres inside the arena by at least the robot radius and outside every nest. In each quarter of the scoring window, count the distinct eligible cells visited by any empty robot, then divide by the number eligible. Report the average of these four fractions, or zero when no cells qualify. A repeated pass earns no extra credit within that quarter. This measures ground searched, including trips along familiar routes. It cannot establish that a robot found food.

**Sustained return.** `sustained_delivery_rate` divides its scoring window into four equal intervals. For each, count delivered value per minute. Average the mean of the four rates and the lowest of the four, weighting both equally. An item delivered exactly at an interval boundary counts in the interval ending there. `sources` can restrict the measure to a list of IDs. To optimise it over seeds, use a single bounded case with `optimize_mean` enabled. Keep `total_delivered_value` as a separate unbounded measure for the raw count when every item is worth one. An optional `coverage_weight` from zero (default) to one multiplies this rate by `1 + coverage_weight × search_coverage`. For example, a weight of 0.25 and 40% coverage increase a rate of 10 to 11. Zero returns always score zero. Use the same `window` and `cell` on a separate `search_coverage` measure to track the bonus.

**Trail measures.** Only the originally placed trail determines these scores. A robot reaches it when its centre is within the half-width. All three measures use the final `window` seconds, sampled every tick. Use the full duration for cumulative scoring.

| Measure | What is averaged |
| --- | --- |
| `trail_discovery` | Fraction of the swarm that has already reached the trail, averaged over time. Earlier discoveries contribute longer. |
| `trail_retention` | Fraction of robot time spent within the trail, counting time after each robot first reaches it. Zero when no robot has arrived. |
| `trail_progress` | Absolute speed along the centreline in m/s averaged over the swarm and time. Both directions count. Steps off the trail, entry steps and standing still contribute zero. Each step is capped at maximum speed. |

The measures track presence and travel. Reversals count as travel. Use an additional measure if the goal requires reaching the far end. In the replay, green shows the original trail and violet shows deposited material. Click a robot to see the sampled sector, concentration and bearing at the displayed pose.

## 4. Noise

Three levels; a scenario may adjust them.

| Noise | none | standard | hard |
|---|---|---|---|
| neighbour distance (relative, s.d.) | 0 | 10% | 20% |
| bearings, light direction (s.d.) | 0 | 10° | 20° |
| compass (s.d.) | 0 | 5° | 10° |
| light and ground value (relative, s.d.) | 0 | 10% | 20% |
| message loss (per neighbour and tick) | 0 | 10% | 30% |
| wheel speeds (relative, s.d., per wheel and tick) | 0 | 5% | 10% |
| constant difference between a robot's two wheels (relative, s.d. between robots) | 0 | 1% | 2% |
| proximity readings (s.d., on nonzero readings) | 0 | 0.05 | 0.10 |

**No robot drives straight.** Each robot draws one relative difference between its
wheels at the start of a trial and keeps it: some always veer a little to the left,
others to the right. It does not know its value, and its encoders do not show it. With a
difference of 1%, the path bends by about 11 degrees and leaves the straight line by about 9 cm after 1 m, and
by about 83 cm after 3 m. A typical robot has two thirds of that. Walking straight is
therefore no substitute for a cue: a robot that must keep a direction has to correct it
with something it senses. The random error per tick comes on top and averages out over
time, whereas this one does not. A scenario can set it with
`"noise": {"standard": {"wheel_bias": 0.01}}`, from 0 to 0.2.

The values follow measurements. A precise laboratory robot had wheels differing by 0.084%
(Borenstein and Feng 1996). A small low-cost robot left its path by up to 6 to 9 cm per metre even with
a gyroscope correcting it, and drove in arcs without (GNBot, arXiv 1509.02154). One
percent is a choice of the right order for small wheeled robots, not a measurement of one
platform.

**Contact between robots.** Robots are discs that cannot overlap: two that would are
pushed apart. They also rub, with a friction of 0.4 unless the scenario sets another value
from 0 to 2: `"robots": {"friction": 0.4}`. Friction has two effects.

- *Sliding.* Sliding along the contact is held back by up to that fraction of the push that
  keeps the two apart (Coulomb's law). Robots that meet at a glancing angle slow each other
  down. Two that drive at each other stop when the line between them is within about 20
  degrees of their paths at 0.4, and 41 degrees at 0.96.
- *Turning.* A robot turns more slowly while it is pressed, by its own push or by another's.
  At 0.4 a full push takes 53% of the turning, and from 0.76 on it takes all of it. Robots that
  touch without pushing turn freely. The strength of the motors cancels out, since the same
  motors push and turn.

Values measured between small robots with different covers: 0.26 for plastic tape, 0.40 for
paper tape, 0.96 for sandpaper (Rozenblit et al. 2020, J. Phys. Conf. Ser. 1695, 012201).
Robots with protruding wheels or parts can hold each other more than smooth ones. Results with and without friction are not comparable where robots meet often. Not
modelled: wheels that lose their grip on the floor, a turning robot that drags its neighbour
along, and friction against walls.

The object sense has the errors of the neighbour sense: the distance and
the bearing of an object are read with the errors of the first two lines,
and each object within range is missed, at each tick, with the probability
of a lost message. The load sense has the same errors.

## 5. Scenarios and measures

A scenario (`behaviours/*/scenario.json`) gives the arena (a circle, a
circle around a pillar, or a rectangle), the number and types of robots and
where they start, the senses, the neighbour range, areas on the ground (with an id, a value, optionally
`sensed`, what the ground sensor reads there, by default the id, and
optionally `"kind"`: `"source"`, where items can be loaded, or `"nest"`,
where they are delivered), an optional light, the duration, and one or more measures with their
bounds. Measures use the ids; robots read `sensed`. With
`"forget_off_site": T`, a robot that has been off every area for more than
T seconds forgets everything: its controller restarts from its initial
states, with its initial variables and message fields (once per time off
the areas). With `"randomize_values": {"areas": [ids], "scale": [low,
high]}`, at the start of each run the values of those areas are dealt at
random among them and multiplied by one factor drawn between the two
bounds. A source may take `"nest": id`, the id of a nest area: an item taken from that source
counts as delivered only when released in that nest; released anywhere
else, another nest included, it is lost (no delivery, no change of
demand).
Any area may take `"noise": sd` and `"bias": sd` (both 0 by default): a robot's reading of the
area's value (`ground_value`) then gets, besides the relative noise, an
absolute noise of standard deviation `noise` at each reading, and an error
of its own, the same all run, of standard deviation `bias` (a sensor's
calibration). A robot can average its noise away over time, not its bias;
averaging across robots can. The measure `best_area_share`: the share of
robots on the area whose value is the highest in this run.
`randomize_values` may take `"again": [low, high]`: at a time drawn between the two bounds
(s), the values of those areas are dealt again among them, so that another
area has the highest value from then on. `best_area_share` then counts the
area highest at each sample; with `"before_change": true` its window is
the `window` seconds before that time instead of the end of the run.

Three options serve object clustering and division
of labour:

- `"arena": {"circle": [x, y, r], "hole": h}`: a circular arena around a
  round pillar of radius `h` at its centre. Robots move between the two
  walls and their proximity sensors read the pillar as they read the wall.
- `"objects": {"n": 60, "range": 0.2}`: that many objects lie on the floor
  at the start, at random over the arena (or over `"placement"`, a shape);
  `range` (m, default 0.2) is how far the sense `objects` reaches. Robots
  with a gripper pick them up and put them down (section 2).
- `"demand": {"areas": [1, 2], "need": [0.6, 0.15], "rate": 0.01, "change":
  [1500, 2100]}`: the listed areas are task areas. The value of a task area
  is its demand, between 0 and 1, which robots read as `ground_value` when
  they stand on it. A robot standing on a task area works on it: at every
  instant the demand changes by `rate` x (need - share of the swarm standing
  on the area) per second, so that an area's `need` is the share of the
  swarm that holds its demand steady. An area's `value` is its demand at the
  start. At the time `change` (a number, or two bounds between which it is
  drawn at each run) the needs are exchanged: their list is reversed.
  With `"per_item": p`,
  the listed areas must be sources, and their demand falls with the items
  delivered from them instead of with the robots standing on them: it grows
  by `rate` x need per second and falls by `p` for each item taken from the
  area and delivered to a nest (an item lost elsewhere does not count).
  With `"schedule": [{"at": [lo, hi], "need": [...]}, ...]` in place of
  `change`, the needs
  change several times: at a time drawn between `lo` and `hi` (or the one
  time given) for each entry, in order, the needs become the entry's list
  (one share per task area). The entries' times must come in order without
  overlapping; `change` and `schedule` cannot be given together.
  `demand_before` then refers to the window before the first change of the
  schedule.

Two more serve fault detection and transport:

- `"faults": {"n": 3, "time": [300, 800]}`: `n` robots drawn at random
  fail, each at its own time drawn between the two bounds (or at the one
  time given). A failed robot's controller stops for good: its wheels stop
  and its LED stays as it was at that instant. Its body remains: the others
  perceive it as before (proximity, range, bearing, LED), and it holds its
  ground. With `"kind": "stuck"` and `"value": [lo, hi]` (the default kind is `"stop"`,
  as above), a failed robot keeps working: its controller runs, it moves,
  broadcasts, docks and uses energy as usual, but from its failure on it
  reads every field (`field1` … `field4`) as a value drawn for it between
  `lo` and `hi`, with the usual relative noise, whatever is under it (a
  robot that does not observe still reads 0). It does not know. The trace
  marks it in `fail` from that time. Such a robot is never counted as
  observing: `field_match` and `event_response` with `observing` leave it
  out, and `event_response` leaves it out even without `observing`. With
  `"per_field": true`, the stuck value is drawn for each field separately
  (each between `lo` and `hi`), so that its fields no longer read alike.
- `"load": {"x": -1.0, "y": 0, "spread": 0.3, "radius": 0.15, "weight":
  2.5, "range": 1.0}`: a round load that robots push. It starts at a point
  drawn within `spread` of (x, y). Robots cannot enter it. A robot touching
  it (within 5 mm) pushes with a strength between 0 and 1: its commanded
  forward speed projected on the direction of the load's centre, over its
  top speed. The pushes add as vectors to a net push P. While |P| <=
  `weight` the load does not move; beyond, it moves along P at
  vmax x (1 - weight / |P|). Walls stop the load, and a robot in its way is
  pushed aside. Robots with the sense `load` perceive it within `range` of
  its centre; it hides the scenario's light from the robots behind it (the
  straight line from the robot to the lamp crosses the load). This rule is
  ours: the simulator has no forces. With `"placement"` (a shape) in place
  of `x`, `y` and `spread`, the load starts at a point drawn at random in
  that shape at each run, at least `"min_from_goal"` metres from the lamp.

Scalar fields:

- `"fields": [{"base": 0.05, "bumps": [{"x": 0, "y": 0, "h": 1, "w": 0.4}], "random": {"n": [2, 4], "h": [0.4, 1], "w": [0.3, 0.6], "placement": {"circle": [0, 0, 1.8]}}}]`:
  up to four scalar fields. Each is a background level `base` plus Gaussian
  bumps, of value base + sum of h exp(-d^2 / (2 w^2)) at d m from each bump's
  centre: bumps given in `bumps`, and bumps drawn at the start of each run
  (`random`: their number, a number or two bounds; their height and width
  between two bounds; their centres in a region). Robots with the sense
  `fields` read field k as `fieldk`. The trace gives the bumps of the run
  (top-level `fields`).
  A field may also have `events`: kinds of temporary bumps, `{"rate": r,
  "h": [lo, hi], "w": [lo, hi], "duration": [lo, hi], "placement": shape,
  "interesting": true}`, which appear during the run at random times (r per
  second on average) and places in the region, with a height, width and
  lifetime drawn between the bounds; robots read them as part of the field;
  `interesting` is seen only by the measures. The trace lists them
  (top-level `events`: field, start, end, x, y, height, width, interesting).
  A field with random bumps may also take `"change": {"at": [lo, hi]}`: at a time drawn
  between the two bounds (or the one time given), its random bumps are
  drawn again by the same `random` part (their number, places, heights and
  widths); given bumps, beacons and events stay. The trace's `fields` then
  gives the maps at the start, and the top-level `field_changes` each
  change: [field (0 for field1, as in `events`), time, the field's bumps
  from then on].
  A field may take `"noise_floor": sd` (default 0): every reading of it gets, after the
  relative noise, an absolute Gaussian noise of that standard deviation
  (the reading is still at least 0), the floor of a real sensor: a field
  of 0 no longer reads exactly 0, and a faint tail is lost in the noise.
  The floor belongs to the field: it applies at every noise level, `none`
  included.
  A kind of event may spread: with `"grow": g` (m/s), its width grows by g per second while
  it lasts; with `"contain": {"sectors": 6, "need": 4, "margin": 0.1}`, at
  each tick it is contained when at least `need` of `sectors` equal angular
  sectors around its centre each hold a robot (alive, not docked, not
  failed) whose centre is within the event's width + `margin` (m, default 0)
  of its centre (`sectors` default 6; `need` required); a contained event
  does not grow; with `"extinguish": T` (s; needs `contain`), once it has
  been contained for T seconds in all it ends (it is gone from the field;
  the trace's `events` give that time as its end). Otherwise it ends at its
  drawn lifetime. Robots read it with its width at that tick. Each trace
  frame gives the spreading events under way in `ev_w`: [index in
  `events`, width now (m), 1 while contained].

Energy and docks:

- `"energy": {"capacity": 7200, "move": 10, "observe": 2, "message": 0.05,
  "idle": 0, "start": [0.5, 1]}`: each robot has a battery of `capacity`
  units. At each tick, a robot alive and not docked loses dt x (`move` x
  the larger of |speed| / vmax and |turn| / wmax, from the commands its
  controller set, + `observe` while it observes + `idle`), and `message` in
  each tick in which what it broadcasts (its message fields) differs from
  what it broadcast at the previous tick: repeating a message costs
  nothing, and the first broadcast, at the start, is free. Defaults: move
  10, observe 2, message 0.05, idle 0. `start`: each robot's charge at the
  start, a fraction of the capacity drawn between the two bounds (default
  [1, 1]). A robot whose battery reaches 0 is dead for good: it stops, its
  controller no longer runs, its LED goes off, it observes nothing and
  broadcasts nothing (its neighbours read its message fields as 0); its
  body remains, an obstacle that its neighbours still perceive at its range
  and bearing. Robots observe from the start; with the sense `energy` they
  can stop (`observe = 0`): a robot that does not observe when a tick
  starts reads every field as 0 at that tick.
- `"docks": {"n": 2, "radius": 1.0, "placement": {"circle": [0, 0, 80]},
  "charge": 60, "beacon": {"field": 2, "h": 1, "w": 30}}` (needs
  `energy`): `n` dock pads, discs of `radius` m (default 1) placed at
  random at the start of each run in `placement` (default: the arena), not
  overlapping, within the arena, and with `"spacing": s` (m, default 0) at
  least `s` apart, centre to centre (when they cannot be placed so, the
  run stops with an error saying that the docks do not fit). A robot docks
  when its controller has set
  `dock = 1`, its centre is on a pad where no robot is docked, and its
  battery is below capacity (two robots docking on one pad at the same
  tick: the first in the simulator's order docks). A docked robot is frozen
  until full: it does not move and nothing pushes it, its controller is
  suspended, it observes nothing, broadcasts nothing (its message fields
  read 0) and its LED is off; it remains a body, perceived as above. It
  charges at `charge` units per second and does not drain. When full it is
  released: its controller resumes in the states it was in, with the
  actuators it had when it docked, except `dock`, reset to 0 so that it
  does not dock again at once. `beacon` (optional): adds to field `field`
  (one of the scenario's, for example `{"name": "beacon", "base": 0}`) a
  bump of height `h` (default 1) and width `w` at each pad, so that robots
  can find the docks by climbing that field; the trace lists these bumps
  with the field's others.
  `"at_light": true` (one pad, no `placement`): the pad stands where the scenario's lamp
  stands in the run, so that robots can head for it by the light's
  direction.
  `"jam": {"radius": r, "count": k}`: a pad does not charge while more than `k`
  robots, alive and not docked, have their centre within `r` m of its
  centre (a crowd stalls the charger).

And one for the light, used by construction and transport:

- `"light": {"placement": {"circle": [0, 0, 0.5]}, "falloff": 0.6}`: with
  `"placement"` (a shape) in place of `x` and `y`, the lamp stands at a
  point drawn at random in that shape at the start of each run. The light
  sense, the shadows, the measures that refer to the light and the trace
  all use the lamp's place of the run. When the load's place is drawn too,
  the two are drawn again together until they are `min_from_goal` apart.
  `"move": {"speed": v, "turn": s, "within": shape}`: the lamp wanders during the run. It
  starts where it would stand, with a heading drawn at random, and goes at
  `speed` m/s; at each tick its heading changes by a Gaussian of standard
  deviation `turn` x sqrt(dt) (rad; default 0); a step that would take it
  out of `within` (a shape; default the light's `placement`, else the arena
  shrunk by 10 cm) is not made, and its heading is turned toward the
  shape's centre instead (a lamp that starts outside the shape moves toward
  its centre). The light sense, the light's direction, the shadows and the
  measures use the lamp where it is at each tick; the trace gives its
  starting place in `light` (with `"moves": true`) and its place in each
  frame (`lamp`). It cannot be combined with docks `at_light`.

Measures are computed from the true state of the world, sampled once per
second over the last `window` seconds and averaged (exploration accumulates
over the whole run; synchronisation uses every flash in the window). A trial
succeeds when every measure meets its bound. Any measure may take `round` (a
whole number of decimals, 0 to 9): its value is rounded to
that many decimals before it is compared with `min` and `max`; the value
reported is unchanged. Samples added one by one can fall a hair below a bound
they meet exactly (24 of 30 robots at each of a window's 61 samples average to
0.7999999999999993, below a `min` of 0.8); with `round` 2 the value is 0.8.

Measures available: `largest_cluster`, `groups_of_size`, `groups_formed`
(the groups whose size is within `tolerance` of `size`, as a
share of the most the swarm can make, floor(n / size), at most 1; leftover
robots do not count),
`fuller_area_share`, `even_split`, `area_fraction`, `coverage`, `lattice`,
`segregation`, `chain`, `polarisation`, `milling`, `centroid_progress`,
`visited`, `ring`, `ring_uniformity`, `led_fraction`, `led_density_match`,
`flash_sync`, `flash_rate`, `velocity_order`, `delivery_rate`,
`items_delivered`, `total_delivered_value`, `sustained_delivery_rate`, `search_coverage`, `delivered_value`, `best_source_share`, `largest_pile`,
`demand_before`, `demand_after` (definitions in `sim/src/measure.rs` and in
each scenario's comments). With a flash being an LED lighting up: `flash_spread`, the flashes of all the
robots over the window in time order, 1 / (1 + the coefficient of variation of
the intervals between successive ones) (1 at equal intervals, about 0.5 at
random times, less when they bunch; 0 with fewer than 3 flashes);
`flash_regularity`, the same for each robot's own flashes, averaged over the
robots; with `inject` (a wave: a message put into a robot), `wave_reach`
(`wave`, s, default 3; `threshold`, default 0.1): for each wave started in the
window, the share of the robots it can reach through others (within the
messages' range, not hidden) that heard a value above `threshold` within `wave`
seconds, averaged over the waves; `wave_echo` (same parameters): at the ticks
when no wave is under way, the share of the robots sending a value beyond
`threshold`, averaged over the window. Also: `area_after_light`
(`area`: an area id; `radius`, m; `margin`, m, default 0: a robot is on the area when its centre is within `margin` of it; needs a
light): the share of the robots (of all of them) that stand on that area and
have been within `radius` of the lamp earlier in the run, averaged over the
window (the order "light, then shelter"). `items_delivered`, `total_delivered_value`, `delivery_rate`, `delivered_value` and
`best_source_share` take `"sources": [ids]` (default: all): only the items
from those sources count, and the best source is the best of them; with
two flows, a scenario measures each with its own label. `largest_pile`: the share of all the objects
(those in a gripper included) that lie in the largest pile, two objects on
the floor being in one pile when they are within `link` (m, default 0.1) of
each other. `event_response` (`field`; `count`, default 3; `radius`, m, default 0.3; `hold`, s, default 20): the share of the field's interesting events, among those lasting at least `hold` + 60 s within the run, at which `count` robots stayed within `radius` of the event's centre for `hold` seconds in a row while it lasted (1 when there is none); `event_distraction` (`field`, `radius`): the share of robot-time spent within `radius` of a spurious event while it lasts. `field_match` (`field`, default 1; `cell`, m, default 0.3; `skip_events`, m, default 0): where the robots were, counted in cells once per second over the window, compared with the field's value at the cells' centres (its fixed part, events left out): 1 minus the total variation distance between the two distributions (1 when the robots' density follows the field exactly); with `skip_events`, robots within that distance of an interesting event under way, of any field, are left out (they are observing it). `field_match` and `event_response` take `observing` (default false): when true, only the robots that observe (observe = 1, alive and not docked) are counted. On a field whose map changes, `field_match` compares where the robots were with the map in force at each sample: the maps, each normalised and counted as many times as robots were counted at its sample, are summed, and the total variation distance is taken between the robots' counts and that sum (for a map that does not change, this is the computation above). `estimate_error` (`message`, the name of a message field of the controller; `field`, default 1): once per second over the window, over the robots alive, not docked and not failed, the mean of |what the robot broadcasts in that message field - the value of the field's fixed part (the map in force, events left out) where it stands|; a run whose controller does not declare that message field stops with an error, and the value is 1e9 when no robot at work was sampled. Typically used with `max`. `dock_crowding` (needs `docks`; `radius`, m): the share of the robots, alive and not docked, whose centre is within `radius` of a dock pad's centre, averaged over the window. `led_area_count_error` (`areas`: one area id; `led`; `target`): |the number of robots on that area showing that LED - target|, averaged over the window; `led_spacing` (`led`; `radius`, m): the share of the robots showing that LED that have another one within `radius` (0 when none shows it), averaged over the window. `connected` (`area`: the id of the base area; `range`, m, default the neighbour range; `reach`, m, default `range`; needs a light): once per second over the window, 1 when a chain of robots (alive, not docked, not failed; two robots linked when their centres are within `range`) links a robot whose centre is on the area to a robot within `reach` of the lamp (one robot may be both), else 0; averaged. `event_size` (`field`, default 1; `interesting`, default true): over the whole run (`window` not used), the mean of the largest width (m) reached by the field's events of that kind (interesting or not) that started during the run, an event still on at the end counting with its width then; 0 when none started. `led_bands` (`leds`: the LED values of the bands from the centre outward, for example [1, 2, 3]): once per second over the window, over the robots alive ranked by their distance from the centroid of the robots alive, the robot of rank i (from 0) of m is expected to show leds[floor(i k / m)] (k bands of equal numbers); the share of the robots showing their expected LED, averaged. `alive` (needs `energy`): the share of the robots alive at the end of the run; `active` (needs `energy`): the share of the robots alive and not docked, averaged over the window. `demand_after`: the highest demand among the task areas,
averaged over the last `window` seconds of the run; `demand_before`: the
same over the last `window` seconds before the needs change.

For fault detection, construction and transport:
`fault_detection` (`delay`, s, default 60; `led`, default 2; `range`, m,
default the neighbour range): the share of the robots that failed for
which some working (not failed) robot within `range` of it showed LED
colour `led` within `delay` seconds of the failure; `false_alarm` (`led`,
`range`): the share of working-robot time spent showing LED colour `led`
with no failed robot within `range` (both over the whole run: `window` is
not used);
`wall` (`radius`, `width`, `sectors`, default 36): the share of the sectors
around the light that hold at least one object on the floor between
`radius` - `width` / 2 and `radius` + `width` / 2 from it; `wall_share`
(`radius`, `width`): the share of all the objects (those in a gripper
included) that lie on the floor in that band; `load_to_goal`: the distance
(m) between the load's centre and the light.

Seeds: 1 to 999 are for design and tuning; 1001 to 1030 are the test seeds
of the references.


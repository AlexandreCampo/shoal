# Tasks: tasks/NAME.json

A task is the arena, the robots, what they can sense, how long a trial lasts and what is measured.

```json
{
  "description": "Go to the lamp, placed at random",
  "parameters": {
    "robots": {"value": 20, "about": "Number of robots", "low": 1, "high": 200},
    "duration": {"value": 300, "about": "Length of a trial", "unit": "s"},
    "size": {"value": 1.5, "about": "Radius of the arena", "unit": "m"}
  },
  "scenario": {
    "duration": "=duration",
    "arena": {"circle": [0, 0, "=size"]},
    "robots": {"n": "=robots"},
    "senses": ["proximity", "light", "light_direction"],
    "light": {"placement": {"circle": [0, 0, "=size - 0.4"]}, "falloff": 1},
    "areas": [],
    "measures": [{"name": "wall_contact", "label": "Time against the wall", "window": 60}]
  }
}
```

`friction` (0.4) and `wheel_difference` (0.01, between the two wheels of a robot) are parameters of every task, also when it does not name them: real robots have both.

A text that starts with `=` is a formula of the parameters: `+ - * / **`, `sin cos sqrt exp log min max radians hypot…`, `a if b else c`.

## The scenario

| Key | Meaning |
|---|---|
| `arena` | `{"circle": [x, y, radius]}`, with `"hole": r` for a pillar, or `{"rect": [centre x, centre y, width, height]}` |
| `robots` | `n`; `placements`: list of shapes where they start (one is drawn); `friction` 0.4; `spacing` |
| `senses` | proximity, neighbours, neighbour_headings, messages, compass, ground, light, light_direction, led, pheromone, gripper, odometry, fields, objects, load, energy, identity |
| `neighbour_range`, `proximity_range` | 0.5 m and 0.15 m |
| `areas` | `[{"id": 1, "circle": […], "value": 1, "sensed": 1, "kind": "source" or "nest", "nest": 3}]`; `sensed` is what `ground` reads |
| `place_areas` | `{"areas": [1, 2], "radius": [0.8, 1.5]}`: turned and moved at random in each trial |
| `ground_sensor` | `front` or `center` |
| `light` | `x`, `y`, or `placement` (drawn in a shape); `falloff` (m); `shadows` |
| `pheromone` | `{"cell": 0.005, "threshold": 0.05, "saturation": 1, "aperture": 30, "noise": 0.03, "drops": {"radius": 0.028, "half_life": 60}}` |
| `automatic_transfer` | true: food is taken on a source and left in the nest by itself |
| `messages`, `objects`, `load`, `fields`, `demand`, `faults`, `energy`, `docks`, `source_schedule` | see the topic simulator |

## Measures

Each has a `name`, usually a `label`, a `window` (the last seconds of the trial, over which it is averaged) and, if wanted, `min` or `max` for success. The label is the name shown everywhere: say what it is, with its unit.

| Name | What | Needs |
|---|---|---|
| `items_delivered` | items brought to the nest | `sources`: ids, all by default |
| `total_delivered_value` | the same, times the value of each source | |
| `delivery_rate` | items per robot and minute | |
| `main_source_share`, `best_source_share` | largest share of the items that comes from one source; share from the source of highest value | |
| `largest_cluster` | share of robots in the largest group | `link`: distance that joins two robots (m) |
| `groups_of_size` | share of robots in groups of about `size` | `size`, `tolerance`, `link` |
| `area_fraction` | share of robots on an area | `area`, `margin` |
| `fuller_area_share` | share of robots on the fuller of several areas | `areas`, `margin` |
| `even_split` | how evenly robots share areas | `areas` |
| `best_area_share` | share on the area of highest value | `areas` |
| `visited`, `coverage`, `covered_area` | ground covered since the start; at each moment | `cell` or `radius` |
| `search_coverage` | ground visited by robots without food | `cell` |
| `polarisation`, `milling`, `velocity_order` | common heading; turning around a centre; common movement | |
| `centroid_progress` | the swarm's way to the lamp | |
| `mean_speed`, `wall_contact` | m/s; share of time against the wall | |
| `lattice`, `segregation`, `chain`, `ring`, `ring_uniformity` | shapes and patterns | see simulator |
| `led_fraction`, `flash_sync`, `flash_rate` | LEDs and flashes | `led` |
| `largest_pile`, `load_to_goal`, `demand_after`, `alive` | objects, transport, division of labour, energy | see simulator |

## Fitness functions

They belong to the task, under `fitness`, by name. One says what success is, for evolution and for counting successes.

```json
"fitness": {
  "choose one source": {
    "description": "Most food comes from one source, and there is food",
    "cases": [
      {"measure": "Main source, last third (share)", "aim": "max", "enough": 0.8},
      {"measure": "Food, last third", "aim": "max", "enough": 100}
    ],
    "conditions": ["", "near and far"]
  }
}
```

- `measure` is the label of a measure of the task. `aim` is max (more is better) or min.
- `enough`: beyond this level the case no longer ranks. A trial is a success when every case has enough. Without it the case always ranks and never fails.
- Cases are never added up. Selection is epsilon-lexicase: for each parent, the cases of all trials are taken one by one in a random order, keeping each time the controllers close to the best. Write one case for each thing that matters, not a weighted sum.
- `conditions`: names of configurations of the task (`""` for its default values) on which a controller is judged at once. Leave it out to judge on the task as it is chosen.
- Test a fitness function on a controller known to be good and one known to be bad (`score`) before evolving.
- In an experiment, `Success: NAME` is a measure: 1 for a successful trial, otherwise 0.

## Configurations

A configuration is a named set of values of one task (or controller, or model). It belongs to the document, whatever its version: `configure` writes it, and it is chosen by its name.

# Controllers written in Python

A controller is a short Python file. Each state is a function marked `@state`. Every robot runs its current state 10 times per second. `return other_state` hands over to another state. The first state in the file is where robots start.

```python
"""Walk straight, and turn to a random side at random moments. Turn away from what is close."""

tau = parameter(10, "Mean time between turns", unit="s", low=1, high=60)
near = parameter(0.6, "Proximity reading above which the robot turns away", low=0, high=1)
longest_turn = parameter(0.7, "Longest turn", unit="s", low=0.1, high=1.4)

side = variable(1, "Side of the current turn: 1 left, -1 right")
duration = variable(0)


@state
def walk():
    speed = 1
    turn = 0
    if max(prox[7], prox[0], prox[1]) > near:
        return avoid
    if chance(1 / tau):
        return tumble


@state
def tumble():
    if entering:
        side = 1 if noise > 0 else -1
        duration = longest_turn * abs(noise2)
    speed = 0
    turn = side
    if time_in_state >= duration:
        return walk


@state
def avoid():
    speed = 0
    turn = -1 if prox[1] + prox[2] > prox[7] + prox[6] else 1
    if prox_max < near:
        return walk
```

## One scale: −1 to 1

A controller knows nothing of the robot's body. Orders and readings go from −1 to 1, or from 0 to 1 when they have no sign. The body alone turns them into metres and limits them. A controller can then be reused as a module, moved to another robot, and evolved over comparable ranges.

| 1 means | On this robot |
|---|---|
| `speed` | full speed, 0.12 m/s |
| `turn` | the fastest turn, to the left, about 4.5 rad/s: a full turn in 1.4 s |
| `prox[k]` | contact; 0 is nothing within 15 cm. An obstacle at 5 cm reads 0.67 |
| `nb.dist`, `obj_dist`, `load_dist` | as far as it is perceived: 50 cm for neighbours, 20 cm for objects and 1 m for a load, unless the task says otherwise |

- A distance therefore follows the range of its sensor: when a task doubles the range, `nb.dist < 0.4` is twice as far.
- Times are in seconds. Say how long to walk, not how far: at full speed, 0.5 m takes 4.2 s.
- Angles are in radians, from −π to π.
- Counts, and the values of areas and fields, are the numbers the task gives.

## What is declared at the top

| Line | Meaning |
|---|---|
| `x = parameter(value, "about", unit="s", low=0, high=1)` | A setting. It keeps its value during a trial. Configurations and experiments change it. |
| `x = variable(value, "about")` | Memory of the robot, shared by its states. The value can be a formula such as `rand()`. |
| `x = input("level", value, "about")` | Comes from a wire when the controller is a module of an assembly. Alone, it keeps its value. |
| `x = output("direction", "about")` | Goes to a wire. `speed = output("motor")` can be declared too. Without any `output`, the orders used are the outputs. |
| `x = message(value, "about")` | A number the robot broadcasts at each step. Neighbours read it as `nb.x`. |

Wire types are `motor`, `direction` and `level` (more can be defined). A name that is only assigned inside a state is temporary: give it a value before you use it.

## What a state can do

- Compute: `+ - * / // % **`, comparisons, `and or not`, `a if condition else b`.
- Functions: `abs sqrt exp log sin cos tan atan2(y, x) floor ceil round min max clamp(x, low, high) sign wrap(angle) logistic hypot rand() randn()`.
- `if`, `elif`, `else`. `for k in range(8):` with fixed numbers. No `while`, no lists, no imports.
- `if entering:` first in a state: done once, when the state is entered.
- `chance(rate)`: true with this rate per second. `if chance(0.1): return walk` leaves after 10 s on average.
- `return state`: hand over. What follows is not done.
- Call your own functions: `def f(x): return formula` in formulas, or a function with several lines that gives orders, on a line of its own.
- A second set of states that runs at the same time: `@state("led")`.

## Orders

`speed` (−1 to 1), `turn` (−1 to 1, positive to the left), `led` (its colour, 0 to 3), `deposit` (pheromone left in this step, 0 to 1), `grip` (1 closes), `msg` (−1 to 1), `msg_out[k]`. `speed`, `turn`, `led` and `grip` keep their value until changed; `deposit` is for one step. `speed` and `turn` can also be read.

## Senses

Always there: `time_in_state`, `time` (own clock, not shared), `dt`, `noise`, `noise2` (random numbers between −1 and 1, new at each step).

| Needs, in the task | Names |
|---|---|
| proximity | `prox[0]`…`prox[7]`: 0 front, then every 45° to the left (2 left, 4 back, 6 right); 0 nothing, 1 contact. `prox_x`, `prox_y` (all together, as a vector, −1 to 1), `prox_max` |
| pheromone | `pheromone` (strongest mark ahead, 0 to 1), `pheromone_dir` (rad) |
| light, light_direction | `light` (0 to 1), `light_dir` (rad) |
| ground | `ground` (0 outside, otherwise the area's number), `ground_value` |
| gripper | `carrying` (0 or 1) |
| neighbours | sums over the robots within range, below |
| neighbour_headings | `nb.heading` |
| compass, odometry | `heading` (rad); `odo_d`, `odo_dth` (what the wheels did in the last step, −1 to 1: 1 is full speed, or the fastest turn) |
| messages | `msg_count`, `msg_mean`, `msg_max`, `msg_x`, `msg_y`, `msg_in[0]`…`msg_in[7]` |
| fields, objects, load, energy | `field[1]`…`field[4]`; `obj_count`, `obj_dist`, `obj_bearing`; `load_seen`, `load_dist`, `load_bearing`; `battery`, `pad` |

Angles are in the robot's frame, positive to the left. All readings have noise.

Neighbours:

```python
crowd = count(neighbours)
close = count(nb for nb in neighbours if nb.dist < 0.3)
x = sum(cos(nb.bearing) / (nb.dist + 0.1) for nb in neighbours)
toward = nearest(nb.bearing for nb in neighbours if nb.led == 1)
```

`count sum mean min max nearest` work so. A neighbour has `dist`, `bearing`, `led`, `heading` and your messages.

## Physical facts

A robot is a disc of 7 cm. Its two wheels differ by about 1%, so no robot walks straight for long. Robots that touch rub (friction 0.40): they slow each other and turn less easily while pressed.

## Programs in metres

A line `physical_units()` at the top lets a program use the units of the simulator: speed in m/s, turn in rad/s, distances in m, and the names `vmax`, `wmax` and `nb_range`. Between modules, orders still go from −1 to 1. Avoid it when you can: such a program depends on the robot.

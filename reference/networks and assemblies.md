# Neural networks: NAME.network.json

```json
{
  "description": "Go to the light, avoid obstacles",
  "inputs": [
    {"name": "front", "type": "level", "reads": {"source": "prox0"}},
    {"name": "light_y", "type": "direction", "reads": {"source": "light_uy", "scale": 1, "shift": 0}}
  ],
  "layers": [{"neurons": 8, "activation": "tanh"}],
  "outputs": [{"name": "speed", "type": "motor"}, {"name": "turn", "type": "motor"}]
}
```

- `reads` names the sensor an input reads when nothing is wired to it. Without it the input keeps `value` (0).
- Activations: tanh, sigmoid, relu, linear, on/off, gauss, dead zone, multiply, accumulate. `"recurrent": true` gives a layer memory; such a network cannot be distilled.
- An output named speed, turn, led, grip, deposit or msg drives the robot. An order goes from −1 to 1 (deposit and grip from 0 to 1, led is the colour, 0 to 3) and the robot limits it. The `activation` of an output keeps it in this range: tanh for speed, turn, msg, deposit and any output of type motor, sigmoid for grip (closed from 0.5), linear otherwise.
- `weights`, written by training or by hand: `{"layers": [[{"bias": 0, "act": "tanh", "w": [one per input]}, …]], "outputs": [{"bias": 0, "act": "tanh", "w": [one per neuron of the last layer], "w_in": [one per input]}]}`. Leave it out at first.
- To train one, use `distil` with a teacher controller and a task. The error is the mean squared difference between the network's orders and the teacher's.

# Assemblies: NAME.assembly.json

Controllers wired together. A module can be a program, a network or another assembly.

```json
{
  "description": "Search, follow the light when it is seen, keep clear of others",
  "outputs": [{"name": "speed", "type": "motor"}, {"name": "turn", "type": "motor"}],
  "modules": [
    {"id": "guide", "controller": "controllers/modules/guide.py", "values": {"limit": 0.3}},
    {"id": "search", "controller": "controllers/modules/random heading.py"},
    {"id": "mover", "controller": "controllers/modules/steer.py", "values": {"gain": 2}}
  ],
  "wires": [
    {"from": "guide.dx", "to": "mover.dx"},
    {"from": "search.dy", "to": "mover.dy"},
    {"from": "guide.at_search", "to": "search.active"},
    {"from": "sensor.carrying", "to": "out.deposit", "gain": 0.2},
    {"from": "mover.speed", "to": "out.speed"},
    {"from": "mover.turn", "to": "out.turn"}
  ]
}
```

- A wire goes from `MODULE.OUTPUT`, `sensor.NAME` or `in.NAME` (an input of the assembly) to `MODULE.INPUT`, `MODULE.active` or `out.NAME`.
- Wires join ports of the same type. Several wires into one port are added. `gain` multiplies and `shift` adds; both are optional. Orders go from −1 to 1, and the robot limits them once, at `out`: 1 + 0.3 − 0.5 is 0.8, whatever the order of the wires, and 1 + 0.3 is full speed.
- Every state of a program is also an output: `guide.at_search` is 1 while guide is in its state search.
- `MODULE.active` switches a module: it is on while the sum of what is wired there is at least 0.5. A wire with `"gain": -1` switches it off. A module with nothing wired there is always on. A module that is off gives 0; its states keep running.
- `"delayed": true` carries the value of the step before. A loop between modules needs one.
- A value set in `values`, or an input that is not wired, is a parameter of the assembly: `guide.limit`.
- Programs read the robot's senses by themselves; only networks and plain signals need `sensor` wires.
- `inputs` and `outputs` are what the assembly offers. Used alone, it needs outputs speed or turn.
- Types of wires are in the file `wire types.json` of the workspace: `{"motor": {"about": "…", "colour": "#a8246e", "accepts": ["level"]}}`. `accepts` lists other types that may be wired to it.

# Regulators

A regulator decides how much of each signal passes. It reads any signals, and gives a gain g to each thing it controls. What passes is **g × the signal**: 0 is nothing, 1 is all of it, 2 is twice as much (never beyond the top speed of the robot).

It controls, under `switches`:

| Written | What it is |
|---|---|
| `"MODULE"` | all the outputs of a module |
| `"MODULE.OUTPUT"` | one of its outputs. When the module is controlled too, both gains multiply |
| `"gate.NAME"` | the wires that have `"gate": "NAME"`: a sense or a message going into a module, for instance. Several wires can share a gate |

It is a neural network or a state machine. Use a network when signals weigh for or against, a state machine when the robot goes through phases. A single state that switches a module can also be wired to its `active`, without a regulator.

## A neural network

```json
"wires": [
  {"from": "sensor.msg_max", "to": "follow.heard", "gate": "heard"}
],
"regulators": [
  {
    "id": "regulator",
    "reads": ["avoid.at_avoid", "sensor.prox_max", "sensor.carrying"],
    "neurons": {
      "standing": {"activation": "on/off", "bias": -0.6, "weights": {"sensor.prox_max": 1}, "memory": {"standing": 0.3}}
    },
    "switches": {
      "taxis": {"bias": 1, "weights": {"avoid.at_avoid": -2, "standing": -2}},
      "gate.heard": {"activation": "sigmoid", "slope": 8, "bias": 0.5, "weights": {"sensor.carrying": -1}},
      "mark.deposit": {"activation": "relu", "bias": 0.2, "weights": {"sensor.carrying": 0.8}}
    }
  }
]
```

- Each switch adds up s = bias + its weights × the signals. Its response turns s into the gain g. A positive weight lets more pass, a negative weight less.
- `activation`, the response of a switch:
  - `"sigmoid"`: g = 1 / (1 + e^(−slope × s)). To enable or inhibit gradually: the larger `slope` (1 if not given), the sharper. Below 0.001 it is 0, above 0.999 it is 1.
  - `"on/off"`, the default: the steepest sigmoid. g is 1 when s is above 0, otherwise 0.
  - `"relu"`: g = s when s is above 0, otherwise 0; at most 10. To dose or amplify. It has no plateau at 1: all of the signal passes only when s is 1.
- With `{"bias": 1}` and no weights everything passes: a new regulator changes nothing.
- `neurons` are optional. They combine signals before the switches (both at once, one but not the other). They read signals, not the present value of other neurons. Their `activation` can also be tanh, linear, gauss, dead zone or multiply.
- `memory` of a neuron: weights on what neurons gave one step before (0.1 s), its own value or that of others. Without it a network has no memory. Above, standing begins when prox_max is above 0.6 and, because it adds 0.3 to itself, ends below 0.3: it holds a decision. A relu neuron with a memory of itself just below 1 fades: 0.99 loses 1% per step.
- Its weights are part of the assembly, not of its configurations. They evolve with `"switches": true`, and so do the weights of memories that are there; no memory is added. Slopes do not evolve: an evolved slope of 6 is written as 8, the nearest power of two, with weights that give the same response.

## A state machine

```json
"regulators": [
  {
    "id": "regulator",
    "parameters": {"near": {"value": 0.8, "about": "Proximity at which the robot stops"}, "patience": 20},
    "states": {
      "walk": [{"to": "stand", "when": "sensor.prox_max > near and sensor.nb_near > 0"}],
      "stand": [{"to": "walk", "when": "sensor.prox_max < 0.5 or time_in_state > patience"}]
    },
    "switches": {
      "taxis": {"gains": {"walk": 1}},
      "clock.msg": {"gains": {"stand": 1}}
    }
  }
]
```

- The first state is the start. Each state lists what ends it: `to` and the condition `when`. The first condition that holds decides, and the gains of the new state act at once.
- `gains` has a gain from 0 to 10 for each state. A state that is not named there is 0: nothing passes.
- A condition is written as in a program, with signals named as in wires. It can use the regulator's `parameters`, `time_in_state` (s), `chance(rate per second)`, `and`, `or`, `not`, comparisons and the functions of programs.
- `parameters` are parameters of the assembly, `regulator.near`: configurations set them, experiments vary them, and they can evolve.
- Its state is shown in replays, as that of any program. The state is its only memory; for a quantity that builds up, read a module that keeps it.

## Both

- Signals are named as in wires: `MODULE.OUTPUT`, `MODULE.at_STATE`, `sensor.NAME`, `in.NAME`. A module is read as it is before it is controlled, so a regulator can read a module it switches off.
- `reads` may be left out: a signal with a weight or in a condition is read. List there those that have no use yet.
- `"delayed": ["avoid.at_avoid"]` lists signals it reads as they were one step before. It is needed when a signal depends on what the regulator controls: a gate on what enters avoid, decided by the state of avoid.
- What is off gives 0, but the module keeps running and its states go on. A wire with `"delayed": true` carries what a module computes even while it is off.
- One thing controls each target: one regulator, or wires to `active`, not both.
- Wires that meet are still added. Two orders at full strength do not share the robot: let the regulator turn one down.
- Wires cannot evolve while a regulator controls wires, reads the step before, or is a state machine.

# The stretched scale

`"stretched": true` puts an assembly or a network on another scale, which new controllers do not need: an order is the atanh of its share of the maximum. There, half of a full speed is still full speed, 1 + (−0.5) is still 1, a switch lets at most all of a signal pass, and an LED that is switched off shows colour 2. Such a controller and all it contains must be stretched; programs fit in both. A stretched network whose outputs are linear becomes an ordinary one when their activation, in `outputs` and in `weights`, is changed to tanh and `stretched` is removed (speed, turn and msg; not led or grip).

# Configurations of an assembly

One configuration covers all modules, with a section for each:

```json
{"description": "Weak marks, gentle turns", "values": {"guide": {"dose": 0.02, "m": 4}, "mover": {"gain": 1}}}
```

`configure` writes it. A section can be filled with the values of a configuration of the module's own controller; they are copied. A module inside a module has a section inside a section.

# Senses and ports that go together

The page folds `NAMEx` and `NAMEy` of one type, and numbered ports such as `prox0` to `prox7`, on one line, and wires them at once: x to x, y to y. In the text each keeps a wire of its own. Name ports this way when they belong together. `"senses": ["light", "carrying"]` lists senses shown on the canvas and not wired yet; it has no effect on the robot.

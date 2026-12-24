# Experiments: experiments/NAME, whose text is experiment.json

```json
{
  "description": "Does friction hurt large swarms more?",
  "task": {"path": "tasks/foraging/two sources.json", "configuration": "far sources", "values": {"duration": 1200}},
  "controllers": [
    {"path": "controllers/foraging/two feedbacks.assembly.json"},
    {"path": "controllers/foraging/four modules.assembly.json", "configuration": "weak marks", "name": "four modules, weak marks"}
  ],
  "vary": [
    {"parameter": "task.robots", "values": [10, 20, 40, 80]},
    {"parameter": "controller.guide.dose", "from": 0.01, "to": 1, "steps": 7, "scale": "log"}
  ],
  "trials": 30,
  "first_seed": 1,
  "noise": "standard",
  "series": 60,
  "wanted": "what the researcher wants to see, in their words",
  "plots": [],
  "notes": "what was found"
}
```

- `vary`: `task.NAME` or `controller.NAME`, with a list or from, to, steps and scale (linear or log). Every combination is one condition. A controller without the parameter runs once for the other settings.
- All conditions use the same seeds, from `first_seed`. A trial that was done is never run again: adding values or trials runs only what is new.
- `series`: seconds between points of the measures over time; leave it out when it is not needed.
- `run` starts it. `results` gives the numbers, `compare` tests controllers against each other at the same settings.
- `wanted` is the researcher's. Do not change it.

## Figures of experiments

`plot` takes `figure`, and keeps it in the experiment with `save`:

| Key | Meaning |
|---|---|
| kind | curve, bars, distribution (one dot per trial), histogram, map (two parameters), time (needs series), scatter (two measures, one point per trial) |
| y | a measure, or a formula with names in quotes: `'Items from source 1' / ('Items from source 1' + 'Items from source 2')` |
| x | the varied parameter on the horizontal axis, or `controller` |
| group | what the colours are: `controller` or a varied parameter (at most 8 values) |
| panel | one panel per value |
| y_axis | map only: the second parameter |
| x_measure | scatter only: the other measure |
| fixed | `{"task.robots": 20}`: the value of what is varied but not drawn |
| spread | sd (default), ci or none |
| title, x_label, y_label, y_from, y_to, log_x, log_y, bins | as they say |
| reference | `{"value": 0.5, "label": "equal shares"}`: a line |
| model | `{"path": "models/traffic", "y": "Q", "x": "N", "values": {}, "group": "b"}`: the curve of a model over the points. `x` is the model's symbol for the horizontal axis; `group` its symbol for what the colours are |

Give a `title` that says what is found or compared: a figure with the same title replaces the earlier one.

# Evolution: also in experiments/NAME, with `"kind": "evolution"`

```json
{
  "kind": "evolution",
  "description": "Can a small network forage as well?",
  "task": {"path": "tasks/foraging/two sources.json", "configuration": null, "values": {"duration": 1200}},
  "fitness": "choose one source",
  "controller": {"path": "controllers/foraging/two feedbacks.assembly.json", "configuration": "linear response"},
  "evolve": {
    "parameters": {"guide.m": [1, 8], "guide.half": [0.05, 5]},
    "weights": ["net"],
    "wiring": false,
    "senses": ["light_ux"],
    "switches": false
  },
  "start": "current",
  "population": 60, "generations": 50, "trials": 5, "runs": 4, "test_trials": 30, "seed": 1,
  "notes": ""
}
```

- The fitness function is one of the task's (reference: tasks). `evolvable` says what can evolve in a controller.
- `evolve`: `parameters` of programs and values of inputs that are not wired, each with its range (a range of a factor 100 or more is walked by ratio); `weights`: true for a network, or the names of modules that are networks; `wiring`: wires are added, removed and moved between ports of the same type, and may come from the `senses` listed; `switches`: gains and thresholds of what switches modules. Free as little as the question needs.
- `start`: current (the controller as it is, and mutated copies) or random.
- Every generation plays `trials` new trials, the same for all controllers. A run ends when its best succeeds on all of them and on 10 more, or after `generations`.
- `run` starts it; each independent run is a job of its own. `results` compares each evolved controller with the controller as it was, on `test_trials` trials that no run has seen. `plot` with `{"kind": "progress"}` shows the successes over the generations, `{"kind": "case", "y": "a measure"}` one case.
- `keep_evolved` writes a result under a new name: a configuration when only parameters evolved, otherwise new documents.
- One run proves little: use at least 4. Afterwards test what was kept in an ordinary experiment, beside the original.

# Shoal

A workspace for swarm robotics, in which the researcher decides and an AI helps.

In Shoal, you write controllers for robots, wire them into larger ones, run them in a simulator, compare them in experiments, evolve them and describe them with mathematical models. Controllers, tasks, experiments and models are plain files in folders. An AI assistant can use the same actions on the same files, so that each of you sees what the other does.

![A foraging controller made of four modules, and a trial with two food sources](docs/img/assembly.png)

*A controller made of four modules, joined by wires, and one trial with two food sources. The robots have chosen the upper source.*

## Why modules

A collective behavior is difficult to design, because the rules are given to each robot and the result appears in the group. Shoal treats controllers as parts that can be understood, tested and used again. A module may be a short program or a small neural network. Modules are joined into an assembly, in which a regulator can switch them on and off. An assembly can itself be a module of a larger one.

![A program, its states and its parameters](docs/img/program.png)

*A program with three states. Its parameters have a meaning, a unit and a range, so that they can be varied or evolved.*

## What it contains

- **Controllers**: programs with states, written in a small part of Python, neural networks, or assemblies. Orders and readings go from −1 to 1, so that a controller does not depend on the size, the speed or the sensors of a robot.
- **Tasks**: an arena, a number of robots, what they sense, what is measured, and fitness functions.
- **Experiments**: controllers compared on a task, over any parameter, with the figures and the tests that go with them.
- **Evolution**: selection by epsilon-lexicase. Weights, parameters, wires and regulators can evolve. A network can also be taught by a program.
- **Models**: equations written in LaTeX and computed, with curves, trajectories, steady states and fits to experiments.
- **Versions**: every change is saved at once, a commit numbers what has changed, and results record exactly what was run.

![Results of an experiment](docs/img/experiment.png)

*An experiment with 180 trials. With 20 robots, a steep response to pheromone makes the swarm gather at one of two equal sources, in 27 trials of 30. With a linear response, it shares them.*

![A model](docs/img/model.png)

*A model of the traffic on a trail, computed from its text.*

## Install

Shoal runs on Linux, on a 64-bit Intel or AMD processor of 2013 or later. It needs Python (tested with 3.14) with four packages, and Rust to build the simulator, which takes about half a minute.

```sh
pip install -r requirements.txt
sh engine/build.sh
python3 start.py
```

Then open <http://127.0.0.1:8911/>. The first start makes a folder `workspace/` with the examples. Stop with Ctrl+C.

## The AI

- **In the page**, the button *Assistant* starts [Claude Code](https://claude.com/claude-code), which must be installed and connected to your account. It gets only the actions of Shoal: it cannot run commands or open other files. You can point at a module, a robot or a part of a figure, and ask about it. Its instructions are in [reference/assistant.md](reference/assistant.md), and you can change them.
- **From outside**, any program that speaks the Model Context Protocol can connect to `http://127.0.0.1:8911/mcp` while Shoal runs.

The assistant does not commit, delete or restore anything unless you ask. Shoal works without any AI.

## Clusters

Long batches can run on a computing cluster that uses Slurm. To use yours, copy `clusters.example.json` to `clusters.json` and replace the placeholders. Git ignores this file, so your settings stay on your computer. Without it, everything runs on your computer.

| In `clusters.json` | Meaning |
|---|---|
| the name, `my-cluster` | the host, as in your `~/.ssh/config` |
| `about` | a few words shown beside the name |
| `partitions` | the Slurm partitions to use, the preferred one first |
| `cpus` | cores for each job |
| `scratch` | a folder of yours that all the nodes can read and write, or a variable such as `$SCRATCH` |

Only you can open a connection, and Shoal never asks for a password.

## Folders

| Folder | Content |
|---|---|
| `examples/` | the documents copied to a new workspace |
| `reference/` | how to write each kind of document; the AI reads the same pages |
| `shoal/` | the program, in Python |
| `engine/` | the simulator and the evolution, in Rust, without external packages |
| `ui/` | the page, in TypeScript; `ui/dist/` is ready to use, `npm install && npm run build` makes it again |
| `tests/` | `sh tests/run.sh` runs all tests, `sh tests/run.sh engine` those of the simulator too (the tests of the page need Playwright with Chromium) |

## The simulator

The robots are small discs with two wheels, close to an e-puck. They sense obstacles, light, the ground, pheromone, their neighbors and messages, each with noise. They touch with friction, and their two wheels are never quite equal. Shoal is a research tool in active development.

## Credits and license

Alexandre Campo. License: [GNU General Public License, version 3](LICENSE) or later. The page includes [Preact](https://preactjs.com/) and [markdown-it](https://github.com/markdown-it/markdown-it) (MIT), the icons of [Lucide](https://lucide.dev/) (ISC) and the font TeX Gyre Schola Math (GUST Font License).

# Models: models/NAME

The text is LaTeX. Running text explains; equations on lines of their own (`\[ … \]`, `equation`, `align`) are computed.

```latex
\section{Traffic on a trail}
A robot alone needs $T$ seconds for a trip. Each other robot on the trail adds $b$ seconds.
\[ Q = \frac{N}{T + b N} \]
With a share $x$ of the robots on the first trail:
\begin{align}
\frac{dx}{dt} &= (1 - x) p(x) - x p(1 - x) \\
p(x) &= \mu + \frac{x^m}{k^m + x^m} \\
x(0) &= 0.5
\end{align}
```

| Written | Meaning |
|---|---|
| `Q = …` | a quantity |
| `p(x) = …` | a function |
| `\frac{dx}{dt} = …` or `\dot{x} = …` | a differential equation; `x` is a state |
| `x(0) = …` | its start (0 when not given) |

Every other symbol is a parameter. Its value is in `settings`:

```json
{
  "parameters": {"T": {"value": 60, "unit": "s", "about": "Trip time of a robot alone", "low": 20, "high": 200}},
  "states": {"x": {"low": 0, "high": 1}},
  "until": 2000,
  "plots": []
}
```

- Symbols: one letter, Greek letters, `N_1`, `k_{on}`, `N^*` (called `N_star`), `\mathrm{speed}`. Letters side by side multiply.
- Understood: fractions, powers, roots, brackets, `\exp \ln \log \sin \cos \tan \tanh \min \max`, `|x|`, `\sum_{i=1}^{N}`, `\begin{cases}`. `\log` is the natural logarithm. What is not understood is shown and not computed; `read` says why.
- A line that starts with something else than one quantity (a derivation, an approximation) is shown and not computed.
- `low` and `high` of a state limit where steady states are searched.
- A quantity that depends on a state is taken after the time `until`.

`compute`: `value`, `steady` (steady states and stability), `same` (two formulas agree, tested with 200 random draws; not a proof), `fit` (parameters from an experiment).

## Figures of models

| Key | Meaning |
|---|---|
| kind | curve (y for a parameter), time (states over time), steady (steady states for a parameter, stable and unstable), map (y for two parameters) |
| y | a quantity, a list of quantities, or a LaTeX formula |
| x, from, to, points, scale | the parameter on the horizontal axis and its range |
| y_axis, y_low, y_high | map: the second parameter |
| group | `{"parameter": "b", "values": [1, 2, 4]}`: one curve per value |
| values | parameter values for this figure only |
| until | time: how long |
| title, x_label, y_label, y_from, y_to, log_y, reference | as for experiments |

`configure` keeps a named set of parameter values, a configuration of the model.

//! Left/right reflection of a module. Hidden coordinates come in adjacent pairs.
//! The dense arrays on disk and in the simulator remain ordinary module weights.
use crate::spec::{ModuleSpec, ModuleW, Port};
use crate::ties::{pairs, Axis, Ties};
use shoal_sim::json::{obj, Json};
use shoal_sim::net::Act;

#[derive(Clone, Debug, PartialEq)]
pub struct Symmetry {
    pub inputs: Axis,
    pub outputs: Axis,
    pub dense: Ties,
    pub memory: Ties,
}

fn fields(v: &Json, names: &[&str]) -> Result<(), String> {
    let Json::Obj(items) = v else {
        return Err("symmetry needs an object".into());
    };
    for (name, _) in items {
        if !names.contains(&name.as_str()) {
            return Err(format!("unknown symmetry field '{name}'"));
        }
    }
    Ok(())
}

fn axis(v: &Json, key: &str, ports: &[Port]) -> Result<Axis, String> {
    let mut a: Axis = (0..ports.len()).map(|i| (i, 1.)).collect();
    let Some(o) = v.get(key) else { return Ok(a) };
    fields(o, &["odd", "pairs"])?;
    let mut used = vec![false; ports.len()];
    let mut index = |name: &Json| -> Result<usize, String> {
        let name = name.as_str().ok_or("symmetry ports must be names")?;
        let i = ports
            .iter()
            .position(|p| p.name == name)
            .ok_or_else(|| format!("unknown {key} symmetry port '{name}'"))?;
        if used[i] {
            return Err(format!("'{name}' occurs twice in {key} symmetry"));
        }
        used[i] = true;
        Ok(i)
    };
    if let Some(odd) = o.get("odd") {
        for name in odd.as_arr().ok_or("symmetry odd must be a list")? {
            a[index(name)?].1 = -1.;
        }
    }
    if let Some(ps) = o.get("pairs") {
        for pair in ps.as_arr().ok_or("symmetry pairs must be a list")? {
            let [x, y] = pair.as_arr().ok_or("expected a left–right pair")? else {
                return Err("a left–right pair needs two names".into());
            };
            let (i, j) = (index(x)?, index(y)?);
            a[i].0 = j;
            a[j].0 = i;
        }
    }
    Ok(a)
}

fn compatible(act: Act, other: Act, sign: f64) -> Result<(), String> {
    if act != other {
        return Err("left–right pairs need matching activations".into());
    }
    if matches!(act, Act::Random | Act::Multiply) {
        return Err(
            "use deterministic, additive paired units and supply randomness at a signed input"
                .into(),
        );
    }
    if sign < 0. && !matches!(act, Act::Linear | Act::Tanh | Act::DeadZone) {
        return Err("a sign-changing output needs linear, tanh or dead zone activation".into());
    }
    Ok(())
}

impl Symmetry {
    pub fn parse(spec: &ModuleSpec, v: &Json) -> Result<Self, String> {
        fields(v, &["inputs", "outputs"])?;
        let inputs = axis(v, "inputs", &spec.inputs)?;
        let outputs = axis(
            v,
            "outputs",
            &spec.outputs.iter().map(|o| o.0.clone()).collect::<Vec<_>>(),
        )?;
        let mut dense = Ties::default();
        let mut memory = Ties::default();
        let mut prev = inputs.clone();
        for (k, &(n, act)) in spec.layers.iter().enumerate() {
            if n == 0 || n % 2 != 0 {
                return Err(format!(
                    "symmetry needs an even, positive width in layer {}",
                    k + 1
                ));
            }
            let hidden = pairs(n);
            let f = |i: usize| spec.neuron_acts[k].get(i).copied().unwrap_or(act);
            for j in (0..n).step_by(2) {
                compatible(f(j), f(j + 1), 1.)?;
            }
            let mut columns = vec![(0, 1.)];
            columns.extend(prev.iter().map(|&(j, s)| (j + 1, s)));
            dense.matrix(&hidden, &columns);
            if spec.recurrent[k] {
                memory.matrix(&hidden, &hidden);
            }
            prev = hidden;
        }
        let mut columns = vec![(0, 1.)];
        if !spec.layers.is_empty() {
            columns.extend(prev.iter().map(|&(j, s)| (j + 1, s)));
        }
        let offset = columns.len();
        columns.extend(inputs.iter().map(|&(j, s)| (offset + j, s)));
        for (i, &(j, s)) in outputs.iter().enumerate() {
            compatible(spec.outputs[i].1, spec.outputs[j].1, s)?;
        }
        dense.matrix(&outputs, &columns);
        Ok(Self {
            inputs,
            outputs,
            dense,
            memory,
        })
    }

    pub fn count(&self) -> usize {
        self.dense.independent().count() + self.memory.independent().count()
    }

    pub fn validate(&self, w: &ModuleW) -> Result<(), String> {
        for layer in &w.layers {
            for pair in layer.chunks_exact(2) {
                compatible(pair[0].act, pair[1].act, 1.)?;
                if pair[0].scale != pair[1].scale {
                    return Err("left–right pairs need matching scales".into());
                }
            }
        }
        for (i, &(j, s)) in self.outputs.iter().enumerate() {
            compatible(w.outputs[i].act, w.outputs[j].act, s)?;
            if w.outputs[i].scale != w.outputs[j].scale {
                return Err("paired outputs need matching scales".into());
            }
        }
        let dense: Vec<_> = w
            .layers
            .iter()
            .flatten()
            .chain(&w.outputs)
            .flat_map(|n| std::iter::once(n.bias).chain(n.w.iter().chain(&n.w_in).copied()))
            .collect();
        let memory: Vec<_> = w.rec.iter().flatten().flatten().copied().collect();
        for (t, x) in [(&self.dense, dense), (&self.memory, memory)] {
            if x.len() != t.slots.len()
                || t.slots
                    .iter()
                    .enumerate()
                    .any(|(i, &(j, s))| x[i] != s * x[j])
            {
                return Err("weights violate module symmetry. Edit one side through the weight editor or train a new version".into());
            }
        }
        Ok(())
    }

    /// The editor uses the engine's exact ordering and signs, including fixed zeroes.
    pub fn layout(&self) -> Json {
        let table = |axis: &Axis| {
            Json::Arr(
                axis.iter()
                    .map(|&(j, s)| Json::Num(s * (j + 1) as f64))
                    .collect(),
            )
        };
        obj(vec![
            ("dense", table(&self.dense.slots)),
            ("memory", table(&self.memory.slots)),
            ("inputs", table(&self.inputs)),
            ("outputs", table(&self.outputs)),
            ("free", Json::Num(self.count() as f64)),
        ])
    }
}

impl ModuleW {
    /// Scratch initialization and mutation visit each independent coefficient once.
    pub fn tied_update(&mut self, mut change: impl FnMut(&mut f64, Option<f64>)) {
        let t = self.symmetry.as_ref().unwrap();
        let mut slots = Vec::with_capacity(t.dense.slots.len());
        for n in self.layers.iter_mut().flatten().chain(&mut self.outputs) {
            let scale = 1. / ((n.w.len() + n.w_in.len()).max(1) as f64).sqrt();
            slots.push((&mut n.bias, None));
            slots.extend(n.w.iter_mut().chain(&mut n.w_in).map(|p| (p, Some(scale))));
        }
        for (i, j, s) in t.dense.independent() {
            let (x, scale) = &mut slots[i];
            change(x, *scale);
            *slots[j].0 = s * *slots[i].0;
        }
        let mut rec = Vec::with_capacity(t.memory.slots.len());
        for layer in &mut self.rec {
            let scale = 1.2 / (layer.len().max(1) as f64).sqrt();
            rec.extend(layer.iter_mut().flatten().map(|p| (p, scale)));
        }
        for (i, j, s) in t.memory.independent() {
            let (x, scale) = &mut rec[i];
            change(x, Some(*scale));
            *rec[j].0 = s * *rec[i].0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{evolve, imitate};
    use shoal_sim::rng::Rng;

    fn module(memory: bool) -> ModuleSpec {
        let doc = r#"{"inputs":[{"name":"x"},{"name":"dy"},{"name":"a"},{"name":"b"}],
            "layers":[{"neurons":2,"activation":"relu","recurrent":false},{"neurons":2}],
            "outputs":[{"name":"speed"},{"name":"turn","activation":"dead zone"}],
            "symmetry":{"inputs":{"odd":["dy"],"pairs":[["a","b"]]},"outputs":{"odd":["turn"]}}}"#;
        ModuleSpec::from_json(
            &Json::parse(&doc.replace("false", if memory { "true" } else { "false" })).unwrap(),
        )
        .unwrap()
    }

    fn forward(w: &ModuleW, input: &[f64]) -> Vec<f64> {
        let mut state = input.to_vec();
        for layer in w.layers.iter().chain(std::iter::once(&w.outputs)) {
            state = layer
                .iter()
                .map(|n| {
                    let x = n.bias
                        + n.w
                            .iter()
                            .zip(&state)
                            .chain(n.w_in.iter().zip(input))
                            .map(|(a, b)| a * b)
                            .sum::<f64>();
                    n.scale * n.act.f(x)
                })
                .collect();
        }
        state
    }

    #[test]
    fn evolution_and_reload_preserve_bilateral_response() {
        let mut rng = Rng::new(73);
        for memory in [false, true] {
            let spec = module(memory);
            let mut g = evolve::Genome::default();
            let free = vec![("module".to_string(), "drive".to_string())];
            let t = spec.symmetry.as_ref().unwrap();
            g.modules.insert("drive".into(), ModuleW::zeros(&spec));
            let mul = evolve::MulScope::default();
            let acts = [(Act::Relu, 0.5), (Act::Tanh, 0.5)];
            evolve::randomise(&mut g, &acts, &mul, &mut rng);
            let params = imitate::params(&g, &free);
            assert_eq!(params.n, 30);
            assert_eq!(params.ties.independent().count(), 15);
            for _ in 0..50 {
                let w = &g.modules["drive"];
                assert_eq!(w.n_params(), if memory { 17 } else { 15 });
                t.validate(w).unwrap();
                let loaded = ModuleW::from_json(&spec, &w.to_json("test")).unwrap();
                t.validate(&loaded).unwrap();
                if !memory {
                    let x = [rng.normal(), rng.normal(), rng.f64(), rng.f64()];
                    let a = forward(&loaded, &x);
                    let b = forward(&loaded, &[x[0], -x[1], x[3], x[2]]);
                    assert!((a[0] - b[0]).abs() < 1e-10 && (a[1] + b[1]).abs() < 1e-10);
                }
                evolve::mutate_with(&mut g, &free, 0.55, 0.2, 0., &acts, &mul, &mut rng);
                evolve::mutate_module_types(&mut g, &free, 0.3, &acts, &mul, &mut rng);
            }
            let w = g.modules.get_mut("drive").unwrap();
            w.outputs[1].bias = 0.1;
            assert!(ModuleW::from_json(&spec, &w.to_json("untied")).is_err());
        }
    }

    #[test]
    fn malformed_pairs_are_rejected() {
        for cfg in [
            r#"{"inputs":{"odd":["absent"]}}"#,
            r#"{"inputs":{"pairs":[["x","x"]]}}"#,
            r#"{"inputs":{"pairs":[["x","dy"]],"odd":["dy"]}}"#,
            r#"{"outputs":{"typo":[]}}"#,
        ] {
            assert!(Symmetry::parse(&module(false), &Json::parse(cfg).unwrap()).is_err());
        }
        let mut spec = module(false);
        spec.outputs[1].1 = Act::Relu;
        assert!(Symmetry::parse(
            &spec,
            &Json::parse(r#"{"outputs":{"odd":["turn"]}}"#).unwrap()
        )
        .is_err());
    }
}

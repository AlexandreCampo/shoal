//! Modules and supermodules as Shoal stores them (library/KIND/NAME/vN/), with their weights.
//! A module (module.json): typed inputs, 0 to 3 dense hidden layers, typed outputs. Its weights (weights.json
//! beside module.json) give each neuron its bias, activation and incoming weights; an output neuron also reads the
//! inputs directly (`w_in`) and multiplies its value by `scale`. A supermodule (supermodule.json, format 2):
//! inputs (each `reads` a sensor or a constant when the supermodule controls the robot), outputs, member modules
//! or supermodules (on, off or random by default), wiring, regulation networks and the competition where outputs
//! meet. Its weights (weights.json) are those of its regulation networks. A version without weights.json takes
//! those of its parent version when the network's shape is unchanged. A code module: a teacher (teacher.json, a
//! program in the controller language) used as a member of a supermodule. Its inputs are the variables it declares
//! in "inputs" (set by the wiring at every tick), its outputs the actions it sets (speed, turn, led, grip, msg,
//! msg_out0... msg_out7) and the variables it declares in "outputs" (by default speed, turn, led and grip, and msg
//! when it sends). It has no weights: evolution and imitation leave it as it is.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use shoal_sim::controller::{tx_index, Controller, CODE_ACTIONS};
use shoal_sim::json::{obj, Json};
use shoal_sim::net::Act;

/// The sense groups a code module is read with (all of them): the scenario it runs in checks it again with its own
/// (graph::Compiled's `check`).
pub fn all_groups() -> Vec<String> {
    shoal_sim::expr::SENSE_GROUPS.iter().map(|s| s.to_string()).collect()
}

/// A code module's outputs: what each is (an action, a message emitter, or a variable).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CodeOut {
    /// speed, turn, led, grip: Mind::acts[k]
    Act(usize),
    /// msg (0), msg_out0 ... msg_out7 (1 to 8): Mind::tx[k]
    Tx(usize),
    /// a variable: Mind::vars[k]
    Var(usize),
}

pub fn act_of(name: &str) -> Result<Act, String> {
    Ok(match name {
        "relu" => Act::Relu,
        "tanh" => Act::Tanh,
        "sigmoid" => Act::Sigmoid,
        "linear" => Act::Linear,
        "dead zone" => Act::DeadZone,
        "on/off" => Act::Step,
        "gauss" => Act::Gauss,
        "random" => Act::Random,
        "accumulate" => Act::Accumulate,
        "multiply" => Act::Multiply,
        _ => return Err(format!("unknown activation '{}' (relu, tanh, sigmoid, linear, dead zone, on/off, gauss, random, accumulate, multiply)", name)),
    })
}

pub fn act_name(a: Act) -> &'static str {
    match a {
        Act::Relu => "relu",
        Act::Tanh => "tanh",
        Act::Sigmoid => "sigmoid",
        Act::Linear => "linear",
        Act::DeadZone => "dead zone",
        Act::Step => "on/off",
        Act::Gauss => "gauss",
        Act::Random => "random",
        Act::Accumulate => "accumulate",
        Act::Multiply => "multiply",
    }
}

/// 's activation codes (shoal_sim::net::Act::from_u8)
pub fn act_of_code(k: u8) -> Act {
    Act::from_u8(k)
}

fn get_str<'a>(v: &'a Json, key: &str) -> Option<&'a str> {
    v.get(key).and_then(|x| x.as_str())
}

fn get_f64(v: &Json, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

fn arr<'a>(v: &'a Json, key: &str) -> &'a [Json] {
    match v.get(key) {
        Some(Json::Arr(a)) => a,
        _ => &[],
    }
}

fn nums(v: &Json, key: &str) -> Result<Vec<f64>, String> {
    arr(v, key).iter().map(|x| x.as_f64().ok_or_else(|| format!("'{}' must hold numbers", key))).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    pub name: String,
    pub typ: String,
}

fn ports(v: &Json, key: &str) -> Result<Vec<Port>, String> {
    let mut out: Vec<Port> = Vec::new();
    for p in arr(v, key) {
        let name = get_str(p, "name").ok_or_else(|| format!("an entry of '{}' has no name", key))?.to_string();
        if out.iter().any(|q| q.name == name) {
            return Err(format!("two {} named '{}'", key, name));
        }
        out.push(Port { name, typ: get_str(p, "type").unwrap_or("").to_string() });
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ modules

#[derive(Clone, Debug)]
pub struct ModuleSpec {
    pub symmetry: Option<Arc<crate::symmetry::Symmetry>>,
    pub inputs: Vec<Port>,
    /// (neurons, activation) per hidden layer
    pub layers: Vec<(usize, Act)>,
    pub outputs: Vec<(Port, Act)>,
    /// Per hidden layer, whether its neurons also read the layer's own values of the previous tick
    /// ("recurrent": true; the module's memory, 0 at the start of a trial)
    pub recurrent: Vec<bool>,
    /// Per hidden layer, one type per neuron ("activations": [...]), in place of the layer's "activation";
    /// empty: all alike
    pub neuron_acts: Vec<Vec<Act>>,
}

impl ModuleSpec {
    pub fn from_json(v: &Json) -> Result<ModuleSpec, String> {
        let inputs = ports(v, "inputs")?;
        let mut layers = Vec::new();
        let mut recurrent = Vec::new();
        let mut neuron_acts = Vec::new();
        for (k, l) in arr(v, "layers").iter().enumerate() {
            let width = get_f64(l, "neurons").ok_or("a layer has no 'neurons'")?;
            if v.get("symmetry").is_some() && width.fract() != 0. {
                return Err("symmetry requires whole numbers of units".into());
            }
            let n = width as usize;
            let act = act_of(get_str(l, "activation").unwrap_or("relu"))?;
            layers.push((n, act));
            recurrent.push(matches!(l.get("recurrent"), Some(Json::Bool(true))));
            let acts: Vec<Act> = arr(l, "activations").iter().map(|x| act_of(x.as_str().unwrap_or(""))).collect::<Result<_, _>>()?;
            if !acts.is_empty() && acts.len() != n {
                return Err(format!("layer {}: {} activations for {} neurons", k + 1, acts.len(), n));
            }
            neuron_acts.push(acts);
        }
        let outs = ports(v, "outputs")?;
        let mut outputs = Vec::new();
        for (p, o) in outs.into_iter().zip(arr(v, "outputs")) {
            outputs.push((p, act_of(get_str(o, "activation").unwrap_or("linear"))?));
        }
        let mut spec = ModuleSpec { inputs, layers, outputs, recurrent, neuron_acts, symmetry: None };
        if let Some(config) = v.get("symmetry") {
            spec.symmetry = Some(Arc::new(crate::symmetry::Symmetry::parse(&spec, config)?));
        }
        Ok(spec)
    }

    /// whether a hidden layer reads its own values of the previous tick (memory)
    pub fn has_memory(&self) -> bool {
        self.recurrent.iter().any(|&r| r)
    }

    /// whether a hidden neuron is an accumulator (it keeps its value from tick to tick)
    pub fn accumulates(&self) -> bool {
        self.layers.iter().any(|l| l.1 == Act::Accumulate) || self.neuron_acts.iter().flatten().any(|&a| a == Act::Accumulate)
    }

    /// what the weights depend on: input names, layer sizes, output names
    pub fn shape(&self) -> String {
        let s = format!(
            "{:?}|{:?}|{:?}",
            self.inputs.iter().map(|p| &p.name).collect::<Vec<_>>(),
            self.layers.iter().map(|l| l.0).collect::<Vec<_>>(),
            self.outputs.iter().map(|p| &p.0.name).collect::<Vec<_>>()
        );
        let s = match &self.symmetry {
            Some(m) => format!("{s}|bilateral {:?} {:?}",m.inputs,m.outputs),
            None => s,
        };
        // a module without memory has the shape it had before recurrent layers existed
        if self.has_memory() {
            format!("{}|recurrent {:?}", s, self.recurrent)
        } else {
            s
        }
    }
}

/// One neuron's parameters: bias, activation, weights from the layer before (`w`), from the inputs (`w_in`, output
/// neurons and switches only), and the factor its value is multiplied by (`scale`, output neurons only).
#[derive(Clone, Debug, PartialEq)]
pub struct NeuronW {
    pub bias: f64,
    pub act: Act,
    pub w: Vec<f64>,
    pub w_in: Vec<f64>,
    pub scale: f64,
}

impl NeuronW {
    pub fn zero(act: Act, n: usize, n_in: usize) -> NeuronW {
        NeuronW { bias: 0.0, act, w: vec![0.0; n], w_in: vec![0.0; n_in], scale: 1.0 }
    }

    fn from_json(v: &Json, n: usize, n_in: usize, ctx: &str) -> Result<NeuronW, String> {
        let w = nums(v, "w")?;
        let w_in = nums(v, "w_in")?;
        let w = if w.is_empty() { vec![0.0; n] } else { w };
        let w_in = if w_in.is_empty() { vec![0.0; n_in] } else { w_in };
        if w.len() != n || w_in.len() != n_in {
            return Err(format!("{}: {} weights and {} input weights, expected {} and {}", ctx, w.len(), w_in.len(), n, n_in));
        }
        Ok(NeuronW {
            bias: get_f64(v, "bias").unwrap_or(0.0),
            act: act_of(get_str(v, "act").unwrap_or("linear"))?,
            w,
            w_in,
            scale: get_f64(v, "scale").unwrap_or(1.0),
        })
    }

    fn to_json(&self) -> Json {
        let mut items = vec![("bias", Json::Num(self.bias)), ("act", act_name(self.act).into())];
        if !self.w.is_empty() {
            items.push(("w", Json::Arr(self.w.iter().map(|&x| Json::Num(x)).collect())));
        }
        if !self.w_in.is_empty() {
            items.push(("w_in", Json::Arr(self.w_in.iter().map(|&x| Json::Num(x)).collect())));
        }
        if self.scale != 1.0 {
            items.push(("scale", Json::Num(self.scale)));
        }
        obj(items)
    }
}

/// The recurrent weights of a module as created: 0 for each neuron of a recurrent layer over the layer, none elsewhere.
pub fn rec_zeros(m: &ModuleSpec) -> Vec<Vec<Vec<f64>>> {
    m.layers.iter().zip(&m.recurrent).map(|(&(n, _), &r)| if r { vec![vec![0.0; n]; n] } else { vec![] }).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModuleW {
    pub symmetry: Option<Arc<crate::symmetry::Symmetry>>,
    pub layers: Vec<Vec<NeuronW>>,
    pub outputs: Vec<NeuronW>,
    /// per hidden layer, per neuron: its weights over the layer's own values of the previous tick (empty for a layer
    /// that is not recurrent; weights.json "recurrent", written only when a layer is)
    pub rec: Vec<Vec<Vec<f64>>>,
}

impl ModuleW {
    /// all weights 0, activations as the specification says
    pub fn zeros(m: &ModuleSpec) -> ModuleW {
        let n_in = m.inputs.len();
        let mut prev = n_in;
        let mut layers = Vec::new();
        for (k, &(n, act)) in m.layers.iter().enumerate() {
            let acts = m.neuron_acts.get(k).filter(|a| a.len() == n);
            layers.push((0..n).map(|j| NeuronW::zero(acts.map_or(act, |a| a[j]), prev, 0)).collect());
            prev = n;
        }
        let last = if m.layers.is_empty() { 0 } else { prev };
        let outputs = m.outputs.iter().map(|o| NeuronW::zero(o.1, last, n_in)).collect();
        ModuleW { layers, outputs, rec: rec_zeros(m), symmetry: m.symmetry.clone() }
    }

    pub fn from_json(m: &ModuleSpec, v: &Json) -> Result<ModuleW, String> {
        let n_in = m.inputs.len();
        let ls = arr(v, "layers");
        if ls.len() != m.layers.len() {
            return Err(format!("weights for {} hidden layer(s), the module has {}", ls.len(), m.layers.len()));
        }
        let mut layers = Vec::new();
        let mut prev = n_in;
        for (k, (l, &(n, _))) in ls.iter().zip(&m.layers).enumerate() {
            let Json::Arr(neurons) = l else { return Err(format!("layer {} must be a list of neurons", k + 1)) };
            if neurons.len() != n {
                return Err(format!("layer {}: {} neurons in the weights, {} in the module", k + 1, neurons.len(), n));
            }
            layers.push(neurons.iter().enumerate().map(|(j, x)| NeuronW::from_json(x, prev, 0, &format!("layer {} neuron {}", k + 1, j + 1))).collect::<Result<Vec<_>, _>>()?);
            prev = n;
        }
        let last = if m.layers.is_empty() { 0 } else { prev };
        let os = arr(v, "outputs");
        if os.len() != m.outputs.len() {
            return Err(format!("weights for {} output(s), the module has {}", os.len(), m.outputs.len()));
        }
        let outputs = os.iter().zip(&m.outputs).map(|(x, o)| NeuronW::from_json(x, last, n_in, &format!("output {}", o.0.name))).collect::<Result<Vec<_>, _>>()?;
        // the recurrent weights: 0 where the file has none
        let mut rec = rec_zeros(m);
        let rs = arr(v, "recurrent");
        for (k, l) in rs.iter().enumerate() {
            let Json::Arr(neurons) = l else { return Err(format!("recurrent weights of layer {} must be a list", k + 1)) };
            if neurons.is_empty() {
                continue;
            }
            if k >= rec.len() || rec[k].is_empty() {
                return Err(format!("recurrent weights for layer {}, which is not recurrent", k + 1));
            }
            let n = rec[k].len();
            if neurons.len() != n {
                return Err(format!("layer {}: recurrent weights for {} neurons, the layer has {}", k + 1, neurons.len(), n));
            }
            for (j, x) in neurons.iter().enumerate() {
                let Json::Arr(ws) = x else { return Err(format!("layer {} neuron {}: recurrent weights must be a list", k + 1, j + 1)) };
                let ws: Vec<f64> = ws.iter().map(|y| y.as_f64().ok_or("recurrent weights must be numbers")).collect::<Result<_, _>>()?;
                if ws.len() != n {
                    return Err(format!("layer {} neuron {}: {} recurrent weights, expected {}", k + 1, j + 1, ws.len(), n));
                }
                rec[k][j] = ws;
            }
        }
        let w = ModuleW { layers, outputs, rec, symmetry: m.symmetry.clone() };
        if let Some(t) = &w.symmetry { t.validate(&w)?; }
        Ok(w)
    }

    pub fn to_json(&self, note: &str) -> Json {
        let mut items = vec![
            ("note", note.into()),
            ("layers", Json::Arr(self.layers.iter().map(|l| Json::Arr(l.iter().map(|n| n.to_json()).collect())).collect())),
            ("outputs", Json::Arr(self.outputs.iter().map(|n| n.to_json()).collect())),
        ];
        if self.rec.iter().any(|l| !l.is_empty()) {
            items.push((
                "recurrent",
                Json::Arr(self.rec.iter().map(|l| Json::Arr(l.iter().map(|ws| Json::Arr(ws.iter().map(|&x| Json::Num(x)).collect())).collect())).collect()),
            ));
        }
        obj(items)
    }

    /// every number in a fixed order (for evolution)
    pub fn n_params(&self) -> usize {
        if let Some(t) = &self.symmetry { return t.count(); }
        self.layers.iter().chain(std::iter::once(&self.outputs)).flatten().map(|n| 1 + n.w.len() + n.w_in.len()).sum::<usize>()
            + self.rec.iter().flatten().map(|ws| ws.len()).sum::<usize>()
    }
}

// ------------------------------------------------------------------------------------------------ supermodules

#[derive(Clone, Debug, PartialEq)]
pub enum Reads {
    /// a sensor of the simulator (index in shoal_sim::net::SOURCES) × scale + offset
    Source { src: usize, scale: f64, offset: f64 },
    Value(f64),
    Nothing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Default {
    On,
    Off,
    Random,
}

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    In(String),
    Out(String),
    Member(String, String),
}

impl std::fmt::Display for End {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            End::In(n) => write!(f, "in.{}", n),
            End::Out(n) => write!(f, "out.{}", n),
            End::Member(m, n) => write!(f, "{}.{}", m, n),
        }
    }
}

impl End {
    pub fn parse(s: &str) -> Result<End, String> {
        let (a, b) = s.split_once('.').ok_or_else(|| format!("'{}' is not PLACE.NAME", s))?;
        Ok(match a {
            "in" => End::In(b.to_string()),
            "out" => End::Out(b.to_string()),
            _ => End::Member(a.to_string(), b.to_string()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Target {
    pub member: String,
    pub output: Option<String>,
    /// the switch's persistence p in [0, 1): level <- p level + (1 - p) switch
    pub persistence: f64,
    /// The largest level ("most", 1 unless said): above 1 a switch amplifies
    pub most: f64,
    /// A level below 0.001 is 0 and one within 0.001 of 1 is 1 ("ends"), so that a sigmoid closes and opens
    /// fully (a message of exactly 0 is silence, a wheel at exactly 0 is still)
    pub ends: bool,
}

#[derive(Clone, Debug)]
pub struct RegNet {
    pub id: String,
    /// None: "all"
    pub reads: Option<Vec<String>>,
    pub hidden: usize,
    pub targets: Vec<Target>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// a softmax over the switched-on members' regulation, at this temperature (0: the strongest alone)
    Softmax(f64),
    /// the switched-on members' outputs summed, each times its level
    Sum,
}

#[derive(Clone, Debug)]
pub struct Member {
    pub id: String,
    pub reference: String,
    pub default: Default,
    /// Its inputs take other modules' outputs as they are before any switch, as a regulation network reads
    /// them ("raw"): the state machine of a regulator, which can then switch what it reads
    pub raw: bool,
}

#[derive(Clone, Debug)]
pub struct SuperSpec {
    /// Omitted from the reusable interface. Internally all slot indices stay fixed.
    pub private_inputs: Vec<String>,
    pub private_outputs: Vec<String>,
    /// Inputs whose constant may evolve, by name: its range (reads {"value", "range"})
    pub ranges: BTreeMap<String, (f64, f64)>,
    pub inputs: Vec<(Port, Reads)>,
    pub outputs: Vec<Port>,
    pub members: Vec<Member>,
    pub wiring: Vec<(End, End)>,
    /// Wires that carry the value of the tick before ("delayed_wiring", from a module's output or an input to
    /// a module's input): memory on a wire, which lets two modules feed each other (a clock and what moves
    /// it). Kept apart from `wiring`, which evolution may change; these it does not.
    pub delayed: Vec<(End, End)>,
    pub regulation: Vec<RegNet>,
    pub rule: Rule,
    /// "orders": "share". An order is its share of the maximum everywhere between a module and the robot's
    /// body (speed, turn, messages -1 to 1, marks 0 to 1, grip 0 or 1, the LED its colour 0 to 3), and the
    /// body alone limits it. Without it, an order is the atanh of its share, and then half of a full
    /// speed is still full speed. The same for a supermodule and all it contains.
    pub shares: bool,
}

impl SuperSpec {
    pub fn from_json(v: &Json) -> Result<SuperSpec, String> {
        let fmt = get_f64(v, "format").unwrap_or(1.0);
        if fmt != 2.0 {
            return Err(format!("supermodule format {} (the engine reads format 2)", fmt));
        }
        let ps = ports(v, "inputs")?;
        let mut inputs = Vec::new();
        let mut ranges = BTreeMap::new();
        for (p, j) in ps.into_iter().zip(arr(v, "inputs")) {
            let reads = match j.get("reads") {
                None | Some(Json::Null) => Reads::Nothing,
                Some(r) => {
                    if let Some(x) = get_f64(r, "value") {
                        if let Some(Json::Arr(rg)) = r.get("range") {
                            match (rg.first().and_then(|x| x.as_f64()), rg.get(1).and_then(|x| x.as_f64())) {
                                (Some(lo), Some(hi)) if lo < hi => {
                                    ranges.insert(p.name.clone(), (lo, hi));
                                }
                                _ => return Err(format!("input {}: 'range' must be two numbers, the first below the second", p.name)),
                            }
                        }
                        Reads::Value(x)
                    } else if let Some(s) = get_str(r, "source") {
                        let src = shoal_sim::net::source_index(s).ok_or_else(|| format!("input {}: unknown source '{}'", p.name, s))?;
                        Reads::Source { src, scale: get_f64(r, "scale").unwrap_or(1.0), offset: get_f64(r, "offset").unwrap_or(0.0) }
                    } else {
                        Reads::Nothing
                    }
                }
            };
            inputs.push((p, reads));
        }
        let outputs = ports(v, "outputs")?;
        let mut members: Vec<Member> = Vec::new();
        for m in arr(v, "modules") {
            let id = get_str(m, "id").ok_or("a module has no id")?.to_string();
            if id == "in" || id == "out" || members.iter().any(|x| x.id == id) {
                return Err(format!("module id '{}' is reserved or used twice", id));
            }
            let reference = get_str(m, "module").ok_or_else(|| format!("module {} names no module", id))?.to_string();
            let default = match get_str(m, "default").unwrap_or("on") {
                "on" => Default::On,
                "off" => Default::Off,
                "random" => Default::Random,
                d => return Err(format!("module {}: default '{}' (on, off or random)", id, d)),
            };
            let raw = matches!(m.get("raw"), Some(Json::Bool(true)));
            members.push(Member { id, reference, default, raw });
        }
        let mut wiring = Vec::new();
        for w in arr(v, "wiring") {
            let from = End::parse(get_str(w, "from").ok_or("a connection has no 'from'")?)?;
            let to = End::parse(get_str(w, "to").ok_or("a connection has no 'to'")?)?;
            if matches!(from, End::Out(_)) || matches!(to, End::In(_)) {
                return Err("a connection goes from in.* or a module's output to out.* or a module's input".into());
            }
            wiring.push((from, to));
        }
        let mut delayed = Vec::new();
        for w in arr(v, "delayed_wiring") {
            let from = End::parse(get_str(w, "from").ok_or("a delayed connection has no 'from'")?)?;
            let to = End::parse(get_str(w, "to").ok_or("a delayed connection has no 'to'")?)?;
            if matches!(from, End::Out(_)) || !matches!(to, End::Member(..)) {
                return Err("a delayed connection goes from in.* or a module's output to a module's input".into());
            }
            delayed.push((from, to));
        }
        let reg = v.get("regulation");
        let mut regulation = Vec::new();
        if let Some(r) = reg {
            for n in arr(r, "networks") {
                let id = get_str(n, "id").ok_or("a regulation network has no id")?.to_string();
                let reads = match n.get("reads") {
                    None | Some(Json::Str(_)) => None,
                    Some(Json::Arr(a)) => Some(a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()),
                    _ => return Err(format!("regulation {}: 'reads' is \"all\" or a list", id)),
                };
                let mut targets = Vec::new();
                for t in arr(n, "targets") {
                    targets.push(Target {
                        member: get_str(t, "module").ok_or_else(|| format!("regulation {}: a target names no module", id))?.to_string(),
                        output: get_str(t, "output").map(|s| s.to_string()),
                        persistence: get_f64(t, "persistence").unwrap_or(0.0),
                        most: get_f64(t, "most").unwrap_or(1.0).clamp(0.0, 10.0),
                        ends: matches!(t.get("ends"), Some(Json::Bool(true))),
                    });
                }
                regulation.push(RegNet { id, reads, hidden: get_f64(n, "hidden").unwrap_or(0.0) as usize, targets });
            }
        }
        let rule = match reg.and_then(|r| r.get("competition")) {
            None => Rule::Softmax(0.1),
            Some(c) => match get_str(c, "rule").unwrap_or("softmax") {
                "softmax" => Rule::Softmax(get_f64(c, "temperature").unwrap_or(0.1).max(0.0)),
                "sum" => Rule::Sum,
                x => return Err(format!("competition rule '{}' (softmax or sum)", x)),
            },
        };
        let shares = match get_str(v, "orders") {
            None => false,
            Some("share") => true,
            Some(x) => return Err(format!("orders '{}' (share, or nothing for the stretched scale)", x)),
        };
        let private = |key| arr(v, key).iter()
            .filter(|p| matches!(p.get("private"), Some(Json::Bool(true))))
            .filter_map(|p| get_str(p, "name").map(String::from)).collect::<Vec<_>>();
        let private_inputs = private("inputs");
        for (p, reads) in &inputs {
            if private_inputs.contains(&p.name) && matches!(reads, Reads::Nothing) {
                return Err(format!("private input {} needs a sensor or constant", p.name));
            }
        }
        Ok(SuperSpec { private_inputs, private_outputs: private("outputs"), ranges, inputs, outputs, members, wiring, delayed, regulation, rule, shares })
    }

    /// what the regulation weights depend on: input names, member ids, the regulation networks
    pub fn shape(&self) -> String {
        format!(
            "{:?}|{:?}|{:?}",
            self.inputs.iter().map(|p| &p.0.name).collect::<Vec<_>>(),
            self.members.iter().map(|m| &m.id).collect::<Vec<_>>(),
            self.regulation.iter().map(|r| (&r.id, &r.reads, r.hidden, r.targets.iter().map(|t| (&t.member, &t.output)).collect::<Vec<_>>())).collect::<Vec<_>>()
        )
    }
}

/// A regulation network's parameters: what it reads (names), its hidden neurons (weights over the reads) and one
/// switch per target (weights over the hidden neurons, `w_in` over the reads). `rec`: per hidden neuron, weights
/// over the hidden layer's values of the previous tick (0 at the start of a trial), as a module's recurrent layer;
/// written in the weights as each hidden neuron's "rec"; empty (the default, and every network before) when none
/// has one. Evolution mutates those already non-zero (the memory's structure kept); imitation leaves them (a free
/// network's parameters are laid out in the same way).
#[derive(Clone, Debug, PartialEq)]
pub struct RegW {
    pub reads: Vec<String>,
    pub hidden: Vec<NeuronW>,
    pub switches: Vec<NeuronW>,
    pub rec: Vec<Vec<f64>>,
}

impl RegW {
    pub fn from_json(v: &Json, ctx: &str) -> Result<RegW, String> {
        let reads: Vec<String> = arr(v, "reads").iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
        let hjs = arr(v, "hidden");
        let hidden = hjs.iter().enumerate().map(|(k, x)| NeuronW::from_json(x, reads.len(), 0, &format!("{} hidden {}", ctx, k + 1))).collect::<Result<Vec<_>, _>>()?;
        let switches = arr(v, "switches").iter().enumerate().map(|(k, x)| NeuronW::from_json(x, hidden.len(), reads.len(), &format!("{} switch {}", ctx, k + 1))).collect::<Result<Vec<_>, _>>()?;
        let mut rec = Vec::new();
        for (k, x) in hjs.iter().enumerate() {
            let r = nums(x, "rec")?;
            if !r.is_empty() && r.len() != hidden.len() {
                return Err(format!("{} hidden {}: {} recurrent weights, expected {} (one per hidden neuron)", ctx, k + 1, r.len(), hidden.len()));
            }
            rec.push(if r.is_empty() { vec![0.0; hidden.len()] } else { r });
        }
        if rec.iter().flatten().all(|&x| x == 0.0) {
            rec.clear();
        }
        Ok(RegW { reads, hidden, switches, rec })
    }

    pub fn to_json(&self) -> Json {
        let hidden = self.hidden.iter().enumerate().map(|(k, n)| {
            let mut j = n.to_json();
            if let (Json::Obj(items), Some(r)) = (&mut j, self.rec.get(k)) {
                items.push(("rec".to_string(), Json::Arr(r.iter().map(|&x| Json::Num(x)).collect())));
            }
            j
        });
        obj(vec![
            ("reads", Json::Arr(self.reads.iter().map(|s| Json::from(s.as_str())).collect())),
            ("hidden", Json::Arr(hidden.collect())),
            ("switches", Json::Arr(self.switches.iter().map(|n| n.to_json()).collect())),
        ])
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SuperW {
    pub regulation: BTreeMap<String, RegW>,
}

impl SuperW {
    pub fn from_json(v: &Json) -> Result<SuperW, String> {
        let mut regulation = BTreeMap::new();
        if let Some(Json::Obj(items)) = v.get("regulation") {
            for (k, x) in items {
                regulation.insert(k.clone(), RegW::from_json(x, &format!("regulation {}", k))?);
            }
        }
        Ok(SuperW { regulation })
    }

    pub fn to_json(&self, note: &str) -> Json {
        obj(vec![
            ("note", note.into()),
            ("regulation", Json::Obj(self.regulation.iter().map(|(k, r)| (k.clone(), r.to_json())).collect())),
        ])
    }
}

// ------------------------------------------------------------------------------------------------ units

/// A module or a supermodule with everything it contains, ready to compile.
#[derive(Clone, Debug)]
pub enum Unit {
    Module { reference: String, spec: ModuleSpec, w: ModuleW, weights_from: Option<String> },
    Super { reference: String, spec: SuperSpec, w: SuperW, weights_from: Option<String>, members: Vec<Unit> },
    /// a code module (see the top of this file): its program, compiled; the program as stored (for the fingerprint and
    /// for checking it in a scenario); its inputs (name, type, index in the program's variables) and outputs (name,
    /// type, what it is)
    Code { reference: String, program: Arc<Controller>, source: Json, inputs: Vec<(String, String, usize)>, outputs: Vec<(String, String, CodeOut)> },
}

impl Unit {
    /// A code module from a teacher's program.
    pub fn code(reference: &str, content: &Json) -> Result<Unit, String> {
        if content.get("messages").is_some() {
            return Err(format!("{}: message fields (\"messages\") are not supported in a code module inside a supermodule: send on msg", reference));
        }
        let program = Controller::from_json(content, &all_groups(), &[]).map_err(|e| format!("{}: {}", reference, e))?;
        let typ = |list: &str, name: &str| -> String {
            content.get(list).and_then(|x| x.as_arr()).and_then(|a| a.iter().find(|p| p.get("name").and_then(|n| n.as_str()) == Some(name)))
                .and_then(|p| p.get("type")).and_then(|x| x.as_str()).unwrap_or("").to_string()
        };
        let inputs = program.inputs.iter().map(|(n, k)| (n.clone(), typ("inputs", n), *k)).collect();
        let mut names: Vec<String> = program.outputs.clone();
        if names.is_empty() {
            names = CODE_ACTIONS.iter().map(|s| s.to_string()).collect();
            if program.machines.iter().any(|m| m.states.iter().any(|s| {
                shoal_sim::expr::deposits(&s.enter) || shoal_sim::expr::deposits(&s.tick)
            })) {
                names.push("deposit".to_string());
            }
            if program.sends {
                names.push("msg".to_string());
            }
        }
        let mut outputs = Vec::new();
        for n in names {
            let what = if let Some(k) = CODE_ACTIONS.iter().position(|a| *a == n) {
                CodeOut::Act(k)
            } else if n == "deposit" {
                CodeOut::Act(6)
            } else if let Some(k) = tx_index(&n) {
                CodeOut::Tx(k)
            } else {
                CodeOut::Var(program.var_names.iter().position(|v| *v == n).ok_or_else(|| format!("{}: output {}: no such variable", reference, n))?)
            };
            let default_type = match what {
                CodeOut::Act(0) | CodeOut::Act(1) => "motor",
                CodeOut::Act(_) => "level",
                CodeOut::Tx(_) => "message",
                CodeOut::Var(_) => "level",
            };
            let ty = typ("outputs", &n);
            outputs.push((n, if ty.is_empty() { default_type.to_string() } else { ty }, what));
        }
        Ok(Unit::Code { reference: reference.to_string(), program: Arc::new(program), source: content.clone(), inputs, outputs })
    }
}

impl Unit {
    /// whether this module, or a module inside this supermodule, has memory (a recurrent layer)
    pub fn has_memory(&self) -> bool {
        match self {
            Unit::Module { spec, w, .. } => spec.has_memory() || spec.accumulates() || w.layers.iter().flatten().any(|n| n.act == Act::Accumulate),
            Unit::Super { members, w, .. } => members.iter().any(|m| m.has_memory()) || w.regulation.values().any(|r| !r.rec.is_empty()),
            // a state machine keeps its state, a program its variables
            Unit::Code { program, .. } => !program.var_names.is_empty() || program.machines.iter().any(|m| m.states.len() > 1),
        }
    }

    pub fn reference(&self) -> &str {
        match self {
            Unit::Module { reference, .. } | Unit::Super { reference, .. } | Unit::Code { reference, .. } => reference,
        }
    }

    pub fn input_names(&self) -> Vec<String> {
        match self {
            Unit::Module { spec, .. } => spec.inputs.iter().map(|p| p.name.clone()).collect(),
            Unit::Super { spec, .. } => spec.inputs.iter().filter(|p| !spec.private_inputs.contains(&p.0.name)).map(|p| p.0.name.clone()).collect(),
            Unit::Code { inputs, .. } => inputs.iter().map(|p| p.0.clone()).collect(),
        }
    }

    pub fn output_names(&self) -> Vec<String> {
        match self {
            Unit::Module { spec, .. } => spec.outputs.iter().map(|p| p.0.name.clone()).collect(),
            Unit::Super { spec, .. } => spec.outputs.iter().filter(|p| !spec.private_outputs.contains(&p.name)).map(|p| p.name.clone()).collect(),
            Unit::Code { outputs, .. } => outputs.iter().map(|p| p.0.clone()).collect(),
        }
    }

    /// the type of each input (as the editor matches them)
    pub fn input_types(&self) -> Vec<String> {
        match self {
            Unit::Module { spec, .. } => spec.inputs.iter().map(|p| p.typ.clone()).collect(),
            Unit::Super { spec, .. } => spec.inputs.iter().filter(|p| !spec.private_inputs.contains(&p.0.name)).map(|p| p.0.typ.clone()).collect(),
            Unit::Code { inputs, .. } => inputs.iter().map(|p| p.1.clone()).collect(),
        }
    }

    pub fn output_types(&self) -> Vec<String> {
        match self {
            Unit::Module { spec, .. } => spec.outputs.iter().map(|p| p.0.typ.clone()).collect(),
            Unit::Super { spec, .. } => spec.outputs.iter().filter(|p| !spec.private_outputs.contains(&p.name)).map(|p| p.typ.clone()).collect(),
            Unit::Code { outputs, .. } => outputs.iter().map(|p| p.1.clone()).collect(),
        }
    }

    /// where the weights come from, for every module and supermodule inside (depth first)
    pub fn weight_sources(&self, path: &str, out: &mut Vec<String>) {
        match self {
            Unit::Module { reference, weights_from, .. } => out.push(format!("{}{}: {}", path, reference, weights_from.as_deref().unwrap_or("no weights (zeros)"))),
            Unit::Code { reference, .. } => out.push(format!("{}{}: code (no weights)", path, reference)),
            Unit::Super { reference, weights_from, members, spec, .. } => {
                if !spec.regulation.is_empty() {
                    out.push(format!("{}{} (regulation): {}", path, reference, weights_from.as_deref().unwrap_or("no weights (as created: each module in its default state)")));
                }
                for (m, u) in spec.members.iter().zip(members) {
                    u.weight_sources(&format!("{}{}/", path, m.id), out);
                }
            }
        }
    }
}

/// The regulation network made from a state machine: fixed, so evolution leaves it alone.
pub const BY_STATE: &str = "states:";

/// Regulation by a state machine: "regulation": {"machines": [{"module": ID, "states": {STATE: [PART,...]},
/// "off_when": [{"signal": S, "parts": [...]}]}]}. The code module ID is an ordinary member. A part named in a
/// state is on while the machine is in that state and off in all others. A signal of "off_when" at 0.5 or above
/// switches its parts off in any state. The member gets one level output per state, at_STATE, 1 in the step that
/// this state acted. The parts follow them through fixed on/off switches, which are compiled like any other.
pub(crate) fn by_state(content: &Json, spec: &mut SuperSpec, w: &mut SuperW, members: &mut [Unit]) -> Result<(), String> {
    let machines = content.get("regulation").map(|r| arr(r, "machines")).unwrap_or(&[]);
    for m in machines {
        let id = get_str(m, "module").ok_or("a regulating machine names no module")?;
        let ctx = format!("regulation by {}", id);
        let j = spec.members.iter().position(|x| x.id == id).ok_or_else(|| format!("{}: no such module", ctx))?;
        let Unit::Code { reference, source, .. } = &members[j] else {
            return Err(format!("{}: only a code module has states", ctx));
        };
        let Some(Json::Obj(table)) = m.get("states") else {
            return Err(format!("{}: say in 'states' which parts are on in each state", ctx));
        };
        let mut source = source.clone();
        let states = mark_states(&mut source, table.iter().map(|x| x.0.as_str()).collect(), &ctx)?;
        members[j] = Unit::code(reference, &source)?;
        let mut parts: Vec<String> = Vec::new();
        let mut on: Vec<Vec<bool>> = Vec::new(); // per state, per part
        for s in &states {
            let list = table.iter().find(|x| &x.0 == s).map(|x| x.1.as_arr().ok_or_else(|| format!("{}: state {} needs a list of parts", ctx, s))).transpose()?.unwrap_or(&[]);
            let mut row = vec![false; parts.len()];
            for p in list {
                let p = p.as_str().ok_or_else(|| format!("{}: state {} needs a list of parts", ctx, s))?;
                if p == id || !spec.members.iter().any(|x| x.id == p) {
                    return Err(format!("{}: state {} names '{}', which is not another part", ctx, s, p));
                }
                match parts.iter().position(|x| x == p) {
                    Some(k) => row[k] = true,
                    None => {
                        parts.push(p.to_string());
                        row.push(true);
                    }
                }
            }
            on.push(row);
        }
        let mut reads: Vec<String> = states.iter().map(|s| format!("{}.at_{}", id, s)).collect();
        let vetoes = arr(m, "off_when");
        for v in vetoes {
            reads.push(get_str(v, "signal").ok_or_else(|| format!("{}: 'off_when' needs a signal", ctx))?.to_string());
            for p in arr(v, "parts") {
                if !parts.iter().any(|x| Some(x.as_str()) == p.as_str()) {
                    return Err(format!("{}: 'off_when' names a part that no state switches on", ctx));
                }
            }
        }
        let switches = parts.iter().enumerate().map(|(k, p)| {
            let mut n = NeuronW::zero(Act::Step, 0, reads.len());
            n.bias = -0.5;
            for (i, row) in on.iter().enumerate() {
                n.w_in[i] = row.get(k).copied().unwrap_or(false) as u8 as f64;
            }
            for (i, v) in vetoes.iter().enumerate() {
                if arr(v, "parts").iter().any(|x| x.as_str() == Some(p)) {
                    n.w_in[states.len() + i] = -1.0;
                }
            }
            n
        }).collect();
        let net = format!("{}{}", BY_STATE, id);
        spec.regulation.push(RegNet {
            id: net.clone(), reads: Some(reads.clone()), hidden: 0,
            targets: parts.iter().map(|p| Target { member: p.clone(), output: None, persistence: 0.0, most: 1.0, ends: false }).collect(),
        });
        w.regulation.insert(net, RegW { reads, hidden: vec![], switches, rec: vec![] });
    }
    Ok(())
}

/// Give a code module one output per state of the machine that has all the `named` states. Returns its states.
fn mark_states(source: &mut Json, named: Vec<&str>, ctx: &str) -> Result<Vec<String>, String> {
    let field = |v: &mut Json, key: &str| -> Option<usize> { if let Json::Obj(items) = v { items.iter().position(|x| x.0 == key) } else { None } };
    let Some(mi) = field(source, "machines") else { return Err(format!("{}: the module has no machine", ctx)) };
    let mut states: Option<Vec<String>> = None;
    if let Json::Obj(items) = source {
        if let Json::Arr(list) = &mut items[mi].1 {
            for machine in list {
                let Some(si) = field(machine, "states") else { continue };
                let Json::Obj(mf) = machine else { continue };
                let Json::Obj(table) = &mut mf[si].1 else { continue };
                if !named.iter().all(|n| table.iter().any(|x| x.0 == *n)) || states.is_some() {
                    continue;
                }
                let names: Vec<String> = table.iter().map(|x| x.0.clone()).collect();
                for (s, body) in table.iter_mut() {
                    let mark = names.iter().map(|n| format!("at_{} = {}", n, (n == s) as u8)).collect::<Vec<_>>().join("; ");
                    let Json::Obj(b) = body else { return Err(format!("{}: state {} is not an object", ctx, s)) };
                    match b.iter_mut().find(|x| x.0 == "do") {
                        Some((_, Json::Arr(lines))) => lines.insert(0, Json::from(mark.as_str())),
                        Some((_, one)) => *one = Json::Arr(vec![Json::from(mark.as_str()), one.clone()]),
                        None => b.push(("do".to_string(), Json::Arr(vec![Json::from(mark.as_str())]))),
                    }
                }
                states = Some(names);
            }
        }
    }
    let states = states.ok_or_else(|| format!("{}: no machine of this module has the states {}", ctx, named.join(", ")))?;
    let Json::Obj(items) = source else { unreachable!() };
    if !items.iter().any(|x| x.0 == "outputs") {
        items.push(("outputs".to_string(), Json::Arr(vec![])));
    }
    if !items.iter().any(|x| x.0 == "variables") {
        items.push(("variables".to_string(), Json::Obj(vec![])));
    }
    for (k, v) in items.iter_mut() {
        for s in &states {
            let name = format!("at_{}", s);
            match (k.as_str(), &mut *v) {
                ("outputs", Json::Arr(a)) => a.push(obj(vec![("name", name.as_str().into()), ("type", "level".into())])),
                ("variables", Json::Obj(a)) => a.push((name, Json::Num(0.0))),
                _ => {}
            }
        }
    }
    Ok(states)
}

// ------------------------------------------------------------------------------------------------ the library

pub struct Library {
    pub root: PathBuf,
}

/// Where the parts of a wired teacher are read from (set by the command line).
pub static TEACHER_LIBRARY: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// A teacher: one program, or a wired controller, compiled as it runs on its own.
pub fn teacher(content: &Json, senses: &[String]) -> Result<Controller, String> {
    if get_f64(content, "format") == Some(2.0) {
        let root = TEACHER_LIBRARY.get().ok_or("a wired teacher needs a library")?;
        let unit = Library::new(root).unit_from_json(content, "teacher")?;
        return Ok(crate::graph::controller(crate::graph::compile(&unit)?));
    }
    Controller::from_json(content, senses, &[])
}

const KINDS: [(&str, &str); 3] = [("module", "module.json"), ("supermodule", "supermodule.json"), ("teacher", "teacher.json")];

pub fn parse_ref(r: &str) -> Option<(String, String, Option<u32>)> {
    let (kind, rest) = r.split_once('/')?;
    let (name, n) = match rest.split_once("@v") {
        Some((a, b)) => (a, Some(b.parse().ok()?)),
        None => (rest, None),
    };
    if kind.is_empty() || name.is_empty() || !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
        return None;
    }
    Some((kind.to_string(), name.to_string(), n))
}

fn read_json(p: &Path) -> Result<Json, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {}", p.display(), e))?;
    Json::parse(&text).map_err(|e| format!("{}: {}", p.display(), e))
}

impl Library {
    pub fn new(root: &Path) -> Library {
        Library { root: root.to_path_buf() }
    }

    fn versions(&self, kind: &str, name: &str) -> Vec<u32> {
        let mut v: Vec<u32> = std::fs::read_dir(self.root.join(kind).join(name))
            .map(|rd| rd.filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|s| s.strip_prefix('v')).and_then(|s| s.parse().ok())).collect())
            .unwrap_or_default();
        v.sort();
        v
    }

    /// The version a reference names (without one: the reference version, else the latest accepted, else the latest),
    /// as the program resolves it.
    pub fn version(&self, kind: &str, name: &str, n: Option<u32>) -> Result<u32, String> {
        if let Some(n) = n {
            return Ok(n);
        }
        let meta = read_json(&self.root.join(kind).join(name).join("object.json")).ok();
        if let Some(r) = meta.as_ref().and_then(|m| m.get("reference")).and_then(|x| x.as_f64()) {
            return Ok(r as u32);
        }
        let vs = self.versions(kind, name);
        for &k in vs.iter().rev() {
            let v = read_json(&self.root.join(kind).join(name).join(format!("v{}", k)).join("version.json")).ok();
            if v.as_ref().and_then(|x| get_str(x, "status")) == Some("accepted") {
                return Ok(k);
            }
        }
        vs.last().copied().ok_or_else(|| format!("no {} named {}", kind, name))
    }

    pub fn dir(&self, kind: &str, name: &str, n: u32) -> PathBuf {
        self.root.join(kind).join(name).join(format!("v{}", n))
    }

    /// The content of a reference and its version directory.
    pub fn content(&self, r: &str) -> Result<(String, String, u32, Json), String> {
        let (kind, name, n) = parse_ref(r).ok_or_else(|| format!("'{}' is not a reference KIND/NAME@vN", r))?;
        let file = KINDS.iter().find(|k| k.0 == kind).map(|k| k.1).ok_or_else(|| format!("{}: only modules, supermodules and code modules (teachers) can be compiled", r))?;
        let n = self.version(&kind, &name, n)?;
        let content = read_json(&self.dir(&kind, &name, n).join(file))?;
        Ok((kind, name, n, content))
    }

    /// weights.json of this version, or of the nearest parent version of the same shape
    fn weights(&self, kind: &str, name: &str, n: u32, shape: &dyn Fn(&Json) -> Option<String>) -> Result<Option<(Json, String)>, String> {
        let file = KINDS.iter().find(|k| k.0 == kind).map(|k| k.1).unwrap_or("");
        let own = shape(&read_json(&self.dir(kind, name, n).join(file))?);
        let mut k = n;
        for _ in 0..1000 {
            let d = self.dir(kind, name, k);
            let wp = d.join("weights.json");
            if wp.exists() {
                return Ok(Some((read_json(&wp)?, format!("{}/{}@v{}", kind, name, k))));
            }
            let parent = read_json(&d.join("version.json")).ok().and_then(|v| get_str(&v, "parent").map(|s| s.to_string()));
            let Some((pk, pn, Some(pv))) = parent.as_deref().and_then(parse_ref) else { return Ok(None) };
            if pk != kind || pn != name {
                return Ok(None);
            }
            let ps = read_json(&self.dir(kind, name, pv).join(file)).ok().and_then(|c| shape(&c));
            if ps.is_none() || ps != own {
                return Ok(None);
            }
            k = pv;
        }
        Ok(None)
    }

    /// A module or supermodule with all it contains (`depth` guards against a supermodule containing itself).
    pub fn unit(&self, r: &str) -> Result<Unit, String> {
        self.unit_at(r, 0)
    }

    fn unit_at(&self, r: &str, depth: usize) -> Result<Unit, String> {
        if depth > 8 {
            return Err(format!("{}: supermodules nested more than 8 deep (does one contain itself?)", r));
        }
        let (kind, name, n, content) = self.content(r)?;
        let reference = format!("{}/{}@v{}", kind, name, n);
        if kind == "teacher" {
            return Unit::code(&reference, &content);
        }
        if kind == "module" {
            let spec = ModuleSpec::from_json(&content).map_err(|e| format!("{}: {}", reference, e))?;
            let found = self.weights(&kind, &name, n, &|c| ModuleSpec::from_json(c).ok().map(|s| s.shape()))?;
            let (w, weights_from) = match found {
                Some((wj, from)) => (ModuleW::from_json(&spec, &wj).map_err(|e| format!("{} weights ({}): {}", reference, from, e))?, Some(from)),
                None => (ModuleW::zeros(&spec), None),
            };
            Ok(Unit::Module { reference, spec, w, weights_from })
        } else {
            let spec = SuperSpec::from_json(&content).map_err(|e| format!("{}: {}", reference, e))?;
            let found = self.weights(&kind, &name, n, &|c| SuperSpec::from_json(c).ok().map(|s| s.shape()))?;
            let (w, weights_from) = match found {
                Some((wj, from)) => (SuperW::from_json(&wj).map_err(|e| format!("{} weights ({}): {}", reference, from, e))?, Some(from)),
                None => (SuperW::default(), None),
            };
            let mut members = spec.members.iter().map(|m| self.unit_at(&m.reference, depth + 1).map_err(|e| format!("{} (module {}): {}", reference, m.id, e))).collect::<Result<Vec<_>, _>>()?;
            let (mut spec, mut w) = (spec, w);
            by_state(&content, &mut spec, &mut w, &mut members).map_err(|e| format!("{}: {}", reference, e))?;
            Ok(Unit::Super { reference, spec, w, weights_from, members })
        }
    }

    /// A supermodule given as a file (format 2, members from the library), with its regulation weights inline
    /// ("weights") if any.
    pub fn unit_from_json(&self, content: &Json, label: &str) -> Result<Unit, String> {
        let spec = SuperSpec::from_json(content).map_err(|e| format!("{}: {}", label, e))?;
        let (w, weights_from) = match content.get("weights") {
            Some(wj) => (SuperW::from_json(wj)?, Some(format!("{} (inline)", label))),
            None => (SuperW::default(), None),
        };
        let mut members = spec.members.iter().map(|m| self.unit_at(&m.reference, 1).map_err(|e| format!("{} (module {}): {}", label, m.id, e))).collect::<Result<Vec<_>, _>>()?;
        let (mut spec, mut w) = (spec, w);
        by_state(content, &mut spec, &mut w, &mut members).map_err(|e| format!("{}: {}", label, e))?;
        Ok(Unit::Super { reference: label.to_string(), spec, w, weights_from, members })
    }
}

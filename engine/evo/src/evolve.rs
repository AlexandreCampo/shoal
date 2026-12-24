//! Evolution of a job's free parts.
//!
//! The genome is the free parts only: the weights of members of the target supermodule ("weights:ID"; "weights:module"
//! for a module target) and its regulation networks ("regulation"). Everything else stays as the library has it.
//! A run (`RunSpec`, prepared by the program from the job, its task and the task's fitness functions):
//! - each generation, every individual plays the same `trials` fresh trials (seeds drawn from 1 to 900);
//! - its cases are every case of the fitness functions on every trial, oriented by the case's aim and saturated at its
//!   success bound (beyond the bound, a case no longer ranks); epsilon-lexicase selection
//!   over them (epsilon: each case's median absolute deviation in the population);
//! - a trial succeeds when every case meets its bound; the best individual is the one with the most successes (then
//!   the best mean of its cases, normalised); the best few are kept unchanged (elites), the others are mutated copies of
//!   lexicase-selected parents;
//! - when the best succeeds on all its trials, it plays the 10 validation trials (901-910); 10 of 10 ends the stage
//!   (an early stop); the final choice among the 5 best is made on the validation trials, then tested on 1001-1030;
//! - a single optimize_mean measure instead ranks the uncapped mean across seeds. Its reporting threshold
//!   never stops the search. Validation uses the same ranking for the final choice.
//! - stages ("sequence") each free some parts for some generations, the population carried from one to the next.
//! Mutation: each number with probability `w_rate` moves by N(0, w_sigma); a regulation neuron's type changes with
//! probability `act_rate`, drawn from the job's neuron-type probabilities; on/off becoming a sigmoid multiplies
//! its weights by 5 so that it stays close to the step. The wiring ("wiring", see
//! wiring.rs): an offspring's wiring changes once with probability `wire_rate` (0.3), always when the wiring is
//! all that is free in the stage; "scratch" draws a random wiring. With a teacher (`teacher` in the run), the free
//! parts are learnt by imitation instead (imitate.rs).

use crate::graph::{self, fresh_regulation};
use crate::spec::{act_name, Default, ModuleW, NeuronW, RegW, Unit};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use shoal_sim::controller::Controller;
use shoal_sim::json::{obj, round, Json};
use shoal_sim::net::Act;
use shoal_sim::rng::Rng;
use shoal_sim::run::{run_one, Outcome};
use shoal_sim::scenario::{Noise, Scenario};

#[derive(Clone, Debug)]
pub struct Case {
    pub label: String,
    pub aim_max: bool,
    pub bound: Option<f64>,
    pub optimize_mean: bool,
    /// index in the scenario's measures
    pub measure: usize,
}

#[derive(Clone, Debug)]
pub struct Stage {
    pub free: Vec<String>,
    pub generations: usize,
}

/// A teacher a run imitates (several at once): its task's scenario and cases, its controller, and for a module
/// trained directly, the rig its binding makes (a supermodule, inline).
#[derive(Clone, Debug)]
pub struct Lesson {
    pub name: String,
    pub task: String,
    pub scenario: Scenario,
    pub cases: Vec<Case>,
    pub teacher: Json,
    pub target: Option<Json>,
}

pub struct RunSpec {
    /// Where an evolution run saves its state at the start of each generation, and continues from if the file
    /// is there (set by `shoal-engine evolve`, not read from the run file)
    pub checkpoint: Option<std::path::PathBuf>,
    /// seconds after which an evolution run saves its state and stops, to be continued (`shoal-engine evolve --stop-after`:
    /// the cluster's time limit, less what a generation and the final test take)
    pub stop_after: Option<f64>,
    pub target: String,
    pub scenario: Scenario,
    pub cases: Vec<Case>,
    pub stages: Vec<Stage>,
    pub start_current: bool,
    pub population: usize,
    pub trials: usize,
    pub runs: usize,
    pub validation: usize,
    pub test_seeds: Vec<u64>,
    pub types: Vec<(Act, f64)>,
    /// where multiply neurons may be drawn (job "multiply"; none by default)
    pub mul: MulScope,
    pub seed: u64,
    pub threads: usize,
    pub w_rate: f64,
    pub w_sigma: f64,
    pub act_rate: f64,
    /// The free modules' hidden neurons change type too (each with probability `act_rate`, drawn from the
    /// job's proportions); off unless the job frees "types", so that the other jobs draw the same numbers
    pub module_types: bool,
    pub elites: usize,
    pub wire_rate: f64,
    /// imitation (imitate.rs): the teacher's controller (its content), trials recorded every `every` ticks, `epochs`
    /// of Adam at rate `lr` on minibatches of `batch` after each DAgger iteration (a stage's `generations`)
    pub teacher: Option<Json>,
    pub every: u64,
    pub epochs: usize,
    pub lr: f64,
    pub batch: usize,
    /// the teachers imitated (empty: evolution towards the cases)
    pub lessons: Vec<Lesson>,
    /// The range of each parameter that may evolve ("parameters": {PATH: [low, high]})
    pub ranges: BTreeMap<String, (f64, f64)>,
    /// Whether a run may end before its last generation, once its best succeeds on every validation trial
    /// ("early_stop"; not when a case has no bound, since every trial then counts as a success)
    pub early_stop: bool,
}

fn parse_cases(v: &Json, scenario: &Scenario) -> Result<Vec<Case>, String> {
    let label_of = |k: usize| scenario.measures[k].label.clone().unwrap_or_else(|| scenario.measures[k].name.clone());
    let mut cases = Vec::new();
    for c in v.get("cases").and_then(|x| x.as_arr()).unwrap_or(&[]) {
        let label = c.get("label").and_then(|x| x.as_str()).ok_or("a case has no label")?.to_string();
        let measure = (0..scenario.measures.len()).find(|&k| label_of(k) == label).ok_or_else(|| format!("case {}: no such measure in the scenario", label))?;
        let aim_max = c.get("aim").and_then(|x| x.as_str()).unwrap_or("max") != "min";
        let bound = if aim_max { c.get("min") } else { c.get("max") }.and_then(|x| x.as_f64());
        let optimize_mean = scenario.measures[measure].params.get("optimize_mean").and_then(|b| b.as_bool()).unwrap_or(false);
        cases.push(Case { label, aim_max, bound, measure, optimize_mean });
    }
    Ok(cases)
}

fn f(v: &Json, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

/// The job's neuron-type probabilities ("others": sigmoid and linear in equal shares, as the job form says).
pub fn neuron_types(v: Option<&Json>) -> Vec<(Act, f64)> {
    let mut out: Vec<(Act, f64)> = Vec::new();
    let mut add = |a: Act, p: f64| {
        if p > 0.0 {
            out.push((a, p));
        }
    };
    match v {
        Some(Json::Obj(items)) => {
            for (k, x) in items {
                let p = x.as_f64().unwrap_or(0.0);
                match k.as_str() {
                    "others" => {
                        for a in [Act::Sigmoid, Act::Linear] {
                            add(a, p / 2.0);
                        }
                    }
                    name => {
                        if let Ok(a) = crate::spec::act_of(name) {
                            add(a, p);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    if out.is_empty() {
        out = vec![(Act::Step, 0.5), (Act::Relu, 0.4), (Act::Tanh, 0.05), (Act::Sigmoid, 0.05)];
    }
    let s: f64 = out.iter().map(|x| x.1).sum();
    out.into_iter().map(|(a, p)| (a, p / s)).collect()
}

impl RunSpec {
    pub fn from_json(v: &Json) -> Result<RunSpec, String> {
        let target = v.get("target").and_then(|x| x.as_str()).ok_or("the run names no target")?.to_string();
        // the teachers imitated, each on its own task ("teachers"), or one on the run's task ("teacher")
        let mut lessons = Vec::new();
        // "teachers" (imitation) or "subtests" (evolution on several tasks at once): each its task,
        // scenario, cases, and rig
        let imitating = v.get("teachers").is_some();
        let list = v.get(if imitating { "teachers" } else { "subtests" }).and_then(|x| x.as_arr()).unwrap_or(&[]);
        for t in list {
            let name = t.get("name").and_then(|x| x.as_str()).unwrap_or("teacher").to_string();
            let sc = Scenario::from_json(t.get("scenario").ok_or_else(|| format!("teacher {}: no scenario", name))?).map_err(|e| format!("teacher {}: {}", name, e))?;
            let cases = parse_cases(t, &sc).map_err(|e| format!("teacher {}: {}", name, e))?;
            lessons.push(Lesson {
                task: t.get("task").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                teacher: if imitating { t.get("teacher").cloned().ok_or_else(|| format!("teacher {}: no controller", name))? } else { Json::Null },
                target: t.get("target_inline").cloned(),
                scenario: sc,
                cases,
                name,
            });
        }
        let scenario = match v.get("scenario") {
            Some(s) => Scenario::from_json(s)?,
            None => lessons.first().map(|l| l.scenario.clone()).ok_or("the run has no scenario")?,
        };
        let cases = if v.get("scenario").is_some() { parse_cases(v, &scenario)? } else { lessons[0].cases.clone() };
        let teacher = v.get("teacher").cloned().filter(|t| !matches!(t, Json::Null)).or_else(|| if imitating { lessons.first().map(|l| l.teacher.clone()) } else { None });
        if lessons.is_empty() {
            if let Some(t) = &teacher {
                lessons.push(Lesson {
                    name: v.get("teacher_ref").and_then(|x| x.as_str()).unwrap_or("teacher").to_string(),
                    task: v.get("task").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    scenario: scenario.clone(),
                    cases: cases.clone(),
                    teacher: t.clone(),
                    target: None,
                });
            }
        }
        if cases.is_empty() && teacher.is_none() {
            return Err("no case to evolve towards (the task selects no fitness function with bounds)".into());
        }
        let mut stages = Vec::new();
        for s in v.get("stages").and_then(|x| x.as_arr()).unwrap_or(&[]) {
            let free: Vec<String> = s.get("free").and_then(|x| x.as_arr()).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
            stages.push(Stage { free, generations: f(s, "generations", 100.0) as usize });
        }
        if stages.is_empty() {
            return Err("no stage (nothing free)".into());
        }
        let mut ranges = BTreeMap::new();
        if let Some(Json::Obj(items)) = v.get("parameters") {
            for (k, r) in items {
                match (r.as_arr().and_then(|a| a.first()).and_then(|x| x.as_f64()), r.as_arr().and_then(|a| a.get(1)).and_then(|x| x.as_f64())) {
                    (Some(lo), Some(hi)) if lo < hi => ranges.insert(k.clone(), (lo, hi)),
                    _ => return Err(format!("parameter {}: give its range as [low, high]", k)),
                };
            }
        }
        let test_seeds = match v.get("test_seeds").and_then(|x| x.as_str()) {
            Some(s) => shoal_sim::cli::parse_seeds(s)?,
            None => (1001..=1030).collect(),
        };
        Ok(RunSpec {
            target,
            scenario,
            cases,
            stages,
            start_current: v.get("start").and_then(|x| x.as_str()) == Some("current"),
            population: (f(v, "population", 100.0) as usize).max(4),
            trials: (f(v, "trials", 10.0) as usize).max(1),
            runs: (f(v, "runs", 1.0) as usize).max(1),
            validation: f(v, "validation", 10.0) as usize,
            test_seeds,
            types: neuron_types(v.get("neuron_types")),
            mul: MulScope::from_json(v.get("multiply")),
            seed: f(v, "seed", 1.0) as u64,
            threads: f(v, "threads", 0.0) as usize,
            w_rate: f(v, "w_rate", 0.1),
            w_sigma: f(v, "w_sigma", 0.2),
            act_rate: f(v, "act_rate", 0.02),
            module_types: matches!(v.get("module_types"), Some(Json::Bool(true))),
            elites: f(v, "elites", 2.0) as usize,
            wire_rate: f(v, "wire_rate", 0.3),
            teacher,
            every: (f(v, "every", 5.0) as u64).max(1),
            epochs: f(v, "epochs", 20.0) as usize,
            lr: f(v, "lr", 0.003),
            batch: (f(v, "batch", 512.0) as usize).max(1),
            lessons,
            ranges,
            early_stop: !matches!(v.get("early_stop"), Some(Json::Bool(false))),
            checkpoint: None,
            stop_after: None,
        })
    }
}

// ------------------------------------------------------------------------------------------------ the genome

/// The free parts: member weights by member id ("module" for a module target), regulation networks by id, and the
/// supermodule's wiring (connections from, to) when it is free.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Genome {
    pub modules: BTreeMap<String, ModuleW>,
    pub regulation: BTreeMap<String, RegW>,
    pub wiring: Option<Vec<(String, String)>>,
    /// The values of the supermodule's evolvable constants, by input name
    pub consts: BTreeMap<String, f64>,
    /// Parameters of programs inside the target, by path ("guide.dose", "group.guide.dose")
    pub params: BTreeMap<String, f64>,
}

impl Genome {
    pub fn to_json(&self) -> Json {
        let mut items = vec![
            ("modules", Json::Obj(self.modules.iter().map(|(k, w)| (k.clone(), w.to_json(""))).collect())),
            ("regulation", Json::Obj(self.regulation.iter().map(|(k, r)| (k.clone(), r.to_json())).collect())),
        ];
        if let Some(w) = &self.wiring {
            items.push(("wiring", Json::Arr(w.iter().map(|(a, b)| obj(vec![("from", a.as_str().into()), ("to", b.as_str().into())])).collect())));
        }
        if !self.consts.is_empty() {
            items.push(("constants", Json::Obj(self.consts.iter().map(|(k, v)| (k.clone(), Json::Num(*v))).collect())));
        }
        if !self.params.is_empty() {
            items.push(("parameters", Json::Obj(self.params.iter().map(|(k, v)| (k.clone(), Json::Num(*v))).collect())));
        }
        obj(items)
    }

    pub fn from_json(v: &Json, target: &Unit) -> Result<Genome, String> {
        let mut g = Genome::default();
        if let Some(Json::Arr(ws)) = v.get("wiring") {
            let mut w = Vec::new();
            for c in ws {
                let a = c.get("from").and_then(|x| x.as_str()).ok_or("a connection has no 'from'")?;
                let b = c.get("to").and_then(|x| x.as_str()).ok_or("a connection has no 'to'")?;
                w.push((a.to_string(), b.to_string()));
            }
            g.wiring = Some(w);
        }
        if let Some(Json::Obj(items)) = v.get("modules") {
            for (id, w) in items {
                let spec = match member(target, id) {
                    Some(Unit::Module { spec, .. }) => spec,
                    _ => return Err(format!("no module member '{}'", id)),
                };
                g.modules.insert(id.clone(), ModuleW::from_json(spec, w)?);
            }
        }
        if let Some(Json::Obj(items)) = v.get("regulation") {
            for (id, r) in items {
                g.regulation.insert(id.clone(), RegW::from_json(r, id)?);
            }
        }
        if let Some(Json::Obj(items)) = v.get("constants") {
            for (k, x) in items {
                g.consts.insert(k.clone(), x.as_f64().ok_or_else(|| format!("constant {} is not a number", k))?);
            }
        }
        if let Some(Json::Obj(items)) = v.get("parameters") {
            for (k, x) in items {
                param(target, k).ok_or_else(|| format!("no parameter '{}'", k))?;
                g.params.insert(k.clone(), x.as_f64().ok_or_else(|| format!("parameter {} is not a number", k))?);
            }
        }
        Ok(g)
    }
}

/// a top-level member (or the module itself, id "module")
fn member<'a>(u: &'a Unit, id: &str) -> Option<&'a Unit> {
    match u {
        Unit::Module { .. } if id == "module" => Some(u),
        Unit::Super { spec, members, .. } => spec.members.iter().position(|m| m.id == id).map(|j| &members[j]),
        _ => None,
    }
}

/// The value of a parameter of a program inside `u`, by path.
pub fn param(u: &Unit, path: &str) -> Option<f64> {
    match u {
        Unit::Code { source, .. } => source.get("params").and_then(|p| p.get(path)).and_then(|x| x.as_f64()),
        Unit::Super { .. } => path.split_once('.').and_then(|(id, rest)| member(u, id).and_then(|m| param(m, rest))),
        Unit::Module { .. } => None,
    }
}

/// Give these parameters to the programs inside `u`; each program is read again once.
fn set_params(u: &mut Unit, values: &[(&str, f64)]) {
    match u {
        Unit::Code { reference, source, .. } => {
            let mut s = source.clone();
            for (k, x) in values {
                let _ = s.set_path(&format!("params.{}", k), Json::Num(*x));
            }
            if let Ok(n) = Unit::code(&reference.clone(), &s) {
                *u = n;
            }
        }
        Unit::Super { spec, members, .. } => {
            for (j, m) in spec.members.iter().enumerate() {
                let inside: Vec<(&str, f64)> = values.iter().filter_map(|(k, x)| k.strip_prefix(m.id.as_str()).and_then(|r| r.strip_prefix('.')).map(|r| (r, *x))).collect();
                if !inside.is_empty() {
                    set_params(&mut members[j], &inside);
                }
            }
        }
        Unit::Module { .. } => {}
    }
}

/// A new value of a parameter, a tenth of its range away on average. A range over two orders of magnitude or more is
/// walked by ratio.
fn move_param(x: f64, (lo, hi): (f64, f64), rng: &mut Rng) -> f64 {
    if lo > 0.0 && hi / lo >= 100.0 {
        (x.max(lo).ln() + 0.1 * (hi / lo).ln() * rng.normal()).exp().clamp(lo, hi)
    } else {
        (x + 0.1 * (hi - lo) * rng.normal()).clamp(lo, hi)
    }
}

/// The target with the genome's parts put in.
pub fn apply(target: &Unit, g: &Genome) -> Unit {
    let mut u = target.clone();
    if !g.params.is_empty() {
        set_params(&mut u, &g.params.iter().map(|(k, x)| (k.as_str(), *x)).collect::<Vec<_>>());
    }
    match &mut u {
        Unit::Code { .. } => {}
        Unit::Module { w, .. } => {
            if let Some(mw) = g.modules.get("module") {
                *w = mw.clone();
            }
        }
        Unit::Super { spec, w, members, .. } => {
            for (id, mw) in &g.modules {
                if let Some(j) = spec.members.iter().position(|m| &m.id == id) {
                    if let Unit::Module { w: w2, .. } = &mut members[j] {
                        *w2 = mw.clone();
                    }
                }
            }
            for (id, r) in &g.regulation {
                w.regulation.insert(id.clone(), r.clone());
            }
            if let Some(wi) = &g.wiring {
                // checked when drawn (names made from the target's own ends); the connections evolution made delayed join
                // the target's own delayed wires
                if let Ok((p, d)) = crate::wiring::split(wi) {
                    spec.wiring = p;
                    for x in d {
                        if !spec.delayed.contains(&x) {
                            spec.delayed.push(x);
                        }
                    }
                }
            }
            for (name, x) in &g.consts {
                if let Some(inp) = spec.inputs.iter_mut().find(|(p, _)| &p.name == name) {
                    inp.1 = crate::spec::Reads::Value(*x);
                }
            }
        }
    }
    u
}

/// Which parts a free item names: ("module", id) or ("regulation", net id).
pub fn parts_of(target: &Unit, free: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for item in free {
        if item == "regulation" {
            match target {
                Unit::Super { spec, .. } => {
                    // what a state machine switches is part of the design, not a number to evolve
                    let nets = || spec.regulation.iter().filter(|r| !r.id.starts_with(crate::spec::BY_STATE));
                    if nets().next().is_none() {
                        return Err("'regulation' is free but the supermodule has no regulation network".into());
                    }
                    out.extend(nets().map(|r| ("regulation".to_string(), r.id.clone())));
                }
                _ => return Err("'regulation' is free but the target is a module".into()),
            }
        } else if let Some(id) = item.strip_prefix("weights:") {
            match member(target, id) {
                Some(Unit::Module { .. }) => out.push(("module".to_string(), id.to_string())),
                Some(_) => return Err(format!("'{}': member {} is a supermodule (frozen once used); free its own parts in a job on it", item, id)),
                None => return Err(format!("'{}': no module member '{}'", item, id)),
            }
        } else if item == "wiring" {
            match target {
                Unit::Super { .. } => out.push(("wiring".to_string(), String::new())),
                _ => return Err("'wiring' is free but the target is a module (only a supermodule has wiring)".into()),
            }
        } else if let Some(path) = item.strip_prefix("parameter:") {
            param(target, path).ok_or_else(|| format!("'{}' does not name a parameter of a program", item))?;
            out.push(("parameter".to_string(), path.to_string()));
        } else if let Some(id) = item.strip_prefix("constant:") {
            match target {
                Unit::Super { spec, .. } if spec.ranges.contains_key(id) => out.push(("constant".to_string(), id.to_string())),
                _ => return Err(format!("'{}' does not name a ranged constant", item)),
            }
        } else if item == "constants" {
            match target {
                Unit::Super { spec, .. } if !spec.ranges.is_empty() => out.extend(spec.ranges.keys().map(|k| ("constant".to_string(), k.clone()))),
                _ => return Err("'constants' is free but no input of the supermodule has a range (reads {\"value\", \"range\": [lo, hi]})".into()),
            }
        } else {
            return Err(format!("unknown free item '{}' (regulation, weights:ID, wiring, constants, constant:NAME)", item));
        }
    }
    Ok(out)
}

/// The genome as the target has it now (regulation networks without weights: as created).
pub fn current(target: &Unit, parts: &[(String, String)]) -> Result<Genome, String> {
    let (_, reads) = graph::compile_with_reads(target)?;
    let mut g = Genome::default();
    for (kind, id) in parts {
        if kind == "constant" {
            if let Unit::Super { spec, .. } = target {
                if let Some((_, crate::spec::Reads::Value(x))) = spec.inputs.iter().find(|(p, _)| &p.name == id) {
                    g.consts.insert(id.clone(), *x);
                }
            }
        } else if kind == "parameter" {
            g.params.insert(id.clone(), param(target, id).ok_or_else(|| format!("no parameter '{}'", id))?);
        } else if kind == "wiring" {
            g.wiring = Some(crate::wiring::current(target));
        } else if kind == "module" {
            if let Some(Unit::Module { w, .. }) = member(target, id) {
                g.modules.insert(id.clone(), w.clone());
            }
        } else if let Unit::Super { spec, w, .. } = target {
            let net = spec.regulation.iter().find(|r| &r.id == id).unwrap();
            let rw = match w.regulation.get(id) {
                Some(rw) => rw.clone(),
                None => {
                    let names = reads.iter().find(|x| x.0.is_empty() && &x.1 == id).map(|x| x.2.clone()).unwrap_or_default();
                    let defaults: Vec<Default> = net
                        .targets
                        .iter()
                        .map(|t| if t.output.is_some() { Default::On } else { spec.members.iter().find(|m| m.id == t.member).map_or(Default::On, |m| m.default) })
                        .collect();
                    fresh_regulation(net.hidden, &names, &defaults)
                }
            };
            g.regulation.insert(id.clone(), rw);
        }
    }
    Ok(g)
}

/// Where evolution may draw multiply neurons. Off unless a job names the parts (job "multiply": {"share", "in",
/// "max"}), so that every other job draws the same numbers.
#[derive(Clone, Debug, Default)]
pub struct MulScope {
    /// the probability that a type drawn for a hidden neuron of a named part is multiply (else the job's other types)
    pub share: f64,
    /// the regulation networks and modules, by id ("r1", "k"), where multiply neurons may be drawn and their factors moved
    pub parts: Vec<String>,
    /// at most this many multiply neurons per part (those set by hand count too)
    pub max: usize,
}

impl MulScope {
    pub fn from_json(v: Option<&Json>) -> MulScope {
        let Some(v) = v else { return MulScope::default() };
        MulScope {
            share: f(v, "share", 0.0).clamp(0.0, 1.0),
            parts: v.get("in").and_then(|x| x.as_arr()).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
            max: f(v, "max", 1.0).max(0.0) as usize,
        }
    }

    pub fn allows(&self, part: &str) -> bool {
        self.share > 0.0 && self.max > 0 && self.parts.iter().any(|p| p == part)
    }
}

/// A type for a hidden neuron of `part`, which has `others` multiply neurons besides this one: multiply with the scope's
/// share where the scope allows it and the part has room, else one of the job's types (outside the scope the same draws
/// as `draw_type`).
fn draw_type_in(types: &[(Act, f64)], mul: &MulScope, part: &str, others: usize, rng: &mut Rng) -> Act {
    if mul.allows(part) && others < mul.max && rng.chance(mul.share) {
        return Act::Multiply;
    }
    draw_type(types, rng)
}

fn get_w(n: &NeuronW, i: usize) -> f64 {
    if i < n.w.len() {
        n.w[i]
    } else {
        n.w_in[i - n.w.len()]
    }
}

fn set_w(n: &mut NeuronW, i: usize, x: f64) {
    if i < n.w.len() {
        n.w[i] = x;
    } else {
        let k = i - n.w.len();
        n.w_in[k] = x;
    }
}

/// A neuron that becomes multiply multiplies two signals: its two strongest links are kept and the others set to 0; when
/// it has fewer than two, links drawn at random (N(0, 1)) complete them. (A memory link it has stays: a factor too.)
pub fn make_product(n: &mut NeuronW, rng: &mut Rng) {
    let len = n.w.len() + n.w_in.len();
    let mut keep: Vec<usize> = (0..len).filter(|&i| get_w(n, i) != 0.0).collect();
    keep.sort_by(|&a, &b| get_w(n, b).abs().partial_cmp(&get_w(n, a).abs()).unwrap_or(std::cmp::Ordering::Equal));
    keep.truncate(2);
    while keep.len() < 2.min(len) {
        let i = rng.below(len as u32) as usize;
        if !keep.contains(&i) {
            keep.push(i);
            set_w(n, i, rng.normal());
        }
    }
    for i in 0..len {
        if !keep.contains(&i) {
            set_w(n, i, 0.0);
        }
    }
}

/// One factor of a multiply neuron moves to another signal (its weight kept): which two signals it multiplies evolves.
fn move_factor(n: &mut NeuronW, rng: &mut Rng) {
    let len = n.w.len() + n.w_in.len();
    let on: Vec<usize> = (0..len).filter(|&i| get_w(n, i) != 0.0).collect();
    let off: Vec<usize> = (0..len).filter(|&i| get_w(n, i) == 0.0).collect();
    if on.is_empty() || off.is_empty() {
        return;
    }
    let a = on[rng.below(on.len() as u32) as usize];
    let b = off[rng.below(off.len() as u32) as usize];
    let x = get_w(n, a);
    set_w(n, a, 0.0);
    set_w(n, b, x);
}

fn draw_type(types: &[(Act, f64)], rng: &mut Rng) -> Act {
    let mut u = rng.f64();
    for &(a, p) in types {
        if u < p {
            return a;
        }
        u -= p;
    }
    types.last().map_or(Act::Step, |x| x.0)
}

fn change_type(n: &mut NeuronW, a: Act) {
    if n.act == Act::Step && a == Act::Sigmoid {
        // a steep sigmoid keeps close to the step
        n.bias *= 5.0;
        n.w.iter_mut().chain(n.w_in.iter_mut()).for_each(|x| *x *= 5.0);
    }
    n.act = a;
}

/// A new individual for "scratch": regulation hidden neurons of drawn types and random weights (each weight present
/// with probability 0.5, N(0, 1)); switches on/off, their bias as created (-1), random weights; module
/// weights N(0, 1/sqrt(fan-in)), biases 0.
pub fn randomise(g: &mut Genome, types: &[(Act, f64)], mul: &MulScope, rng: &mut Rng) {
    for (id, r) in g.regulation.iter_mut() {
        // multiply neurons only where the job's scope allows them, two factors each
        let mut nmul = 0;
        for h in r.hidden.iter_mut() {
            h.act = draw_type_in(types, mul, id, nmul, rng);
            for x in h.w.iter_mut() {
                *x = if rng.chance(0.5) { rng.normal() } else { 0.0 };
            }
            h.bias = rng.normal() * 0.5;
            if h.act == Act::Multiply {
                make_product(h, rng);
                nmul += 1;
            }
        }
        for s in r.switches.iter_mut() {
            for x in s.w.iter_mut().chain(s.w_in.iter_mut()) {
                *x = if rng.chance(0.5) { rng.normal() } else { 0.0 };
            }
        }
    }
    for m in g.modules.values_mut() {
        if m.symmetry.is_some() {
            m.tied_update(|x, sd| *x = sd.map_or(0., |s| rng.normal()*s));
            continue;
        }
        for n in m.layers.iter_mut().flatten().chain(m.outputs.iter_mut()) {
            if n.act == Act::Multiply {
                // a multiply neuron set by hand keeps which signals it multiplies (its non-zero links), drawn anew
                let k = n.w.iter().chain(n.w_in.iter()).filter(|x| **x != 0.0).count();
                for x in n.w.iter_mut().chain(n.w_in.iter_mut()) {
                    if *x != 0.0 {
                        *x = rng.normal() / (k as f64).sqrt();
                    }
                }
                if k < 2 {
                    make_product(n, rng);
                }
                n.bias = 0.0;
                continue;
            }
            let fan = (n.w.len() + n.w_in.len()).max(1) as f64;
            for x in n.w.iter_mut().chain(n.w_in.iter_mut()) {
                *x = rng.normal() / fan.sqrt();
            }
            n.bias = 0.0;
        }
        // a recurrent layer's weights over its own previous values, N(0, 1.2 / sqrt(neurons)): the layer starts near the
        // edge where its activity neither dies out nor saturates, so that some random networks keep changing (an
        // oscillation to select); drawn after all the others, so that a module without memory draws the same numbers
        for (li, layer) in m.rec.iter_mut().enumerate() {
            let sd = 1.2 / (layer.len().max(1) as f64).sqrt();
            for (j, row) in layer.iter_mut().enumerate() {
                // a multiply neuron's memory links are factors: their pattern kept
                let prod = m.layers.get(li).and_then(|l| l.get(j)).map_or(false, |n| n.act == Act::Multiply);
                for x in row.iter_mut() {
                    if !prod || *x != 0.0 {
                        *x = rng.normal() * sd;
                    }
                }
            }
        }
    }
    // a regulation's recurrent weights (its memory: a scratch start must not keep the hand-set values): each
    // link the target has (non-zero) drawn N(0, 1), the pattern kept; drawn after all the others, so that a
    // regulation without memory draws the same numbers
    for r in g.regulation.values_mut() {
        for x in r.rec.iter_mut().flatten() {
            if *x != 0.0 {
                *x = rng.normal();
            }
        }
    }
}

pub fn mutate(g: &mut Genome, free: &[(String, String)], spec: &RunSpec, target: &Unit, rng: &mut Rng) {
    mutate_with(g, free, spec.w_rate, spec.w_sigma, spec.act_rate, &spec.types, &spec.mul, rng);
    // evolvable constants: each, with the weights' rate, moved by a tenth of its range (kept within it)
    if let Unit::Super { spec: ss, .. } = target {
        for (kind, id) in free {
            if kind == "constant" {
                if let (Some(&(lo, hi)), Some(x)) = (ss.ranges.get(id), g.consts.get_mut(id)) {
                    if rng.chance(spec.w_rate.max(0.2)) {
                        *x = (*x + 0.1 * (hi - lo) * rng.normal()).clamp(lo, hi);
                    }
                }
            }
        }
    }
    let many = free.iter().filter(|p| p.0 == "parameter").count();
    for (kind, id) in free {
        if kind == "parameter" {
            if let (Some(&range), Some(x)) = (spec.ranges.get(id), g.params.get_mut(id)) {
                // with few parameters at least one moves about every other time
                if rng.chance(spec.w_rate.max(0.7 / many as f64)) {
                    *x = move_param(*x, range, rng);
                }
            }
        }
    }
    if free.iter().any(|p| p.0 == "wiring") {
        let rate = if free.len() == 1 { 1.0 } else { spec.wire_rate };
        if rng.chance(rate) {
            change_wiring(g, target, rng);
        }
    }
    if spec.module_types {
        mutate_module_types(g, free, spec.act_rate, &spec.types, &spec.mul, rng);
    }
}

/// The free modules' hidden neurons: each changes type with probability `rate`, drawn from `types` (an output keeps its
/// type: it says what the module's output means, e.g. a motor's dead zone).
pub fn mutate_module_types(g: &mut Genome, free: &[(String, String)], rate: f64, types: &[(Act, f64)], mul: &MulScope, rng: &mut Rng) {
    for (kind, id) in free {
        if kind != "module" {
            continue;
        }
        if let Some(m) = g.modules.get_mut(id) {
            if m.symmetry.is_some() {
                for pair in m.layers.iter_mut().flat_map(|l| l.chunks_exact_mut(2)) {
                    if rng.chance(rate) {
                        let act = draw_type(types, rng);
                        if !matches!(act, Act::Multiply | Act::Random) {
                            for n in pair { change_type(n, act); }
                        }
                    }
                }
                continue;
            }
            let mut nmul = m.layers.iter().flatten().filter(|n| n.act == Act::Multiply).count();
            for n in m.layers.iter_mut().flatten() {
                if rng.chance(rate) {
                    let was = n.act == Act::Multiply;
                    let a = draw_type_in(types, mul, id, nmul - was as usize, rng);
                    change_type(n, a);
                    if a == Act::Multiply && !was {
                        make_product(n, rng);
                        nmul += 1;
                    } else if was && a != Act::Multiply {
                        nmul -= 1;
                    }
                }
            }
        }
    }
}

/// One change of the genome's wiring that the engine accepts (no loop); up to 20 draws, else unchanged.
pub fn change_wiring(g: &mut Genome, target: &Unit, rng: &mut Rng) {
    let Some(e) = crate::wiring::ends(target) else { return };
    let base = g.wiring.clone().unwrap_or_else(|| crate::wiring::current(target));
    for _ in 0..20 {
        let mut w = base.clone();
        if !crate::wiring::change(&mut w, &e, rng) {
            return;
        }
        let mut h = g.clone();
        h.wiring = Some(w.clone());
        match graph::compile(&apply(target, &h)) {
            Ok(_) => {
                *g = h;
                return;
            }
            // a loop: the connection this change added or rewired carries the value of the tick before
            // (a delayed wire), unless it ends at the supermodule's outputs, or the same delayed
            // connection is there already
            Err(e) if e.contains("loop") => {
                let new: Vec<usize> = (0..w.len()).filter(|&i| !base.contains(&w[i])).collect();
                if let [k] = new[..] {
                    if !w[k].1.starts_with("out.") {
                        let mark = format!("{}{}", w[k].0, crate::wiring::DELAYED);
                        let mut w2 = w.clone();
                        if w2.iter().any(|x| x.0 == mark && x.1 == w[k].1) {
                            w2.remove(k);
                        } else {
                            w2[k].0 = mark;
                        }
                        h.wiring = Some(w2);
                        if graph::compile(&apply(target, &h)).is_ok() {
                            *g = h;
                            return;
                        }
                    }
                }
            }
            Err(_) => {}
        }
    }
}

/// A random wiring the engine accepts ("scratch"; up to 20 draws, else the target's own).
pub fn random_wiring(target: &Unit, g: &Genome, rng: &mut Rng) -> Vec<(String, String)> {
    if let Some(e) = crate::wiring::ends(target) {
        for _ in 0..20 {
            let w = crate::wiring::random(&e, &crate::wiring::current(target), rng);
            let mut h = g.clone();
            h.wiring = Some(w.clone());
            if graph::compile(&apply(target, &h)).is_ok() {
                return w;
            }
        }
    }
    crate::wiring::current(target)
}

pub fn mutate_with(g: &mut Genome, free: &[(String, String)], w_rate: f64, w_sigma: f64, act_rate: f64, types: &[(Act, f64)], mul: &MulScope, rng: &mut Rng) {
    let num = |x: &mut f64, rng: &mut Rng| {
        if rng.chance(w_rate) {
            *x += w_sigma * rng.normal();
        }
    };
    // a multiply neuron's weights of 0 stay 0 (it multiplies the signals of its other links); only they move
    let nums = |n: &mut NeuronW, rng: &mut Rng| {
        let prod = n.act == Act::Multiply;
        num(&mut n.bias, rng);
        for x in n.w.iter_mut().chain(n.w_in.iter_mut()) {
            if !prod || *x != 0.0 {
                num(x, rng);
            }
        }
    };
    for (kind, id) in free {
        if kind == "regulation" {
            if let Some(r) = g.regulation.get_mut(id) {
                let nh = r.hidden.len();
                let mut nmul = r.hidden.iter().filter(|n| n.act == Act::Multiply).count();
                for (k, n) in r.hidden.iter_mut().chain(r.switches.iter_mut()).enumerate() {
                    nums(n, rng);
                    if rng.chance(act_rate) {
                        let was = n.act == Act::Multiply;
                        let a = if k >= nh {
                            // a switch stays all-or-nothing: on/off or a steep sigmoid
                            if n.act == Act::Step { Act::Sigmoid } else { Act::Step }
                        } else {
                            draw_type_in(types, mul, id, nmul - was as usize, rng)
                        };
                        change_type(n, a);
                        if a == Act::Multiply && !was {
                            make_product(n, rng);
                            nmul += 1;
                        } else if was && a != Act::Multiply {
                            nmul -= 1;
                        }
                    }
                    // within the scope, which two signals a multiply neuron multiplies evolves too
                    if n.act == Act::Multiply && mul.allows(id) && rng.chance(act_rate) {
                        move_factor(n, rng);
                    }
                }
                // recurrent weights of the hidden layer: only those already non-zero (the memory's
                // structure kept); none without memory
                for x in r.rec.iter_mut().flatten() {
                    if *x != 0.0 {
                        num(x, rng);
                    }
                }
            }
        } else if let Some(m) = g.modules.get_mut(id) {
            if m.symmetry.is_some() {
                m.tied_update(|x,_| num(x, rng));
                continue;
            }
            for n in m.layers.iter_mut().flatten().chain(m.outputs.iter_mut()) {
                nums(n, rng);
                if n.act == Act::Multiply && mul.allows(id) && rng.chance(act_rate) {
                    move_factor(n, rng);
                }
            }
            // recurrent weights last (none without memory); a multiply neuron's memory links
            // of 0 stay 0
            for (li, layer) in m.rec.iter_mut().enumerate() {
                for (j, row) in layer.iter_mut().enumerate() {
                    let prod = m.layers.get(li).and_then(|l| l.get(j)).map_or(false, |n| n.act == Act::Multiply);
                    for x in row.iter_mut() {
                        if !prod || *x != 0.0 {
                            num(x, rng);
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ evaluation

/// Every unit on every seed (in parallel): outcomes[unit][seed].
pub fn evaluate(units: &[Unit], sc: &Scenario, seeds: &[u64], noise: &Noise, threads: usize) -> Result<Vec<Vec<Outcome>>, String> {
    let ctrls: Vec<Controller> = units.iter().map(|u| graph::compile(u).map(graph::controller)).collect::<Result<_, _>>()?;
    evaluate_ctrls(&ctrls, sc, seeds, noise, threads)
}

/// Every controller on every seed (in parallel).
pub fn evaluate_ctrls(ctrls: &[Controller], sc: &Scenario, seeds: &[u64], noise: &Noise, threads: usize) -> Result<Vec<Vec<Outcome>>, String> {
    let jobs: Vec<(usize, usize)> = (0..ctrls.len()).flat_map(|i| (0..seeds.len()).map(move |k| (i, k))).collect();
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Outcome, String>>>> = Mutex::new(vec![None; jobs.len()]);
    let nt = threads.max(1).min(jobs.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| loop {
                let j = next.fetch_add(1, Ordering::SeqCst);
                if j >= jobs.len() {
                    break;
                }
                let (i, k) = jobs[j];
                let r = run_one(sc, &ctrls[i], noise, seeds[k], None).map(|x| x.0);
                results.lock().unwrap()[j] = Some(r);
            });
        }
    });
    let mut out: Vec<Vec<Outcome>> = vec![Vec::with_capacity(seeds.len()); ctrls.len()];
    for (j, r) in results.into_inner().unwrap().into_iter().enumerate() {
        out[jobs[j].0].push(r.unwrap()?);
    }
    Ok(out)
}

/// A case's value on a trial for selection: oriented (higher is better) and saturated at its bound.
pub fn case_score(c: &Case, v: f64) -> f64 {
    let v = if v.is_finite() { v } else if c.aim_max { f64::MIN } else { f64::MAX };
    if c.aim_max {
        c.bound.map_or(v, |b| v.min(b))
    } else {
        -c.bound.map_or(v, |b| v.max(b))
    }
}

/// Epsilon-lexicase: filter on the cases in a random order, keeping those within eps of the best.
pub fn lexicase(cases: &[Vec<f64>], eps: &[f64], rng: &mut Rng) -> usize {
    let n = cases.len();
    let m = cases.first().map_or(0, |c| c.len());
    let mut cand: Vec<usize> = (0..n).collect();
    let mut order: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        let j = rng.below(i as u32 + 1) as usize;
        order.swap(i, j);
    }
    for &c in &order {
        let best = cand.iter().map(|&i| cases[i][c]).fold(f64::NEG_INFINITY, f64::max);
        cand.retain(|&i| cases[i][c] >= best - eps[c]);
        if cand.len() <= 1 {
            break;
        }
    }
    cand[rng.below(cand.len() as u32) as usize]
}

/// Each case's median absolute deviation over the population.
pub fn mad(cases: &[Vec<f64>]) -> Vec<f64> {
    let m = cases.first().map_or(0, |c| c.len());
    let med = |mut x: Vec<f64>| -> f64 {
        x.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = x.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            x[n / 2]
        } else {
            (x[n / 2 - 1] + x[n / 2]) / 2.0
        }
    };
    (0..m)
        .map(|c| {
            let col: Vec<f64> = cases.iter().map(|r| r[c]).collect();
            let md = med(col.clone());
            med(col.iter().map(|x| (x - md).abs()).collect())
        })
        .collect()
}

#[derive(Clone)]
pub struct Scored {
    pub successes: Vec<usize>,
    pub optimize_mean: bool,
    /// mean over trials and cases of each case's score scaled to [0, 1] across the population
    pub score: Vec<f64>,
    pub cases: Vec<Vec<f64>>,
}

pub fn score(outs: &[Vec<Outcome>], cases: &[Case]) -> Scored {
    let succ = outs.iter().map(|o| o.iter().filter(|x| x.success).count()).collect();
    // One uncapped objective: aggregate raw values before normalisation, so a
    // gain of one item has the same value on easy and difficult seeds.
    let optimize_mean = cases.len() == 1 && cases[0].optimize_mean;
    let rows: Vec<Vec<f64>> = if optimize_mean {
        let c = &cases[0];
        let sign = if c.aim_max { 1.0 } else { -1.0 };
        outs.iter().map(|trials| {
            let sum = trials.iter().map(|o| o.values[c.measure]).sum::<f64>();
            vec![sign * sum / trials.len().max(1) as f64]
        }).collect()
    } else {
        outs.iter().map(|o| o.iter().flat_map(|x| cases.iter().map(move |c| case_score(c, x.values[c.measure]))).collect()).collect()
    };
    let m = rows.first().map_or(0, |r| r.len());
    let mut sc = vec![0.0; rows.len()];
    for c in 0..m {
        let lo = rows.iter().map(|r| r[c]).fold(f64::INFINITY, f64::min);
        let hi = rows.iter().map(|r| r[c]).fold(f64::NEG_INFINITY, f64::max);
        for (i, r) in rows.iter().enumerate() {
            sc[i] += if hi > lo { (r[c] - lo) / (hi - lo) } else { 1.0 } / m.max(1) as f64;
        }
    }
    Scored { successes: succ, optimize_mean, score: sc, cases: rows }
}

pub fn rank(s: &Scored) -> Vec<usize> {
    let mut o: Vec<usize> = (0..s.successes.len()).collect();
    o.sort_by(|&a, &b| {
        let priority = if s.optimize_mean { std::cmp::Ordering::Equal } else { s.successes[b].cmp(&s.successes[a]) };
        priority.then(s.score[b].partial_cmp(&s.score[a]).unwrap_or(std::cmp::Ordering::Equal)).then(a.cmp(&b))
    });
    o
}

// ------------------------------------------------------------------------------------------------ a run

pub struct RunResult {
    pub best: Genome,
    pub json: Json,
}

pub fn case_means(outs: &[Outcome], cases: &[Case]) -> Json {
    Json::Obj(
        cases
            .iter()
            .map(|c| {
                let v: Vec<f64> = outs.iter().map(|o| o.values[c.measure]).collect();
                let passed = outs.iter().filter(|o| o.passed[c.measure]).count();
                (c.label.clone(), obj(vec![("mean", round(v.iter().sum::<f64>() / v.len().max(1) as f64, 4)), ("passed", passed.into())]))
            })
            .collect(),
    )
}

/// A subtest of evolution: what evolves there (the target, or a module in the rig of its wiring), its task's scenario
/// and its cases.
pub struct Set<'a> {
    pub unit: Unit,
    pub scenario: &'a Scenario,
    pub cases: &'a [Case],
    pub name: String,
    pub task: String,
}

/// The scores of several subtests as one: successes added, cases side by side, the normalised score weighted by the
/// number of cases (one subtest: unchanged).
fn combine(scs: &[Scored]) -> Scored {
    if scs.len() == 1 {
        return scs[0].clone();
    }
    let n = scs[0].successes.len();
    let ms: Vec<usize> = scs.iter().map(|s| s.cases.first().map_or(0, |c| c.len())).collect();
    let mt = ms.iter().sum::<usize>().max(1) as f64;
    Scored {
        optimize_mean: scs.iter().any(|s| s.optimize_mean),
        successes: (0..n).map(|i| scs.iter().map(|s| s.successes[i]).sum()).collect(),
        score: (0..n).map(|i| scs.iter().zip(&ms).map(|(s, &m)| s.score[i] * m as f64 / mt).sum()).collect(),
        cases: (0..n).map(|i| scs.iter().flat_map(|s| s.cases[i].iter().copied()).collect()).collect(),
    }
}

/// Every individual on every subtest, the same seeds: outcomes[subtest][individual][seed].
fn eval_sets(pop: &[Genome], sets: &[Set], seeds: &[u64], threads: usize) -> Result<Vec<Vec<Vec<Outcome>>>, String> {
    sets.iter()
        .map(|st| {
            let units: Vec<Unit> = pop.iter().map(|g| apply(&st.unit, g)).collect();
            evaluate(&units, st.scenario, seeds, &st.scenario.noise_standard, threads)
        })
        .collect()
}

/// What an evolution run returns as its error when it stopped at its time (`RunSpec::stop_after`), to be continued
/// from its checkpoint (`shoal-engine evolve` then exits with code 75).
pub const CONTINUE: &str = "to be continued from its checkpoint: ";

/// An evolution run's state at the start of a generation (run-K/checkpoint.json): where it is, its random generator,
/// its population, and its counters.
pub struct Checkpoint {
    pub stage: usize,
    pub gen: usize,
    pub rng: [u64; 4],
    pub pop: Vec<Genome>,
    pub trials_spent: u64,
    pub first_success: Option<u64>,
    pub generations_done: usize,
    pub seconds: f64,
}

impl Checkpoint {
    pub fn write(&self, p: &std::path::Path) -> Result<(), String> {
        let j = obj(vec![
            ("stage", self.stage.into()),
            ("generation", self.gen.into()),
            ("rng", Json::Arr(self.rng.iter().map(|x| Json::from(format!("{:016x}", x))).collect())),
            ("trials_spent", (self.trials_spent as f64).into()),
            ("first_success", self.first_success.map_or(Json::Null, |x| (x as f64).into())),
            ("generations_done", self.generations_done.into()),
            ("seconds", self.seconds.into()),
            ("population", Json::Arr(self.pop.iter().map(|g| g.to_json()).collect())),
        ]);
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, j.to_string()).map_err(|e| format!("{}: {}", tmp.display(), e))?;
        std::fs::rename(&tmp, p).map_err(|e| format!("{}: {}", p.display(), e))
    }

    pub fn read(p: &std::path::Path, target: &Unit) -> Result<Checkpoint, String> {
        let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {}", p.display(), e))?;
        let v = Json::parse(&text).map_err(|e| format!("{}: {}", p.display(), e))?;
        let n = |k: &str| v.get(k).and_then(|x| x.as_f64()).ok_or_else(|| format!("{}: no '{}'", p.display(), k));
        let mut rng = [0u64; 4];
        match v.get("rng") {
            Some(Json::Arr(xs)) if xs.len() == 4 => {
                for (k, x) in xs.iter().enumerate() {
                    rng[k] = u64::from_str_radix(x.as_str().unwrap_or(""), 16).map_err(|_| format!("{}: a bad generator state", p.display()))?;
                }
            }
            _ => return Err(format!("{}: no generator state", p.display())),
        }
        let pop = match v.get("population") {
            Some(Json::Arr(gs)) => gs.iter().map(|g| Genome::from_json(g, target)).collect::<Result<Vec<_>, _>>()?,
            _ => return Err(format!("{}: no population", p.display())),
        };
        Ok(Checkpoint {
            stage: n("stage")? as usize,
            gen: n("generation")? as usize,
            rng,
            pop,
            trials_spent: n("trials_spent")? as u64,
            first_success: v.get("first_success").and_then(|x| x.as_f64()).map(|x| x as u64),
            generations_done: n("generations_done")? as usize,
            seconds: n("seconds")?,
        })
    }
}

/// One independent run on the run's task; `log` receives one line per generation.
pub fn run(spec: &RunSpec, target: &Unit, k: usize, log: &mut dyn FnMut(&str)) -> Result<RunResult, String> {
    let sets = [Set { unit: target.clone(), scenario: &spec.scenario, cases: &spec.cases, name: String::new(), task: String::new() }];
    run_sets(spec, &sets, k, log)
}

/// One independent run on several subtests at once (one: as `run`): each individual plays the same fresh trials of
/// every subtest; its cases are all the subtests' cases side by side (lexicase over them all), its successes the sum;
/// validation and test subtest by subtest, 10 of 10 validation trials on each to stop.
pub fn run_sets(spec: &RunSpec, sets: &[Set], k: usize, log: &mut dyn FnMut(&str)) -> Result<RunResult, String> {
    let t0 = Instant::now();
    let nl = sets.len();
    let target = &sets[0].unit;
    let mut rng = Rng::new(spec.seed.wrapping_mul(1_000_003).wrapping_add(k as u64 * 7919 + 1));
    let threads = if spec.threads > 0 { spec.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
    let all_free: Vec<String> = spec.stages.iter().flat_map(|s| s.free.clone()).collect();
    // Explicit release generations refer to the first evaluated population in
    // which a constant can differ. Older schedules keep their stage semantics.
    let scheduled = all_free.iter().any(|name| name.starts_with("constant:"));
    let all_parts = parts_of(target, &all_free)?;
    for st in sets.iter().skip(1) {
        if parts_of(&st.unit, &all_free)? != all_parts {
            return Err(format!("subtest {}: what evolves there has other free parts than in the first subtest", st.name));
        }
    }
    let start = current(target, &all_parts)?;
    // a run stopped before its end (a cluster's time limit) continues from its last checkpoint: the population and the
    // random generator as they were at the start of that generation, so that it goes on exactly as it would have
    let saved = match &spec.checkpoint {
        Some(p) if p.exists() => Some(Checkpoint::read(p, target)?),
        _ => None,
    };
    if let Some(c) = &saved {
        rng = Rng::from_state(c.rng);
    }
    // the population: "current": the target as it is, then mutated copies; "scratch": random individuals only (the
    // free parts of the first stage drawn anew; the target as it is is still tested alongside at the end)
    let first_free = parts_of(target, &spec.stages[0].free)?;
    let mut pop: Vec<Genome> = if spec.start_current { vec![start.clone()] } else { vec![] };
    if let Some(c) = &saved {
        pop = c.pop.clone();
    }
    while pop.len() < spec.population {
        let mut g = start.clone();
        if spec.start_current {
            mutate(&mut g, &first_free, spec, target, &mut rng);
        } else {
            let mut part = Genome::default();
            for (kind, id) in &first_free {
                if kind == "constant" {
                    if let Unit::Super { spec: ss, .. } = target {
                        if let Some(&(lo, hi)) = ss.ranges.get(id) {
                            g.consts.insert(id.clone(), rng.range(lo, hi));
                        }
                    }
                } else if kind == "parameter" {
                    if let Some(&(lo, hi)) = spec.ranges.get(id) {
                        g.params.insert(id.clone(), if lo > 0.0 && hi / lo >= 100.0 { (rng.range(lo.ln(), hi.ln())).exp() } else { rng.range(lo, hi) });
                    }
                } else if kind == "wiring" {
                    g.wiring = Some(random_wiring(target, &g, &mut rng));
                } else if kind == "module" {
                    part.modules.insert(id.clone(), g.modules[id].clone());
                } else {
                    part.regulation.insert(id.clone(), g.regulation[id].clone());
                }
            }
            randomise(&mut part, &spec.types, &spec.mul, &mut rng);
            g.modules.extend(part.modules);
            g.regulation.extend(part.regulation);
        }
        pop.push(g);
    }
    let mut trials_spent: u64 = saved.as_ref().map_or(0, |c| c.trials_spent);
    let mut first_success: Option<u64> = saved.as_ref().and_then(|c| c.first_success);
    let mut generations_done: usize = saved.as_ref().map_or(0, |c| c.generations_done);
    let seconds_before = saved.as_ref().map_or(0.0, |c| c.seconds);
    let resume_at = saved.as_ref().map_or((0, 0), |c| (c.stage, c.gen));
    let mut here = 0usize; // generations played by this process
    let mut stopped_by = "generations";
    let vseeds: Vec<u64> = (901..901 + spec.validation as u64).collect();
    for (si, stage) in spec.stages.iter().enumerate() {
        let free = parts_of(target, &stage.free)?;
        if si < resume_at.0 {
            continue;
        }
        for gen in 0..stage.generations {
            if (si, gen) < resume_at {
                continue;
            }
            if let Some(p) = &spec.checkpoint {
                Checkpoint { stage: si, gen, rng: rng.state(), pop: pop.clone(), trials_spent, first_success, generations_done, seconds: seconds_before + t0.elapsed().as_secs_f64() }.write(p)?;
                if here > 0 && spec.stop_after.is_some_and(|s| t0.elapsed().as_secs_f64() > s) {
                    return Err(format!("{}stage {}, generation {}", CONTINUE, si + 1, gen));
                }
            }
            here += 1;
            let seeds: Vec<u64> = (0..spec.trials).map(|_| 1 + rng.below(900) as u64).collect();
            let per = eval_sets(&pop, sets, &seeds, threads)?;
            trials_spent += (pop.len() * seeds.len() * nl) as u64;
            let scs: Vec<Scored> = per.iter().zip(sets).map(|(o, st)| score(o, st.cases)).collect();
            let s = combine(&scs);
            let order = rank(&s);
            let best = order[0];
            if first_success.is_none() && s.successes[best] > 0 {
                first_success = Some(trials_spent);
            }
            let mean_succ = s.successes.iter().sum::<usize>() as f64 / pop.len() as f64;
            let mut solved = false;
            let mut vtxt = String::new();
            let can_stop = spec.early_stop && (!scheduled || si + 1 == spec.stages.len());
            if can_stop && !s.optimize_mean && spec.validation > 0 && s.successes[best] == spec.trials * nl {
                let mut ok = 0;
                let mut all = true;
                for st in sets {
                    let v = evaluate(std::slice::from_ref(&apply(&st.unit, &pop[best])), st.scenario, &vseeds, &st.scenario.noise_standard, threads)?;
                    trials_spent += vseeds.len() as u64;
                    let o = v[0].iter().filter(|o| o.success).count();
                    ok += o;
                    all &= o == vseeds.len();
                }
                vtxt = format!("{}/{}", ok, vseeds.len() * nl);
                solved = all;
            }
            generations_done += 1;
            // the best's raw case values, averaged over its trials (comparable from one generation to the next); with
            // several subtests, its successes on each
            let raw: Vec<String> = if nl == 1 {
                sets[0]
                    .cases
                    .iter()
                    .map(|c| format!("{}={:.3}", c.label.rsplit(": ").next().unwrap_or(&c.label), per[0][best].iter().map(|o| o.values[c.measure]).sum::<f64>() / per[0][best].len().max(1) as f64))
                    .collect()
            } else {
                sets.iter().zip(&scs).map(|(st, sc)| format!("{} {}/{}", st.name.rsplit('/').next().unwrap_or(&st.name), sc.successes[best], spec.trials)).collect()
            };
            log(&format!(
                "{}\t{}\t{}\t{}/{}\t{:.2}\t{:.4}\t{}\t{}\t{:.1}\t{}",
                k + 1,
                si + 1,
                gen,
                s.successes[best],
                spec.trials * nl,
                mean_succ,
                s.score[best],
                vtxt,
                trials_spent,
                seconds_before + t0.elapsed().as_secs_f64(),
                raw.join(if nl == 1 { " " } else { "; " })
            ));
            // Preserve the last training leader of each stage for independent
            // comparisons. This consumes no simulation or selection draws.
            if spec.stages.len() > 1 && (solved || gen + 1 == stage.generations) {
                if let Some(p) = &spec.checkpoint {
                    let path = p.with_file_name(format!("stage-{}.json", si + 1));
                    let row = obj(vec![
                        ("generation", generations_done.into()),
                        ("seeds", Json::Arr(seeds.iter().map(|seed| (*seed).into()).collect())),
                        ("genome", pop[best].to_json()),
                    ]);
                    std::fs::write(&path, row.to_string()).map_err(|e| format!("{}: {}", path.display(), e))?;
                }
            }
            if solved {
                // 10 of 10 validation trials (on every subtest): this stage is done (the next one, if any, starts from
                // this population)
                stopped_by = "validation";
                break;
            }
            if gen + 1 == stage.generations && si + 1 == spec.stages.len() {
                break;
            }
            // Produce the incoming stage's offspring with its newly released
            // constants, even if it is only one generation long.
            let incoming;
            let mutable = if scheduled && gen + 1 == stage.generations {
                incoming = parts_of(target, &spec.stages[si + 1].free)?;
                &incoming
            } else {
                &free
            };
            let eps = mad(&s.cases);
            let mut next: Vec<Genome> = order.iter().take(spec.elites.min(pop.len())).map(|&i| pop[i].clone()).collect();
            while next.len() < spec.population {
                let p = lexicase(&s.cases, &eps, &mut rng);
                let mut c = pop[p].clone();
                mutate(&mut c, mutable, spec, target, &mut rng);
                next.push(c);
            }
            pop = next;
        }
    }
    // the final choice: the 5 best of the last population (ranked on fresh trials), on the validation trials
    let seeds: Vec<u64> = (0..spec.trials).map(|_| 1 + rng.below(900) as u64).collect();
    let per = eval_sets(&pop, sets, &seeds, threads)?;
    trials_spent += (pop.len() * seeds.len() * nl) as u64;
    let s = combine(&per.iter().zip(sets).map(|(o, st)| score(o, st.cases)).collect::<Vec<_>>());
    let top: Vec<usize> = rank(&s).into_iter().take(5).collect();
    let cand: Vec<Genome> = top.iter().map(|&i| pop[i].clone()).collect();
    let vs = if spec.validation > 0 { vseeds.clone() } else { seeds.clone() };
    let v = eval_sets(&cand, sets, &vs, threads)?;
    trials_spent += (cand.len() * vs.len() * nl) as u64;
    let vsc = combine(&v.iter().zip(sets).map(|(o, st)| score(o, st.cases)).collect::<Vec<_>>());
    let pick = rank(&vsc)[0];
    let best = cand[pick].clone();
    // the test, subtest by subtest; the target as it was beside it (the reference)
    let (mut test_ok, mut start_ok) = (0usize, 0usize);
    let mut runs = Vec::new();
    let mut per_json = Vec::new();
    let mut first = (Json::Null, Json::Null);
    for (l, st) in sets.iter().enumerate() {
        let t = evaluate(std::slice::from_ref(&apply(&st.unit, &best)), st.scenario, &spec.test_seeds, &st.scenario.noise_standard, threads)?;
        let t_start = evaluate(std::slice::from_ref(&apply(&st.unit, &start)), st.scenario, &spec.test_seeds, &st.scenario.noise_standard, threads)?;
        let (a, b) = (t[0].iter().filter(|o| o.success).count(), t_start[0].iter().filter(|o| o.success).count());
        test_ok += a;
        start_ok += b;
        for o in &t[0] {
            let mut items = vec![("seed", o.seed.into()), ("success", o.success.into()), ("values", Json::Obj(st.cases.iter().map(|c| (c.label.clone(), round(o.values[c.measure], 4))).collect()))];
            if nl > 1 {
                items.insert(1, ("teacher", st.name.as_str().into()));
            }
            runs.push(obj(items));
        }
        if l == 0 {
            first = (case_means(&t[0], st.cases), case_means(&t_start[0], st.cases));
        }
        per_json.push(obj(vec![
            ("name", st.name.as_str().into()),
            ("task", st.task.as_str().into()),
            ("test", obj(vec![("successes", a.into()), ("trials", spec.test_seeds.len().into()), ("cases", case_means(&t[0], st.cases))])),
            ("start_test", obj(vec![("successes", b.into()), ("trials", spec.test_seeds.len().into()), ("cases", case_means(&t_start[0], st.cases))])),
        ]));
    }
    let ub = apply(target, &best);
    let fp = graph::fingerprint(&graph::compile(&ub)?);
    // every regulation network of the best (free or not; as created where it has no weights), so that a new version of
    // the target written from it loses nothing
    let reg_parts: Vec<(String, String)> = match target {
        Unit::Super { spec: s, .. } => s.regulation.iter().filter(|r| !r.id.starts_with(crate::spec::BY_STATE)).map(|r| ("regulation".to_string(), r.id.clone())).collect(),
        _ => vec![],
    };
    let all_reg = current(&ub, &reg_parts)?;
    let trials = spec.test_seeds.len() * nl;
    let one = |x: Json| if nl == 1 { x } else { Json::Null };
    let mut items = vec![
        ("run", (k + 1).into()),
        ("generations", generations_done.into()),
        ("stopped_by", stopped_by.into()),
        ("trials_spent", trials_spent.into()),
        ("trials_to_first_success", first_success.map_or(Json::Null, |x| x.into())),
        ("validation", obj(vec![("successes", vsc.successes[pick].into()), ("trials", (vs.len() * nl).into())])),
        ("test", obj(vec![("successes", test_ok.into()), ("trials", trials.into()), ("cases", one(first.0))])),
        ("start_test", obj(vec![("successes", start_ok.into()), ("trials", trials.into()), ("cases", one(first.1))])),
        ("test_runs", Json::Arr(runs)),
        ("fingerprint", fp.into()),
        ("seconds", round(t0.elapsed().as_secs_f64(), 1)),
        ("genome", best.to_json()),
        ("regulation_all", Json::Obj(all_reg.regulation.iter().map(|(k, r)| (k.clone(), r.to_json())).collect())),
        ("neuron_types_used", Json::Arr(best.regulation.values().flat_map(|r| r.hidden.iter().chain(r.switches.iter())).map(|n| Json::from(act_name(n.act))).collect())),
    ];
    if nl > 1 {
        items.insert(8, ("subtests", Json::Arr(per_json)));
    }
    Ok(RunResult { best, json: obj(items) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_that_would_close_a_loop_becomes_delayed() {
        use crate::spec::{ModuleSpec, ModuleW, SuperSpec, SuperW};
        let module = |bias: f64| {
            let spec = ModuleSpec::from_json(&Json::parse(r#"{"inputs": [{"name": "x", "type": "t"}], "layers": [], "outputs": [{"name": "y", "type": "t", "activation": "linear"}]}"#).unwrap()).unwrap();
            let w = ModuleW::from_json(&spec, &Json::parse(&format!(r#"{{"layers": [], "outputs": [{{"bias": {}, "act": "linear", "w_in": [1]}}]}}"#, bias)).unwrap()).unwrap();
            Unit::Module { reference: "module/m@v1".into(), spec, w, weights_from: None }
        };
        let spec = SuperSpec::from_json(&Json::parse(r#"{"format": 2, "inputs": [], "outputs": [{"name": "led", "type": "t"}],
            "modules": [{"id": "a", "module": "module/a@v1"}, {"id": "b", "module": "module/b@v1"}],
            "wiring": [{"from": "a.y", "to": "b.x"}, {"from": "b.y", "to": "out.led"}]}"#).unwrap()).unwrap();
        let target = Unit::Super { reference: "supermodule/s@v1".into(), spec, w: SuperW::default(), weights_from: None, members: vec![module(1.0), module(0.0)] };
        // b.y -> a.x would close a loop (a feeds b): drawn by evolution, it is made delayed, and accepted
        let mut found = false;
        for seed in 1..200 {
            let mut g = Genome::default();
            let mut rng = Rng::new(seed);
            change_wiring(&mut g, &target, &mut rng);
            let w = g.wiring.clone().unwrap_or_default();
            assert!(!w.iter().any(|(a, b)| a == "b.y" && b == "a.x"), "never as an ordinary connection");
            if w.iter().any(|(a, b)| a == "b.y@prev" && b == "a.x") {
                found = true;
                let u = apply(&target, &g);
                let Unit::Super { spec, .. } = &u else { unreachable!() };
                assert_eq!(spec.delayed.len(), 1);
                // a adds 1 to what it reads, b passes it on, and back to a a tick later: 1, 2, 3, 4
                let gr = graph::compile(&u).unwrap();
                let mut v = vec![0.0; gr.len];
                let mut r = Rng::new(1);
                gr.start_values(&mut v, &mut r);
                let out = gr.actuators[2].unwrap() as usize;
                let mut seen = Vec::new();
                for _ in 0..4 {
                    gr.compute(&mut v, &mut r);
                    seen.push(v[out]);
                }
                assert_eq!(seen, vec![1.0, 2.0, 3.0, 4.0]);
            }
        }
        assert!(found, "some change adds b.y -> a.x, delayed");
    }

    #[test]
    fn a_scratch_regulation_draws_its_memory_links_and_keeps_their_pattern() {
        use crate::spec::{NeuronW, RegW};
        let reg = |rec: Vec<Vec<f64>>| RegW {
            reads: vec!["in.a".into(), "in.b".into()],
            hidden: (0..2).map(|_| NeuronW::zero(Act::Step, 2, 0)).collect(),
            switches: vec![NeuronW::zero(Act::Step, 2, 2)],
            rec,
        };
        let types = vec![(Act::Step, 1.0)];
        let mut with = Genome::default();
        with.regulation.insert("r1".into(), reg(vec![vec![0.0, 2.0], vec![0.0, 0.0]]));
        let mut without = Genome::default();
        without.regulation.insert("r1".into(), reg(vec![]));
        randomise(&mut with, &types, &MulScope::default(), &mut Rng::new(7));
        randomise(&mut without, &types, &MulScope::default(), &mut Rng::new(7));
        let (a, b) = (&with.regulation["r1"], &without.regulation["r1"]);
        // the link the target has is drawn anew, the others stay absent
        assert!(a.rec[0][1] != 0.0 && a.rec[0][1] != 2.0);
        assert_eq!((a.rec[0][0], a.rec[1][0], a.rec[1][1]), (0.0, 0.0, 0.0));
        // everything else is drawn exactly as for a regulation without memory
        for (x, y) in a.hidden.iter().zip(&b.hidden).chain(a.switches.iter().zip(&b.switches)) {
            assert_eq!((x.bias, &x.w, &x.w_in), (y.bias, &y.w, &y.w_in));
        }
    }

    #[test]
    fn saturation_at_the_bound() {
        let mx = Case { label: "a".into(), aim_max: true, bound: Some(0.8), measure: 0, optimize_mean: false };
        assert_eq!(case_score(&mx, 0.9), 0.8);
        assert_eq!(case_score(&mx, 0.5), 0.5);
        let mn = Case { label: "b".into(), aim_max: false, bound: Some(0.05), measure: 0, optimize_mean: false };
        assert_eq!(case_score(&mn, 0.01), -0.05);
        assert_eq!(case_score(&mn, 0.2), -0.2);
        let free = Case { label: "c".into(), aim_max: false, bound: None, measure: 0, optimize_mean: false };
        assert_eq!(case_score(&free, 0.3), -0.3);
    }

    #[test]
    fn mean_objective_rewards_deliveries_beyond_the_reporting_bound() {
        let outcome = |n: f64| Outcome {
            seed: 1, trail: None, values: vec![n], passed: vec![n >= 20.0], success: n >= 20.0,
            food: None, responses: None, collisions: 0, secs: 0.0, series: None
        };
        let trials = vec![vec![outcome(21.), outcome(22.)], vec![outcome(18.), outcome(45.)]];
        let mut c = Case { label: "items".into(), aim_max: true, bound: Some(20.), measure: 0, optimize_mean: true };
        let s = score(&trials, std::slice::from_ref(&c));
        assert_eq!(s.cases, vec![vec![21.5], vec![31.5]]);
        assert_eq!(s.successes, vec![2,1]);
        assert_eq!(rank(&s), vec![1,0]);
        c.optimize_mean = false;
        assert_eq!(rank(&score(&trials, &[c])), vec![0,1]);
    }

    #[test]
    fn lexicase_picks_the_specialist_on_its_case() {
        // individual 1 is best on every case: always picked; with eps 0
        let cases = vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![0.5, 0.2]];
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            assert_eq!(lexicase(&cases, &[0.0, 0.0], &mut rng), 1);
        }
        // two specialists: each picked about half of the time, the generalist never
        let cases = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.4, 0.4]];
        let mut n = [0; 3];
        for _ in 0..2000 {
            n[lexicase(&cases, &[0.0, 0.0], &mut rng)] += 1;
        }
        assert_eq!(n[2], 0);
        assert!(n[0] > 800 && n[1] > 800, "{:?}", n);
    }

    #[test]
    fn mad_of_a_column() {
        let cases = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![100.0]];
        assert_eq!(mad(&cases), vec![1.0]);
    }

    #[test]
    fn neuron_types_normalised() {
        let j = Json::parse(r#"{"on/off": 50, "relu": 40, "tanh": 5, "others": 5}"#).unwrap();
        let t = neuron_types(Some(&j));
        let s: f64 = t.iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-12);
        assert!(t.iter().any(|x| x.0 == Act::Step && (x.1 - 0.5).abs() < 1e-12));
        assert!(t.iter().any(|x| x.0 == Act::Linear && (x.1 - 0.025).abs() < 1e-12));
    }

    fn genome() -> Genome {
        let n = |k: usize, m: usize| NeuronW { bias: 0.5, act: Act::Relu, w: vec![0.1; k], w_in: vec![0.2; m], scale: 1.0 };
        let mut g = Genome::default();
        g.modules.insert("d".into(), ModuleW { symmetry: None, layers: vec![vec![n(3, 0), n(3, 0)]], outputs: vec![n(2, 3)], rec: vec![] });
        g.regulation.insert("r1".into(), RegW { reads: vec!["in.a".into(), "in.b".into()], hidden: vec![NeuronW { act: Act::Step, ..n(2, 0) }], switches: vec![NeuronW { act: Act::Step, ..n(1, 2) }], rec: vec![] });
        g
    }

    #[test]
    fn mutation_changes_only_the_free_parts() {
        let g0 = genome();
        let mut rng = Rng::new(7);
        let types = [(Act::Tanh, 1.0)];
        // the regulation free: the module's weights stay as they were, every number of the network moves (rate 1)
        let mut g = g0.clone();
        mutate_with(&mut g, &[("regulation".into(), "r1".into())], 1.0, 0.2, 0.0, &types, &MulScope::default(), &mut rng);
        assert_eq!(g.modules, g0.modules);
        let (a, b) = (&g.regulation["r1"], &g0.regulation["r1"]);
        for (x, y) in a.hidden.iter().chain(&a.switches).zip(b.hidden.iter().chain(&b.switches)) {
            assert_ne!(x.bias, y.bias);
            assert!(x.w.iter().zip(&y.w).all(|(p, q)| p != q) && x.w_in.iter().zip(&y.w_in).all(|(p, q)| p != q));
            assert_eq!(x.act, y.act, "act_rate 0: no type changes");
        }
        // a module free: the regulation stays, the module's numbers move
        let mut g = g0.clone();
        mutate_with(&mut g, &[("module".into(), "d".into())], 1.0, 0.2, 0.0, &types, &MulScope::default(), &mut rng);
        assert_eq!(g.regulation, g0.regulation);
        assert_ne!(g.modules["d"], g0.modules["d"]);
        let all = |m: &ModuleW| m.layers.iter().flatten().chain(&m.outputs).flat_map(|n| n.w.iter().chain(&n.w_in).copied().chain(std::iter::once(n.bias))).collect::<Vec<f64>>();
        assert!(all(&g.modules["d"]).iter().zip(all(&g0.modules["d"])).all(|(p, q)| *p != q));
        // type changes (rate 1): hidden neurons take the job's types, a switch stays all-or-nothing (on/off <-> sigmoid)
        let mut g = g0.clone();
        mutate_with(&mut g, &[("regulation".into(), "r1".into())], 0.0, 0.2, 1.0, &types, &MulScope::default(), &mut rng);
        assert_eq!(g.regulation["r1"].hidden[0].act, Act::Tanh);
        assert_eq!(g.regulation["r1"].switches[0].act, Act::Sigmoid);
        assert_eq!(g.regulation["r1"].switches[0].w, vec![0.5], "on/off to sigmoid: weights x 5");
        // a small rate changes about that share
        let mut g = g0.clone();
        let mut changed = 0;
        for _ in 0..200 {
            let mut h = g0.clone();
            mutate_with(&mut h, &[("module".into(), "d".into())], 0.1, 0.2, 0.0, &types, &MulScope::default(), &mut rng);
            changed += all(&h.modules["d"]).iter().zip(all(&g0.modules["d"])).filter(|(p, q)| **p != *q).count();
            g = h;
        }
        let n = all(&g.modules["d"]).len() * 200;
        let share = changed as f64 / n as f64;
        assert!((share - 0.1).abs() < 0.02, "share of numbers changed: {}", share);
    }

    #[test]
    fn steep_sigmoid_stays_close_to_the_step() {
        let mut n = NeuronW { bias: -0.6, act: Act::Step, w: vec![1.0], w_in: vec![], scale: 1.0 };
        change_type(&mut n, Act::Sigmoid);
        for x in [0.0, 0.3, 0.5, 0.7, 1.0] {
            let step = if -0.6 + x > 0.0 { 1.0 } else { 0.0 };
            let sig = n.act.f(n.bias + n.w[0] * x);
            assert!((sig - step).abs() < 0.5, "at {}: {} against {}", x, sig, step);
        }
    }

    fn factors(n: &NeuronW) -> usize {
        n.w.iter().chain(&n.w_in).filter(|x| **x != 0.0).count()
    }

    fn two_regulations() -> Genome {
        use crate::spec::RegW;
        let reg = || RegW {
            reads: (0..4).map(|k| format!("in.x{}", k)).collect(),
            hidden: (0..8).map(|_| NeuronW::zero(Act::Step, 4, 0)).collect(),
            switches: vec![NeuronW::zero(Act::Step, 8, 4)],
            rec: vec![],
        };
        let mut g = Genome::default();
        g.regulation.insert("r1".into(), reg());
        g.regulation.insert("r2".into(), reg());
        g
    }

    #[test]
    fn multiply_neurons_are_drawn_only_where_the_job_allows_them() {
        let types = vec![(Act::Step, 0.5), (Act::Relu, 0.5)];
        // no scope, or a scope naming another part: exactly the draws of before
        let mut a = two_regulations();
        let mut b = two_regulations();
        randomise(&mut a, &types, &MulScope::default(), &mut Rng::new(3));
        randomise(&mut b, &types, &MulScope { share: 0.5, parts: vec!["zz".into()], max: 1 }, &mut Rng::new(3));
        assert_eq!(a.regulation, b.regulation);
        assert!(a.regulation.values().flat_map(|r| &r.hidden).all(|n| n.act != Act::Multiply));
        // r1 named, at most 2: never in r2, never more than 2 in r1, each with two factors; drawn in most starts
        let scope = MulScope { share: 0.5, parts: vec!["r1".into()], max: 2 };
        let mut seen = 0;
        for s in 0..200 {
            let mut g = two_regulations();
            randomise(&mut g, &types, &scope, &mut Rng::new(s));
            let m1: Vec<&NeuronW> = g.regulation["r1"].hidden.iter().filter(|n| n.act == Act::Multiply).collect();
            assert!(m1.len() <= 2);
            assert!(m1.iter().all(|n| factors(n) == 2), "two factors each");
            assert!(g.regulation["r2"].hidden.iter().all(|n| n.act != Act::Multiply));
            seen += m1.len();
        }
        assert!(seen > 300, "{} multiply neurons in 200 starts", seen);
        // type changes (rate 1) within the scope: at most `max` become multiply, with two factors
        let mut g = two_regulations();
        randomise(&mut g, &types, &MulScope::default(), &mut Rng::new(5));
        let one = MulScope { share: 1.0, parts: vec!["r1".into(), "r2".into()], max: 1 };
        let mut rng = Rng::new(9);
        mutate_with(&mut g, &[("regulation".into(), "r1".into())], 0.0, 0.2, 1.0, &types, &one, &mut rng);
        let m1: Vec<&NeuronW> = g.regulation["r1"].hidden.iter().filter(|n| n.act == Act::Multiply).collect();
        assert_eq!(m1.len(), 1);
        assert_eq!(factors(m1[0]), 2);
        assert!(g.regulation["r2"].hidden.iter().all(|n| n.act != Act::Multiply), "r2 not free");
    }

    #[test]
    fn a_multiply_neuron_keeps_two_factors_under_mutation() {
        // a module whose hidden neuron and output multiply (set by hand): weights of 0 stay 0 under mutation
        let mut g = Genome::default();
        let hid = NeuronW { bias: 0.0, act: Act::Multiply, w: vec![0.0, 1.5, -0.5, 0.0], w_in: vec![], scale: 1.0 };
        let out = NeuronW { bias: 0.0, act: Act::Multiply, w: vec![2.0, 1.0], w_in: vec![0.0, 0.0, 0.0, 0.0], scale: 0.01 };
        let relu = NeuronW { bias: 0.1, act: Act::Relu, w: vec![0.0, 1.0, 0.0, 0.0], w_in: vec![], scale: 1.0 };
        g.modules.insert("k".into(), ModuleW { symmetry: None, layers: vec![vec![hid, relu]], outputs: vec![out], rec: vec![] });
        let types = vec![(Act::Relu, 1.0)];
        let free = [("module".to_string(), "k".to_string())];
        let mut rng = Rng::new(4);
        // outside the scope: the factors stay where they are
        for _ in 0..50 {
            mutate_with(&mut g, &free, 1.0, 0.2, 1.0, &types, &MulScope::default(), &mut rng);
        }
        let m = &g.modules["k"];
        assert_eq!(m.layers[0][0].w.iter().map(|x| *x != 0.0).collect::<Vec<_>>(), vec![false, true, true, false]);
        assert_eq!(factors(&m.outputs[0]), 2);
        assert!(m.layers[0][1].w.iter().all(|x| *x != 0.0), "an ordinary neuron's weights of 0 do move");
        // within the scope: which two signals move, still two
        let scope = MulScope { share: 0.5, parts: vec!["k".into()], max: 1 };
        let before = m.layers[0][0].w.clone();
        let mut moved = false;
        for _ in 0..50 {
            mutate_with(&mut g, &free, 0.0, 0.2, 1.0, &types, &scope, &mut rng);
            let n = &g.modules["k"].layers[0][0];
            assert_eq!(factors(n), 2);
            moved |= n.w.iter().zip(&before).any(|(a, b)| (*a != 0.0) != (*b != 0.0));
        }
        assert!(moved, "the factors moved within the scope");
        // a scratch start keeps which signals a hand-set multiply neuron multiplies
        let mut h = g.clone();
        let pattern: Vec<bool> = h.modules["k"].layers[0][0].w.iter().map(|x| *x != 0.0).collect();
        randomise(&mut h, &types, &MulScope::default(), &mut Rng::new(1));
        assert_eq!(h.modules["k"].layers[0][0].w.iter().map(|x| *x != 0.0).collect::<Vec<_>>(), pattern);
        assert_eq!(factors(&h.modules["k"].outputs[0]), 2);
    }

    #[test]
    fn the_scope_is_read_from_the_job() {
        let j = Json::parse(r#"{"share": 0.1, "in": ["r1", "k"], "max": 2}"#).unwrap();
        let s = MulScope::from_json(Some(&j));
        assert_eq!((s.share, s.max), (0.1, 2));
        assert!(s.allows("r1") && s.allows("k") && !s.allows("r2"));
        assert!(!MulScope::from_json(None).allows("r1"));
    }
}

//! Imitation of a teacher: a job whose objective is a teacher learns its free parts (module weights,
//! regulation networks) by gradient descent on the teacher's actions, with DAgger (Ross, Gordon & Bagnell 2011).
//!
//! - Iteration 0: the teacher drives every robot; every `every` ticks each robot's state as the student sees it (the 35
//!   sensor values, the per-trial draws, the previous level of each switch with a persistence) and the teacher's
//!   actions (speed / vmax, turn / wmax, led / 1.5 - 1, grip as -1 or 1, for the actuators the student drives) are
//!   recorded. Iteration k >= 1: the student drives (the teacher on a share 0.5^k of the ticks) and the teacher labels
//!   the states the student reaches. All samples are kept; after each iteration the free parts are trained on all of
//!   them (Adam, minibatches, `epochs` passes), the loss being the squared difference between tanh of the student's
//!   output and the teacher's action.
//! - The gradient runs through the compiled network itself (graph.rs, `compile_train`: the same operations, weights
//!   of 0 kept), so what is learnt is what runs. Where a neuron is all-or-nothing (on/off), the forward pass keeps the
//!   step and the backward pass uses the derivative of a steep sigmoid (the straight-through estimator, Bengio,
//!   Léonard & Courville 2013), its slope raised from 1 to 5 over the training (slope annealing, Chung, Ahn & Bengio
//!   2017); a random neuron (1 with probability logistic(x)) passes the derivative of that probability; a dead zone
//!   passes the identity inside [-1.1, 1.1]. Where outputs meet at temperature 0 (the strongest alone),
//!   the signals and levels learn through a softmax at temperature 1 / slope (the same steepness as the on/off neurons, so
//!   that switching on and winning, often one decision, learn alike); a switched-off part learns as if it were
//!   switched on a little (so that a switch can learn to turn on). A level's persistence is cut after one tick (its previous
//!   value is taken as given).
//! - After each iteration the student plays the 10 validation trials (901-910) twice: scored by the task's fitness
//!   functions (successes), and driving alone with the teacher labelling (the imitation loss on its own states). The
//!   iteration kept is the one with the most validation successes, then the lowest loss; it is tested on 1001-1030,
//!   beside the target as it was and the teacher.
//! - Stages ("sequence") free different parts in turn, each for its `generations` DAgger iterations; the samples are
//!   kept from one stage to the next. The wiring cannot be learnt by gradient: a job with a teacher and the wiring free
//!   is refused (evolve the wiring towards the task's fitness functions).

use crate::evolve::{self, apply, case_means, current, evaluate, evaluate_ctrls, parts_of, randomise, Genome, RunResult, RunSpec};
use crate::graph::{self, Graph, Op, Part, Tag};
use crate::spec::{NeuronW, Rule, Unit};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use shoal_sim::controller::{Controller, Policy};
use shoal_sim::expr::{NbRec, Senses};
use shoal_sim::json::{obj, round, Json};
use shoal_sim::net::{Act, Net, DEAD_ZONE, N_SRC};
use shoal_sim::rng::Rng;
use shoal_sim::run::run_one;
use shoal_sim::scenario::{Noise, Scenario};

// ------------------------------------------------------------------------------------------------ parameters

fn neurons<'a>(g: &'a Genome, kind: &str, id: &str) -> Vec<&'a NeuronW> {
    if kind == "module" {
        g.modules.get(id).map(|m| m.layers.iter().flatten().chain(m.outputs.iter()).collect()).unwrap_or_default()
    } else if kind == "regulation" {
        g.regulation.get(id).map(|r| r.hidden.iter().chain(r.switches.iter()).collect()).unwrap_or_default()
    } else {
        vec![]
    }
}

fn neurons_mut<'a>(g: &'a mut Genome, kind: &str, id: &str) -> Vec<&'a mut NeuronW> {
    if kind == "module" {
        g.modules.get_mut(id).map(|m| m.layers.iter_mut().flatten().chain(m.outputs.iter_mut()).collect()).unwrap_or_default()
    } else if kind == "regulation" {
        g.regulation.get_mut(id).map(|r| r.hidden.iter_mut().chain(r.switches.iter_mut()).collect()).unwrap_or_default()
    } else {
        vec![]
    }
}

/// The free numbers in one vector: each free part in turn, each neuron as (bias, w..., w_in...), in the order the
/// compiler meets them (a module: its layers then its outputs; a regulation network: hidden neurons then switches).
pub struct Params {
    pub parts: Vec<(String, String)>,
    pub offsets: BTreeMap<(String, String), u32>,
    pub n: usize,
    pub ties: crate::ties::Ties,
}

pub fn params(g: &Genome, parts: &[(String, String)]) -> Params {
    let mut offsets = BTreeMap::new();
    let mut n = 0usize;
    let mut kept = Vec::new();
    for (k, id) in parts {
        if k == "wiring" {
            continue;
        }
        offsets.insert((k.clone(), id.clone()), n as u32);
        kept.push((k.clone(), id.clone()));
        for x in neurons(g, k, id) {
            n += 1 + x.w.len() + x.w_in.len();
        }
    }
    let mut ties = crate::ties::Ties { slots: (0..n).map(|i|(i,1.)).collect() };
    for key in &kept {
        if key.0 == "module" {
            if let Some(t) = g.modules.get(&key.1).and_then(|w| w.symmetry.as_ref()) {
                let base = offsets[key] as usize;
                for (i,&(j,s)) in t.dense.slots.iter().enumerate() {
                    ties.slots[base+i] = (base+j,s);
                }
            }
        }
    }
    Params { parts: kept, offsets, n, ties }
}

pub fn flatten(g: &Genome, p: &Params) -> Vec<f64> {
    let mut th = Vec::with_capacity(p.n);
    for (k, id) in &p.parts {
        for x in neurons(g, k, id) {
            th.push(x.bias);
            th.extend_from_slice(&x.w);
            th.extend_from_slice(&x.w_in);
        }
    }
    th
}

pub fn unflatten(g: &mut Genome, p: &Params, th: &[f64]) {
    let mut i = 0;
    for (k, id) in &p.parts {
        for x in neurons_mut(g, k, id) {
            x.bias = th[i];
            i += 1;
            for w in x.w.iter_mut().chain(x.w_in.iter_mut()) {
                *w = th[i];
                i += 1;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the student

/// The student while samples are recorded: the compiled network, recording after each tick what `Learner` needs to
/// redo that tick: the sensor values, the per-trial draws and each persistent switch's level before the tick.
#[derive(Debug)]
pub struct Student {
    pub graph: Graph,
    pub keep: Vec<u32>,
    pub shadows: Vec<u32>,
}

impl Student {
    pub fn new(graph: Graph) -> Student {
        // the per-trial draws, and the code modules' outputs (learning cannot run their programs, so it
        // reads what they gave)
        let keep = graph.draws.iter().flat_map(|&(c, s)| [c, s])
            .chain(graph.pheromone_unit0.into_iter().flat_map(|m| m..m + shoal_sim::net::PHEROMONE_UNIT_SOURCES.len() as u32))
            .chain(graph.pheromone0.into_iter().flat_map(|m| m..m + shoal_sim::net::PHEROMONE_SOURCES.len() as u32))
            .chain(graph.ops.iter().flat_map(|o| if let Op::Code { outs, .. } = o { outs.iter().map(|x| x.1).collect::<Vec<_>>() } else { vec![] }))
            .collect();
        let shadows = graph.ops.iter().filter_map(|o| if let Op::Level { out, p, .. } = o { if *p > 0.0 { Some(*out) } else { None } } else { None }).collect();
        Student { graph, keep, shadows }
    }

    pub fn state_len(&self) -> usize {
        N_SRC + n_msg(&self.graph) + self.keep.len() + self.shadows.len()
    }
}

/// The values read of the messages received that a sample records (0 when the network reads none).
fn n_msg(g: &Graph) -> usize {
    if g.msg0.is_some() { shoal_sim::net::N_MSG } else { 0 }
}

impl Policy for Student {
    fn buffer_len(&self) -> usize {
        self.graph.len + self.shadows.len()
    }

    fn start(&self, v: &mut [f64], s: &Senses, rng: &mut Rng) {
        self.graph.start_values(v, rng);
        self.graph.start_codes(v, s, rng);
    }

    fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, nbs: &[NbRec], rng: &mut Rng) {
        let g = &self.graph;
        Net::sense(&mut v[g.src0..g.src0 + N_SRC], s, nbs, rng);
        g.read_messages(v, s);
        g.read_pheromone(v, s);
        for (i, &l) in self.shadows.iter().enumerate() {
            v[g.len + i] = v[l as usize];
        }
        g.compute_in(v, rng, s, nbs);
        g.actuate(v, acts, s);
    }

    fn sources_at(&self) -> usize {
        self.graph.src0
    }

    fn record(&self, v: &[f64], out: &mut Vec<f32>) {
        let g = &self.graph;
        out.extend(v[g.src0..g.src0 + N_SRC].iter().map(|&x| x as f32));
        if let Some(m) = g.msg0 {
            out.extend(v[m as usize..m as usize + shoal_sim::net::N_MSG].iter().map(|&x| x as f32));
        }
        out.extend(self.keep.iter().map(|&k| v[k as usize] as f32));
        out.extend(v[g.len..g.len + self.shadows.len()].iter().map(|&x| x as f32));
    }

    fn radio(&self, v: &[f64]) -> Option<f64> {
        self.graph.radio_value(v)
    }

    fn check(&self, groups: &[String]) -> Result<(), String> {
        self.graph.check_codes(groups)
    }
}

// ------------------------------------------------------------------------------------------------ learning

#[inline]
fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The derivative used for learning: exact where the activation is smooth, straight-through where it is not.
pub fn dact(a: Act, x: f64, slope: f64) -> f64 {
    match a {
        Act::Tanh => {
            let t = x.tanh();
            1.0 - t * t
        }
        Act::Sigmoid | Act::Random => {
            let s = sig(x);
            s * (1.0 - s)
        }
        Act::Relu => {
            if x > 0.0 && x < 10.0 {
                1.0
            } else {
                0.0
            }
        }
        // a multiply neuron is linear in its sum (the product is differentiated in `backward`)
        Act::Linear | Act::Multiply => {
            if x.abs() < 10.0 {
                1.0
            } else {
                0.0
            }
        }
        Act::Step => {
            let s = sig(slope * x);
            slope * s * (1.0 - s)
        }
        Act::Gauss => -2.0 * x * (-x * x).exp(),
        // not learnt by imitation (refused: it keeps its value); its slope inside [0, 1]
        Act::Accumulate => {
            if x > 0.0 && x < 1.0 {
                1.0
            } else {
                0.0
            }
        }
        Act::DeadZone => {
            if x.abs() < 1.0 + DEAD_ZONE {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// A switch's level is its activation kept in [0, 1]: no gradient where it is clipped (except all-or-nothing ones).
fn dlevel(a: Act, x: f64, slope: f64) -> f64 {
    match a {
        Act::Step | Act::Random => dact(a, x, slope),
        _ => {
            let y = a.f(x);
            if y > 0.0 && y < 1.0 {
                dact(a, x, slope)
            } else {
                0.0
            }
        }
    }
}

fn mix_back(v: &[f64], dv: &mut [f64], parts: &[Part], rule: Rule, d: f64, slope: f64) {
    let val = |p: &Part| v[p.value as usize];
    let lv = |p: &Part| v[p.level as usize];
    let sg = |p: &Part| v[p.signal as usize];
    match rule {
        Rule::Sum => {
            for p in parts {
                dv[p.level as usize] += val(p) * d;
                dv[p.value as usize] += lv(p) * d;
            }
        }
        Rule::Softmax(t) => {
            let on: Vec<bool> = parts.iter().map(|p| lv(p) > 0.0).collect();
            if !on.iter().any(|&x| x) {
                // nothing on (the value is 0): each part learns as if it alone were switched on a little
                for p in parts {
                    dv[p.level as usize] += val(p) * d;
                }
                return;
            }
            let m = parts.iter().zip(&on).filter(|x| *x.1).map(|x| sg(x.0)).fold(f64::NEG_INFINITY, f64::max);
            // the value: the forward weights
            let fw: Vec<f64> = parts
                .iter()
                .zip(&on)
                .map(|(p, &o)| {
                    if !o {
                        0.0
                    } else if t > 0.0 {
                        lv(p) * ((sg(p) - m) / t).exp()
                    } else if sg(p) == m {
                        lv(p)
                    } else {
                        0.0
                    }
                })
                .collect();
            let fs: f64 = fw.iter().sum();
            if fs > 0.0 {
                for (p, w) in parts.iter().zip(&fw) {
                    dv[p.value as usize] += d * w / fs;
                }
            }
            // levels and signals: the softmax itself, or at temperature 1 / slope where it takes the strongest alone
            let tb = if t > 0.0 { t } else { 1.0 / slope.max(1e-6) };
            let e: Vec<f64> = parts.iter().map(|p| ((sg(p) - m) / tb).min(50.0).exp()).collect();
            let bw: Vec<f64> = parts.iter().zip(&on).zip(&e).map(|((p, &o), &e)| if o { lv(p) * e } else { 0.0 }).collect();
            let bs: f64 = bw.iter().sum();
            if bs <= 0.0 {
                return;
            }
            let ob: f64 = parts.iter().zip(&bw).map(|(p, w)| w * val(p)).sum::<f64>() / bs;
            for (k, p) in parts.iter().enumerate() {
                dv[p.level as usize] += d * e[k] * (val(p) - ob) / bs;
                if on[k] {
                    dv[p.signal as usize] += d * bw[k] * (val(p) - ob) / (bs * tb);
                }
            }
        }
    }
}

/// The backward pass over the operations (in reverse): `dv` holds d loss / d value, `grad` receives d loss / d
/// parameter through the tags.
pub fn backward(g: &Graph, tag_of: &[Option<(u32, u32)>], v: &[f64], pre: &[f64], dv: &mut [f64], grad: &mut [f64], slope: f64) {
    for (k, op) in g.ops.iter().enumerate().rev() {
        match op {
            Op::Affine { out, src, a, .. } => {
                let d = dv[*out as usize];
                if d != 0.0 {
                    dv[*src as usize] += a * d;
                }
            }
            Op::Neuron { out, act, links, scale, .. } => {
                let d = dv[*out as usize];
                if d == 0.0 {
                    continue;
                }
                let dx = d * scale * dact(*act, pre[k], slope);
                if dx == 0.0 {
                    continue;
                }
                if *act == Act::Multiply {
                    // the product rule: d sum / d w_j = x_j times the other factors, d sum / d x_j = w_j times them;
                    // links of weight 0 are not factors (no gradient)
                    let f: Vec<f64> = links.iter().map(|&(i, w)| w * v[i as usize]).collect();
                    let others = |j: usize| -> f64 { f.iter().enumerate().filter(|&(m, _)| m != j && links[m].1 != 0.0).map(|(_, &y)| y).product() };
                    if let Some((base, n)) = tag_of[k] {
                        grad[base as usize] += dx;
                        for (j, &(i, w)) in links.iter().take(n as usize).enumerate() {
                            if w != 0.0 {
                                grad[base as usize + 1 + j] += dx * v[i as usize] * others(j);
                            }
                        }
                    }
                    for (j, &(i, w)) in links.iter().enumerate() {
                        if w != 0.0 {
                            dv[i as usize] += dx * w * others(j);
                        }
                    }
                    continue;
                }
                if let Some((base, n)) = tag_of[k] {
                    grad[base as usize] += dx;
                    for (j, &(i, _)) in links.iter().take(n as usize).enumerate() {
                        grad[base as usize + 1 + j] += dx * v[i as usize];
                    }
                }
                for &(i, w) in links {
                    dv[i as usize] += dx * w;
                }
            }
            Op::Sum { out, links, .. } => {
                let d = dv[*out as usize];
                if d == 0.0 {
                    continue;
                }
                if let Some((base, n)) = tag_of[k] {
                    grad[base as usize] += d;
                    for (j, &(i, _)) in links.iter().take(n as usize).enumerate() {
                        grad[base as usize + 1 + j] += d * v[i as usize];
                    }
                }
                for &(i, w) in links {
                    dv[i as usize] += d * w;
                }
            }
            Op::Level { out, src, act, p, .. } => {
                let d = dv[*out as usize] * (1.0 - p);
                if d != 0.0 {
                    dv[*src as usize] += d * dlevel(*act, pre[k], slope);
                }
            }
            Op::Mul { out, a, b } => {
                let d = dv[*out as usize];
                if d != 0.0 {
                    let (va, vb) = (v[*a as usize], v[*b as usize]);
                    dv[*a as usize] += vb * d;
                    dv[*b as usize] += va * d;
                }
            }
            Op::Add { out, a, b } => {
                let d = dv[*out as usize];
                if d != 0.0 {
                    dv[*a as usize] += d;
                    dv[*b as usize] += d;
                }
            }
            Op::Mix { out, parts, rule } => {
                let d = dv[*out as usize];
                if d != 0.0 {
                    mix_back(v, dv, parts, *rule, d, slope);
                }
            }
            // a code module has nothing to learn, and nothing passes through it back to what feeds it
            Op::Code { .. } => {}
        }
    }
}

/// Write the parameters into the network's operations.
pub fn set_params(g: &mut Graph, tags: &[Tag], th: &[f64]) {
    for t in tags {
        let b = t.base as usize;
        match &mut g.ops[t.op as usize] {
            Op::Neuron { bias, links, .. } | Op::Sum { bias, links, .. } => {
                *bias = th[b];
                for j in 0..t.n as usize {
                    links[j].1 = th[b + 1 + j];
                }
            }
            _ => {}
        }
    }
}

/// A worker's buffers for one network.
pub struct Bufs {
    v: Vec<f64>,
    pre: Vec<f64>,
    dv: Vec<f64>,
}

/// The network being trained and how a sample maps onto it.
pub struct Learner {
    pub g: Graph,
    pub tags: Vec<Tag>,
    tag_of: Vec<Option<(u32, u32)>>,
    template: Vec<f64>,
    keep: Vec<u32>,
    shadows: Vec<u32>,
    /// the slots of the actuators learnt, in the order of the samples' targets
    outs: Vec<u32>,
    /// which actuator each of them is
    acts: Vec<usize>,
    pub n_params: usize,
}

impl Learner {
    pub fn new(g: Graph, tags: Vec<Tag>, outs: &[usize], n_params: usize) -> Result<Learner, String> {
        let st = Student::new(g.clone());
        let mut tag_of = vec![None; g.ops.len()];
        for t in &tags {
            tag_of[t.op as usize] = Some((t.base, t.n));
        }
        let mut template = vec![0.0; g.len];
        for &(k, c) in &g.consts {
            template[k as usize] = c;
        }
        let acts = outs.to_vec();
        let outs = outs.iter().map(|&a| (if a == 6 { g.deposit } else { g.actuators[a] }).ok_or("an actuator learnt is not driven")).collect::<Result<Vec<_>, _>>()?;
        Ok(Learner { tag_of, template, keep: st.keep, shadows: st.shadows, outs, acts, n_params, tags, g })
    }

    pub fn state_len(&self) -> usize {
        N_SRC + n_msg(&self.g) + self.keep.len() + self.shadows.len()
    }

    pub fn row(&self) -> usize {
        self.state_len() + self.outs.len()
    }

    pub fn bufs(&self) -> Bufs {
        Bufs { v: vec![0.0; self.g.len], pre: vec![0.0; self.g.ops.len()], dv: vec![0.0; self.g.len] }
    }

    /// One sample: returns its loss times `w`; if `learn`, adds its gradient times `w` to `grad`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(&self, r: &[f32], slope: f64, b: &mut Bufs, grad: &mut [f64], w: f64, rng: &mut Rng, learn: bool) -> f64 {
        let g = &self.g;
        b.v.copy_from_slice(&self.template);
        for i in 0..N_SRC {
            b.v[g.src0 + i] = r[i] as f64;
        }
        let nm = n_msg(g);
        if let Some(m) = g.msg0 {
            for i in 0..nm {
                b.v[m as usize + i] = r[N_SRC + i] as f64;
            }
        }
        let nk = self.keep.len();
        for (j, &s) in self.keep.iter().enumerate() {
            b.v[s as usize] = r[N_SRC + nm + j] as f64;
        }
        for (j, &s) in self.shadows.iter().enumerate() {
            b.v[s as usize] = r[N_SRC + nm + nk + j] as f64;
        }
        g.compute_with(&mut b.v, rng, Some(&mut b.pre));
        let t = &r[self.state_len()..];
        let no = self.outs.len() as f64;
        if learn {
            b.dv.iter_mut().for_each(|x| *x = 0.0);
        }
        let mut loss = 0.0;
        for (o, &slot) in self.outs.iter().enumerate() {
            let y = b.v[slot as usize];
            // what the body makes of it, from -1 to 1 as the teacher's action, and how it changes with y. Beyond a
            // limit the slope is kept, so that an order that is too large learns to come back.
            let (p, slope) = match (g.shares, self.acts[o]) {
                (false, _) => (y.tanh(), 1.0 - y.tanh() * y.tanh()),
                (true, 2) => ((y / 1.5 - 1.0).clamp(-1.0, 1.0), 1.0 / 1.5),
                (true, 3) => ((2.0 * y - 1.0).clamp(-1.0, 1.0), 2.0),
                (true, 6) => (y.clamp(0.0, 1.0), 1.0),
                (true, _) => (y.clamp(-1.0, 1.0), 1.0),
            };
            let e = p - t[o] as f64;
            loss += w * e * e / no;
            if learn {
                b.dv[slot as usize] += w * 2.0 * e * slope / no;
            }
        }
        if learn {
            backward(g, &self.tag_of, &b.v, &b.pre, &mut b.dv, grad, slope);
        }
        loss
    }

    /// Mean loss over samples (no learning), in parallel.
    pub fn mean_loss(&self, data: &[f32], threads: usize, seed: u64) -> f64 {
        let row = self.row();
        let n = data.len() / row;
        if n == 0 {
            return f64::NAN;
        }
        let nt = threads.clamp(1, 32).min(n);
        let chunk = n.div_ceil(nt);
        let total: f64 = std::thread::scope(|s| {
            let hs: Vec<_> = (0..nt)
                .map(|t| {
                    s.spawn(move || {
                        let mut b = self.bufs();
                        let mut rng = Rng::new(seed ^ (t as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                        let mut loss = 0.0;
                        for k in t * chunk..((t + 1) * chunk).min(n) {
                            loss += self.sample(&data[k * row..(k + 1) * row], 1.0, &mut b, &mut [], 1.0, &mut rng, false);
                        }
                        loss
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        total / n as f64
    }

    /// `train_many` with this network alone.
    #[allow(clippy::too_many_arguments)]
    pub fn train(&mut self, th: &mut [f64], data: &[f32], epochs: usize, lr: f64, batch: usize, slopes: (f64, f64), threads: usize, rng: &mut Rng) -> f64 {
        train_many(std::slice::from_mut(self), &[data], &[1.0], th, epochs, lr, batch, slopes, threads, rng)
    }
}

/// Adam on minibatches drawn from the samples of every network (one per teacher: each its own task and binding), the
/// parameters shared: network l's samples weigh `weights[l]` each (so that every teacher counts alike, whatever its
/// number of samples). Each minibatch is split over the threads, the gradients summed in a fixed order (the same result
/// whatever the threads' timing); the slope of the on/off neurons' derivative goes from slopes.0 to slopes.1 over the
/// epochs. Returns the weighted mean loss of the last epoch.
#[allow(clippy::too_many_arguments)]
pub fn train_many(ls: &mut [Learner], data: &[&[f32]], weights: &[f64], th: &mut [f64], epochs: usize, lr: f64, batch: usize, slopes: (f64, f64), threads: usize, rng: &mut Rng) -> f64 {
    let identity = crate::ties::Ties { slots: (0..th.len()).map(|i| (i, 1.)).collect() };
    train_tied(&identity, ls, data, weights, th, epochs, lr, batch, slopes, threads, rng)
}

#[allow(clippy::too_many_arguments)]
fn train_tied(ties: &crate::ties::Ties, ls: &mut [Learner], data: &[&[f32]], weights: &[f64], th: &mut [f64], epochs: usize, lr: f64, batch: usize, slopes: (f64, f64), threads: usize, rng: &mut Rng) -> f64 {
    let rows: Vec<usize> = ls.iter().map(|l| l.row()).collect();
    let mut idx: Vec<(u32, u32)> = Vec::new();
    for (l, d) in data.iter().enumerate() {
        idx.extend((0..d.len() / rows[l]).map(|k| (l as u32, k as u32)));
    }
    let n = idx.len();
    if n == 0 || th.is_empty() {
        return f64::NAN;
    }
    let wsum: f64 = idx.iter().map(|&(l, _)| weights[l as usize]).sum();
    let np = th.len();
    ties.enforce(th);
    let genes: Vec<_> = ties.independent().collect();
    let (mut m, mut vv) = (vec![0.0; genes.len()], vec![0.0; genes.len()]);
    let (b1, b2, eps): (f64, f64, f64) = (0.9, 0.999, 1e-8);
    let mut step = 0i32;
    let nt = threads.clamp(1, 16);
    let mut grads: Vec<Vec<f64>> = (0..nt).map(|_| vec![0.0; np]).collect();
    let mut losses: Vec<f64> = vec![0.0; nt];
    let mut bufs: Vec<Vec<Bufs>> = (0..nt).map(|_| ls.iter().map(|l| l.bufs()).collect()).collect();
    let mut last = 0.0;
    let seed = rng.below(u32::MAX) as u64;
    for e in 0..epochs {
        let slope = if epochs > 1 { slopes.0 + (slopes.1 - slopes.0) * e as f64 / (epochs - 1) as f64 } else { slopes.1 };
        for i in (1..n).rev() {
            let j = rng.below(i as u32 + 1) as usize;
            idx.swap(i, j);
        }
        let mut total = 0.0;
        for (bi, b) in idx.chunks(batch).enumerate() {
            for l in ls.iter_mut() {
                let tags = l.tags.clone();
                set_params(&mut l.g, &tags, th);
            }
            let me: &[Learner] = ls;
            let rows = &rows;
            let chunk = b.len().div_ceil(nt);
            std::thread::scope(|s| {
                for (t, ((grad, loss), bf)) in grads.iter_mut().zip(losses.iter_mut()).zip(bufs.iter_mut()).enumerate() {
                    let part = &b[(t * chunk).min(b.len())..((t + 1) * chunk).min(b.len())];
                    grad.iter_mut().for_each(|x| *x = 0.0);
                    *loss = 0.0;
                    if part.is_empty() {
                        continue;
                    }
                    s.spawn(move || {
                        let mut rng = Rng::new(seed ^ ((e as u64) << 40) ^ ((bi as u64) << 8) ^ t as u64);
                        for &(l, k) in part {
                            let (l, k) = (l as usize, k as usize);
                            *loss += me[l].sample(&data[l][k * rows[l]..(k + 1) * rows[l]], slope, &mut bf[l], grad, weights[l], &mut rng, true);
                        }
                    });
                }
            });
            step += 1;
            let bw: f64 = b.iter().map(|&(l, _)| weights[l as usize]).sum::<f64>().max(1e-12);
            let (c1, c2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
            for (k,&(i,j,sign)) in genes.iter().enumerate() {
                let gk = grads.iter().map(|g| if i == j { g[i] } else { g[i] + sign*g[j] }).sum::<f64>() / bw;
                m[k] = b1 * m[k] + (1.0 - b1) * gk;
                vv[k] = b2 * vv[k] + (1.0 - b2) * gk * gk;
                th[i] -= lr * (m[k] / c1) / ((vv[k] / c2).sqrt() + eps);
                if i != j { th[j] = sign*th[i]; }
            }
            total += losses.iter().sum::<f64>();
        }
        last = total / wsum;
        if std::env::var("SHOAL_DEBUG").is_ok() {
            eprintln!("shoal-engine debug: epoch {} slope {:.2} loss {:.5} first parameters {:?}", e, slope, last, &th[..th.len().min(8)]);
        }
    }
    for l in ls.iter_mut() {
        let tags = l.tags.clone();
        set_params(&mut l.g, &tags, th);
    }
    last
}

// ------------------------------------------------------------------------------------------------ recording

/// Run `seeds` with the teacher and the student (one controller per seed, so that the samples come in the seeds'
/// order whatever the threads do) and return the samples, row after row.
#[allow(clippy::too_many_arguments)]
pub fn record(sc: &Scenario, teacher: &Json, u: &Unit, outs: &[usize], beta: f64, every: u64, seeds: &[u64], noise: &Noise, threads: usize) -> Result<Vec<f32>, String> {
    let g = graph::compile(u)?;
    let next = AtomicUsize::new(0);
    let res: Mutex<Vec<Option<Result<Vec<f32>, String>>>> = Mutex::new(vec![None; seeds.len()]);
    std::thread::scope(|s| {
        for _ in 0..threads.max(1).min(seeds.len()) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= seeds.len() {
                    break;
                }
                let r = (|| {
                    let t = crate::spec::teacher(teacher, &sc.senses)?;
                    let ctrl = Controller::imitating_policy(t, Box::new(Student::new(g.clone())), beta, every, outs.to_vec());
                    run_one(sc, &ctrl, noise, seeds[k], None)?;
                    let im = ctrl.imitation.as_ref().unwrap();
                    let v = std::mem::take(&mut *im.samples.lock().unwrap());
                    Ok(v)
                })();
                res.lock().unwrap()[k] = Some(r);
            });
        }
    });
    let mut out = Vec::new();
    for r in res.into_inner().unwrap() {
        out.extend(r.unwrap()?);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ a run

fn short(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name).split('@').next().unwrap_or(name)
}

fn runs_json(outs: &[shoal_sim::run::Outcome], cases: &[crate::evolve::Case], teacher: &str) -> Vec<Json> {
    outs.iter()
        .map(|o| {
            obj(vec![
                ("seed", o.seed.into()),
                ("teacher", teacher.into()),
                ("success", o.success.into()),
                ("values", Json::Obj(cases.iter().map(|c| (c.label.clone(), round(o.values[c.measure], 4))).collect())),
            ])
        })
        .collect()
}

/// One independent run of imitation (the same result file as evolution, plus "imitation" and, per teacher, "teachers").
/// `units[l]` is what learns from teacher l (the target itself, or for a module trained directly, the module inside the
/// rig that its binding for that teacher makes): they share the free parts.
pub fn run(spec: &RunSpec, units: &[Unit], k: usize, log: &mut dyn FnMut(&str)) -> Result<RunResult, String> {
    let t0 = Instant::now();
    let lessons = &spec.lessons;
    if lessons.is_empty() || units.len() != lessons.len() {
        return Err("imitation without a teacher".into());
    }
    let nl = lessons.len();
    for l in lessons {
        crate::spec::teacher(&l.teacher, &l.scenario.senses).map_err(|e| format!("teacher {} on {}: {}", l.name, l.task, e))?;
    }
    let mut rng = Rng::new(spec.seed.wrapping_mul(1_000_003).wrapping_add(k as u64 * 7919 + 1));
    let threads = if spec.threads > 0 { spec.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
    let all_free: Vec<String> = spec.stages.iter().flat_map(|s| s.free.clone()).collect();
    let all_parts = parts_of(&units[0], &all_free)?;
    if all_parts.iter().any(|p| p.0 == "wiring") {
        return Err("the wiring cannot be learnt by imitation (it is not a number to follow a gradient); evolve it towards the task's fitness functions, or free only weights and regulation".into());
    }
    // memory and the LEDs seen are not learnt by imitation yet (a recurrent layer needs gradients through time;
    // the LEDs seen are not recorded with the samples)
    for u in units {
        if u.has_memory() {
            return Err("a module with memory (a recurrent layer) cannot be learnt by imitation yet; evolve it towards the task's fitness functions".into());
        }
        let g = graph::compile(u)?;
        if g.led0.is_some() || g.clk0.is_some() || g.rab0.is_some() {
            return Err("a network that reads the LEDs it sees, what drives a clock, or the board's intensities, cannot be learnt by imitation yet; evolve it towards the task's fitness functions".into());
        }
    }
    for (l, u) in units.iter().enumerate().skip(1) {
        if parts_of(u, &all_free)? != all_parts {
            return Err(format!("teacher {}: what learns from it has other free parts than for the first teacher", lessons[l].name));
        }
    }
    let start = current(&units[0], &all_parts)?;
    for u in units.iter().skip(1) {
        let other = current(u,&all_parts)?;
        if start.modules.iter().any(|(id,w)| other.modules[id].symmetry != w.symmetry) {
            return Err("teachers need matching symmetry for shared modules".into());
        }
    }
    let mut g = start.clone();
    if !spec.start_current {
        let first = parts_of(&units[0], &spec.stages[0].free)?;
        let mut part = Genome::default();
        for (kind, id) in &first {
            if kind == "module" {
                part.modules.insert(id.clone(), g.modules[id].clone());
            } else {
                part.regulation.insert(id.clone(), g.regulation[id].clone());
            }
        }
        randomise(&mut part, &spec.types, &spec.mul, &mut rng);
        g.modules.extend(part.modules);
        g.regulation.extend(part.regulation);
    }
    let mut outs: Vec<Vec<usize>> = Vec::new();
    for u in units {
        let cg = graph::compile(&apply(u, &g))?;
        let mut o: Vec<usize> = (0..4).filter(|&a| cg.actuators[a].is_some()).collect();
        if cg.deposit.is_some() { o.push(6); }
        if o.is_empty() {
            return Err("the target drives none of the robot's outputs (speed, turn, led, grip, deposit): nothing to imitate".into());
        }
        outs.push(o);
    }
    let vseeds: Vec<u64> = (901..901 + spec.validation.max(1) as u64).collect();
    let total_epochs: usize = spec.stages.iter().map(|s| s.generations).sum::<usize>() * spec.epochs;
    let slope_at = |e: usize| 1.0 + 4.0 * e as f64 / total_epochs.saturating_sub(1).max(1) as f64;
    let mut data: Vec<Vec<f32>> = vec![Vec::new(); nl];
    let mut trials_spent: u64 = 0;
    let mut first_success: Option<u64> = None;
    let mut it = 0usize;
    let mut epoch0 = 0usize;
    let mut iters_json = Vec::new();
    let vtrials: usize = lessons.iter().filter(|l| !l.cases.is_empty()).count() * vseeds.len();
    // the iteration kept: (validation successes, validation loss, genome, iteration, per teacher (successes, loss))
    #[allow(clippy::type_complexity)]
    let mut best: Option<(usize, f64, Genome, usize, Vec<(usize, f64)>)> = None;
    for (si, stage) in spec.stages.iter().enumerate() {
        let parts = parts_of(&units[0], &stage.free)?;
        for _gen in 0..stage.generations {
            let beta = 0.5f64.powi(it as i32);
            // record: the teacher drives (iteration 0), then the student with the teacher on a share beta of the ticks
            for (l, les) in lessons.iter().enumerate() {
                let seeds: Vec<u64> = (0..spec.trials).map(|_| 1 + rng.below(900) as u64).collect();
                let new = record(&les.scenario, &les.teacher, &apply(&units[l], &g), &outs[l], beta, spec.every, &seeds, &les.scenario.noise_standard, threads)?;
                trials_spent += seeds.len() as u64;
                data[l].extend(new);
            }
            // learn, from every teacher's samples at once
            let p = params(&g, &parts);
            let mut th = flatten(&g, &p);
            let mut ls = Vec::new();
            for (l, u) in units.iter().enumerate() {
                let (tg, tags) = graph::compile_train(&apply(u, &g), p.offsets.clone())?;
                ls.push(Learner::new(tg, tags, &outs[l], p.n)?);
            }
            let counts: Vec<usize> = ls.iter().zip(&data).map(|(l, d)| d.len() / l.row()).collect();
            let ntot: usize = counts.iter().sum();
            let weights: Vec<f64> = counts.iter().map(|&c| if c > 0 { ntot as f64 / (nl as f64 * c as f64) } else { 0.0 }).collect();
            let views: Vec<&[f32]> = data.iter().map(|d| d.as_slice()).collect();
            let loss = train_tied(&p.ties, &mut ls, &views, &weights, &mut th, spec.epochs, spec.lr, spec.batch, (slope_at(epoch0), slope_at(epoch0 + spec.epochs.saturating_sub(1))), threads, &mut rng);
            epoch0 += spec.epochs;
            unflatten(&mut g, &p, &th);
            // validate, teacher by teacher: its task's cases, and the loss on the student's own states
            let mut per: Vec<(usize, f64)> = Vec::new();
            let mut texts = Vec::new();
            for (l, les) in lessons.iter().enumerate() {
                let u = apply(&units[l], &g);
                let (succ, means) = if les.cases.is_empty() {
                    (0, Json::Null)
                } else {
                    let v = evaluate(std::slice::from_ref(&u), &les.scenario, &vseeds, &les.scenario.noise_standard, threads)?;
                    trials_spent += vseeds.len() as u64;
                    (v[0].iter().filter(|o| o.success).count(), case_means(&v[0], &les.cases))
                };
                let own = record(&les.scenario, &les.teacher, &u, &outs[l], 0.0, spec.every, &vseeds, &les.scenario.noise_standard, threads)?;
                trials_spent += vseeds.len() as u64;
                let vl = ls[l].mean_loss(&own, threads, 17);
                per.push((succ, vl));
                texts.push(if nl == 1 {
                    match &means {
                        Json::Obj(items) => items.iter().map(|(k, x)| format!("{}={}", k.rsplit(": ").next().unwrap_or(k), x.get("mean").and_then(|m| m.as_f64()).map_or("?".into(), |m| format!("{:.3}", m)))).collect::<Vec<_>>().join(" "),
                        _ => String::new(),
                    }
                } else {
                    format!("{} {}{:.4}", short(&les.name), if les.cases.is_empty() { String::new() } else { format!("{}/{} ", succ, vseeds.len()) }, vl)
                });
            }
            let vsucc: usize = per.iter().map(|x| x.0).sum();
            let vloss: f64 = per.iter().map(|x| x.1).sum::<f64>() / nl as f64;
            if first_success.is_none() && vsucc > 0 {
                first_success = Some(trials_spent);
            }
            let better = match &best {
                None => true,
                Some((s, l, _, _, _)) => vsucc > *s || (vsucc == *s && vloss < *l),
            };
            if better {
                best = Some((vsucc, vloss, g.clone(), it, per.clone()));
            }
            log(&format!(
                "{}\t{}\t{}\t{}/{}\t{:.4}\t{:.4}\t{}\t{}\t{:.1}\tsamples={} beta={} {}",
                k + 1,
                si + 1,
                it,
                vsucc,
                vtrials,
                loss,
                vloss,
                if vtrials == 0 { String::new() } else { format!("{}/{}", vsucc, vtrials) },
                trials_spent,
                t0.elapsed().as_secs_f64(),
                ntot,
                beta,
                texts.join(if nl == 1 { " " } else { "; " })
            ));
            iters_json.push(obj(vec![
                ("iteration", it.into()),
                ("stage", (si + 1).into()),
                ("beta", round(beta, 4)),
                ("samples", ntot.into()),
                ("train_loss", round(loss, 5)),
                ("validation_loss", round(vloss, 5)),
                ("validation_successes", vsucc.into()),
                ("per_teacher", Json::Arr(per.iter().zip(lessons).map(|(x, les)| obj(vec![("teacher", les.name.as_str().into()), ("successes", x.0.into()), ("loss", round(x.1, 5))])).collect())),
            ]));
            it += 1;
        }
    }
    let (vsucc, vloss, best_g, best_it, best_per) = best.ok_or("no iteration (every stage has 0 generations)")?;
    // the test, teacher by teacher: the best, the target as it was, the teacher itself (successes only where the teacher's
    // task has success bounds: without, every trial would count as one); and the imitation loss on the test trials, the
    // student driving and the teacher labelling what it would do
    let (mut test_ok, mut start_ok, mut teacher_ok) = (0usize, 0usize, 0usize);
    let mut test_losses: Vec<f64> = Vec::new();
    let p_best = params(&best_g, &all_parts);
    let mut runs = Vec::new();
    let mut per_json = Vec::new();
    let mut first_cases = (Json::Null, Json::Null, Json::Null);
    for (l, les) in lessons.iter().enumerate() {
        let nz = &les.scenario.noise_standard;
        let t = evaluate(std::slice::from_ref(&apply(&units[l], &best_g)), &les.scenario, &spec.test_seeds, nz, threads)?;
        let t_start = evaluate(std::slice::from_ref(&apply(&units[l], &start)), &les.scenario, &spec.test_seeds, nz, threads)?;
        let tt = evaluate_ctrls(&[crate::spec::teacher(&les.teacher, &les.scenario.senses)?], &les.scenario, &spec.test_seeds, nz, threads)?;
        let bounded = !les.cases.is_empty();
        let c = |o: &[shoal_sim::run::Outcome]| o.iter().filter(|x| x.success).count();
        let (a, b, d) = (c(&t[0]), c(&t_start[0]), c(&tt[0]));
        if bounded {
            test_ok += a;
            start_ok += b;
            teacher_ok += d;
        }
        let ub_l = apply(&units[l], &best_g);
        let own = record(&les.scenario, &les.teacher, &ub_l, &outs[l], 0.0, spec.every, &spec.test_seeds, nz, threads)?;
        let (tg, tags) = graph::compile_train(&ub_l, p_best.offsets.clone())?;
        let tl = Learner::new(tg, tags, &outs[l], p_best.n)?.mean_loss(&own, threads, 29);
        test_losses.push(tl);
        let sx = |n: usize| if bounded { Json::from(n) } else { Json::Null };
        runs.extend(runs_json(&t[0], &les.cases, &les.name));
        if l == 0 {
            first_cases = (case_means(&t[0], &les.cases), case_means(&t_start[0], &les.cases), case_means(&tt[0], &les.cases));
        }
        let trials = spec.test_seeds.len();
        per_json.push(obj(vec![
            ("teacher", les.name.as_str().into()),
            ("task", les.task.as_str().into()),
            ("bounded", bounded.into()),
            ("test", obj(vec![("successes", sx(a)), ("trials", trials.into()), ("loss", round(tl, 5)), ("cases", case_means(&t[0], &les.cases))])),
            ("start_test", obj(vec![("successes", sx(b)), ("trials", trials.into()), ("cases", case_means(&t_start[0], &les.cases))])),
            ("teacher_test", obj(vec![("successes", sx(d)), ("trials", trials.into()), ("cases", case_means(&tt[0], &les.cases))])),
            ("validation", obj(vec![("successes", best_per[l].0.into()), ("loss", round(best_per[l].1, 5))])),
        ]));
    }
    let trials = spec.test_seeds.len() * lessons.iter().filter(|l| !l.cases.is_empty()).count();
    let test_loss = test_losses.iter().sum::<f64>() / nl as f64;
    let one = |x: Json| if nl == 1 { x } else { Json::Null };
    let ub = apply(&units[0], &best_g);
    let fp = graph::fingerprint(&graph::compile(&ub)?);
    let reg_parts: Vec<(String, String)> = match &units[0] {
        Unit::Super { spec: s, .. } => s.regulation.iter().map(|r| ("regulation".to_string(), r.id.clone())).collect(),
        _ => vec![],
    };
    let all_reg = current(&ub, &reg_parts)?;
    let json = obj(vec![
        ("run", (k + 1).into()),
        ("objective", "teacher".into()),
        ("generations", it.into()),
        ("stopped_by", "iterations".into()),
        ("trials_spent", trials_spent.into()),
        ("trials_to_first_success", first_success.map_or(Json::Null, |x| x.into())),
        ("validation", obj(vec![("successes", vsucc.into()), ("trials", vtrials.into()), ("loss", round(vloss, 5))])),
        ("test", obj(vec![("successes", test_ok.into()), ("trials", trials.into()), ("loss", round(test_loss, 5)), ("cases", one(first_cases.0))])),
        ("start_test", obj(vec![("successes", start_ok.into()), ("trials", trials.into()), ("cases", one(first_cases.1))])),
        ("teacher_test", obj(vec![("successes", teacher_ok.into()), ("trials", trials.into()), ("cases", one(first_cases.2))])),
        ("teachers", Json::Arr(per_json)),
        ("test_runs", Json::Arr(runs)),
        ("fingerprint", fp.into()),
        ("seconds", round(t0.elapsed().as_secs_f64(), 1)),
        ("genome", best_g.to_json()),
        ("regulation_all", Json::Obj(all_reg.regulation.iter().map(|(k, r)| (k.clone(), r.to_json())).collect())),
        (
            "imitation",
            obj(vec![
                ("chosen_iteration", best_it.into()),
                ("every", (spec.every as usize).into()),
                ("epochs", spec.epochs.into()),
                ("lr", spec.lr.into()),
                ("batch", spec.batch.into()),
                ("outputs", Json::Arr(outs[0].iter().map(|&a| Json::from(if a == 6 { "deposit" } else { graph::ACTUATOR_NAMES[a] })).collect())),
                ("teachers_weighted_alike", true.into()),
                ("iterations", Json::Arr(iters_json)),
            ]),
        ),
    ]);
    let _ = evolve::rank;
    Ok(RunResult { best: best_g, json })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Default as D, End, Member, ModuleSpec, ModuleW, Port, Reads, RegW, SuperSpec, SuperW, Target};
    use crate::spec::RegNet;

    fn port(n: &str, t: &str) -> Port {
        Port { name: n.into(), typ: t.into() }
    }

    /// Two modules (smooth activations) meeting at out.speed and out.turn under a softmax at temperature 0.5, both
    /// switched by one regulation network with a sigmoid hidden neuron and sigmoid switches, one on a module, one on an
    /// output, one with a persistence: every kind of operation, all smooth (so that finite differences apply).
    fn unit(rng: &mut Rng) -> Unit {
        let mk = |rng: &mut Rng, acts: (Act, Act)| {
            let spec = ModuleSpec {
                symmetry: None,
                inputs: vec![port("x", "level"), port("y", "level")],
                layers: vec![(3, acts.0)],
                outputs: vec![(port("speed", "motor"), acts.1), (port("turn", "motor"), acts.1)],
                recurrent: vec![false],
                neuron_acts: vec![],
            };
            let mut w = ModuleW::zeros(&spec);
            for n in w.layers.iter_mut().flatten().chain(w.outputs.iter_mut()) {
                n.bias = 0.3 * rng.normal();
                n.w.iter_mut().chain(n.w_in.iter_mut()).for_each(|x| *x = 0.7 * rng.normal());
            }
            Unit::Module { reference: "module/m@v1".into(), spec, w, weights_from: None }
        };
        let members = vec![mk(rng, (Act::Tanh, Act::Linear)), mk(rng, (Act::Sigmoid, Act::Tanh))];
        let e = |s: &str| End::parse(s).unwrap();
        let spec = SuperSpec {
            private_inputs: vec![], private_outputs: vec![],
            ranges: Default::default(),
            inputs: vec![
                (port("a", "level"), Reads::Source { src: 10, scale: 1.0, offset: 0.0 }),
                (port("b", "level"), Reads::Source { src: 2, scale: 2.0, offset: -0.1 }),
            ],
            outputs: vec![port("speed", "motor"), port("turn", "motor")],
            members: vec![Member { id: "p".into(), reference: "module/m@v1".into(), default: D::On, raw: false }, Member { id: "q".into(), reference: "module/m@v1".into(), default: D::Random, raw: false }],
            wiring: vec![
                (e("in.a"), e("p.x")),
                (e("in.b"), e("p.y")),
                (e("in.b"), e("q.x")),
                (e("in.a"), e("q.y")),
                (e("p.speed"), e("out.speed")),
                (e("q.speed"), e("out.speed")),
                (e("p.turn"), e("out.turn")),
                (e("q.turn"), e("out.turn")),
            ],
            delayed: vec![],
            regulation: vec![RegNet {
                id: "r".into(),
                reads: Some(vec!["in.a".into(), "in.b".into()]),
                hidden: 1,
                targets: vec![
                    Target { member: "p".into(), output: None, persistence: 0.3, most: 1.0, ends: false },
                    Target { member: "q".into(), output: Some("turn".into()), persistence: 0.0, most: 1.0, ends: false },
                ],
            }],
            rule: Rule::Softmax(0.5),
            shares: false,
        };
        let mut rw = RegW { reads: vec!["in.a".into(), "in.b".into()], hidden: vec![NeuronW::zero(Act::Sigmoid, 2, 0)], switches: vec![NeuronW::zero(Act::Sigmoid, 1, 2), NeuronW::zero(Act::Sigmoid, 1, 2)], rec: vec![] };
        for n in rw.hidden.iter_mut().chain(rw.switches.iter_mut()) {
            n.bias = 0.5 * rng.normal();
            n.w.iter_mut().chain(n.w_in.iter_mut()).for_each(|x| *x = rng.normal());
        }
        let mut w = SuperW::default();
        w.regulation.insert("r".into(), rw);
        Unit::Super { reference: "supermodule/t@v1".into(), spec, w, weights_from: None, members }
    }

    fn parts() -> Vec<(String, String)> {
        vec![("module".into(), "p".into()), ("module".into(), "q".into()), ("regulation".into(), "r".into())]
    }

    #[test]
    fn the_trainable_network_computes_what_runs() {
        let mut rng = Rng::new(11);
        let mut u = unit(&mut rng);
        // some weights at exactly 0: the trainable network keeps their links, the running one drops them
        if let Unit::Super { members, .. } = &mut u {
            if let Unit::Module { w, .. } = &mut members[0] {
                w.outputs[0].w[1] = 0.0;
                w.layers[0][2].w_in.clear();
            }
        }
        let g = current(&u, &parts()).unwrap();
        let p = params(&g, &parts());
        let run = graph::compile(&u).unwrap();
        let (tr, tags) = graph::compile_train(&u, p.offsets.clone()).unwrap();
        assert_eq!(run.len, tr.len);
        assert!(tr.n_links() > run.n_links(), "zero links kept");
        assert_eq!(tags.len(), 3 + 2 + 3 + 2 + 1 + 2, "every free neuron and switch tagged");
        for trial in 0..50 {
            let mut v1 = vec![0.0; run.len];
            let mut r1 = Rng::new(trial);
            run.start_values(&mut v1, &mut r1);
            for i in 0..N_SRC {
                v1[run.src0 + i] = rng.normal();
            }
            let mut v2 = v1.clone();
            let mut r2 = r1.clone();
            run.compute(&mut v1, &mut r1);
            tr.compute(&mut v2, &mut r2);
            for k in 0..4 {
                if let Some(s) = run.actuators[k] {
                    assert_eq!(v1[s as usize], v2[s as usize]);
                }
            }
        }
        // flatten / unflatten round trip, and set_params writes the same numbers the compiler put in
        let th = flatten(&g, &p);
        assert_eq!(th.len(), p.n);
        let mut g2 = g.clone();
        unflatten(&mut g2, &p, &th.iter().map(|x| x + 1.0).collect::<Vec<_>>());
        unflatten(&mut g2, &p, &th);
        assert_eq!(g2, g);
        let mut tr2 = tr.clone();
        set_params(&mut tr2, &tags, &th);
        assert_eq!(format!("{:?}", tr2), format!("{:?}", tr));
    }

    #[test]
    fn adam_updates_both_sides_and_holds_fixed_zeroes() {
        let mut rng = Rng::new(97);
        let u = unit(&mut rng);
        let g = current(&u, &parts()).unwrap();
        let p = params(&g, &parts());
        let (tr, tags) = graph::compile_train(&u, p.offsets.clone()).unwrap();
        let l = Learner::new(tr, tags, &[0, 1], p.n).unwrap();
        let mut th = flatten(&g, &p);
        let mut ties = p.ties.clone();
        ties.slots[0] = (1, -1.);
        ties.slots[1] = (0, -1.);
        ties.slots[2] = (2, -1.);
        let before = th[0];
        let rows: Vec<f32> = (0..(12*l.row())).map(|_| rng.f64() as f32).collect();
        let loss = train_tied(&ties, &mut [l], &[&rows], &[1.], &mut th, 3, 0.01, 4, (1.,1.), 2, &mut rng);
        assert!(loss.is_finite());
        assert_ne!(before, th[0]);
        assert_eq!(th[0], -th[1]);
        assert_eq!(th[2], 0.);
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(3);
        let u = unit(&mut rng);
        let g = current(&u, &parts()).unwrap();
        let p = params(&g, &parts());
        let th0 = flatten(&g, &p);
        let (tr, tags) = graph::compile_train(&u, p.offsets.clone()).unwrap();
        let mut l = Learner::new(tr, tags, &[0, 1], p.n).unwrap();
        // samples: random sources, the coin of q's random default on (1, sign 1) or off (0, -1), p's previous level,
        // random targets
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for k in 0..6 {
            let mut r: Vec<f32> = (0..N_SRC).map(|_| rng.normal() as f32).collect();
            let c = (k % 2) as f32;
            r.extend([c, 2.0 * c - 1.0]);
            r.push(rng.f64() as f32);
            r.extend([(rng.f64() * 1.6 - 0.8) as f32, (rng.f64() * 1.6 - 0.8) as f32]);
            assert_eq!(r.len(), l.row());
            rows.push(r);
        }
        let loss_at = |l: &mut Learner, th: &[f64]| -> f64 {
            set_params(&mut l.g, &l.tags.clone(), th);
            let mut b = l.bufs();
            let mut r = Rng::new(1);
            let mut loss = 0.0;
            for row in &rows {
                loss += l.sample(row, 1.0, &mut b, &mut [], 1.0, &mut r, false);
            }
            loss
        };
        set_params(&mut l.g, &l.tags.clone(), &th0);
        let mut b = l.bufs();
        let mut grad = vec![0.0; p.n];
        let mut r = Rng::new(1);
        for row in &rows {
            l.sample(row, 1.0, &mut b, &mut grad, 1.0, &mut r, true);
        }
        let mut worst: f64 = 0.0;
        let mut checked = 0;
        for i in 0..p.n {
            let h = 1e-6;
            let mut a = th0.clone();
            a[i] += h;
            let mut b = th0.clone();
            b[i] -= h;
            let fd = (loss_at(&mut l, &a) - loss_at(&mut l, &b)) / (2.0 * h);
            let err = (fd - grad[i]).abs() / (1e-6 + fd.abs().max(grad[i].abs()));
            if fd.abs() > 1e-7 || grad[i].abs() > 1e-7 {
                checked += 1;
                worst = worst.max(if fd.abs().max(grad[i].abs()) < 1e-5 { 0.0 } else { err });
            }
        }
        assert!(checked > p.n / 2, "{} of {} parameters with a gradient", checked, p.n);
        assert!(worst < 1e-4, "worst relative error {}", worst);
    }

    #[test]
    fn a_multiply_neuron_learns_by_the_product_rule() {
        // led = 2 + (0.5 random) (-1.5 random2) (2 light): the gradients over its inputs, its weights and its bias
        // against finite differences
        let spec = ModuleSpec::from_json(&Json::parse(r#"{"inputs": [{"name": "random"}, {"name": "random2"}, {"name": "light"}],
            "layers": [], "outputs": [{"name": "led", "activation": "multiply"}]}"#).unwrap()).unwrap();
        let w = ModuleW::from_json(&spec, &Json::parse(r#"{"layers": [], "outputs": [{"bias": 2, "act": "multiply", "w_in": [0.5, -1.5, 2]}]}"#).unwrap()).unwrap();
        let u = Unit::Module { reference: "module/m@v1".into(), spec, w, weights_from: None };
        let g = graph::compile(&u).unwrap();
        let k = g.ops.iter().position(|o| matches!(o, Op::Neuron { act: Act::Multiply, .. })).unwrap();
        let out = g.actuators[2].unwrap() as usize;
        let ins = [g.src0 + 1, g.src0 + 29, g.src0 + 10];
        let x0 = [0.3, -0.7, 0.9];
        let forward = |g: &Graph, x: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut v = vec![0.0; g.len];
            let mut rng = Rng::new(1);
            g.start_values(&mut v, &mut rng);
            for (s, &a) in ins.iter().zip(x) {
                v[*s] = a;
            }
            let mut pre = vec![0.0; g.ops.len()];
            g.compute_with(&mut v, &mut rng, Some(&mut pre));
            (v, pre)
        };
        let (v, pre) = forward(&g, &x0);
        let nl = if let Op::Neuron { links, .. } = &g.ops[k] { links.len() } else { 0 };
        assert_eq!(nl, 3);
        let mut tag_of = vec![None; g.ops.len()];
        tag_of[k] = Some((0u32, nl as u32));
        let mut dv = vec![0.0; g.len];
        dv[out] = 1.0;
        let mut grad = vec![0.0; 1 + nl];
        backward(&g, &tag_of, &v, &pre, &mut dv, &mut grad, 1.0);
        let h = 1e-6;
        for (j, s) in ins.iter().enumerate() {
            let (mut a, mut b) = (x0, x0);
            a[j] += h;
            b[j] -= h;
            let fd = (forward(&g, &a).0[out] - forward(&g, &b).0[out]) / (2.0 * h);
            assert!((fd - dv[*s]).abs() < 1e-6, "input {}: {} against {}", j, dv[*s], fd);
        }
        for p in 0..=nl {
            let shift = |d: f64| -> Graph {
                let mut g2 = g.clone();
                if let Op::Neuron { bias, links, .. } = &mut g2.ops[k] {
                    if p == 0 {
                        *bias += d;
                    } else {
                        links[p - 1].1 += d;
                    }
                }
                g2
            };
            let fd = (forward(&shift(h), &x0).0[out] - forward(&shift(-h), &x0).0[out]) / (2.0 * h);
            assert!((fd - grad[p]).abs() < 1e-6, "parameter {}: {} against {}", p, grad[p], fd);
        }
    }

    #[test]
    fn straight_through_on_off_and_argmax() {
        // a step forward; backward the steep sigmoid's derivative, steeper with the slope
        assert_eq!(Act::Step.f(0.2), 1.0);
        assert!((dact(Act::Step, 0.0, 1.0) - 0.25).abs() < 1e-12);
        assert!((dact(Act::Step, 0.0, 5.0) - 1.25).abs() < 1e-12);
        assert!(dact(Act::Step, 1.0, 5.0) < dact(Act::Step, 1.0, 1.0));
        // argmax: the value of the winner passes exactly; the loser's signal and level still learn
        let v = vec![1.0, 1.0, 2.0, 0.0, 0.5, -3.0, 0.0];
        // parts: (value 2, level 0, signal 4) and (value 5, level 1, signal 6)
        let parts = [Part { value: 2, level: 0, signal: 4 }, Part { value: 5, level: 1, signal: 6 }];
        assert_eq!(graph::mix(&v, &parts, Rule::Softmax(0.0)), 2.0);
        let mut dv = vec![0.0; 7];
        mix_back(&v, &mut dv, &parts, Rule::Softmax(0.0), 1.0, 10.0);
        assert_eq!(dv[2], 1.0, "the winner's value");
        assert_eq!(dv[5], 0.0, "the loser's value does not reach the output");
        assert!(dv[6] < 0.0 && dv[6] > -1.0, "raising the loser's signal would pull the output toward -3: {}", dv[6]);
        // nothing on: the output is 0, a level that turns on brings its value
        let v = vec![0.0, 0.0, 2.0, 0.0, 0.5, -3.0, 0.0];
        assert_eq!(graph::mix(&v, &parts, Rule::Softmax(0.0)), 0.0);
        let mut dv = vec![0.0; 7];
        mix_back(&v, &mut dv, &parts, Rule::Softmax(0.0), 1.0, 10.0);
        assert_eq!((dv[0], dv[1]), (2.0, -3.0));
    }

    #[test]
    fn learning_reduces_the_loss_with_on_off_switches() {
        // a regulation network of on/off neurons must learn to switch q on when in.a > 0.5 (p gives -0.5, q 0.8)
        let mut rng = Rng::new(9);
        let mut u = unit(&mut rng);
        if let Unit::Super { w, spec, .. } = &mut u {
            spec.rule = Rule::Softmax(0.0);
            spec.regulation[0].targets = vec![Target { member: "q".into(), output: None, persistence: 0.0, most: 1.0, ends: false }];
            spec.members[1].default = D::Off;
            let r = w.regulation.get_mut("r").unwrap();
            r.hidden[0].act = Act::Step;
            r.switches = vec![NeuronW { bias: -1.0, act: Act::Step, w: vec![0.0], w_in: vec![0.0, 0.0], scale: 1.0 }];
        }
        let free = vec![("regulation".to_string(), "r".to_string())];
        let g = current(&u, &free).unwrap();
        let p = params(&g, &free);
        let mut th = flatten(&g, &p);
        let (tr, tags) = graph::compile_train(&u, p.offsets.clone()).unwrap();
        // the modules' outputs as they are: targets are what p or q gives, by the rule
        let run = graph::compile(&u).unwrap();
        let mut rows: Vec<f32> = Vec::new();
        let mut l = Learner::new(tr, tags, &[0], p.n).unwrap();
        let mut want_q = 0;
        for _ in 0..400 {
            let mut src: Vec<f64> = (0..N_SRC).map(|_| rng.normal() * 0.5).collect();
            src[10] = rng.f64();
            // what p and q say alone
            let out_of = |on_q: bool| {
                let mut v = vec![0.0; run.len];
                let mut r = Rng::new(1);
                run.start_values(&mut v, &mut r);
                v[run.src0..run.src0 + N_SRC].copy_from_slice(&src);
                let mut uu = u.clone();
                if let Unit::Super { spec, .. } = &mut uu {
                    spec.regulation.clear();
                    spec.members[0].default = if on_q { D::Off } else { D::On };
                    spec.members[1].default = if on_q { D::On } else { D::Off };
                }
                let gg = graph::compile(&uu).unwrap();
                let mut v2 = vec![0.0; gg.len];
                gg.start_values(&mut v2, &mut r);
                v2[gg.src0..gg.src0 + N_SRC].copy_from_slice(&src);
                gg.compute(&mut v2, &mut r);
                v2[gg.actuators[0].unwrap() as usize].tanh()
            };
            let q_on = src[10] > 0.5;
            want_q += q_on as usize;
            let t = out_of(q_on);
            rows.extend(src.iter().map(|&x| x as f32));
            rows.extend([0.0f32, -1.0]); // q's draw slots (default off: no coin is drawn; kept for the layout)
            rows.push(t as f32);
        }
        // the layout: q is off by default, so no draws; p has no persistence now: the state is the sources alone
        let row = l.row();
        let rows: Vec<f32> = rows.chunks(N_SRC + 3).flat_map(|r| r[..N_SRC].iter().copied().chain(std::iter::once(r[N_SRC + 2]))).collect();
        assert_eq!(row, N_SRC + 1);
        let before = l.mean_loss(&rows, 1, 1);
        let after = l.train(&mut th, &rows, 60, 0.03, 32, (1.0, 5.0), 2, &mut rng);
        let after2 = l.mean_loss(&rows, 1, 1);
        assert!(want_q > 100 && want_q < 300);
        assert!(after2 < before * 0.5, "loss {} -> {} ({})", before, after2, after);
    }
}

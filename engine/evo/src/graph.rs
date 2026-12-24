//! A module or supermodule compiled to one flat network per robot, run by the simulator (shoal_sim::controller::Policy).
//! The robot's value buffer: first the values shown in traces (each module's level: 1 on, 0 off), then the 35
//! sensor values of the simulator (shoal_sim::net::SOURCES, filled by `Net::sense`), then one value per operation.
//! Operations run in order at each tick; nothing is read before it is computed in the same tick (no memory),
//! except a switch's own level when its persistence is above 0, and the values of the previous tick of a
//! regulation network's hidden layer, read by its hidden neurons that have recurrent weights (`rec`).
//! Regulation: a regulation network of a supermodule reads the supermodule's inputs and its modules' outputs and
//! sends one switch per target (a module, all its outputs at once, or one output). A switch's signal r = bias +
//! weighted sum (a module that is random by default adds ±1, drawn per robot at each trial); its level L = its
//! activation of r, kept in [0, 1] (on/off: 1 when r > 0). As created (no weights), a network inhibits: every
//! switch's bias is -1. A module no network switches keeps its default level (on 1, off 0, random 0 or 1 drawn per
//! robot at each trial) and a signal of 0. A switch on one output multiplies the module's level by its own and
//! adds its signal to the module's. Where several outputs meet at an input (of a module or of the supermodule),
//! the switched-off ones (L = 0) leave the competition and the others are weighed by a softmax of their signals at
//! the supermodule's temperature (the strongest wins when it is low), times their level. An input fed by nothing
//! reads 0. The supermodule's outputs named speed, turn, led and grip drive the robot as follows: speed = vmax
//! tanh(y), turn = wmax tanh(y), led = round(1.5 + 1.5 tanh(y)), grip = y > 0; an LED no output drives is off.
//! A code module (spec.rs) is one operation, `Op::Code`: at each tick its inputs are written into its program's
//! variables, the program runs one tick (its machines, as the simulator runs a hand-written controller, with the
//! robot's senses and neighbours), and its outputs are read in the network's units, so that they meet, mix and are
//! switched as any module's: speed and turn atanh(speed / vmax), atanh(turn / wmax), led atanh((led - 1.5) / 1.5),
//! grip +1 or -1, msg and msg_outK atanh of what it sends, a variable as it is (atanh of ±1 or beyond: ±20, whose
//! tanh is ±1 exactly). The program's state (each machine's state and the time it entered it, its variables,
//! actions, what it sends, its random walk) is kept in the robot's values (Controller::mind_write). Regulation
//! switches its outputs; the program runs on whatever its level (as a network module is computed whatever its
//! level). It has no numbers to learn: imitation records its outputs with each sample and leaves them as they are.

use crate::spec::{CodeOut, Default, End, ModuleSpec, ModuleW, NeuronW, Reads, RegW, Rule, SuperSpec, SuperW, Unit};
use std::sync::Arc;
use shoal_sim::controller::{Controller, Policy};
use shoal_sim::json::Json;
use shoal_sim::expr::{NbRec, Senses};
use shoal_sim::net::{PHEROMONE_UNIT_START, PHEROMONE_UNIT_SOURCES, PHEROMONE_START, PHEROMONE_SOURCES, multiply_sum, source_name, Act, Net, N_CLK, N_LED, N_MSG, N_RAB, N_SRC, SOURCES};
use shoal_sim::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub value: u32,
    pub level: u32,
    pub signal: u32,
}

#[derive(Clone, Debug)]
pub enum Op {
    /// v = a x + b
    Affine { out: u32, src: u32, a: f64, b: f64 },
    /// v = scale act(bias + sum w x) (a random neuron: 1 with probability logistic(.), else 0)
    Neuron { out: u32, bias: f64, act: Act, links: Vec<(u32, f64)>, scale: f64 },
    /// v = bias + sum w x (a switch's signal, unbounded)
    Sum { out: u32, bias: f64, links: Vec<(u32, f64)> },
    /// v = p v + (1 - p) clamp(act(x), 0, most) (a switch's level)
    Level { out: u32, src: u32, act: Act, p: f64, init: u32, most: f64, ends: bool },
    Mul { out: u32, a: u32, b: u32 },
    Add { out: u32, a: u32, b: u32 },
    /// where outputs meet: see the module's documentation
    Mix { out: u32, parts: Vec<Part>, rule: Rule },
    /// a code module (see the module's documentation): program `code` of `Graph::codes`, its state in `len` values from
    /// `base`, its inputs (index in its variables, value read) and outputs (what, value written)
    Code { code: u32, base: u32, len: u32, ins: Vec<(u32, u32)>, outs: Vec<(CodeOut, u32)> },
}

/// A code module's program, with its reference and its source (for the fingerprint and for checking it in a scenario).
#[derive(Clone, Debug)]
pub struct Code {
    pub program: Arc<Controller>,
    pub reference: String,
    pub source: Json,
}

/// atanh, with ±1 and beyond at ±20 (tanh(±20) is ±1 exactly in f64): a code module's actions in the network's units.
#[inline]
fn units(x: f64) -> f64 {
    if !x.is_finite() {
        0.0
    } else if x >= 1.0 {
        20.0
    } else if x <= -1.0 {
        -20.0
    } else {
        x.atanh()
    }
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub len: usize,
    /// index of the first sensor value
    pub src0: usize,
    pub consts: Vec<(u32, f64)>,
    /// per robot at each trial: a coin (0 or 1) and its sign (-1 or 1)
    pub draws: Vec<(u32, u32)>,
    pub ops: Vec<Op>,
    /// (name, slot) of the values shown in traces (copied to the first slots after each tick)
    pub shown: Vec<(String, u32)>,
    /// slot of the value driving speed, turn, led, grip
    pub actuators: [Option<u32>; 4],
    /// Local messages: the first of the N_MSG values read of the messages received (net::MSG_SOURCES),
    /// allocated only when the network reads one of them; the slot of the output `msg` (what the robot sends:
    /// tanh of it), None when it sends nothing. A network with neither is laid out, and fingerprinted, in the same way.
    pub msg0: Option<u32>,
    pub radio: Option<u32>,
    /// LEDs seen: the first of the N_LED values (net::LED_SOURCES), allocated only when the network reads one
    /// of them; a network without them is laid out and fingerprinted in the same way.
    pub led0: Option<u32>,
    /// What drives a clock: the first of the N_CLK values (net::CLOCK_SOURCES), allocated only when the
    /// network reads one of them; a network without them is fingerprinted in the same way.
    pub clk0: Option<u32>,
    /// The board's intensities: the first of the N_RAB values (net::RAB_SOURCES), allocated only when the
    /// network reads one of them; and the slots of the outputs `msg_out0`... `msg_out7`, what each emitter
    /// sends (tanh of it), when the network drives them one by one. A network with none of them is laid out,
    /// and fingerprinted in the same way.
    pub rab0: Option<u32>,
    pub pheromone0: Option<u32>,
    pub pheromone_unit0: Option<u32>,
    pub deposit: Option<u32>,
    pub emit: [Option<u32>; 8],
    /// (name, slot) of each module's outputs ("n.size", "a/c.charge"), shown in traces after the levels.
    /// Copied after the network's own values (the buffer is longer by as many), so that the network, its
    /// layout and its fingerprint stay the same.
    pub shown_out: Vec<(String, u32)>,
    /// the programs of its code modules; empty for a network without them
    pub codes: Vec<Code>,
    /// orders are shares of their maximum, limited by the body (SuperSpec::shares)
    pub shares: bool,
}

/// The output that sends a local message (not an actuator: the world reads it after each tick).
pub const RADIO_NAME: &str = "msg";

pub const ACTUATOR_NAMES: [&str; 4] = ["speed", "turn", "led", "grip"];

/// The version of the rules by which a compiled network runs (part of the fingerprint, so that cached traces are
/// redone when they change). 2: an LED no output drives is off.
pub const RULES: &str = "shoal-engine rules 2";

#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Graph {
    pub fn start_values(&self, v: &mut [f64], rng: &mut Rng) {
        for &(k, c) in &self.consts {
            v[k as usize] = c;
        }
        for &(coin, sign) in &self.draws {
            let c = if rng.f64() < 0.5 { 1.0 } else { 0.0 };
            v[coin as usize] = c;
            v[sign as usize] = 2.0 * c - 1.0;
        }
        for op in &self.ops {
            if let Op::Level { out, init, .. } = op {
                v[*out as usize] = v[*init as usize];
            }
        }
        self.show(v);
    }

    fn show(&self, v: &mut [f64]) {
        for (k, (_, s)) in self.shown.iter().enumerate() {
            v[k] = v[*s as usize];
        }
    }

    /// One tick, the sensor values already in place. Code modules do not run (no senses): their outputs keep their
    /// values (imitation's learning puts back those recorded); see `compute_in`.
    pub fn compute(&self, v: &mut [f64], rng: &mut Rng) {
        self.run_ops(v, rng, None, None)
    }

    /// `compute`, keeping each neuron's and level's input (before its activation) in `pre` (by operation), for
    /// learning (imitation): one code for running and learning.
    pub fn compute_with(&self, v: &mut [f64], rng: &mut Rng, pre: Option<&mut [f64]>) {
        self.run_ops(v, rng, pre, None)
    }

    /// One tick of a robot in the world: as `compute`, code modules running with its senses and neighbours.
    pub fn compute_in(&self, v: &mut [f64], rng: &mut Rng, s: &Senses, nbs: &[NbRec]) {
        self.run_ops(v, rng, None, Some((s, nbs)))
    }

    /// The code modules' programs started (their variables' first values, their initial states entered), once per
    /// robot at the start of a trial, after `start_values`; their outputs then as their first actions set them.
    pub fn start_codes(&self, v: &mut [f64], s: &Senses, rng: &mut Rng) {
        let mut order = Vec::new();
        for op in &self.ops {
            if let Op::Code { code, base, len, ins, outs } = op {
                let c = &self.codes[*code as usize].program;
                let mut m = c.new_mind();
                // its inputs keep their declared values until the first tick writes what they read
                let _ = ins;
                c.start(&mut m, s, &[], &[], rng, s.true_heading, &mut order);
                c.mind_write(&m, &mut v[*base as usize..(*base + *len) as usize]);
                self.code_outputs(&m, outs, v, s);
            }
        }
    }

    #[inline]
    fn code_outputs(&self, m: &shoal_sim::controller::Mind, outs: &[(CodeOut, u32)], v: &mut [f64], s: &Senses) {
        for &(what, slot) in outs {
            v[slot as usize] = match what {
                CodeOut::Act(0) if self.shares => m.acts[0] / s.vmax,
                CodeOut::Act(1) if self.shares => m.acts[1] / s.wmax,
                CodeOut::Act(3) if self.shares => f64::from(m.acts[3] >= 0.5),
                CodeOut::Act(k) if self.shares => m.acts[k],
                CodeOut::Tx(k) if self.shares => if m.tx[k].is_finite() { m.tx[k] } else { 0.0 },
                CodeOut::Act(0) => units(m.acts[0] / s.vmax),
                CodeOut::Act(1) => units(m.acts[1] / s.wmax),
                CodeOut::Act(2) => units((m.acts[2] - 1.5) / 1.5),
                CodeOut::Act(6) => units(m.acts[6].clamp(0.0, 1.0)),
                CodeOut::Act(_) => {
                    if m.acts[3] >= 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                CodeOut::Tx(k) => units(m.tx[k]),
                CodeOut::Var(k) => {
                    let x = m.vars[k];
                    if x.is_finite() {
                        x
                    } else {
                        0.0
                    }
                }
            };
        }
    }

    fn run_ops(&self, v: &mut [f64], rng: &mut Rng, mut pre: Option<&mut [f64]>, ctx: Option<(&Senses, &[NbRec])>) {
        for (k, op) in self.ops.iter().enumerate() {
            match op {
                Op::Affine { out, src, a, b } => v[*out as usize] = a * v[*src as usize] + b,
                Op::Neuron { out, bias, act, links, scale } => {
                    // a multiply neuron: its bias plus the product of its weighted inputs
                    let mut x = if *act == Act::Multiply {
                        multiply_sum(*bias, links, v)
                    } else {
                        let mut x = *bias;
                        for &(i, w) in links {
                            x += w * v[i as usize];
                        }
                        x
                    };
                    if let Some(p) = pre.as_deref_mut() {
                        p[k] = x;
                    }
                    // an accumulator adds its value of the tick before (its own slot, not yet overwritten this tick)
                    if *act == Act::Accumulate {
                        x += v[*out as usize];
                    }
                    let y = if *act == Act::Random {
                        if rng.f64() < logistic(x) {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        act.f(x)
                    };
                    let y = if *scale != 1.0 { y * scale } else { y };
                    v[*out as usize] = if y.is_finite() { y } else { 0.0 };
                }
                Op::Sum { out, bias, links } => {
                    let mut x = *bias;
                    for &(i, w) in links {
                        x += w * v[i as usize];
                    }
                    v[*out as usize] = if x.is_finite() { x } else { 0.0 };
                }
                Op::Level { out, src, act, p, most, ends, .. } => {
                    let x = v[*src as usize];
                    if let Some(q) = pre.as_deref_mut() {
                        q[k] = x;
                    }
                    let l = if *act == Act::Random {
                        if rng.f64() < logistic(x) {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        let y = act.f(x);
                        if y.is_finite() {
                            let y = y.clamp(0.0, *most);
                            if *ends && y < 1e-3 {
                                0.0
                            } else if *ends && (y - 1.0).abs() < 1e-3 {
                                1.0
                            } else {
                                y
                            }
                        } else {
                            0.0
                        }
                    };
                    let o = *out as usize;
                    v[o] = if *p > 0.0 { p * v[o] + (1.0 - p) * l } else { l };
                }
                Op::Mul { out, a, b } => v[*out as usize] = v[*a as usize] * v[*b as usize],
                Op::Add { out, a, b } => v[*out as usize] = v[*a as usize] + v[*b as usize],
                Op::Mix { out, parts, rule } => v[*out as usize] = mix(v, parts, *rule),
                Op::Code { code, base, len, ins, outs } => {
                    if let Some((s, nbs)) = ctx {
                        let c = &self.codes[*code as usize].program;
                        let (b, l) = (*base as usize, *len as usize);
                        SCRATCH.with_borrow_mut(|(m, order)| {
                            let m = m.get_or_insert_with(|| c.new_mind());
                            c.mind_load(&v[b..b + l], m);
                            for &(var, slot) in ins {
                                m.vars[var as usize] = v[slot as usize];
                            }
                            c.step(m, s, nbs, &[], rng, s.true_heading, order);
                            c.mind_write(m, &mut v[b..b + l]);
                            self.code_outputs(m, outs, v, s);
                        });
                    }
                }
            }
        }
        self.show(v);
    }

    pub fn n_links(&self) -> usize {
        self.ops
            .iter()
            .map(|o| match o {
                Op::Neuron { links, .. } | Op::Sum { links, .. } => links.len(),
                _ => 0,
            })
            .sum()
    }
}

/// Where outputs meet: the switched-on parts weighed by a softmax of their signals (temperature T; T = 0: the
/// strongest alone, ties shared) times their level; with the rule "sum", each part times its level.
pub fn mix(v: &[f64], parts: &[Part], rule: Rule) -> f64 {
    match rule {
        Rule::Sum => parts.iter().map(|p| v[p.level as usize] * v[p.value as usize]).sum(),
        Rule::Softmax(t) => {
            let mut m = f64::NEG_INFINITY;
            for p in parts {
                if v[p.level as usize] > 0.0 {
                    m = m.max(v[p.signal as usize]);
                }
            }
            if m == f64::NEG_INFINITY {
                return 0.0;
            }
            let (mut sw, mut sy) = (0.0, 0.0);
            for p in parts {
                let l = v[p.level as usize];
                if l <= 0.0 {
                    continue;
                }
                let r = v[p.signal as usize];
                let w = if t > 0.0 {
                    l * ((r - m) / t).exp()
                } else if r == m {
                    l
                } else {
                    0.0
                };
                sw += w;
                sy += w * v[p.value as usize];
            }
            if sw > 0.0 {
                sy / sw
            } else {
                0.0
            }
        }
    }
}

thread_local! {
    /// The mind and the order of machines used by the program that runs now, kept from step to step.
    static SCRATCH: std::cell::RefCell<(Option<shoal_sim::controller::Mind>, Vec<usize>)> = const { std::cell::RefCell::new((None, Vec::new())) };
}

#[derive(Debug)]
pub struct Compiled {
    pub graph: Graph,
}

impl Policy for Compiled {
    fn buffer_len(&self) -> usize {
        self.graph.len + self.graph.shown_out.len()
    }

    fn start(&self, v: &mut [f64], s: &Senses, rng: &mut Rng) {
        self.graph.start_values(v, rng);
        self.graph.start_codes(v, s, rng);
        self.graph.show_outputs(v);
    }

    fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, nbs: &[NbRec], rng: &mut Rng) {
        let g = &self.graph;
        Net::sense(&mut v[g.src0..g.src0 + N_SRC], s, nbs, rng);
        g.read_messages(v, s);
        g.read_leds(v, s);
        g.read_clock(v, s);
        g.read_rab(v, s);
        g.read_pheromone(v, s);
        g.compute_in(v, rng, s, nbs);
        g.show_outputs(v);
        g.actuate(v, acts, s);
    }

    fn sources_at(&self) -> usize {
        self.graph.src0
    }

    fn radio(&self, v: &[f64]) -> Option<f64> {
        self.graph.radio_value(v)
    }

    fn emitters(&self, v: &[f64]) -> Option<[f64; 8]> {
        self.graph.emitter_values(v)
    }

    fn check(&self, groups: &[String]) -> Result<(), String> {
        self.graph.check_codes(groups)
    }
}

impl Graph {
    /// Each code module's program read again with the sense groups a scenario gives, as a hand-written controller is
    /// (a program reading a sense the scenario does not give is refused there too).
    pub fn check_codes(&self, groups: &[String]) -> Result<(), String> {
        for c in &self.codes {
            Controller::from_json(&c.source, groups, &[]).map_err(|e| format!("code module {}: {}", c.reference, e))?;
        }
        Ok(())
    }
}

impl Graph {
    /// The modules' outputs shown in traces, copied after the network's own values (see `shown_out`).
    #[inline]
    pub fn show_outputs(&self, v: &mut [f64]) {
        for (k, (_, s)) in self.shown_out.iter().enumerate() {
            v[self.len + k] = v[*s as usize];
        }
    }

    /// The messages received this tick into the network's values (only if it reads them).
    #[inline]
    pub fn read_messages(&self, v: &mut [f64], s: &Senses) {
        if let Some(m) = self.msg0 {
            v[m as usize..m as usize + N_MSG].copy_from_slice(&s.radio);
        }
    }

    /// The LEDs seen this tick into the network's values (only if it reads them).
    #[inline]
    pub fn read_leds(&self, v: &mut [f64], s: &Senses) {
        if let Some(m) = self.led0 {
            v[m as usize..m as usize + N_LED].copy_from_slice(&s.leds);
        }
    }

    /// What drives a clock, this tick, into the network's values (only if it reads it).
    #[inline]
    pub fn read_clock(&self, v: &mut [f64], s: &Senses) {
        if let Some(m) = self.clk0 {
            v[m as usize..m as usize + N_CLK].copy_from_slice(&s.clock);
        }
    }

    /// The board's intensities, this tick, into the network's values (only if it reads them).
    #[inline]
    pub fn read_pheromone(&self, v: &mut [f64], s: &Senses) {
        if let Some(m) = self.pheromone_unit0 {
            let (y, x) = if s.pheromone > 0. { s.pheromone_dir.sin_cos() } else { (0., 0.) };
            v[m as usize..m as usize + PHEROMONE_UNIT_SOURCES.len()].copy_from_slice(&[x, y]);
        }
        if let Some(m) = self.pheromone0 {
            let (y, x) = s.pheromone_dir.sin_cos();
            let level = s.pheromone;
            v[m as usize..m as usize + PHEROMONE_SOURCES.len()].copy_from_slice(&[level, s.pheromone_dir, level*x, level*y]);
        }
    }

    #[inline]
    pub fn read_rab(&self, v: &mut [f64], s: &Senses) {
        if let Some(m) = self.rab0 {
            v[m as usize..m as usize + N_RAB].copy_from_slice(&s.rab_int);
        }
    }

    /// With the board, what each emitter sends now when the network drives them one by one (outputs `msg_out0` ...
    /// `msg_out7`): tanh of each; an emitter without its own output sends the output `msg` (0 without it). None: the
    /// network has no such output (its `msg` goes on every emitter).
    pub fn emitter_values(&self, v: &[f64]) -> Option<[f64; 8]> {
        if self.emit.iter().all(|e| e.is_none()) {
            return None;
        }
        let base = self.radio_value(v).unwrap_or(0.0);
        let mut e = [base; 8];
        for (k, x) in e.iter_mut().enumerate() {
            if let Some(i) = self.emit[k] {
                *x = self.sent(v[i as usize]);
            }
        }
        Some(e)
    }

    /// What the robot sends now: tanh of the output `msg`, or the output itself, limited (None: it sends nothing).
    #[inline]
    pub fn radio_value(&self, v: &[f64]) -> Option<f64> {
        self.radio.map(|k| self.sent(v[k as usize]))
    }

    #[inline]
    fn sent(&self, x: f64) -> f64 {
        if self.shares { x.clamp(-1.0, 1.0) } else { x.tanh() }
    }

    /// The robot's actuators from the values (after `compute`).
    pub fn actuate(&self, v: &[f64], acts: &mut [f64], s: &Senses) {
        let y = |k: usize| self.actuators[k].map_or(0.0, |i| v[i as usize]);
        if self.shares {
            // the body: the one place where a share becomes a speed, and where it is limited
            acts[0] = s.vmax * y(0).clamp(-1.0, 1.0);
            acts[1] = s.wmax * y(1).clamp(-1.0, 1.0);
            acts[2] = match s.led_above {
                Some(th) => f64::from(self.actuators[2].is_some() && y(2) > th),
                None => y(2).round().clamp(0.0, 3.0),
            };
            acts[3] = f64::from(y(3) >= 0.5);
            if let Some(k) = self.deposit {
                acts[6] = v[k as usize].clamp(0.0, 1.0);
            }
            return;
        }
        acts[0] = s.vmax * y(0).tanh();
        acts[1] = s.wmax * y(1).tanh();
        // an LED no output drives is off
        acts[2] = match (self.actuators[2], s.led_above) {
            (None, _) => 0.0,
            // the scenario's leds.lit_above: lit (colour 1) above it, off otherwise
            (Some(_), Some(th)) => {
                if y(2) > th {
                    1.0
                } else {
                    0.0
                }
            }
            (Some(_), None) => (1.5 + 1.5 * y(2).tanh()).round().clamp(0.0, 3.0),
        };
        if let Some(k) = self.deposit {
            acts[6] = v[k as usize].tanh().max(0.0);
        }
        acts[3] = if y(3) > 0.0 { 1.0 } else { 0.0 };
    }
}

pub fn controller(g: Graph) -> Controller {
    let shown = g.shown.iter().chain(&g.shown_out).map(|s| s.0.clone()).collect();
    let at = (0..g.shown.len()).chain((0..g.shown_out.len()).map(|k| g.len + k)).collect();
    Controller::from_policy_at(Box::new(Compiled { graph: g }), shown, at)
}

// ------------------------------------------------------------------------------------------------ compiling

struct Builder {
    src0: usize,
    /// the first value read of the messages received, once a source among them is read
    msg0: Option<u32>,
    /// the first value read of the LEDs seen, once a source among them is read
    led0: Option<u32>,
    /// the first value read of what drives a clock, once one of them is read
    clk0: Option<u32>,
    /// the first value read of the board's intensities, once one of them is read
    rab0: Option<u32>,
    pheromone0: Option<u32>,
    pheromone_unit0: Option<u32>,
    len: usize,
    consts: Vec<(u32, f64)>,
    draws: Vec<(u32, u32)>,
    ops: Vec<Op>,
    shown: Vec<(String, u32)>,
    /// each module's outputs, shown in traces (see Graph::shown_out)
    shown_out: Vec<(String, u32)>,
    /// (path of the supermodule, network id, what it reads), for writing weights
    reads_used: Vec<(String, String, Vec<String>)>,
    /// for learning: links of weight 0 kept (so that they can learn), and the free parts' place in the parameters
    keep_zero: bool,
    free: std::collections::BTreeMap<(String, String), u32>,
    /// the parameter index of the next neuron of the free module being compiled
    cur: Option<u32>,
    tags: Vec<Tag>,
    /// the code modules' programs
    codes: Vec<Code>,
    /// see Graph::shares
    shares: bool,
}

/// A neuron or switch whose numbers are free (learning): operation `op`'s bias is parameter `base`, its first `n`
/// links are parameters base + 1 ... base + n (a switch's ±1 link for a random default comes after them, not free).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tag {
    pub op: u32,
    pub base: u32,
    pub n: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Node {
    M(usize),
    R(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    In(usize),
    M(usize, usize),
    /// a value held from the tick before (a delayed wire)
    Held(u32),
}

impl Builder {
    fn binding(&mut self, r: &Reads) -> Option<u32> {
        match r {
            Reads::Source { src, scale, offset } => {
                let at = self.sensor(self.src0, *src);
                let out = self.slot();
                let mut from = at;
                if self.shares && shoal_sim::net::SOURCES.get(*src) == Some(&"nb_near") {
                    // the one sense of networks that can exceed 1: a fifth of the robots close by, here at most 1
                    from = self.slot();
                    self.ops.push(Op::Level { out: from, src: at, act: Act::Linear, p: 0.0, init: at, most: 1.0, ends: false });
                }
                self.ops.push(Op::Affine { out, src: from, a: *scale, b: *offset });
                Some(out)
            }
            Reads::Value(x) => Some(self.constant(*x)),
            Reads::Nothing => None,
        }
    }

    /// Where source `k` (as net::source_index numbers them) is in the values: among the sensors, or in the block of
    /// the messages received, allocated when first read.
    fn sensor(&mut self, src0: usize, k: usize) -> u32 {
        if k < N_SRC {
            return (src0 + k) as u32;
        }
        if k >= PHEROMONE_UNIT_START {
            let m = self.pheromone_unit0.get_or_insert_with(|| {
                let start = self.len;
                self.len += PHEROMONE_UNIT_SOURCES.len();
                start as u32
            });
            return *m + (k - PHEROMONE_UNIT_START) as u32;
        }
        if k >= PHEROMONE_START {
            let m = self.pheromone0.get_or_insert_with(|| {
                let start = self.len;
                self.len += PHEROMONE_SOURCES.len();
                start as u32
            });
            return *m + (k - PHEROMONE_START) as u32;
        }
        if k >= N_SRC + N_MSG + N_LED + N_CLK {
            let m = match self.rab0 {
                Some(m) => m,
                None => {
                    let m = self.len as u32;
                    self.len += N_RAB;
                    self.rab0 = Some(m);
                    m
                }
            };
            return m + (k - N_SRC - N_MSG - N_LED - N_CLK) as u32;
        }
        if k >= N_SRC + N_MSG + N_LED {
            let m = match self.clk0 {
                Some(m) => m,
                None => {
                    let m = self.len as u32;
                    self.len += N_CLK;
                    self.clk0 = Some(m);
                    m
                }
            };
            return m + (k - N_SRC - N_MSG - N_LED) as u32;
        }
        if k >= N_SRC + N_MSG {
            let m = match self.led0 {
                Some(m) => m,
                None => {
                    let m = self.len as u32;
                    self.len += N_LED;
                    self.led0 = Some(m);
                    m
                }
            };
            return m + (k - N_SRC - N_MSG) as u32;
        }
        let m = match self.msg0 {
            Some(m) => m,
            None => {
                let m = self.len as u32;
                self.len += N_MSG;
                self.msg0 = Some(m);
                m
            }
        };
        m + (k - N_SRC) as u32
    }

    fn slot(&mut self) -> u32 {
        self.len += 1;
        (self.len - 1) as u32
    }

    fn constant(&mut self, c: f64) -> u32 {
        if let Some(&(k, _)) = self.consts.iter().find(|x| x.1.to_bits() == c.to_bits()) {
            return k;
        }
        let k = self.slot();
        self.consts.push((k, c));
        k
    }

    /// tag the operation just pushed when a free part is being compiled (`n` free links)
    fn tag(&mut self, base: Option<u32>, n: usize) {
        if let Some(b) = base {
            self.tags.push(Tag { op: (self.ops.len() - 1) as u32, base: b, n: n as u32 });
        }
    }

    fn module(&mut self, spec: &ModuleSpec, w: &ModuleW, inputs: &[u32]) -> Vec<u32> {
        let neuron = |b: &mut Builder, n: &NeuronW, prev: &[u32], ins: &[u32], rec: (&[f64], &[u32])| -> u32 {
            let mut links = Vec::new();
            for (k, &x) in n.w.iter().enumerate() {
                if x != 0.0 || b.keep_zero {
                    links.push((prev[k], x));
                }
            }
            for (k, &x) in n.w_in.iter().enumerate() {
                if x != 0.0 || b.keep_zero {
                    links.push((ins[k], x));
                }
            }
            // a recurrent layer: the layer's values of the previous tick (memory)
            for (k, &x) in rec.0.iter().enumerate() {
                if x != 0.0 || b.keep_zero {
                    links.push((rec.1[k], x));
                }
            }
            let out = b.slot();
            b.ops.push(Op::Neuron { out, bias: n.bias, act: n.act, links, scale: n.scale });
            let np = n.w.len() + n.w_in.len();
            let base = b.cur;
            b.tag(base, np);
            if let Some(c) = b.cur.as_mut() {
                *c += 1 + np as u32;
            }
            out
        };
        let mut prev: Vec<u32> = inputs.to_vec();
        for (li, layer) in w.layers.iter().enumerate() {
            // a recurrent layer keeps its values of the previous tick in slots of its own (0 at the start of a trial),
            // read by its neurons, then overwritten with this tick's values
            let rec = w.rec.get(li).filter(|r| !r.is_empty());
            let held: Vec<u32> = if rec.is_some() { (0..layer.len()).map(|_| self.slot()).collect() } else { vec![] };
            let mut cur = Vec::new();
            for (j, n) in layer.iter().enumerate() {
                // an accumulator keeps its own value with a weight of 1 (built in): its recurrent weight on itself is left out
                let own: Vec<f64> = rec.map_or(vec![], |r| r[j].iter().enumerate().map(|(k, &x)| if k == j && n.act == Act::Accumulate { 0.0 } else { x }).collect());
                cur.push(neuron(self, n, &prev, &[], (&own, &held)));
            }
            for (j, &h) in held.iter().enumerate() {
                self.ops.push(Op::Affine { out: h, src: cur[j], a: 1.0, b: 0.0 });
            }
            prev = cur;
        }
        let last: Vec<u32> = if spec.layers.is_empty() { vec![] } else { prev };
        w.outputs.iter().map(|n| neuron(self, n, &last, inputs, (&[], &[]))).collect()
    }

    fn unit(&mut self, u: &Unit, inputs: &[u32], path: &str) -> Result<Vec<u32>, String> {
        match u {
            Unit::Module { spec, w, .. } => {
                if path.is_empty() {
                    // the target is this module: free as "module"
                    self.cur = self.free.get(&("module".to_string(), "module".to_string())).copied();
                }
                let o = self.module(spec, w, inputs);
                if path.is_empty() {
                    self.cur = None;
                }
                Ok(o)
            }
            Unit::Super { spec, w, members, reference, .. } => self.supermodule(spec, w, members, inputs, path).map_err(|e| format!("{}: {}", reference, e)),
            Unit::Code { reference, program, source, inputs: ins, outputs } => {
                let code = self.codes.len() as u32;
                self.codes.push(Code { program: program.clone(), reference: reference.clone(), source: source.clone() });
                let len = program.mind_len();
                let base = self.len as u32;
                self.len += len;
                // the state each machine of this program is in, shown in replays as "PART@MACHINE"
                for (k, m) in program.machines.iter().enumerate() {
                    self.shown_out.push((format!("{}@{}", path.trim_end_matches('/'), m.name), base + k as u32));
                }
                let outs: Vec<(CodeOut, u32)> = outputs.iter().map(|o| (o.2, self.slot())).collect();
                let slots = outs.iter().map(|o| o.1).collect();
                let ins = ins.iter().zip(inputs).map(|(p, &slot)| (p.2 as u32, slot)).collect();
                self.ops.push(Op::Code { code, base, len: len as u32, ins, outs });
                Ok(slots)
            }
        }
    }

    fn supermodule(&mut self, spec: &SuperSpec, w: &SuperW, members: &[Unit], inputs: &[u32], path: &str) -> Result<Vec<u32>, String> {
        let nm = members.len();
        if spec.shares != self.shares {
            return Err("orders are shares of their maximum in one part and not in the other".into());
        }
        let idx = |id: &str| spec.members.iter().position(|m| m.id == id);
        let ins: Vec<Vec<String>> = members.iter().map(|u| u.input_names()).collect();
        let outs: Vec<Vec<String>> = members.iter().map(|u| u.output_names()).collect();
        let src_of = |e: &End| -> Result<Src, String> {
            match e {
                End::In(n) => spec.inputs.iter().position(|p| &p.0.name == n).map(Src::In).ok_or_else(|| format!("no input '{}'", n)),
                End::Member(m, o) => {
                    let j = idx(m).ok_or_else(|| format!("no module '{}'", m))?;
                    let k = outs[j].iter().position(|x| x == o).ok_or_else(|| format!("module {} has no output '{}'", m, o))?;
                    Ok(Src::M(j, k))
                }
                End::Out(_) => Err("out.* is not a source".into()),
            }
        };
        // sinks: what feeds each member input and each output
        let mut feeds_in: Vec<Vec<Vec<Src>>> = ins.iter().map(|v| vec![Vec::new(); v.len()]).collect();
        let mut feeds_out: Vec<Vec<Src>> = vec![Vec::new(); spec.outputs.len()];
        for (from, to) in &spec.wiring {
            let s = src_of(from)?;
            match to {
                End::Out(n) => {
                    let k = spec.outputs.iter().position(|p| &p.name == n).ok_or_else(|| format!("no output '{}'", n))?;
                    feeds_out[k].push(s);
                }
                End::Member(m, i) => {
                    let j = idx(m).ok_or_else(|| format!("no module '{}'", m))?;
                    let k = ins[j].iter().position(|x| x == i).ok_or_else(|| format!("module {} has no input '{}'", m, i))?;
                    feeds_in[j][k].push(s);
                }
                End::In(_) => return Err("in.* is not a sink".into()),
            }
        }
        // delayed wires: the module input reads a value held from the tick before, written once everything
        // is computed; no ordering between the two ends, so two modules may feed each other
        let mut held: Vec<(u32, Src)> = Vec::new();
        for (from, to) in &spec.delayed {
            let s = src_of(from)?;
            let End::Member(m, i) = to else { return Err("a delayed connection must end at a module's input".into()) };
            let j = idx(m).ok_or_else(|| format!("no module '{}'", m))?;
            let k = ins[j].iter().position(|x| x == i).ok_or_else(|| format!("module {} has no input '{}'", m, i))?;
            let h = self.slot();
            held.push((h, s));
            feeds_in[j][k].push(Src::Held(h));
        }
        // regulation: targets (member, output) and what each network reads
        let mut targets: Vec<Vec<(usize, Option<usize>, f64, f64, bool)>> = Vec::new();
        for r in &spec.regulation {
            let mut t = Vec::new();
            for x in &r.targets {
                let j = idx(&x.member).ok_or_else(|| format!("regulation {}: no module '{}'", r.id, x.member))?;
                let o = match &x.output {
                    None => None,
                    Some(o) => Some(outs[j].iter().position(|y| y == o).ok_or_else(|| format!("regulation {}: module {} has no output '{}'", r.id, x.member, o))?),
                };
                if targets.iter().flatten().chain(t.iter()).any(|&(j2, o2, ..)| j2 == j && o2 == o) {
                    return Err(format!("regulation {}: {}{} is switched by two networks or twice", r.id, x.member, o.map(|k| format!(".{}", outs[j][k])).unwrap_or_default()));
                }
                t.push((j, o, x.persistence.clamp(0.0, 0.999), x.most, x.ends));
            }
            targets.push(t);
        }
        // a member depends on the members feeding its inputs and on the networks switching those
        let switched_by = |j: usize| -> Vec<usize> { (0..targets.len()).filter(|&r| targets[r].iter().any(|t| t.0 == j)).collect() };
        let mut mdeps: Vec<Vec<Node>> = Vec::new();
        for j in 0..nm {
            let mut d = Vec::new();
            for s in feeds_in[j].iter().flatten() {
                if let Src::M(j2, _) = s {
                    d.push(Node::M(*j2));
                    if !spec.members[j].raw {
                        d.extend(switched_by(*j2).into_iter().map(Node::R));
                    }
                }
            }
            mdeps.push(d);
        }
        // whether member j's value depends on network r (through the switches of what feeds it)
        let depends_on = |j: usize, r: usize| -> bool {
            let mut seen = vec![false; nm];
            let mut stack = vec![j];
            while let Some(a) = stack.pop() {
                if seen[a] {
                    continue;
                }
                seen[a] = true;
                for d in &mdeps[a] {
                    match *d {
                        Node::R(r2) if r2 == r => return true,
                        Node::M(b) => stack.push(b),
                        _ => {}
                    }
                }
            }
            false
        };
        let mut reads: Vec<Vec<Src>> = Vec::new();
        let mut reads_names: Vec<Vec<String>> = Vec::new();
        for (r, net) in spec.regulation.iter().enumerate() {
            let names: Vec<String> = match (w.regulation.get(&net.id), &net.reads) {
                (Some(rw), _) => rw.reads.clone(),
                (None, Some(list)) => list.clone(),
                (None, None) => {
                    // "all": the inputs, then the outputs of the members whose value does not depend on this network
                    let mut v: Vec<String> = spec.inputs.iter().map(|p| format!("in.{}", p.0.name)).collect();
                    for j in 0..nm {
                        if !depends_on(j, r) {
                            v.extend(outs[j].iter().map(|o| format!("{}.{}", spec.members[j].id, o)));
                        }
                    }
                    v
                }
            };
            let mut srcs = Vec::new();
            for n in &names {
                let s = src_of(&End::parse(n)?).map_err(|e| format!("regulation {} reads {}: {}", net.id, n, e))?;
                srcs.push(s);
            }
            reads.push(srcs);
            self.reads_used.push((path.to_string(), net.id.clone(), names.clone()));
            reads_names.push(names);
        }
        let mut rdeps: Vec<Vec<Node>> = Vec::new();
        for r in 0..spec.regulation.len() {
            rdeps.push(reads[r].iter().filter_map(|s| if let Src::M(j, _) = s { Some(Node::M(*j)) } else { None }).collect());
        }
        // the order: members and networks once all they depend on is done
        let mut order: Vec<Node> = Vec::new();
        let all: Vec<Node> = (0..nm).map(Node::M).chain((0..spec.regulation.len()).map(Node::R)).collect();
        while order.len() < all.len() {
            let ready = all.iter().find(|n| {
                !order.contains(n)
                    && match n {
                        Node::M(j) => mdeps[*j].iter().all(|d| order.contains(d)),
                        Node::R(r) => rdeps[*r].iter().all(|d| order.contains(d)),
                    }
            });
            match ready {
                Some(&n) => order.push(n),
                None => {
                    let left: Vec<String> = all
                        .iter()
                        .filter(|n| !order.contains(n))
                        .map(|n| match n {
                            Node::M(j) => format!("module {}", spec.members[*j].id),
                            Node::R(r) => format!("regulation {}", spec.regulation[*r].id),
                        })
                        .collect();
                    return Err(format!("a loop (no memory allowed): {} depend on each other", left.join(", ")));
                }
            }
        }
        // compile in that order
        let one = self.constant(1.0);
        let zero = self.constant(0.0);
        let mut member_out: Vec<Option<Vec<u32>>> = vec![None; nm];
        // per member: (level, signal) of the member as a whole and per output once known
        let mut lvl: Vec<Option<(u32, u32)>> = vec![None; nm];
        let mut out_lvl: Vec<Vec<Option<(u32, u32)>>> = outs.iter().map(|o| vec![None; o.len()]).collect();
        let mut coin: Vec<Option<(u32, u32)>> = vec![None; nm];
        for (j, m) in spec.members.iter().enumerate() {
            if m.default == Default::Random {
                let (c, s) = (self.slot(), self.slot());
                self.draws.push((c, s));
                coin[j] = Some((c, s));
            }
        }
        let default_level = |j: usize, coin: &Vec<Option<(u32, u32)>>| -> u32 {
            match spec.members[j].default {
                Default::On => one,
                Default::Off => zero,
                Default::Random => coin[j].unwrap().0,
            }
        };
        for n in &order {
            match *n {
                Node::R(r) => {
                    let net = &spec.regulation[r];
                    let rs: Vec<u32> = reads[r].iter().map(|s| self.source(*s, inputs, &member_out)).collect();
                    let rw = match w.regulation.get(&net.id) {
                        Some(rw) => {
                            if rw.switches.len() != net.targets.len() {
                                return Err(format!("regulation {}: {} switches in the weights, {} targets", net.id, rw.switches.len(), net.targets.len()));
                            }
                            rw.clone()
                        }
                        // a switch on one output starts on (the module's own level decides)
                        None => fresh_regulation(net.hidden, &reads_names[r], &targets[r].iter().map(|t| if t.1.is_some() { Default::On } else { spec.members[t.0].default }).collect::<Vec<_>>()),
                    };
                    let kz = self.keep_zero;
                    // the network's parameters, if it is free (top level only)
                    let mut pc = if path.is_empty() { self.free.get(&("regulation".to_string(), net.id.clone())).copied() } else { None };
                    let mut hid = Vec::new();
                    // recurrent hidden neurons: the hidden layer's values of the previous tick,
                    // held in slots of their own (0 at the start of a trial), read after a
                    // neuron's other links (fixed weights: not tagged as parameters), then
                    // overwritten with this tick's values; none when `rec` is empty
                    let held: Vec<u32> = if rw.rec.is_empty() { vec![] } else { (0..rw.hidden.len()).map(|_| self.slot()).collect() };
                    for (hk, h) in rw.hidden.iter().enumerate() {
                        let mut links: Vec<(u32, f64)> = h.w.iter().enumerate().filter(|x| *x.1 != 0.0 || kz).map(|(k, &x)| (rs[k], x)).collect();
                        if let Some(r) = rw.rec.get(hk) {
                            links.extend(r.iter().enumerate().filter(|x| *x.1 != 0.0).map(|(k, &x)| (held[k], x)));
                        }
                        let out = self.slot();
                        self.ops.push(Op::Neuron { out, bias: h.bias, act: h.act, links, scale: 1.0 });
                        self.tag(pc, h.w.len());
                        if let Some(c) = pc.as_mut() {
                            *c += 1 + h.w.len() as u32;
                        }
                        hid.push(out);
                    }
                    for (k, &h) in held.iter().enumerate() {
                        self.ops.push(Op::Affine { out: h, src: hid[k], a: 1.0, b: 0.0 });
                    }
                    for (t, sw) in targets[r].iter().zip(&rw.switches) {
                        let mut links: Vec<(u32, f64)> = sw.w.iter().enumerate().filter(|x| *x.1 != 0.0 || kz).map(|(k, &x)| (hid[k], x)).collect();
                        links.extend(sw.w_in.iter().enumerate().filter(|x| *x.1 != 0.0 || kz).map(|(k, &x)| (rs[k], x)));
                        if t.1.is_none() {
                            if let Some((_, sign)) = coin[t.0] {
                                links.push((sign, 1.0));
                            }
                        }
                        let sig = self.slot();
                        self.ops.push(Op::Sum { out: sig, bias: sw.bias, links });
                        let np = sw.w.len() + sw.w_in.len();
                        self.tag(pc, np);
                        if let Some(c) = pc.as_mut() {
                            *c += 1 + np as u32;
                        }
                        let init = if t.1.is_none() { default_level(t.0, &coin) } else { one };
                        let l = self.slot();
                        self.ops.push(Op::Level { out: l, src: sig, act: sw.act, p: t.2, init, most: t.3, ends: t.4 });
                        match t.1 {
                            None => lvl[t.0] = Some((l, sig)),
                            Some(o) => out_lvl[t.0][o] = Some((l, sig)),
                        }
                    }
                }
                Node::M(j) => {
                    let mut xs = Vec::new();
                    for k in 0..ins[j].len() {
                        let x = self.sink(&feeds_in[j][k], inputs, &member_out, &mut lvl, &mut out_lvl, &coin, &default_level, spec.members[j].raw, spec.rule, one, zero);
                        xs.push(x);
                    }
                    // Expand the public wires into the child's original port order. Private
                    // bindings use this robot's sensor buffer, including scale and offset.
                    if let Unit::Super { spec: child, .. } = &members[j] {
                        let mut public = xs.into_iter();
                        xs = child.inputs.iter().map(|(p, r)| {
                            if child.private_inputs.contains(&p.name) {
                                self.binding(r)
                            } else {
                                public.next()
                            }.ok_or_else(|| format!("missing input {}", p.name))
                        }).collect::<Result<_, _>>()?;
                    }
                    let p = format!("{}{}", path, spec.members[j].id);
                    // a free module member (top level only): its neurons are parameters
                    if path.is_empty() {
                        self.cur = self.free.get(&("module".to_string(), spec.members[j].id.clone())).copied();
                    }
                    let o = self.unit(&members[j], &xs, &format!("{}/", p));
                    self.cur = None;
                    let values = o?;
                    member_out[j] = Some(match &members[j] {
                        Unit::Super { spec: child, .. } => child.outputs.iter().zip(values)
                            .filter(|(p, _)| !child.private_outputs.contains(&p.name))
                            .map(|(_, x)| x).collect(),
                        _ => values,
                    });
                }
            }
        }
        // the delayed wires keep this tick's values for the next
        for (h, s) in held {
            let v = self.source(s, inputs, &member_out);
            self.ops.push(Op::Affine { out: h, src: v, a: 1.0, b: 0.0 });
        }
        // the levels shown: each member's level as a whole
        for j in 0..nm {
            let (l, _) = self.member_level(j, &mut lvl, &coin, &default_level, zero);
            self.shown.push((format!("on.{}{}", path, spec.members[j].id), l));
        }
        // and each module's outputs, as it computes them (before any switch), for traces
        for j in 0..nm {
            if let (Unit::Module { .. } | Unit::Code { .. }, Some(o)) = (&members[j], &member_out[j]) {
                for (name, &slot) in outs[j].iter().zip(o) {
                    self.shown_out.push((format!("{}{}.{}", path, spec.members[j].id, name), slot));
                }
            }
        }
        let mut result = Vec::new();
        for k in 0..spec.outputs.len() {
            let x = self.sink(&feeds_out[k], inputs, &member_out, &mut lvl, &mut out_lvl, &coin, &default_level, false, spec.rule, one, zero);
            result.push(x);
        }
        Ok(result)
    }

    fn source(&mut self, s: Src, inputs: &[u32], member_out: &[Option<Vec<u32>>]) -> u32 {
        match s {
            Src::In(k) => inputs[k],
            Src::M(j, o) => member_out[j].as_ref().expect("compiled in order")[o],
            Src::Held(h) => h,
        }
    }

    fn member_level(&mut self, j: usize, lvl: &mut [Option<(u32, u32)>], coin: &Vec<Option<(u32, u32)>>, default_level: &dyn Fn(usize, &Vec<Option<(u32, u32)>>) -> u32, zero: u32) -> (u32, u32) {
        if let Some(x) = lvl[j] {
            return x;
        }
        let x = (default_level(j, coin), zero);
        lvl[j] = Some(x);
        x
    }

    #[allow(clippy::too_many_arguments)]
    fn sink(
        &mut self,
        feeds: &[Src],
        inputs: &[u32],
        member_out: &[Option<Vec<u32>>],
        lvl: &mut [Option<(u32, u32)>],
        out_lvl: &mut [Vec<Option<(u32, u32)>>],
        coin: &Vec<Option<(u32, u32)>>,
        default_level: &dyn Fn(usize, &Vec<Option<(u32, u32)>>) -> u32,
        raw: bool,
        rule: Rule,
        one: u32,
        zero: u32,
    ) -> u32 {
        if feeds.is_empty() {
            return zero;
        }
        if feeds.len() == 1 {
            if let Src::In(k) = feeds[0] {
                return inputs[k];
            }
        }
        let mut parts = Vec::new();
        for &s in feeds {
            let value = self.source(s, inputs, member_out);
            let (level, signal) = match s {
                Src::In(_) | Src::Held(_) => (one, zero),
                Src::M(..) if raw => (one, zero),
                Src::M(j, o) => {
                    let (lm, sm) = self.member_level(j, lvl, coin, default_level, zero);
                    match out_lvl[j][o] {
                        None => (lm, sm),
                        Some((lo, so)) => {
                            let (l, sg) = (self.slot(), self.slot());
                            self.ops.push(Op::Mul { out: l, a: lm, b: lo });
                            self.ops.push(Op::Add { out: sg, a: sm, b: so });
                            (l, sg)
                        }
                    }
                }
            };
            parts.push(Part { value, level, signal });
        }
        let out = self.slot();
        self.ops.push(Op::Mix { out, parts, rule });
        out
    }
}

/// A regulation network as created: no weights, every switch's bias at -1, so that it inhibits its targets; on/off
/// switches and hidden neurons. A module's default state applies when no network switches it. (`defaults` is kept
/// for the call sites; it does not change the bias.)
pub fn fresh_regulation(hidden: usize, reads: &[String], defaults: &[Default]) -> RegW {
    RegW {
        reads: reads.to_vec(),
        hidden: (0..hidden).map(|_| NeuronW::zero(Act::Step, reads.len(), 0)).collect(),
        switches: defaults
            .iter()
            .map(|d| {
                let mut n = NeuronW::zero(Act::Step, hidden, reads.len());
                let _ = d;
                n.bias = -1.0;
                n
            })
            .collect(),
        rec: vec![],
    }
}

/// A paired motor controller may also expose a member's level to its parent.
/// In a standalone test, show that level in the replay. Requiring a matching
/// wire keeps a misspelled actuator or an unwired output a compilation error.
fn reported_level(u: &Unit, name: &str) -> bool {
    let Unit::Super { spec, .. } = u else { return false };
    ["speed", "turn"].iter().all(|motor| spec.outputs.iter().any(|o| o.name == *motor))
        && spec.outputs.iter().any(|o| o.name == name && o.typ == "level")
        && spec.wiring.iter().any(|(src, dest)| {
            matches!((src, dest), (End::Member(_, port), End::Out(out)) if port == name && out == name)
        })
}

/// Compile a module or supermodule that controls the robot: a supermodule's inputs read what they say; a module's
/// inputs must be named as sensors (otherwise it is used inside a supermodule that says what they read).
pub fn compile(u: &Unit) -> Result<Graph, String> {
    compile_with_reads(u).map(|x| x.0)
}

/// `compile`, with what each regulation network reads: (path of its supermodule, network id, names).
pub fn compile_with_reads(u: &Unit) -> Result<(Graph, Vec<(String, String, Vec<String>)>), String> {
    compile_full(u, false, std::collections::BTreeMap::new()).map(|x| (x.0, x.1))
}

/// For learning (imitation): the network with every link kept (weight 0 included) and the free parts' operations
/// tagged with their parameters; `free` gives each free part's first parameter (see `imitate::Params`). It computes
/// exactly what `compile` does.
pub fn compile_train(u: &Unit, free: std::collections::BTreeMap<(String, String), u32>) -> Result<(Graph, Vec<Tag>), String> {
    compile_full(u, true, free).map(|x| (x.0, x.2))
}

#[allow(clippy::type_complexity)]
fn compile_full(u: &Unit, keep_zero: bool, free: std::collections::BTreeMap<(String, String), u32>) -> Result<(Graph, Vec<(String, String, Vec<String>)>, Vec<Tag>), String> {
    let mut b = Builder { src0: 0, len: 0, consts: vec![], draws: vec![], ops: vec![], shown: vec![], shown_out: vec![], reads_used: vec![], keep_zero, free, cur: None, tags: vec![], msg0: None, led0: None, clk0: None, rab0: None, pheromone0: None, pheromone_unit0: None, codes: vec![], shares: matches!(u, Unit::Super { spec, .. } if spec.shares) };
    // the shown values come first; their number is known once compiled, so compile with an offset found by a first
    // pass (cheap)
    let n_shown = count_members(u);
    b.len = n_shown;
    let src0 = b.len;
    b.src0 = src0;
    b.len += N_SRC;
    let mut inputs = Vec::new();
    match u {
        Unit::Super { spec, .. } => {
            for (p, r) in &spec.inputs {
                let s = b.binding(r).ok_or_else(|| format!("{}: input {} reads nothing; say which sensor or value it reads", u.reference(), p.name))?;
                inputs.push(s);
            }
        }
        Unit::Module { spec, reference, .. } => {
            for p in &spec.inputs {
                let k = shoal_sim::net::source_index(&p.name).ok_or_else(|| {
                    format!("{}: input {} is not a sensor; to run this module, use it in a supermodule that says what its inputs read", reference, p.name)
                })?;
                let at = b.sensor(src0, k);
                inputs.push(at);
            }
        }
        Unit::Code { reference, .. } => {
            return Err(format!("{}: a code module runs inside a supermodule (alone, run it as the controller it is)", reference));
        }
    }
    let outs = b.unit(u, &inputs, "")?;
    let mut actuators = [None; 4];
    let mut deposit = None;
    let mut radio = None;
    let mut emit = [None; 8];
    // Visibility applies only when embedded. Standalone actuators are unchanged.
    let actions = match u {
        Unit::Super { spec, .. } => spec.outputs.iter().map(|p| p.name.clone()).collect(),
        _ => u.output_names(),
    };
    for (name, slot) in actions.iter().zip(&outs) {
        if name == "deposit" {
            deposit = Some(*slot);
            continue;
        }
        if name == RADIO_NAME {
            radio = Some(*slot);
            continue;
        }
        if let Some(k) = name.strip_prefix("msg_out").and_then(|k| k.parse::<usize>().ok()).filter(|k| *k < 8 && name.len() == 8) {
            emit[k] = Some(*slot);
            continue;
        }
        match ACTUATOR_NAMES.iter().position(|a| a == name) {
            Some(k) => actuators[k] = Some(*slot),
            None if reported_level(u, name) => b.shown_out.push((format!("out.{}", name), *slot)),
            None => return Err(format!("{}: output {} drives nothing (the robot's outputs are speed, turn, led, grip, deposit, msg: a local message, and msg_out0 ... msg_out7: one emitter of the board)", u.reference(), name)),
        }
    }
    if b.shown.len() != n_shown {
        return Err(format!("internal: {} values shown, {} expected", b.shown.len(), n_shown));
    }
    Ok((Graph { len: b.len, src0, consts: b.consts, draws: b.draws, ops: b.ops, shown: b.shown, actuators, msg0: b.msg0, radio, led0: b.led0, clk0: b.clk0, rab0: b.rab0, pheromone0: b.pheromone0, pheromone_unit0: b.pheromone_unit0, deposit, emit, shown_out: b.shown_out, codes: b.codes, shares: b.shares }, b.reads_used, b.tags))
}

fn count_members(u: &Unit) -> usize {
    match u {
        Unit::Module { .. } | Unit::Code { .. } => 0,
        Unit::Super { members, .. } => members.len() + members.iter().map(count_members).sum::<usize>(),
    }
}

/// A hash (FNV-1a, 64 bits) of the compiled network: every operation and number (written exactly), the values shown
/// and the actuators. Two networks with the same fingerprint drive the robots the same way.
pub fn fingerprint(g: &Graph) -> String {
    // a network without local messages is written without them, so that its fingerprint does not depend on them
    let text = if g.msg0.is_none() && g.radio.is_none() && g.led0.is_none() && g.clk0.is_none() {
        format!("{}|{:?}", RULES, legacy::Graph { len: g.len, src0: g.src0, consts: &g.consts, draws: &g.draws, ops: &g.ops, shown: &g.shown, actuators: &g.actuators })
    } else if g.led0.is_none() && g.clk0.is_none() {
        // with local messages and no LEDs: as written before LEDs were seen
        format!(
            "{}|{:?}",
            RULES,
            legacy_msg::Graph { len: g.len, src0: g.src0, consts: &g.consts, draws: &g.draws, ops: &g.ops, shown: &g.shown, actuators: &g.actuators, msg0: g.msg0, radio: g.radio }
        )
    } else if g.clk0.is_none() {
        // with LEDs seen and no clock: as written before clocks were driven
        format!(
            "{}|{:?}",
            RULES,
            legacy_led::Graph {
                len: g.len,
                src0: g.src0,
                consts: &g.consts,
                draws: &g.draws,
                ops: &g.ops,
                shown: &g.shown,
                actuators: &g.actuators,
                msg0: g.msg0,
                radio: g.radio,
                led0: g.led0,
            }
        )
    } else {
        // with a clock: as written before the modules' outputs were shown, which they do not change
        format!(
            "{}|{:?}",
            RULES,
            legacy_clk::Graph {
                len: g.len,
                src0: g.src0,
                consts: &g.consts,
                draws: &g.draws,
                ops: &g.ops,
                shown: &g.shown,
                actuators: &g.actuators,
                msg0: g.msg0,
                radio: g.radio,
                led0: g.led0,
                clk0: g.clk0,
            }
        )
    };
    // with the board: the same text followed by its intensities' block and emitters, so that a network without
    // them keeps its fingerprint
    let text = if g.rab0.is_none() && g.emit.iter().all(|e| e.is_none()) { text } else { format!("{}|rab0 {:?}|emit {:?}", text, g.rab0, g.emit) };
    // with code modules: their programs as written (not their names: the same program, the same robots); a
    // network without them keeps its fingerprint
    let text = if let Some(m) = g.pheromone_unit0 { format!("{}|pheromone_unit {}", text, m) } else { text };
    let text = if g.pheromone0.is_none() && g.deposit.is_none() { text } else {
        format!("{}|pheromone {:?}|deposit {:?}", text, g.pheromone0, g.deposit)
    };
    let text = if g.shares { format!("{}|orders are shares", text) } else { text };
    let text = if g.codes.is_empty() {
        text
    } else {
        let mut c = String::new();
        for code in &g.codes {
            c.push('|');
            code.source.write(&mut c);
        }
        format!("{}|codes{}", text, c)
    };
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", h)
}

/// A readable listing of the compiled network.
pub fn describe(u: &Unit, g: &Graph) -> String {
    let mut s = String::new();
    let mut ws = Vec::new();
    u.weight_sources("", &mut ws);
    s.push_str(&format!("{}: {} values ({} shown, 35 sensors), {} operations, {} links\n", u.reference(), g.len, g.shown.len(), g.ops.len(), g.n_links()));
    s.push_str("weights:\n");
    for w in ws {
        s.push_str(&format!("  {}\n", w));
    }
    s.push_str(&format!("shown: {}\n", g.shown.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")));
    for (k, a) in ACTUATOR_NAMES.iter().enumerate() {
        s.push_str(&format!("{}: {}\n", a, g.actuators[k].map_or("not driven (0)".to_string(), |i| format!("value {}", i))));
    }
    if let Some(i) = g.deposit {
        s.push_str(&format!("deposit: value {}\n", i));
    }
    let name = |i: u32| -> String {
        let i = i as usize;
        if i >= g.src0 && i < g.src0 + N_SRC {
            SOURCES[i - g.src0].to_string()
        } else if let Some(m) = g.msg0.map(|m| m as usize).filter(|m| i >= *m && i < *m + N_MSG) {
            source_name(N_SRC + i - m).to_string()
        } else if let Some(m) = g.led0.map(|m| m as usize).filter(|m| i >= *m && i < *m + N_LED) {
            source_name(N_SRC + N_MSG + i - m).to_string()
        } else if let Some(m) = g.clk0.map(|m| m as usize).filter(|m| i >= *m && i < *m + N_CLK) {
            source_name(N_SRC + N_MSG + N_LED + i - m).to_string()
        } else if let Some(m) = g.rab0.map(|m| m as usize).filter(|m| i >= *m && i < *m + N_RAB) {
            source_name(N_SRC + N_MSG + N_LED + N_CLK + i - m).to_string()
        } else if let Some(m) = g.pheromone_unit0.map(|m| m as usize).filter(|m| i >= *m && i < *m + PHEROMONE_UNIT_SOURCES.len()) {
            source_name(PHEROMONE_UNIT_START + i - m).to_string()
        } else if let Some(m) = g.pheromone0.map(|m| m as usize).filter(|m| i >= *m && i < *m + PHEROMONE_SOURCES.len()) {
            source_name(PHEROMONE_START + i - m).to_string()
        } else if let Some(c) = g.consts.iter().find(|c| c.0 as usize == i) {
            format!("{}", c.1)
        } else {
            format!("#{}", i)
        }
    };
    for op in &g.ops {
        let line = match op {
            Op::Affine { out, src, a, b } => format!("#{} = {} {} + {}", out, a, name(*src), b),
            Op::Neuron { out, bias, act, links, scale } => format!(
                "#{} = {}{}({:+.3}{})",
                out,
                if *scale != 1.0 { format!("{} x ", scale) } else { String::new() },
                crate::spec::act_name(*act),
                bias,
                if links.len() > 6 { format!(" + {} links", links.len()) } else { links.iter().map(|(i, w)| format!(" {:+.3} {}", w, name(*i))).collect::<String>() }
            ),
            Op::Sum { out, bias, links } => format!("#{} = signal {:+.3}{}", out, bias, links.iter().map(|(i, w)| format!(" {:+.3} {}", w, name(*i))).collect::<String>()),
            Op::Level { out, src, act, p, init, most, ends } => format!("#{} = level {}({}){}{}{} (starts at {})", out, crate::spec::act_name(*act), name(*src), if *p > 0.0 { format!(", persistence {}", p) } else { String::new() }, if *most != 1.0 { format!(", at most {}", most) } else { String::new() }, if *ends { ", exact ends" } else { "" }, name(*init)),
            Op::Mul { out, a, b } => format!("#{} = {} x {}", out, name(*a), name(*b)),
            Op::Add { out, a, b } => format!("#{} = {} + {}", out, name(*a), name(*b)),
            Op::Mix { out, parts, rule } => format!(
                "#{} = mix {:?} of {}",
                out,
                rule,
                parts.iter().map(|p| format!("{} (level {}, signal {})", name(p.value), name(p.level), name(p.signal))).collect::<Vec<_>>().join(", ")
            ),
            Op::Code { code, base, len, ins, outs } => format!(
                "{} = code {} (its state in values {} to {}), reading {}",
                outs.iter().map(|o| format!("#{} {:?}", o.1, o.0)).collect::<Vec<_>>().join(", "),
                g.codes[*code as usize].reference,
                base,
                base + len - 1,
                if ins.is_empty() { "its senses only".to_string() } else { ins.iter().map(|i| format!("variable {} = {}", i.0, name(i.1))).collect::<Vec<_>>().join(", ") }
            ),
        };
        s.push_str(&line);
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v_with(vals: &[(usize, f64)]) -> Vec<f64> {
        let mut v = vec![0.0; 16];
        for &(i, x) in vals {
            v[i] = x;
        }
        v
    }

    #[test]
    fn softmax_strongest_wins_at_low_temperature() {
        // values 0 and 1, levels 1 and 1, signals 2 and 1
        let v = v_with(&[(0, 0.7), (1, -0.3), (2, 1.0), (3, 1.0), (4, 2.0), (5, 1.0)]);
        let parts = [Part { value: 0, level: 2, signal: 4 }, Part { value: 1, level: 3, signal: 5 }];
        let y = mix(&v, &parts, Rule::Softmax(0.1));
        let w = 1.0 / (1.0 + (-10.0f64).exp());
        assert!((y - (0.7 * w - 0.3 * (1.0 - w))).abs() < 1e-12, "{}", y);
        assert_eq!(mix(&v, &parts, Rule::Softmax(0.0)), 0.7);
    }

    #[test]
    fn a_state_machine_says_which_parts_are_on() {
        let part = |r: &str, json: &str| Unit::code(r, &Json::parse(json).unwrap()).unwrap();
        // two states of one step each; "a" is on in the first, "b" in the second
        let choose = r#"{"inputs":[],"outputs":[{"name":"x","type":"level"}],"variables":{"x":0},
            "machines":[{"name":"m","initial":"one","states":{
                "one":{"transitions":[{"to":"two","if":"true"}]},
                "two":{"do":"x = 5","transitions":[{"to":"one","if":"true"}]}}}]}"#;
        let says = |v: f64| format!(r#"{{"inputs":[],"outputs":[{{"name":"y","type":"motor"}}],"variables":{{"y":0}},"machines":[{{"name":"m","states":{{"s":{{"do":["y = {}"]}}}}}}]}}"#, v);
        let json = |veto: f64, states: &str| Json::parse(&format!(r#"{{"format":2,
            "inputs":[{{"name":"stop","type":"level","reads":{{"value":{}}}}}],"outputs":[{{"name":"speed","type":"motor"}},{{"name":"led","type":"level"}}],
            "modules":[{{"id":"a","module":"teacher/a@v1"}},{{"id":"b","module":"teacher/b@v1"}},{{"id":"choose","module":"teacher/c@v1"}}],
            "wiring":[{{"from":"a.y","to":"out.speed"}},{{"from":"b.y","to":"out.speed"}},{{"from":"choose.at_two","to":"out.led"}}],
            "regulation":{{"machines":[{{"module":"choose","states":{},"off_when":[{{"signal":"in.stop","parts":["b"]}}]}}],"competition":{{"rule":"sum"}}}}}}"#, veto, states)).unwrap();
        let build = |j: &Json| -> Result<Unit, String> {
            let mut spec = SuperSpec::from_json(j)?;
            let mut w = SuperW::default();
            let mut members = vec![part("teacher/a@v1", &says(0.1)), part("teacher/b@v1", &says(0.2)), part("teacher/c@v1", choose)];
            crate::spec::by_state(j, &mut spec, &mut w, &mut members)?;
            Ok(Unit::Super { reference: "supermodule/t@v1".into(), spec, w, weights_from: None, members })
        };
        let Unit::Super { spec, w, members, .. } = build(&json(1.0, r#"{"one":["a"],"two":["b"]}"#)).unwrap() else { panic!() };
        assert_eq!(members[2].output_names(), ["x", "at_one", "at_two"]);
        let net = &w.regulation["states:choose"];
        assert_eq!(net.reads, ["choose.at_one", "choose.at_two", "in.stop"]);
        assert_eq!(net.switches.iter().map(|n| n.w_in.clone()).collect::<Vec<_>>(), [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, -1.0]], "a, then b with its veto");
        assert!(net.switches.iter().all(|n| n.bias == -0.5 && n.act == Act::Step));
        let target = Unit::Super { reference: "supermodule/t@v1".into(), spec, w, weights_from: None, members };
        assert!(compile(&target).is_ok());
        assert!(crate::evolve::parts_of(&target, &["regulation".to_string()]).is_err(), "nothing here for evolution");
        assert!(build(&json(0.0, r#"{"three":["a"]}"#)).unwrap_err().contains("no machine of this module has the states three"));
        assert!(build(&json(0.0, r#"{"one":["choose"]}"#)).unwrap_err().contains("not another part"));
    }

    /// "a" gives a full speed; "watch" reads it; a regulation network reads "watch" and switches "a".
    fn regulated(act: &str, bias: f64, weight: f64, most: &str, shares: bool, raw: bool) -> Result<f64, String> {
        let j = Json::parse(&format!(r#"{{"format":2,{}"inputs":[],"outputs":[{{"name":"speed","type":"motor"}}],
            "modules":[{{"id":"a","module":"module/a@v1"}},{{"id":"watch","module":"module/w@v1","raw":{}}}],
            "wiring":[{{"from":"a.y","to":"out.speed"}},{{"from":"a.y","to":"watch.x"}}],
            "regulation":{{"networks":[{{"id":"r","hidden":0,"reads":["watch.y"],"targets":[{{"module":"a","most":{}}}]}}],"competition":{{"rule":"sum"}}}}}}"#, if shares { r#""orders":"share","# } else { "" }, raw, most)).unwrap();
        let w = Json::parse(&format!(r#"{{"regulation":{{"r":{{"reads":["watch.y"],"hidden":[],"switches":[{{"bias":{},"act":"{}","w":[],"w_in":[{}]}}]}}}}}}"#, bias, act, weight)).unwrap();
        let members = vec![
            module(r#"{"inputs":[],"layers":[],"outputs":[{"name":"y","type":"motor","activation":"linear"}]}"#, if shares { r#"{"layers":[],"outputs":[{"bias":1,"act":"linear"}]}"# } else { r#"{"layers":[],"outputs":[{"bias":1,"act":"linear","scale":20}]}"# }),
            module(r#"{"inputs":[{"name":"x"}],"layers":[],"outputs":[{"name":"y","activation":"tanh"}]}"#, r#"{"layers":[],"outputs":[{"act":"tanh","w_in":[1]}]}"#),
        ];
        let u = Unit::Super { reference: "supermodule/t@v1".into(), spec: SuperSpec::from_json(&j)?, w: SuperW::from_json(&w)?, weights_from: None, members };
        let g = compile(&u)?;
        let mut v = vec![0.0; g.len];
        for &(k, x) in &g.consts {
            v[k as usize] = x;
        }
        g.compute(&mut v, &mut Rng::new(1));
        let mut acts = [0.0; shoal_sim::expr::N_ACTS];
        g.actuate(&v, &mut acts, &Senses { vmax: 1.0, wmax: 1.0, ..Senses::default() });
        Ok(acts[0])
    }

    #[test]
    fn a_level_can_multiply_a_share_and_exceed_one() {
        let near = |x: Result<f64, String>, y: f64| { let x = x.unwrap(); assert!((x - y).abs() < 1e-8, "{} against {}", x, y) };
        near(regulated("relu", 0.5, 0.0, "10", true, true), 0.5);
        near(regulated("relu", 0.5, 0.0, "10", false, true), 1.0); // half of atanh(1) is still full speed
        near(regulated("relu", 3.0, 0.0, "10", true, true), 1.0); // never above the maximum
        near(regulated("relu", 3.0, 0.0, "1", false, true), 1.0);
        near(regulated("sigmoid", 0.0, 0.0, "1", true, true), 0.5);
        near(regulated("on/off", 0.0, -1.0, "1", true, true), 0.0); // it reads what it switches off, before the switch
        assert_eq!([-7.0, 7.0].map(|b| regulated("sigmoid", b, 0.0, r#"10,"ends":true"#, true, true).unwrap()), [0.0, 1.0]); // it closes and opens fully
        assert!(regulated("sigmoid", -7.0, 0.0, "10", true, true).unwrap() > 0.0);
        near(regulated("on/off", 0.5, 0.0, "1", true, true), 1.0);
        assert!(regulated("on/off", 0.0, -1.0, "1", true, false).unwrap_err().contains("a loop"));
    }

    /// A program gives full speed (0.12 m/s), half a turn, colour 2, a closed gripper, marks and a message; the wires
    /// carry shares; the body limits their sums and gives metres per second.
    #[test]
    fn orders_are_shares_between_a_program_and_the_body() {
        let source = Json::parse(r#"{"machines":[{"states":{"a":{"do":"speed = vmax; turn = -wmax / 2; led = 2; grip = 1; deposit = 0.3; msg = 0.4"}}}],
            "outputs":[{"name":"speed"},{"name":"turn"},{"name":"led"},{"name":"grip"},{"name":"deposit"},{"name":"msg"}]}"#).unwrap();
        let groups: Vec<String> = ["led", "gripper", "pheromone", "messages"].iter().map(|s| s.to_string()).collect();
        let sn = Senses { vmax: 0.12, wmax: 4.0, dt: 0.1, ..Senses::default() };
        let run = |orders: &str, twice: bool, on: f64| -> Result<([f64; 7], f64, Vec<f64>), String> {
            let names = ["speed", "turn", "led", "grip", "deposit", "msg"];
            let wires = names.iter().map(|n| format!(r#"{{"from":"p.{0}","to":"out.{0}"}}"#, n)).chain(if twice { vec![r#"{"from":"q.speed","to":"out.speed"}"#.to_string()] } else { vec![] }).collect::<Vec<_>>().join(",");
            let ports = names.iter().map(|n| format!(r#"{{"name":"{}"}}"#, n)).collect::<Vec<_>>().join(",");
            let j = Json::parse(&format!(r#"{{"format":2,{}"inputs":[],"outputs":[{}],"modules":[{{"id":"p","module":"teacher/p@v1"}},{{"id":"q","module":"teacher/p@v1"}}],"wiring":[{}],
                "regulation":{{"networks":[{{"id":"r","hidden":0,"reads":[],"targets":[{{"module":"p","most":10}}]}}],"competition":{{"rule":"sum"}}}}}}"#, orders, ports, wires)).unwrap();
            let w = Json::parse(&format!(r#"{{"regulation":{{"r":{{"reads":[],"hidden":[],"switches":[{{"bias":{},"act":"relu","w":[],"w_in":[]}}]}}}}}}"#, on)).unwrap();
            let code = || {
                let program = Arc::new(Controller::from_json(&source, &groups, &[]).unwrap());
                let outputs = names.iter().map(|n| (n.to_string(), "any".to_string(), match *n { "speed" => CodeOut::Act(0), "turn" => CodeOut::Act(1), "led" => CodeOut::Act(2), "grip" => CodeOut::Act(3), "deposit" => CodeOut::Act(6), _ => CodeOut::Tx(0) })).collect();
                Unit::Code { reference: "teacher/p@v1".into(), program, source: source.clone(), inputs: vec![], outputs }
            };
            let u = Unit::Super { reference: "supermodule/t@v1".into(), spec: SuperSpec::from_json(&j)?, w: SuperW::from_json(&w)?, weights_from: None, members: vec![code(), code()] };
            let g = compile(&u)?;
            let (mut v, mut rng) = (vec![0.0; g.len + g.shown_out.len()], Rng::new(1));
            g.start_values(&mut v, &mut rng);
            g.start_codes(&mut v, &sn, &mut rng);
            g.compute_in(&mut v, &mut rng, &sn, &[]);
            g.show_outputs(&mut v);
            let mut acts = [0.0; shoal_sim::expr::N_ACTS];
            g.actuate(&v, &mut acts, &sn);
            let wires = g.shown_out.iter().enumerate().filter(|(_, x)| x.0.starts_with("p.")).map(|(k, _)| v[g.len + k]).collect();
            Ok((std::array::from_fn(|k| acts[k]), g.radio_value(&v).unwrap(), wires))
        };
        let share = r#""orders":"share","#;
        let near = |a: &[f64], b: &[f64]| assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12), "{:?} against {:?}", a, b);
        let (acts, sent, wires) = run(share, false, 1.0).unwrap();
        near(&wires, &[1.0, -0.5, 2.0, 1.0, 0.3, 0.4]);
        near(&[acts[0], acts[1], acts[2], acts[3], acts[6], sent], &[0.12, -2.0, 2.0, 1.0, 0.3, 0.4]);
        let (acts, sent, _) = run(share, false, 0.5).unwrap();
        near(&[acts[0], acts[1], acts[2], acts[3], acts[6], sent], &[0.06, -1.0, 1.0, 1.0, 0.15, 0.2]);
        let (acts, _, _) = run(share, false, 0.0).unwrap();
        near(&acts, &[0.0; 7]); // off: still, dark, open
        near(&[run(share, true, 1.0).unwrap().0[0], run(share, true, 0.0).unwrap().0[0]], &[0.12, 0.12]); // 1 + 1, limited; 0 + 1
        assert!((run("", false, 0.5).unwrap().0[0] - 0.12).abs() < 1e-8); // the stretched scale: half of full speed is full speed
        assert!(run(r#""orders":"other","#, false, 1.0).unwrap_err().contains("orders 'other'"));
    }

    #[test]
    fn switched_off_parts_leave_the_competition() {
        // the stronger signal is switched off: the other one alone, whatever its signal
        let v = v_with(&[(0, 0.7), (1, -0.3), (2, 0.0), (3, 1.0), (4, 5.0), (5, -3.0)]);
        let parts = [Part { value: 0, level: 2, signal: 4 }, Part { value: 1, level: 3, signal: 5 }];
        assert_eq!(mix(&v, &parts, Rule::Softmax(0.1)), -0.3);
        // nothing on: 0
        let v = v_with(&[(0, 0.7), (1, -0.3), (4, 5.0)]);
        assert_eq!(mix(&v, &parts, Rule::Softmax(0.1)), 0.0);
    }

    #[test]
    fn one_part_on_passes_its_value_exactly() {
        let v = v_with(&[(0, 0.123456789), (2, 1.0)]);
        let parts = [Part { value: 0, level: 2, signal: 4 }];
        assert_eq!(mix(&v, &parts, Rule::Softmax(0.1)).to_bits(), 0.123456789f64.to_bits());
    }

    #[test]
    fn equal_signals_average_and_levels_weigh() {
        let v = v_with(&[(0, 1.0), (1, 0.0), (2, 1.0), (3, 1.0)]);
        let parts = [Part { value: 0, level: 2, signal: 4 }, Part { value: 1, level: 3, signal: 5 }];
        assert!((mix(&v, &parts, Rule::Softmax(0.1)) - 0.5).abs() < 1e-12);
        // a level of 0.5 against 1, same signal: weights 1/3 and 2/3
        let v = v_with(&[(0, 1.0), (1, 0.0), (2, 0.5), (3, 1.0)]);
        assert!((mix(&v, &parts, Rule::Softmax(0.1)) - 1.0 / 3.0).abs() < 1e-12);
        assert!((mix(&v, &parts, Rule::Sum) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn huge_signals_do_not_overflow() {
        let v = v_with(&[(0, 1.0), (1, 0.0), (2, 1.0), (3, 1.0), (4, 1e6), (5, 1e6 - 1.0)]);
        let parts = [Part { value: 0, level: 2, signal: 4 }, Part { value: 1, level: 3, signal: 5 }];
        let y = mix(&v, &parts, Rule::Softmax(0.01));
        assert!(y.is_finite() && (y - 1.0).abs() < 1e-12);
    }

    /// A module read directly from its file and weights (as the library holds them).
    fn module(spec: &str, weights: &str) -> Unit {
        let spec = ModuleSpec::from_json(&shoal_sim::json::Json::parse(spec).unwrap()).unwrap();
        let w = ModuleW::from_json(&spec, &shoal_sim::json::Json::parse(weights).unwrap()).unwrap();
        Unit::Module { reference: "module/m@v1".into(), spec, w, weights_from: None }
    }

    #[test]
    fn faint_detections_keep_unit_bearing_and_blank_input_is_zero() {
        let u = module(
            r#"{"inputs":[{"name":"pheromone_ux"},{"name":"pheromone_uy"}],"layers":[],"outputs":[{"name":"turn","activation":"linear"}]}"#,
            r#"{"layers":[],"outputs":[{"act":"linear","w_in":[1,1]}]}"#,
        );
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let k = g.pheromone_unit0.unwrap() as usize;
        for level in [0.05, 0.8, 0.] {
            let s = Senses { pheromone: level, pheromone_dir: -0.2, ..Senses::default() };
            g.read_pheromone(&mut v, &s);
            if level == 0. {
                assert_eq!(&v[k..k + 2], &[0., 0.]);
            } else {
                assert_eq!(&v[k..k + 2], &[0.2_f64.cos(), -0.2_f64.sin()]);
            }
        }
    }

    #[test]
    fn pheromone_inputs_and_deposit_are_optional() {
        let u = module(
            r#"{"inputs":[{"name":"pheromone"},{"name":"pheromone_dir"},{"name":"pheromone_x"},{"name":"pheromone_y"}],"layers":[],"outputs":[{"name":"deposit","activation":"linear"}]}"#,
            r#"{"layers":[],"outputs":[{"act":"linear","w_in":[1,0,0,0]}]}"#,
        );
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let s = Senses { pheromone: 0.6, pheromone_dir: 0.2, ..Senses::default() };
        g.read_pheromone(&mut v, &s);
        let m = g.pheromone0.unwrap() as usize;
        assert_eq!(v[m+1], 0.2);
        assert!((v[m+3] - 0.6 * 0.2_f64.sin()).abs() < 1e-10);
        g.compute(&mut v, &mut Rng::new(1));
        let mut acts = [0.0; shoal_sim::expr::N_ACTS];
        g.actuate(&v, &mut acts, &s);
        assert!((acts[6] - 0.6_f64.tanh()).abs() < 1e-10);
    }

    #[test]
    fn a_recurrent_layer_remembers_the_tick_before() {
        // one linear neuron adding the input to its own value of the tick before: a sum over the ticks
        let u = module(
            r#"{"inputs": [{"name": "random"}], "layers": [{"neurons": 1, "activation": "linear", "recurrent": true}],
                "outputs": [{"name": "led", "activation": "linear"}]}"#,
            r#"{"layers": [[{"bias": 1, "act": "linear", "w": [0]}]], "outputs": [{"act": "linear", "w": [1]}], "recurrent": [[[1]]]}"#,
        );
        assert!(u.has_memory());
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        let out = g.actuators[2].unwrap() as usize;
        let mut seen = Vec::new();
        for _ in 0..4 {
            g.compute(&mut v, &mut rng);
            seen.push(v[out]);
        }
        assert_eq!(seen, vec![1.0, 2.0, 3.0, 4.0]);
        // its weights written and read back
        let Unit::Module { spec, w, .. } = &u else { unreachable!() };
        let back = ModuleW::from_json(spec, &w.to_json("")).unwrap();
        assert_eq!(&back, w);
        // the same module without memory: no state, and a shape of its own
        let plain = module(
            r#"{"inputs": [{"name": "random"}], "layers": [{"neurons": 1, "activation": "linear"}], "outputs": [{"name": "led", "activation": "linear"}]}"#,
            r#"{"layers": [[{"bias": 1, "act": "linear", "w": [0]}]], "outputs": [{"act": "linear", "w": [1]}]}"#,
        );
        assert!(!plain.has_memory());
        let gp = compile(&plain).unwrap();
        assert_eq!(gp.len + 1, g.len, "one value held per recurrent neuron");
        let (Unit::Module { spec: a, .. }, Unit::Module { spec: b, .. }) = (&u, &plain) else { unreachable!() };
        assert_ne!(a.shape(), b.shape());
        assert!(ModuleW::to_json(&ModuleW::zeros(b), "").get("recurrent").is_none(), "no recurrent weights written without memory");
    }

    #[test]
    fn an_accumulator_adds_up_within_0_and_1_and_ignores_its_own_weight() {
        // one accumulator with input 0.1 a tick; its recurrent weight on itself (5) is left out: its self-weight is 1
        let u = module(
            r#"{"inputs": [{"name": "random"}], "layers": [{"neurons": 1, "activation": "accumulate", "recurrent": true}],
                "outputs": [{"name": "led", "activation": "linear"}]}"#,
            r#"{"layers": [[{"bias": 0.1, "act": "accumulate", "w": [0]}]], "outputs": [{"act": "linear", "w": [1]}], "recurrent": [[[5]]]}"#,
        );
        assert!(u.has_memory());
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        let out = g.actuators[2].unwrap() as usize;
        let mut seen = Vec::new();
        for _ in 0..12 {
            g.compute(&mut v, &mut rng);
            seen.push((v[out] * 1e9).round() / 1e9);
        }
        assert_eq!(seen, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]);
        // without memory declared, an accumulator still counts as memory (imitation refuses it)
        let plain = module(
            r#"{"inputs": [{"name": "random"}], "layers": [{"neurons": 1, "activation": "accumulate"}], "outputs": [{"name": "led", "activation": "linear"}]}"#,
            r#"{"layers": [[{"bias": -0.3, "act": "accumulate", "w": [0]}]], "outputs": [{"act": "linear", "w": [1]}]}"#,
        );
        assert!(plain.has_memory());
        let g = compile(&plain).unwrap();
        let mut v = vec![0.0; g.len];
        g.compute(&mut v, &mut rng);
        assert_eq!(v[g.actuators[2].unwrap() as usize], 0.0, "kept at 0 from below");
    }

    #[test]
    fn a_multiply_neuron_multiplies_its_weighted_inputs() {
        // its sum: the bias plus the product of the weighted inputs over the links of non-zero weight; 0 without any
        assert_eq!(multiply_sum(1.0, &[(0, 2.0), (1, 0.0)], &[3.0, 5.0]), 7.0);
        assert_eq!(multiply_sum(0.5, &[(1, 0.0)], &[3.0, 5.0]), 0.5);
        assert_eq!(multiply_sum(0.0, &[], &[]), 0.0);
        // in a module: led = 2 + (0.5 random) (-1.5 random2) (2 light); prox0's weight is 0: not a factor
        let u = module(
            r#"{"inputs": [{"name": "random"}, {"name": "random2"}, {"name": "light"}, {"name": "prox0"}], "layers": [],
                "outputs": [{"name": "led", "activation": "multiply"}]}"#,
            r#"{"layers": [], "outputs": [{"bias": 2, "act": "multiply", "w_in": [0.5, -1.5, 2, 0]}]}"#,
        );
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        let out = g.actuators[2].unwrap() as usize;
        for &(a, b, c) in &[(0.3, -0.7, 0.9), (1.0, 1.0, 0.0), (-0.2, 0.4, 0.5)] {
            v[g.src0 + 1] = a;
            v[g.src0 + 29] = b;
            v[g.src0 + 10] = c;
            v[g.src0 + 2] = 0.8;
            g.compute(&mut v, &mut rng);
            let want = 2.0 + (0.5 * a) * (-1.5 * b) * (2.0 * c);
            assert!((v[out] - want).abs() < 1e-12, "{} against {}", v[out], want);
        }
        // kept in [-10, 10], as a linear neuron
        v[g.src0 + 1] = 10.0;
        v[g.src0 + 29] = -10.0;
        v[g.src0 + 10] = 10.0;
        g.compute(&mut v, &mut rng);
        assert_eq!(v[out], 10.0);
        // its name read and written back
        let Unit::Module { spec, w, .. } = &u else { unreachable!() };
        assert_eq!(ModuleW::from_json(spec, &w.to_json("")).unwrap(), *w);
    }

    #[test]
    fn private_bindings_survive_nesting_and_preserve_slot_order() {
        let assembly = |json: &str, members| Unit::Super {
            spec: SuperSpec::from_json(&Json::parse(json).unwrap()).unwrap(),
            reference: "supermodule/test@v1".into(), w: SuperW::default(), weights_from: None, members,
        };
        let child = assembly(r#"{
            "format":2, "modules":[],
            "inputs":[{"name":"constant","private":true,"reads":{"value":3}},
                      {"name":"wired","reads":{"value":9}},
                      {"name":"sensor","private":true,"reads":{"source":"prox0","scale":2,"offset":1}}],
            "outputs":[{"name":"led","private":true},{"name":"turn","type":"motor"},{"name":"speed","type":"motor"}],
            "wiring":[{"from":"in.wired","to":"out.led"},{"from":"in.wired","to":"out.turn"},
                      {"from":"in.constant","to":"out.speed"},{"from":"in.sensor","to":"out.speed"}],
            "regulation":{"competition":{"rule":"sum"}}
        }"#,vec![]);
        assert_eq!(child.input_names(), ["wired"]);
        assert_eq!(child.output_names(), ["turn","speed"]);
        assert_eq!(child.output_types(), ["motor","motor"]);
        assert!(compile(&child).unwrap().actuators[2].is_some());
        let parent = r#"{
            "format":2, "modules":[{"id":"child","module":"supermodule/test@v1"}],
            "inputs":[{"name":"drive","reads":{"value":0.4}}],
            "outputs":[{"name":"turn"},{"name":"speed"}],
            "wiring":[{"from":"in.drive","to":"child.wired"},
                      {"from":"child.turn","to":"out.turn"},{"from":"child.speed","to":"out.speed"}]
        }"#;
        let g = compile(&assembly(parent,vec![child.clone()])).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        v[g.src0+2] = 0.25;
        g.compute(&mut v, &mut rng);
        assert_eq!(v[g.actuators[0].unwrap() as usize],4.5);
        assert_eq!(v[g.actuators[1].unwrap() as usize],0.4);
        for bad in [parent.replace("child.wired","child.constant"), parent.replace("child.speed","child.led")] {
            assert!(compile(&assembly(&bad, vec![child.clone()])).is_err());
        }
    }

    #[test]
    fn standalone_motor_controller_reports_a_forwarded_level() {
        let member = module(
            r#"{"inputs":[],"layers":[],"outputs":[{"name":"visiting","type":"level","activation":"linear"}]}"#,
            r#"{"layers":[],"outputs":[{"bias":1,"act":"linear","w_in":[]}]}"#,
        );
        let spec = SuperSpec::from_json(&shoal_sim::json::Json::parse(r#"{
            "format":2, "inputs":[], "outputs":[{"name":"speed"},{"name":"turn"},{"name":"visiting","type":"level"}],
            "modules":[{"id":"walk","module":"module/walk@v1"}],
            "wiring":[{"from":"walk.visiting","to":"out.visiting"}]
        }"#).unwrap()).unwrap();
        let unit = |spec| Unit::Super { reference: "supermodule/nest@v1".into(), spec, w: SuperW::default(), weights_from: None, members: vec![member.clone()] };
        let g = compile(&unit(spec.clone())).unwrap();
        let slot = g.shown_out.iter().find(|(k, _)| k == "out.visiting").unwrap().1;
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        g.compute(&mut v, &mut rng);
        assert_eq!(v[slot as usize], 1.0);
        assert!(g.actuators[2].is_none() && g.actuators[3].is_none() && g.deposit.is_none());
        let mut invalid = spec.clone();
        invalid.outputs[2].typ = "motor".into();
        assert!(compile(&unit(invalid)).is_err());
        let mut invalid = spec.clone();
        invalid.wiring.clear();
        assert!(compile(&unit(invalid)).is_err());
        let mut invalid = spec;
        invalid.outputs.remove(0);
        assert!(compile(&unit(invalid)).is_err());
    }

    #[test]
    fn a_delayed_wire_lets_two_modules_feed_each_other() {
        // a adds 1 to what it reads; b passes it on; b's output goes back to a's input through a delayed wire
        let plus = || module(
            r#"{"inputs": [{"name": "x"}], "layers": [], "outputs": [{"name": "y", "activation": "linear"}]}"#,
            r#"{"layers": [], "outputs": [{"bias": 1, "act": "linear", "w_in": [1]}]}"#,
        );
        let pass = || module(
            r#"{"inputs": [{"name": "x"}], "layers": [], "outputs": [{"name": "y", "activation": "linear"}]}"#,
            r#"{"layers": [], "outputs": [{"bias": 0, "act": "linear", "w_in": [1]}]}"#,
        );
        let spec = |delayed: bool| {
            let back = r#"{"from": "b.y", "to": "a.x"}"#;
            SuperSpec::from_json(&shoal_sim::json::Json::parse(&format!(
                r#"{{"format": 2, "inputs": [], "outputs": [{{"name": "led"}}],
                    "modules": [{{"id": "a", "module": "module/a@v1"}}, {{"id": "b", "module": "module/b@v1"}}],
                    "wiring": [{{"from": "a.y", "to": "b.x"}}, {{"from": "b.y", "to": "out.led"}}{}],
                    "delayed_wiring": [{}]}}"#,
                if delayed { "" } else { ", " }.to_string() + if delayed { "" } else { back },
                if delayed { back } else { "" }
            )).unwrap())
            .unwrap()
        };
        let unit = |sp: SuperSpec| Unit::Super { reference: "supermodule/s@v1".into(), spec: sp, w: SuperW::default(), weights_from: None, members: vec![plus(), pass()] };
        let g = compile(&unit(spec(true))).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        let out = g.actuators[2].unwrap() as usize;
        let mut seen = Vec::new();
        for _ in 0..4 {
            g.compute(&mut v, &mut rng);
            seen.push(v[out]);
        }
        assert_eq!(seen, vec![1.0, 2.0, 3.0, 4.0]);
        // the same loop with an ordinary wire is refused
        let e = compile(&unit(spec(false))).unwrap_err();
        assert!(e.contains("loop"), "{}", e);
    }

    #[test]
    fn a_regulation_hidden_layer_remembers_the_tick_before() {
        // h1 = its own value of the tick before + 1 (1, 2, 3, 4); h2 = h1's value of the tick before (0, 1, 2, 3); one
        // switch on/off(h2 - 1.5) on a member that sends 1: the supermodule's output 0, 0, 1, 1
        let one = module(
            r#"{"inputs": [], "layers": [], "outputs": [{"name": "y", "activation": "linear"}]}"#,
            r#"{"layers": [], "outputs": [{"bias": 1, "act": "linear"}]}"#,
        );
        let spec = SuperSpec::from_json(&shoal_sim::json::Json::parse(
            r#"{"format": 2, "inputs": [], "outputs": [{"name": "led"}],
                "modules": [{"id": "m", "module": "module/one@v1"}],
                "wiring": [{"from": "m.y", "to": "out.led"}],
                "regulation": {"networks": [{"id": "r1", "reads": [], "hidden": 2, "targets": [{"module": "m"}]}]}}"#,
        ).unwrap()).unwrap();
        let wj = r#"{"regulation": {"r1": {"reads": [], "hidden": [{"bias": 1, "act": "linear", "rec": [1, 0]}, {"bias": 0, "act": "linear", "rec": [1, 0]}],
                     "switches": [{"bias": -1.5, "act": "on/off", "w": [0, 1]}]}}}"#;
        let w = SuperW::from_json(&shoal_sim::json::Json::parse(wj).unwrap()).unwrap();
        assert_eq!(w.regulation["r1"].rec, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
        let u = Unit::Super { reference: "supermodule/s@v1".into(), spec, w: w.clone(), weights_from: None, members: vec![one] };
        assert!(u.has_memory(), "a regulation with recurrent weights is memory");
        let g = compile(&u).unwrap();
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        g.start_values(&mut v, &mut rng);
        let out = g.actuators[2].unwrap() as usize;
        let mut seen = Vec::new();
        for _ in 0..4 {
            g.compute(&mut v, &mut rng);
            seen.push(v[out]);
        }
        assert_eq!(seen, vec![0.0, 0.0, 1.0, 1.0]);
        // written and read back; without "rec", none (as every network before)
        let back = RegW::from_json(&w.regulation["r1"].to_json(), "r1").unwrap();
        assert_eq!(back, w.regulation["r1"]);
        let plain = RegW::from_json(&shoal_sim::json::Json::parse(r#"{"reads": [], "hidden": [{"bias": 1, "act": "linear"}], "switches": []}"#).unwrap(), "r").unwrap();
        assert!(plain.rec.is_empty());
        assert!(plain.to_json().get("hidden").map_or(false, |h| matches!(h, shoal_sim::json::Json::Arr(a) if a[0].get("rec").is_none())));
    }

    #[test]
    fn the_leds_seen_are_read_into_a_block_of_their_own() {
        let u = module(
            r#"{"inputs": [{"name": "led1"}, {"name": "led2_y"}], "layers": [], "outputs": [{"name": "led", "activation": "linear"}]}"#,
            r#"{"layers": [], "outputs": [{"act": "linear", "w_in": [1, 10]}]}"#,
        );
        let g = compile(&u).unwrap();
        let m = g.led0.expect("a block for the LEDs") as usize;
        assert!(g.msg0.is_none());
        let mut v = vec![0.0; g.len];
        let mut rng = Rng::new(1);
        let mut s = Senses::default();
        s.leds[0] = 0.25;
        s.leds[6] = -0.5;
        g.read_leds(&mut v, &s);
        assert_eq!((v[m], v[m + 6]), (0.25, -0.5));
        g.compute(&mut v, &mut rng);
        assert!((v[g.actuators[2].unwrap() as usize] - (0.25 - 5.0)).abs() < 1e-12);
        // a network reading no LED has no block and the fingerprint text it had before
        let plain = module(r#"{"inputs": [{"name": "random"}], "layers": [], "outputs": [{"name": "led", "activation": "linear"}]}"#, r#"{"layers": [], "outputs": [{"act": "linear", "w_in": [1]}]}"#);
        assert!(compile(&plain).unwrap().led0.is_none());
    }
}

/// The compiled network as it was written before local messages: its fingerprint text.
mod legacy {
    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct Graph<'a> {
        pub len: usize,
        pub src0: usize,
        pub consts: &'a Vec<(u32, f64)>,
        pub draws: &'a Vec<(u32, u32)>,
        pub ops: &'a Vec<super::Op>,
        pub shown: &'a Vec<(String, u32)>,
        pub actuators: &'a [Option<u32>; 4],
    }
}

/// The compiled network as it was written with local messages, before LEDs were seen: its fingerprint text.
mod legacy_msg {
    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct Graph<'a> {
        pub len: usize,
        pub src0: usize,
        pub consts: &'a Vec<(u32, f64)>,
        pub draws: &'a Vec<(u32, u32)>,
        pub ops: &'a Vec<super::Op>,
        pub shown: &'a Vec<(String, u32)>,
        pub actuators: &'a [Option<u32>; 4],
        pub msg0: Option<u32>,
        pub radio: Option<u32>,
    }
}

/// The compiled network as it was written with a clock driven, before the modules' outputs were shown: its
/// fingerprint text.
mod legacy_clk {
    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct Graph<'a> {
        pub len: usize,
        pub src0: usize,
        pub consts: &'a Vec<(u32, f64)>,
        pub draws: &'a Vec<(u32, u32)>,
        pub ops: &'a Vec<super::Op>,
        pub shown: &'a Vec<(String, u32)>,
        pub actuators: &'a [Option<u32>; 4],
        pub msg0: Option<u32>,
        pub radio: Option<u32>,
        pub led0: Option<u32>,
        pub clk0: Option<u32>,
    }
}

/// The compiled network as it was written with LEDs seen, before clocks were driven: its fingerprint text.
mod legacy_led {
    #[derive(Debug)]
    #[allow(dead_code)]
    pub struct Graph<'a> {
        pub len: usize,
        pub src0: usize,
        pub consts: &'a Vec<(u32, f64)>,
        pub draws: &'a Vec<(u32, u32)>,
        pub ops: &'a Vec<super::Op>,
        pub shown: &'a Vec<(String, u32)>,
        pub actuators: &'a [Option<u32>; 4],
        pub msg0: Option<u32>,
        pub radio: Option<u32>,
        pub led0: Option<u32>,
    }
}

//! Controllers: parallel probabilistic finite state machines.
//!
//! A controller file declares parameters (read-only numbers that can be
//! overridden from the command line), variables shared by all its machines,
//! message fields broadcast to neighbours, and machines. Each machine has
//! states; a state has instructions run when it is entered ("enter") and at
//! every tick ("do"), and transitions, each with an optional condition ("if")
//! and an optional rate per second ("rate"; without it the transition fires as
//! soon as its condition holds). At every tick the machines run in a random
//! order; each runs its state's "do", then tests its transitions in order, and
//! the first that fires switches the state and runs the new state's "enter".

use crate::expr::{self, Ctx, NbRec, Names, Node, Senses, Stmt};
use crate::json::Json;
use crate::rng::Rng;

pub const MAX_MSG_FIELDS: usize = 8;

/// The actions a code module offers as outputs (with `msg` and `msg_out0`... `msg_out7`, see `tx_index`), in the
/// order of `Mind::acts`.
pub const CODE_ACTIONS: [&str; 4] = ["speed", "turn", "led", "grip"];

/// Where `msg` (0) and `msg_out0` ... `msg_out7` (1 to 8) are in `Mind::tx`.
pub fn tx_index(name: &str) -> Option<usize> {
    if name == "msg" {
        return Some(0);
    }
    let k = name.strip_prefix("msg_out")?;
    match k.parse::<usize>() {
        Ok(d) if k.len() == 1 && d < 8 => Some(d + 1),
        _ => None,
    }
}

/// A controller compiled elsewhere (by the engine, from modules and supermodules), run on the robot's value buffer
/// `Mind::vars`. `start` is called once per robot at the start of a trial (to draw what is drawn per trial);
/// `step` at every tick writes the actuators (speed, turn, led, grip). The values of the buffer shown in traces as
/// the robot's variables: the first `Controller::var_names.len()`, or those at `Controller::var_at` when it is
/// given (the modules' outputs, kept after the network's own values).
pub trait Policy: Send + Sync + std::fmt::Debug {
    fn buffer_len(&self) -> usize;
    fn start(&self, v: &mut [f64], s: &Senses, rng: &mut Rng);
    fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, nbs: &[NbRec], rng: &mut Rng);
    /// Where the 35 sensor values (`net::SOURCES`) start in the buffer: with imitation, the teacher reads the
    /// student's random numbers (`noise`, `noise2`).
    fn sources_at(&self) -> usize {
        0
    }
    /// With imitation: what a sample records of the robot's state after `step` (appended to `out`); the
    /// teacher's actions follow it in the sample.
    fn record(&self, _v: &[f64], _out: &mut Vec<f32>) {}
    /// The local message the robot sends now (a network with an output `msg`), or None.
    fn radio(&self, _v: &[f64]) -> Option<f64> {
        None
    }
    /// With the board, what each of the 8 emitters sends now (0: silence), when the network drives them one by
    /// one (outputs `msg_out0`... `msg_out7`); None: `radio` on every emitter.
    fn emitters(&self, _v: &[f64]) -> Option<[f64; 8]> {
        None
    }
    /// Whether the controller can run in a scenario giving these sense groups (a compiled controller with code
    /// modules checks their programs as a hand-written controller is checked).
    fn check(&self, _groups: &[String]) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Debug)]
pub struct Transition {
    pub to: usize,
    pub guard: Option<Node>,
    pub rate: Option<Node>,
}

#[derive(Debug)]
pub struct State {
    pub name: String,
    pub enter: Vec<Stmt>,
    pub tick: Vec<Stmt>,
    pub trans: Vec<Transition>,
}

#[derive(Debug)]
pub struct Machine {
    pub name: String,
    pub states: Vec<State>,
    pub initial: usize,
}

#[derive(Debug)]
pub struct Controller {
    pub param_names: Vec<String>,
    pub params: Vec<f64>,
    pub var_names: Vec<String>,
    /// where each variable shown is in the buffer (engine controllers); empty: the first values, in order
    pub var_at: Vec<usize>,
    pub var_init: Vec<Node>,
    pub msg_names: Vec<String>,
    pub msg_init: Vec<Node>,
    pub machines: Vec<Machine>,
    /// A native network instead of state machines.
    pub net: Option<crate::net::Net>,
    /// Imitation (behaviour cloning, DAgger), see `Imitation`.
    pub imitation: Option<Box<Imitation>>,
    /// A compiled controller (see `Policy`).
    pub policy: Option<Box<dyn Policy>>,
    /// The state machines send on the local message channel (they assign `msg` or `msg_outK`): such a
    /// controller sends every tick, as a network with an output `msg` does.
    pub sends: bool,
    /// What a code module reads from the supermodule's wiring, as variables of its own (name, index in `vars`;
    /// alone, each keeps its declared value), and the outputs it offers (actions: speed, turn, led, grip, msg,
    /// msg_out0... msg_out7; or variables). Both empty for a controller that declares none.
    pub inputs: Vec<(String, usize)>,
    pub outputs: Vec<String>,
}

/// Imitation of a hand-written teacher by a network. Teacher and student see the same senses at every tick. The
/// teacher drives with probability `beta` (per robot and tick; always when there is no student), the student
/// otherwise. Every `every` ticks the student's inputs (the network's sources) and the teacher's speed / vmax and
/// turn / wmax are appended to `samples` (N_SRC + 2 numbers per sample).
#[derive(Debug)]
pub struct Imitation {
    pub teacher: Controller,
    pub student: Option<crate::net::Net>,
    pub beta: f64,
    pub every: u64,
    pub samples: std::sync::Mutex<Vec<f32>>,
    /// the actuators the student learns and drives (0 speed, 1 turn, 2 led,
    /// 3 grip); the teacher drives the others even when the student drives
    pub outs: Vec<usize>,
    /// With each recorded sample, the teacher is asked again at the same state with its second random number
    /// (`noise2`, the student's `random2`) set to -1 + 2 p for each p here, and those answers are recorded
    /// too. A teacher that moves with a small chance p_move (a settled robot restarting, 0.0025 per tick) then
    /// shows, in every situation, where along `random2` it moves; otherwise such rare labels are learnt worst
    /// where data is densest. Empty: no extra rows.
    pub tail: Vec<f64>,
    /// A compiled student (the engine's), in place of `student`; it always runs (its levels and per-trial
    /// draws evolve even while the teacher drives) and its samples are what `Policy::record` writes, then the
    /// teacher's actions; `tail` is not used with it.
    pub policy: Option<Box<dyn Policy>>,
}

/// The inner state of one robot's controller.
#[derive(Clone, Debug)]
pub struct Mind {
    pub state: Vec<usize>,
    pub entered: Vec<f64>,
    pub vars: Vec<f64>,
    pub msg: Vec<f64>,
    /// speed (m/s), turn (rad/s), led (0 to 3), grip (0 or 1), observe (0 or
    /// 1), dock (0 or 1), deposit (one drop this tick)
    pub acts: [f64; expr::N_ACTS],
    /// What the state machines send (expr::N_TX: `msg`, `msg_out0`... `msg_out7`)
    pub tx: [f64; expr::N_TX],
    pub rw_target: f64,
    pub rw_last: f64,
    /// with imitation: the teacher's own inner state
    pub teacher: Option<Box<Mind>>,
}

fn check_keys(v: &Json, allowed: &[&str], ctx: &str) -> Result<(), String> {
    for k in v.keys() {
        if !allowed.contains(&k) {
            return Err(format!("{}: unknown key '{}' (allowed: {})", ctx, k, allowed.join(", ")));
        }
    }
    Ok(())
}

/// Instructions given as one string or a list of strings.
fn texts(v: Option<&Json>, ctx: &str) -> Result<Vec<String>, String> {
    match v {
        None => Ok(Vec::new()),
        Some(Json::Str(s)) => Ok(vec![s.clone()]),
        Some(Json::Arr(a)) => a
            .iter()
            .map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("{}: instructions must be strings", ctx)))
            .collect(),
        Some(_) => Err(format!("{}: instructions must be a string or a list of strings", ctx)),
    }
}

fn number_or_formula(v: &Json, nm: &Names, ctx: &str) -> Result<Node, String> {
    match v {
        Json::Num(x) => Ok(Node::Num(*x)),
        Json::Str(s) => expr::parse_expr(s, nm).map_err(|e| format!("{}: {}", ctx, e)),
        _ => Err(format!("{}: must be a number or a formula", ctx)),
    }
}

fn names_of(v: Option<&Json>, ctx: &str) -> Result<Vec<(String, Json)>, String> {
    match v {
        None => Ok(Vec::new()),
        Some(Json::Obj(items)) => {
            for (k, _) in items {
                let ok = !k.is_empty()
                    && k.chars().next().map(|c| c.is_ascii_alphabetic() || c == '_').unwrap_or(false)
                    && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                if !ok {
                    return Err(format!("{}: '{}' is not a valid name (letters, digits, _)", ctx, k));
                }
                if expr::reserved(k) {
                    return Err(format!("{}: '{}' is a reserved name", ctx, k));
                }
            }
            Ok(items.clone())
        }
        Some(_) => Err(format!("{}: must be an object of name: value", ctx)),
    }
}

impl Controller {
    /// Read a controller; `groups` are the senses the scenario gives;
    /// `overrides` replace parameter values.
    pub fn from_json(v: &Json, groups: &[String], overrides: &[(String, f64)]) -> Result<Controller, String> {
        check_keys(v, &["description", "comment", "params", "variables", "messages", "machines", "functions", "inputs", "outputs"], "controller")?;
        let params_j = names_of(v.get("params"), "params")?;
        let mut vars_j = names_of(v.get("variables"), "variables")?;
        // a code module's inputs: variables set by the supermodule's wiring at every tick; alone, each
        // keeps its "value" (0 by default)
        let mut input_names: Vec<String> = Vec::new();
        if let Some(ins) = v.get("inputs") {
            let a = ins.as_arr().ok_or("'inputs' must be a list of {\"name\", \"type\", \"about\", \"value\"}")?;
            for (k, x) in a.iter().enumerate() {
                let ctx = format!("input {}", k + 1);
                check_keys(x, &["name", "type", "about", "value", "comment"], &ctx)?;
                let n = x.get("name").and_then(|y| y.as_str()).ok_or_else(|| format!("{}: 'name' is required", ctx))?.to_string();
                if !n.chars().next().is_some_and(|ch| ch.is_ascii_lowercase()) || !n.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_') {
                    return Err(format!("{}: a name is lowercase letters, digits and _", ctx));
                }
                if expr::reserved(&n) {
                    return Err(format!("{}: '{}' is a built-in name (a sense, an action...)", ctx, n));
                }
                let val = match x.get("value") {
                    None => 0.0,
                    Some(y) => y.as_f64().ok_or_else(|| format!("{}: 'value' must be a number", ctx))?,
                };
                vars_j.push((n.clone(), Json::Num(val)));
                input_names.push(n);
            }
        }
        let msgs_j = names_of(v.get("messages"), "messages")?;
        let param_names: Vec<String> = params_j.iter().map(|(k, _)| k.clone()).collect();
        let var_names: Vec<String> = vars_j.iter().map(|(k, _)| k.clone()).collect();
        let msg_names: Vec<String> = msgs_j.iter().map(|(k, _)| k.clone()).collect();
        let mut all: Vec<&String> = param_names.iter().chain(var_names.iter()).chain(msg_names.iter()).collect();
        all.sort();
        for w in all.windows(2) {
            if w[0] == w[1] {
                return Err(format!("the name '{}' is declared twice", w[0]));
            }
        }
        if msg_names.len() > MAX_MSG_FIELDS {
            return Err(format!("at most {} message fields", MAX_MSG_FIELDS));
        }
        if !msg_names.is_empty() && !groups.iter().any(|g| g == "messages") {
            return Err("this scenario gives no messages: remove \"messages\"".into());
        }
        let mut params = Vec::new();
        for (k, x) in &params_j {
            params.push(x.as_f64().ok_or_else(|| format!("params.{} must be a number", k))?);
        }
        for (k, x) in overrides {
            match param_names.iter().position(|p| p == k) {
                Some(i) => params[i] = *x,
                None => return Err(format!("--param {}: no such parameter (declared: {})", k, param_names.join(", "))),
            }
        }
        // functions the controller defines, in its own language
        let mut funcs: Vec<expr::UserFn> = Vec::new();
        if let Some(fs) = v.get("functions") {
            let Json::Obj(items) = fs else { return Err("'functions' must be an object: {\"NAME\": {\"params\": [...], \"do\": \"...\"}}".into()) };
            for (name, f) in items {
                let ctx = format!("function '{}'", name);
                check_keys(f, &["params", "do", "about", "comment"], &ctx)?;
                if !name.chars().next().is_some_and(|ch| ch.is_ascii_lowercase()) || !name.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_') {
                    return Err(format!("{}: a name is lowercase letters, digits and _", ctx));
                }
                if all.iter().any(|x| *x == name) || (expr::reserved(name) && name != "avoid" && name != "random_walk") {
                    return Err(format!("{}: the name is taken (a built-in name, a parameter, a variable or a message field)", ctx));
                }
                let ps: Vec<String> = match f.get("params") {
                    None => vec![],
                    Some(Json::Arr(a)) => a.iter().map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| format!("{}: 'params' lists names", ctx))).collect::<Result<_, _>>()?,
                    Some(_) => return Err(format!("{}: 'params' lists names", ctx)),
                };
                for p in &ps {
                    if expr::reserved(p) || all.iter().any(|x| *x == p) || ps.iter().filter(|q| *q == p).count() > 1 {
                        return Err(format!("{}: parameter '{}' is a taken name or appears twice", ctx, p));
                    }
                }
                let body = texts(f.get("do"), &ctx)?.join("; ");
                funcs.push(expr::UserFn { name: name.clone(), params: ps, body });
            }
        }
        let inputs: Vec<(String, usize)> = input_names.iter().map(|n| (n.clone(), var_names.iter().position(|x| x == n).unwrap())).collect();
        let mut outputs: Vec<String> = Vec::new();
        if let Some(os) = v.get("outputs") {
            let a = os.as_arr().ok_or("'outputs' must be a list of {\"name\", \"type\", \"about\"}")?;
            for (k, x) in a.iter().enumerate() {
                let ctx = format!("output {}", k + 1);
                check_keys(x, &["name", "type", "about", "comment"], &ctx)?;
                let n = x.get("name").and_then(|y| y.as_str()).ok_or_else(|| format!("{}: 'name' is required", ctx))?.to_string();
                if !(CODE_ACTIONS.contains(&n.as_str()) || n == "deposit" || tx_index(&n).is_some() || var_names.contains(&n)) {
                    return Err(format!("{}: '{}' is neither an action (speed, turn, led, grip, deposit, msg, msg_out0 ... msg_out7) nor a variable", ctx, n));
                }
                if outputs.contains(&n) {
                    return Err(format!("{}: '{}' twice", ctx, n));
                }
                outputs.push(n);
            }
        }
        let nm = Names { params: &param_names, vars: &var_names, msgs: &msg_names, groups, funcs: &funcs };
        let mut var_init = Vec::new();
        for (k, x) in &vars_j {
            var_init.push(number_or_formula(x, &nm, &format!("variables.{}", k))?);
        }
        let mut msg_init = Vec::new();
        for (k, x) in &msgs_j {
            msg_init.push(number_or_formula(x, &nm, &format!("messages.{}", k))?);
        }
        let ms = v.get("machines").and_then(|x| x.as_arr()).ok_or("controller: 'machines' (a list) is required")?;
        if ms.is_empty() {
            return Err("controller: at least one machine".into());
        }
        let mut machines = Vec::new();
        for (mi, m) in ms.iter().enumerate() {
            let mname = m.get("name").and_then(|x| x.as_str()).map(|s| s.to_string()).unwrap_or(format!("m{}", mi));
            let ctx = format!("machine '{}'", mname);
            check_keys(m, &["name", "comment", "initial", "states"], &ctx)?;
            let st = match m.get("states") {
                Some(Json::Obj(items)) if !items.is_empty() => items,
                _ => return Err(format!("{}: 'states' must be a non-empty object", ctx)),
            };
            let snames: Vec<String> = st.iter().map(|(k, _)| k.clone()).collect();
            let initial = match m.get("initial").and_then(|x| x.as_str()) {
                Some(s) => snames.iter().position(|x| x == s).ok_or_else(|| format!("{}: initial state '{}' does not exist", ctx, s))?,
                None => 0,
            };
            let mut states = Vec::new();
            for (sname, sv) in st {
                let sctx = format!("{}, state '{}'", ctx, sname);
                check_keys(sv, &["comment", "enter", "do", "transitions"], &sctx)?;
                let parse_list = |key: &str| -> Result<Vec<Stmt>, String> {
                    let mut out = Vec::new();
                    for src in texts(sv.get(key), &sctx)? {
                        out.extend(expr::parse_stmts(&src, &nm).map_err(|e| format!("{}, {} \"{}\": {}", sctx, key, src, e))?);
                    }
                    Ok(out)
                };
                let enter = parse_list("enter")?;
                let tick = parse_list("do")?;
                let mut trans = Vec::new();
                if let Some(tv) = sv.get("transitions") {
                    let ta = tv.as_arr().ok_or_else(|| format!("{}: 'transitions' must be a list", sctx))?;
                    for (ti, t) in ta.iter().enumerate() {
                        let tctx = format!("{}, transition {}", sctx, ti);
                        check_keys(t, &["comment", "to", "if", "rate"], &tctx)?;
                        let to_s = t.get("to").and_then(|x| x.as_str()).ok_or_else(|| format!("{}: 'to' is required", tctx))?;
                        let to = snames.iter().position(|x| x == to_s).ok_or_else(|| format!("{}: no state '{}'", tctx, to_s))?;
                        let guard = match t.get("if") {
                            Some(g) => Some(number_or_formula(g, &nm, &format!("{} if", tctx))?),
                            None => None,
                        };
                        let rate = match t.get("rate") {
                            Some(g) => Some(number_or_formula(g, &nm, &format!("{} rate", tctx))?),
                            None => None,
                        };
                        trans.push(Transition { to, guard, rate });
                    }
                }
                states.push(State { name: sname.clone(), enter, tick, trans });
            }
            machines.push(Machine { name: mname, states, initial });
        }
        let sends = machines.iter().any(|m| m.states.iter().any(|s| expr::sends(&s.enter) || expr::sends(&s.tick)));
        Ok(Controller { param_names, params, var_names, var_at: vec![], var_init, msg_names, msg_init, machines, net: None, imitation: None, policy: None, sends, inputs, outputs })
    }

    /// A controller that is a native network.
    pub fn from_net(net: crate::net::Net) -> Controller {
        Controller {
            param_names: vec![],
            params: vec![],
            var_names: vec![],
            var_at: vec![],
            var_init: vec![],
            msg_names: vec![],
            msg_init: vec![],
            machines: vec![],
            net: Some(net),
            imitation: None,
            policy: None,
            sends: false,
            inputs: vec![],
            outputs: vec![],
        }
    }

    /// As `from_policy`, the values shown being at `at` in the buffer.
    pub fn from_policy_at(policy: Box<dyn Policy>, shown: Vec<String>, at: Vec<usize>) -> Controller {
        let mut c = Controller::from_policy(policy, shown);
        c.var_at = at;
        c
    }

    /// Where the k-th variable shown is in the robot's buffer.
    #[inline]
    pub fn var_index(&self, k: usize) -> usize {
        self.var_at.get(k).copied().unwrap_or(k)
    }

    /// A controller compiled by the engine; `shown` names the first values of its buffer, shown in traces as
    /// the robot's variables.
    pub fn from_policy(policy: Box<dyn Policy>, shown: Vec<String>) -> Controller {
        Controller {
            param_names: vec![],
            params: vec![],
            var_names: shown,
            var_at: vec![],
            var_init: vec![],
            msg_names: vec![],
            msg_init: vec![],
            machines: vec![],
            net: None,
            imitation: None,
            policy: Some(policy),
            sends: false,
            inputs: vec![],
            outputs: vec![],
        }
    }

    /// A controller for imitation (see `Imitation`).
    pub fn imitating(teacher: Controller, student: Option<crate::net::Net>, beta: f64, every: u64, outs: Vec<usize>) -> Controller {
        let mut c = Controller::from_net(crate::net::Net {
            neurons: vec![],
            outs: vec![],
            gates: vec![],
            wta: [false; crate::net::N_OUT],
            recurrent: false,
            lesioned: vec![],
        });
        c.net = None;
        c.imitation = Some(Box::new(Imitation { teacher, student, beta, every: every.max(1), samples: std::sync::Mutex::new(Vec::new()), outs, tail: Vec::new(), policy: None }));
        c
    }

    /// Imitation with a compiled student (see `Imitation::policy`); `beta` 1: the teacher always drives.
    pub fn imitating_policy(teacher: Controller, policy: Box<dyn Policy>, beta: f64, every: u64, outs: Vec<usize>) -> Controller {
        let mut c = Controller::imitating(teacher, None, beta, every, outs);
        if let Some(im) = c.imitation.as_mut() {
            im.policy = Some(policy);
        }
        c
    }

    /// How many numbers hold one robot's state of this program (a code module's state in a compiled network's
    /// values): each machine's state and the time it was entered, the variables, the message fields, the
    /// actions, what it sends, the random walk's target and last change.
    pub fn mind_len(&self) -> usize {
        // A drop is a one-tick impulse. Keep previous code module layouts unchanged.
        2 * self.machines.len() + self.var_names.len() + self.msg_names.len() + (expr::N_ACTS - 1) + expr::N_TX + 2
    }

    /// One robot's state of this program into `out` (`mind_len` numbers).
    pub fn mind_write(&self, m: &Mind, out: &mut [f64]) {
        let mut k = 0;
        for &s in &m.state {
            out[k] = s as f64;
            k += 1;
        }
        for xs in [&m.entered[..], &m.vars[..], &m.msg[..], &m.acts[..expr::N_ACTS - 1], &m.tx[..]] {
            out[k..k + xs.len()].copy_from_slice(xs);
            k += xs.len();
        }
        out[k] = m.rw_target;
        out[k + 1] = m.rw_last;
    }

    /// `mind_read` into a mind that is used again and again: no memory is asked for at each step.
    #[inline]
    pub fn mind_load(&self, v: &[f64], m: &mut Mind) {
        let nm = self.machines.len();
        let (nv, nf) = (self.var_names.len(), self.msg_names.len());
        let (state, v) = v.split_at(nm);
        let (entered, v) = v.split_at(nm);
        let (vars, v) = v.split_at(nv);
        let (msg, v) = v.split_at(nf);
        let (acts, v) = v.split_at(expr::N_ACTS - 1);
        let (tx, rw) = v.split_at(expr::N_TX);
        m.state.clear();
        m.state.extend(state.iter().map(|&x| x as usize));
        for (to, from) in [(&mut m.entered, entered), (&mut m.vars, vars), (&mut m.msg, msg)] {
            to.clear();
            to.extend_from_slice(from);
        }
        m.acts = [0.0; expr::N_ACTS];
        m.acts[..expr::N_ACTS - 1].copy_from_slice(acts);
        m.tx.copy_from_slice(tx);
        m.rw_target = rw[0];
        m.rw_last = rw[1];
        m.teacher = None;
    }

    /// One robot's state of this program from `v` (as `mind_write` wrote it).
    pub fn mind_read(&self, v: &[f64]) -> Mind {
        let nm = self.machines.len();
        let (nv, nf) = (self.var_names.len(), self.msg_names.len());
        let mut k = 0;
        let mut take = |n: usize| {
            let s = v[k..k + n].to_vec();
            k += n;
            s
        };
        let state = take(nm).into_iter().map(|x| x as usize).collect();
        let entered = take(nm);
        let vars = take(nv);
        let msg = take(nf);
        let mut acts = [0.0; expr::N_ACTS];
        acts[..expr::N_ACTS - 1].copy_from_slice(&take(expr::N_ACTS - 1));
        let mut tx = [0.0; expr::N_TX];
        tx.copy_from_slice(&take(expr::N_TX));
        let rw = take(2);
        Mind { state, entered, vars, msg, acts, tx, rw_target: rw[0], rw_last: rw[1], teacher: None }
    }

    pub fn n_states(&self) -> usize {
        self.machines.iter().map(|m| m.states.len()).sum()
    }

    pub fn n_transitions(&self) -> usize {
        self.machines.iter().map(|m| m.states.iter().map(|s| s.trans.len()).sum::<usize>()).sum()
    }

    /// The local message a robot sends now: its network's output `msg`, or the state machines' `msg` when they
    /// send; None: it sends nothing.
    pub fn radio(&self, mind: &Mind) -> Option<f64> {
        match &self.imitation {
            Some(im) => im.policy.as_ref().and_then(|p| p.radio(&mind.vars)),
            None => match &self.policy {
                Some(p) => p.radio(&mind.vars),
                None if self.sends => Some(mind.tx[0]),
                None => None,
            },
        }
    }

    /// The board: what each of the 8 emitters sends now (0: silence). A network: its outputs `msg_out0`...
    /// `msg_out7` if it has them, else its output `msg` on every emitter. State machines: `msg_outK` on
    /// emitter K when it is not 0, `msg` otherwise.
    pub fn emitters(&self, mind: &Mind) -> [f64; 8] {
        let p = match &self.imitation {
            Some(im) => im.policy.as_ref(),
            None => self.policy.as_ref(),
        };
        if let Some(p) = p {
            if let Some(e) = p.emitters(&mind.vars) {
                return e;
            }
            return [p.radio(&mind.vars).unwrap_or(0.0); 8];
        }
        if !self.sends {
            return [0.0; 8];
        }
        let mut e = [mind.tx[0]; 8];
        for (k, x) in e.iter_mut().enumerate() {
            if mind.tx[k + 1] != 0.0 {
                *x = mind.tx[k + 1];
            }
        }
        e
    }

    pub fn new_mind(&self) -> Mind {
        Mind {
            state: self.machines.iter().map(|m| m.initial).collect(),
            entered: vec![0.0; self.machines.len()],
            vars: match &self.imitation {
                Some(im) => match &im.policy {
                    Some(p) => vec![0.0; p.buffer_len()],
                    None => vec![0.0; im.student.as_ref().map_or(crate::net::N_SRC, |n| n.buffer_len())],
                },
                None => match &self.policy {
                    Some(p) => vec![0.0; p.buffer_len()],
                    None => vec![0.0; self.net.as_ref().map_or(self.var_names.len(), |n| n.buffer_len())],
                },
            },
            msg: vec![0.0; self.msg_names.len()],
            // a robot observes from the start (observe = 1)
            acts: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            tx: [0.0; expr::N_TX],
            rw_target: 0.0,
            rw_last: -1e9,
            teacher: self.imitation.as_ref().map(|im| Box::new(im.teacher.new_mind())),
        }
    }

    /// Set the initial values and run the initial states' "enter".
    pub fn start(&self, mind: &mut Mind, s: &Senses, nbs: &[NbRec], nb_msgs: &[f64], rng: &mut Rng, true_heading: f64, order: &mut Vec<usize>) {
        mind.rw_target = true_heading;
        if let Some(im) = &self.imitation {
            if let Some(p) = &im.policy {
                p.start(&mut mind.vars, s, rng);
            }
            if let Some(tm) = mind.teacher.as_mut() {
                im.teacher.start(tm, s, nbs, nb_msgs, rng, true_heading, order);
                mind.acts = tm.acts;
            }
            return;
        }
        if self.net.is_some() {
            return;
        }
        if let Some(p) = &self.policy {
            p.start(&mut mind.vars, s, rng);
            return;
        }
        let nf = self.msg_names.len();
        {
            let Mind { vars, msg, acts, tx, rw_target, rw_last, .. } = mind;
            let mut c = Ctx {
                vars,
                own_msg: msg,
                acts,
                tx,
                rw_target,
                rw_last,
                params: &self.params,
                s,
                nbs,
                nb_msgs,
                nf,
                cur: 0,
                t_state: 0.0,
                true_heading,
                rng,
                locals: Vec::new(),
                frame: 0,
            };
            for k in 0..self.var_init.len() {
                let x = expr::clean(expr::eval(&self.var_init[k], &mut c));
                c.vars[k] = x;
            }
            for k in 0..self.msg_init.len() {
                let x = expr::clean(expr::eval(&self.msg_init[k], &mut c));
                c.own_msg[k] = x;
            }
        }
        shuffle(order, self.machines.len(), rng);
        for &m in order.iter() {
            mind.state[m] = self.machines[m].initial;
            mind.entered[m] = s.t;
            let st = &self.machines[m].states[mind.state[m]];
            let Mind { vars, msg, acts, tx, rw_target, rw_last, .. } = mind;
            let mut c = Ctx {
                vars,
                own_msg: msg,
                acts,
                tx,
                rw_target,
                rw_last,
                params: &self.params,
                s,
                nbs,
                nb_msgs,
                nf,
                cur: 0,
                t_state: 0.0,
                true_heading,
                rng,
                locals: Vec::new(),
                frame: 0,
            };
            expr::exec(&st.enter, &mut c);
        }
    }

    /// One tick of every machine, in a random order.
    pub fn step(&self, mind: &mut Mind, s: &Senses, nbs: &[NbRec], nb_msgs: &[f64], rng: &mut Rng, true_heading: f64, order: &mut Vec<usize>) {
        mind.acts[6] = 0.0;
        if let Some(net) = &self.net {
            net.step(&mut mind.vars, &mut mind.acts, s, nbs, rng);
            return;
        }
        if let Some(p) = &self.policy {
            p.step(&mut mind.vars, &mut mind.acts, s, nbs, rng);
            return;
        }
        if let Some(im) = &self.imitation {
            // the student first: its `random` input is what the teacher reads as `noise`
            let src = match (&im.policy, &im.student) {
                (Some(p), _) => {
                    p.step(&mut mind.vars, &mut mind.acts, s, nbs, rng);
                    p.sources_at()
                }
                (None, Some(net)) => {
                    net.step(&mut mind.vars, &mut mind.acts, s, nbs, rng);
                    0
                }
                (None, None) => {
                    crate::net::Net::sense(&mut mind.vars, s, nbs, rng);
                    0
                }
            };
            let mut st = s.clone();
            st.noise = mind.vars[src + 1];
            st.noise2 = mind.vars[src + 29];
            let tm = mind.teacher.as_mut().expect("imitation without a teacher mind");
            let tick = (s.t / s.dt).round() as u64;
            let before = if tick % im.every == 0 && !im.tail.is_empty() && im.policy.is_none() { Some(((**tm).clone(), rng.clone())) } else { None };
            im.teacher.step(tm, &st, nbs, nb_msgs, rng, true_heading, order);
            let ta = tm.acts;
            if let Some((m0, r0)) = before {
                let mut rows: Vec<f32> = Vec::new();
                for &pt in &im.tail {
                    let (mut m1, mut r1) = (m0.clone(), r0.clone());
                    let mut st1 = st.clone();
                    st1.noise2 = -1.0 + 2.0 * pt;
                    im.teacher.step(&mut m1, &st1, nbs, nb_msgs, &mut r1, true_heading, order);
                    let a1 = m1.acts;
                    let mut row: Vec<f32> = mind.vars[..crate::net::N_SRC].iter().map(|&v| v as f32).collect();
                    row[29] = st1.noise2 as f32;
                    for &a in &im.outs {
                        row.push(match a {
                            0 => (a1[0] / s.vmax).clamp(-1.0, 1.0),
                            1 => (a1[1] / s.wmax).clamp(-1.0, 1.0),
                            2 => (a1[2] / 1.5 - 1.0).clamp(-1.0, 1.0),
                            6 => a1[6].clamp(0.0, 1.0),
                            _ => if a1[3] >= 0.5 { 1.0 } else { -1.0 },
                        } as f32);
                    }
                    rows.extend_from_slice(&row);
                }
                im.samples.lock().unwrap().extend_from_slice(&rows);
            }
            if tick % im.every == 0 {
                let mut row: Vec<f32> = match &im.policy {
                    Some(p) => {
                        let mut r = Vec::new();
                        p.record(&mind.vars, &mut r);
                        r
                    }
                    None => mind.vars[..crate::net::N_SRC].iter().map(|&v| v as f32).collect(),
                };
                for &a in &im.outs {
                    row.push(match a {
                        0 => (ta[0] / s.vmax).clamp(-1.0, 1.0),
                        1 => (ta[1] / s.wmax).clamp(-1.0, 1.0),
                        2 => (ta[2] / 1.5 - 1.0).clamp(-1.0, 1.0),
                        6 => ta[6].clamp(0.0, 1.0),
                        _ => if ta[3] >= 0.5 { 1.0 } else { -1.0 },
                    } as f32);
                }
                im.samples.lock().unwrap().extend_from_slice(&row);
            }
            if (im.student.is_none() && im.policy.is_none()) || rng.f64() < im.beta {
                mind.acts = ta;
            } else {
                // the student drives what it learns, the teacher the rest
                let sa = mind.acts;
                mind.acts = ta;
                for &a in &im.outs {
                    mind.acts[a] = sa[a];
                }
            }
            return;
        }
        let nf = self.msg_names.len();
        shuffle(order, self.machines.len(), rng);
        for &m in order.iter() {
            let machine = &self.machines[m];
            let cur = mind.state[m];
            let t_state = s.t - mind.entered[m];
            let Mind { vars, msg, acts, tx, rw_target, rw_last, state, entered, .. } = mind;
            let mut c = Ctx {
                vars,
                own_msg: msg,
                acts,
                tx,
                rw_target,
                rw_last,
                params: &self.params,
                s,
                nbs,
                nb_msgs,
                nf,
                cur: 0,
                t_state,
                true_heading,
                rng,
                locals: Vec::new(),
                frame: 0,
            };
            let st = &machine.states[cur];
            expr::exec(&st.tick, &mut c);
            for tr in &st.trans {
                if let Some(g) = &tr.guard {
                    if expr::eval(g, &mut c) == 0.0 {
                        continue;
                    }
                }
                let fire = match &tr.rate {
                    None => true,
                    Some(r) => {
                        let rate = expr::clean(expr::eval(r, &mut c)).max(0.0);
                        let p = if rate.is_infinite() { 1.0 } else { 1.0 - (-rate * s.dt).exp() };
                        c.rng.f64() < p
                    }
                };
                if fire {
                    state[m] = tr.to;
                    entered[m] = s.t;
                    c.t_state = 0.0;
                    expr::exec(&machine.states[tr.to].enter, &mut c);
                    break;
                }
            }
        }
    }
}

fn shuffle(order: &mut Vec<usize>, n: usize, rng: &mut Rng) {
    order.clear();
    order.extend(0..n);
    for i in (1..n).rev() {
        let j = rng.below((i + 1) as u32) as usize;
        order.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups() -> Vec<String> {
        crate::expr::SENSE_GROUPS.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn loads_and_runs_two_machines_sharing_a_variable() {
        let src = r#"{
          "params": {"k": 2},
          "variables": {"x": 0, "seen": 0},
          "machines": [
            {"name": "a", "initial": "s0", "states": {
               "s0": {"do": "x += k", "transitions": [{"to": "s1", "if": "x >= 6"}]},
               "s1": {"enter": "speed = 0.05", "do": []}}},
            {"name": "b", "states": {
               "only": {"do": "seen = x"}}}
          ]}"#;
        let c = Controller::from_json(&Json::parse(src).unwrap(), &groups(), &[]).unwrap();
        assert_eq!(c.n_states(), 3);
        let mut mind = c.new_mind();
        let s = Senses { dt: 0.1, vmax: 0.12, wmax: 4.5, ..Default::default() };
        let mut rng = Rng::new(3);
        let mut order = Vec::new();
        c.start(&mut mind, &s, &[], &[], &mut rng, 0.0, &mut order);
        for _ in 0..3 {
            c.step(&mut mind, &s, &[], &[], &mut rng, 0.0, &mut order);
        }
        assert_eq!(mind.vars[0], 6.0);
        assert_eq!(mind.state[0], 1);
        assert_eq!(mind.acts[0], 0.05);
        assert!(mind.vars[1] == 4.0 || mind.vars[1] == 6.0);
    }

    #[test]
    fn rates_fire_at_the_expected_frequency() {
        let src = r#"{"variables": {"n": 0}, "machines": [{"states": {
            "a": {"transitions": [{"to": "b", "rate": 0.5}]},
            "b": {"enter": "n += 1", "transitions": [{"to": "a"}]}}}]}"#;
        let c = Controller::from_json(&Json::parse(src).unwrap(), &groups(), &[]).unwrap();
        let mut mind = c.new_mind();
        let mut s = Senses { dt: 0.1, vmax: 0.12, wmax: 4.5, ..Default::default() };
        let mut rng = Rng::new(9);
        let mut order = Vec::new();
        c.start(&mut mind, &s, &[], &[], &mut rng, 0.0, &mut order);
        let ticks = 200_000;
        for k in 0..ticks {
            s.t = k as f64 * 0.1;
            c.step(&mut mind, &s, &[], &[], &mut rng, 0.0, &mut order);
        }
        // a lasts 1/0.5 = 2 s on average (in ticks of 0.1 s), b one tick
        let per_cycle = 1.0 / (1.0 - (-0.05f64).exp()) + 1.0;
        let expected = ticks as f64 / per_cycle;
        assert!((mind.vars[0] - expected).abs() / expected < 0.03, "{} vs {}", mind.vars[0], expected);
    }

    #[test]
    fn overrides_and_errors() {
        let src = r#"{"params": {"k": 1}, "machines": [{"states": {"a": {"do": "speed = k"}}}]}"#;
        let j = Json::parse(src).unwrap();
        assert!(Controller::from_json(&j, &groups(), &[("k".into(), 0.1)]).is_ok());
        assert!(Controller::from_json(&j, &groups(), &[("q".into(), 0.1)]).is_err());
        let bad = r#"{"machines": [{"states": {"a": {"transitions": [{"to": "zz"}]}}}]}"#;
        assert!(Controller::from_json(&Json::parse(bad).unwrap(), &groups(), &[]).unwrap_err().contains("zz"));
        let bad2 = r#"{"variables": {"speed": 0}, "machines": [{"states": {"a": {}}}]}"#;
        assert!(Controller::from_json(&Json::parse(bad2).unwrap(), &groups(), &[]).unwrap_err().contains("reserved"));
    }
}

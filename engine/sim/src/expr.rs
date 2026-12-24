//! Formulas and instructions of the controller language.
//!
//! Every string a controller holds is parsed once, its names resolved to
//! slots (variables, parameters, senses, message fields), and the resulting
//! trees are evaluated at every tick. A formula that yields no number (0/0,
//! the square root of a negative number) gives 0 when it is stored.

use crate::rng::Rng;
use std::f64::consts::PI;

/// Default reading above which `avoid()` reacts: with the standard 15 cm
/// proximity range, an obstacle about 5 cm from the body.
pub const AVOID_THRESHOLD: f64 = 2.0 / 3.0;

/// The groups of senses a scenario can give its robots.
pub const SENSE_GROUPS: &[&str] = &[
    "fields",
    "pheromone",
    "proximity",
    "neighbours",
    "messages",
    "compass",
    "ground",
    "light",
    "light_direction",
    "led",
    "identity",
    "neighbour_headings",
    "gripper",
    "odometry",
    "objects",
    "load",
    "energy",
];

/// Number of actuators: speed, turn, led, grip, observe, dock, deposit.
pub const N_ACTS: usize = 7;

/// What a robot sends on the local message channel (scenario section "messages"): 0, `msg`, on every emitter; 1 to
/// 8, `msg_out0`... `msg_out7`, on one emitter of the board (see `Controller::emitters`); each in [-1, 1], 0 being
/// silence.
pub const N_TX: usize = 9;

pub fn wrap_angle(a: f64) -> f64 {
    let mut a = a % (2.0 * PI);
    if a > PI {
        a -= 2.0 * PI;
    } else if a <= -PI {
        a += 2.0 * PI;
    }
    a
}

/// What a robot senses at one tick (with noise already applied).
#[derive(Clone, Default, Debug)]
pub struct Senses {
    /// The robot's true heading (rad), as `Controller::step` receives it, so that a code module inside a
    /// compiled network can run `random_walk` as it runs alone; not a sense a controller reads.
    pub true_heading: f64,
    pub t: f64,
    pub dt: f64,
    pub id: f64,
    pub typ: f64,
    pub prox: [f64; 8],
    pub prox_x: f64,
    pub prox_y: f64,
    pub prox_max: f64,
    pub heading: f64,
    pub ground: f64,
    pub ground_value: f64,
    pub pheromone: f64,
    pub pheromone_dir: f64,
    pub light: f64,
    pub light_dir: f64,
    pub vmax: f64,
    pub wmax: f64,
    pub nb_range: f64,
    /// 1 while the robot carries an item.
    pub carrying: f64,
    /// Forward distance (m) and rotation (rad) of the previous tick, as the
    /// wheel encoders report them.
    pub odo_d: f64,
    pub odo_dth: f64,
    /// Objects on the floor within the object range: how many, and the
    /// distance (m) and bearing (rad) of the nearest one (0 when none).
    pub obj_count: f64,
    pub obj_dist: f64,
    pub obj_bearing: f64,
    /// How far objects and the load are perceived (m), so that a program can take a distance as a part of the
    /// range.
    pub obj_range: f64,
    pub load_range: f64,
    /// The load: 1 when it is perceived, with the distance (m) and bearing
    /// (rad) of its centre (0 when it is not).
    pub load_seen: f64,
    pub load_dist: f64,
    pub load_bearing: f64,
    /// The scalar fields of the scenario where the robot stands (`field1` to
    /// `field4`; 0 for fields the scenario does not have).
    pub fields: [f64; 4],
    /// The battery's charge as a fraction of its capacity (0 to 1), and 1
    /// when the robot's centre is on a dock pad that no robot occupies.
    pub battery: f64,
    pub pad: f64,
    /// The sense groups the scenario grants, as bits (see net::GROUPS). The simulator computes some senses
    /// whatever the scenario grants (formula controllers are checked instead); a native network reads only
    /// what this mask allows.
    pub granted: u32,
    /// A uniform random number in [-1, 1], new every tick, from a stream of its own (`noise` in the language).
    /// In imitation, the teacher reads the student's `random` input here.
    pub noise: f64,
    /// A second random number, net::mix_noise(noise) (`noise2` in the language; in imitation, the student's
    /// `random2` input).
    pub noise2: f64,
    /// What the robot reads of the local messages received this tick, in the order of net::MSG_SOURCES (all 0
    /// without the scenario's section "messages").
    pub radio: [f64; crate::net::N_MSG],
    /// The LEDs seen (net::LED_SOURCES; 0 without the scenario section "leds")
    pub leds: [f64; crate::net::N_LED],
    /// What drives a clock (net::CLOCK_SOURCES; 0 without the scenario section "clock")
    pub clock: [f64; crate::net::N_CLK],
    /// With the board, the intensity of the message decoded in each sector (net::RAB_SOURCES; 0 otherwise)
    pub rab_int: [f64; crate::net::N_RAB],
    /// A network's LED lit when its output is above this (scenario leds.lit_above); None: the default rule
    pub led_above: Option<f64>,
}

/// One neighbour as a robot perceives it.
#[derive(Clone, Copy, Default, Debug)]
pub struct NbRec {
    pub dist: f64,
    pub bearing: f64,
    pub led: f64,
    /// The neighbour's heading relative to the robot's own (only with the
    /// sense "neighbour_headings").
    pub heading: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sense {
    Noise,
    Noise2,
    T,
    Dt,
    TState,
    Id,
    Type,
    Prox(u8),
    ProxX,
    ProxY,
    ProxMax,
    Heading,
    Ground,
    GroundValue,
    Pheromone,
    PheromoneDir,
    Light,
    LightDir,
    Vmax,
    Wmax,
    NbRange,
    Carrying,
    OdoD,
    OdoDth,
    ObjCount,
    ObjDist,
    ObjBearing,
    ObjRange,
    LoadRange,
    LoadSeen,
    LoadDist,
    LoadBearing,
    Field(u8),
    Battery,
    Pad,
    /// The local messages received, as networks read them (net::MSG_SOURCES)
    Radio(u8),
    /// With the board, the intensity decoded in a sector (net::RAB_SOURCES)
    RabInt(u8),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Speed = 0,
    Turn = 1,
    Led = 2,
    Grip = 3,
    Observe = 4,
    Dock = 5,
    Deposit = 6,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NbField {
    Dist,
    Bearing,
    Led,
    Heading,
    Msg(u16),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Agg {
    Count,
    Sum,
    Mean,
    Min,
    Max,
    Nearest,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Func {
    Abs,
    Sqrt,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Atan2,
    Floor,
    Ceil,
    Round,
    Min,
    Max,
    Clamp,
    Sign,
    Wrap,
    Logistic,
    Hypot,
    Rand,
    Randn,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Clone, Debug)]
pub enum Node {
    Num(f64),
    /// A parameter of the function being run (its value at the call, see `Stmt::Call`)
    Local(u16),
    Var(u16),
    Param(u16),
    Sense(Sense),
    Act(Act),
    OwnMsg(u16),
    /// What the robot sends (see N_TX)
    Tx(u8),
    Nb(NbField),
    Neg(Box<Node>),
    Not(Box<Node>),
    Bin(Op, Box<Node>, Box<Node>),
    Cond(Box<Node>, Box<Node>, Box<Node>),
    Call(Func, Vec<Node>),
    Agg(Agg, Option<Box<Node>>, Option<Box<Node>>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Var(u16),
    Act(Act),
    Msg(u16),
    /// What the robot sends (see N_TX)
    Tx(u8),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign(Target, Option<Op>, Node),
    If(Node, Box<Stmt>, Option<Box<Stmt>>),
    Block(Vec<Stmt>),
    RandomWalk(Option<Node>, Option<Node>),
    /// Obstacle avoidance; reacts to proximity readings above the threshold.
    Avoid(Option<Node>),
    /// A call of a function the controller defines (`UserFn`): its arguments, evaluated once at the call, then
    /// its instructions.
    Call(Vec<Node>, Vec<Stmt>),
}

/// A function a controller defines in its own language ("functions": {"NAME": {"params": [...], "do": "..."}}),
/// called as an instruction, NAME(arguments). Its instructions read its parameters by name and anything the
/// controller may read, and assign what the controller may assign. A function the controller defines takes the
/// place of a built-in instruction of the same name (avoid, random_walk), so that the code that runs is the code
/// written there.
#[derive(Clone, Debug)]
pub struct UserFn {
    pub name: String,
    pub params: Vec<String>,
    pub body: String,
}

/// The names a controller may use.
pub struct Names<'a> {
    pub params: &'a [String],
    pub vars: &'a [String],
    pub msgs: &'a [String],
    /// Sense groups the scenario gives.
    pub groups: &'a [String],
    /// Functions the controller defines.
    pub funcs: &'a [UserFn],
}

const KEYWORDS: &[&str] = &["and", "or", "not", "if", "then", "else", "true", "false", "pi"];

/// Names that a variable, a parameter or a message field may not take.
pub fn reserved(name: &str) -> bool {
    KEYWORDS.contains(&name)
        || sense_of(name).is_some()
        || matches!(name, "speed" | "turn" | "led" | "grip" | "observe" | "dock" | "deposit" | "random_walk" | "avoid")
        || func_of(name).is_some()
        || agg_of(name).is_some()
        || name.starts_with("nb.")
        || name.starts_with("msg.")
        || tx_of(name).is_some()
}

/// A sense by name, with the group a scenario must give for it.
fn sense_of(name: &str) -> Option<(Sense, Option<&'static str>)> {
    let s = match name {
        "t" => (Sense::T, None),
        "dt" => (Sense::Dt, None),
        "t_state" => (Sense::TState, None),
        "id" => (Sense::Id, Some("identity")),
        "type" => (Sense::Type, None),
        "vmax" => (Sense::Vmax, None),
        "wmax" => (Sense::Wmax, None),
        "prox_x" => (Sense::ProxX, Some("proximity")),
        "prox_y" => (Sense::ProxY, Some("proximity")),
        "prox_max" => (Sense::ProxMax, Some("proximity")),
        "heading" => (Sense::Heading, Some("compass")),
        "pheromone" => (Sense::Pheromone, Some("pheromone")),
        "pheromone_dir" => (Sense::PheromoneDir, Some("pheromone")),
        "ground" => (Sense::Ground, Some("ground")),
        "ground_value" => (Sense::GroundValue, Some("ground")),
        "light" => (Sense::Light, Some("light")),
        "noise" => (Sense::Noise, None),
        "noise2" => (Sense::Noise2, None),
        "light_dir" => (Sense::LightDir, Some("light_direction")),
        "nb_range" => (Sense::NbRange, Some("neighbours")),
        "carrying" => (Sense::Carrying, Some("gripper")),
        "odo_d" => (Sense::OdoD, Some("odometry")),
        "odo_dth" => (Sense::OdoDth, Some("odometry")),
        "obj_count" => (Sense::ObjCount, Some("objects")),
        "obj_dist" => (Sense::ObjDist, Some("objects")),
        "obj_range" => (Sense::ObjRange, Some("objects")),
        "load_range" => (Sense::LoadRange, Some("load")),
        "obj_bearing" => (Sense::ObjBearing, Some("objects")),
        "load_seen" => (Sense::LoadSeen, Some("load")),
        "load_dist" => (Sense::LoadDist, Some("load")),
        "load_bearing" => (Sense::LoadBearing, Some("load")),
        "battery" => (Sense::Battery, Some("energy")),
        "pad" => (Sense::Pad, Some("energy")),
        _ => {
            if let Some(k) = name.strip_prefix("field") {
                if let Ok(d) = k.parse::<u8>() {
                    if (1..=4).contains(&d) && k.len() == 1 {
                        return Some((Sense::Field(d - 1), Some("fields")));
                    }
                }
            }
            if let Some(k) = name.strip_prefix("prox") {
                if k.len() == 1 {
                    if let Ok(d) = k.parse::<u8>() {
                        if d < 8 {
                            return Some((Sense::Prox(d), Some("proximity")));
                        }
                    }
                }
            }
            // the local messages, under the names networks read them by
            if let Some(k) = crate::net::MSG_SOURCES.iter().position(|x| *x == name) {
                return Some((Sense::Radio(k as u8), Some("messages")));
            }
            if let Some(k) = crate::net::RAB_SOURCES.iter().position(|x| *x == name) {
                return Some((Sense::RabInt(k as u8), Some("messages")));
            }
            return None;
        }
    };
    Some(s)
}

/// What a robot sends: `msg` (0: on every emitter) or `msg_out0`... `msg_out7` (1 to 8).
fn tx_of(name: &str) -> Option<u8> {
    if name == "msg" {
        return Some(0);
    }
    let k = name.strip_prefix("msg_out")?;
    match k.parse::<u8>() {
        Ok(d) if k.len() == 1 && d < 8 => Some(d + 1),
        _ => None,
    }
}

/// A function by name, with its smallest and largest number of arguments.
fn func_of(name: &str) -> Option<(Func, usize, usize)> {
    Some(match name {
        "abs" => (Func::Abs, 1, 1),
        "sqrt" => (Func::Sqrt, 1, 1),
        "exp" => (Func::Exp, 1, 1),
        "log" => (Func::Log, 1, 1),
        "sin" => (Func::Sin, 1, 1),
        "cos" => (Func::Cos, 1, 1),
        "tan" => (Func::Tan, 1, 1),
        "atan2" => (Func::Atan2, 2, 2),
        "floor" => (Func::Floor, 1, 1),
        "ceil" => (Func::Ceil, 1, 1),
        "round" => (Func::Round, 1, 1),
        "min" => (Func::Min, 1, 64),
        "max" => (Func::Max, 1, 64),
        "clamp" => (Func::Clamp, 3, 3),
        "sign" => (Func::Sign, 1, 1),
        "wrap" => (Func::Wrap, 1, 1),
        "logistic" => (Func::Logistic, 1, 1),
        "hypot" => (Func::Hypot, 2, 2),
        "rand" => (Func::Rand, 0, 0),
        "randn" => (Func::Randn, 0, 0),
        _ => return None,
    })
}

fn agg_of(name: &str) -> Option<Agg> {
    Some(match name {
        "count" => Agg::Count,
        "sum" => Agg::Sum,
        "mean" => Agg::Mean,
        "nmin" => Agg::Min,
        "nmax" => Agg::Max,
        "nearest" => Agg::Nearest,
        _ => return None,
    })
}

// ---------------------------------------------------------------- lexer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Sym(&'static str),
    End,
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    const SYM2: [&str; 10] = ["<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/="];
    const SYM1: [&str; 18] = [
        "+", "-", "*", "/", "%", "^", "<", ">", "=", "!", "(", ")", ",", "?", ":", ";", "{", "}",
    ];
    while i < b.len() {
        let c = b[i];
        if !c.is_ascii() {
            return Err("only plain ASCII characters are allowed".into());
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let st = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let save = i;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                if i < b.len() && b[i].is_ascii_digit() {
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    i = save;
                }
            }
            let txt = &s[st..i];
            out.push(Tok::Num(
                txt.parse().map_err(|_| format!("'{}' is not a number", txt))?,
            ));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let st = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                i += 1;
            }
            out.push(Tok::Id(s[st..i].to_string()));
            continue;
        }
        if i + 1 < b.len() {
            let two = &s[i..i + 2];
            if let Some(&m) = SYM2.iter().find(|&&m| m == two) {
                out.push(Tok::Sym(m));
                i += 2;
                continue;
            }
        }
        let one = &s[i..i + 1];
        if let Some(&m) = SYM1.iter().find(|&&m| m == one) {
            out.push(Tok::Sym(m));
            i += 1;
            continue;
        }
        return Err(format!("unexpected character '{}'", c as char));
    }
    out.push(Tok::End);
    Ok(out)
}

// ---------------------------------------------------------------- parser

struct Parser<'a> {
    t: Vec<Tok>,
    i: usize,
    nm: &'a Names<'a>,
    in_agg: bool,
    /// the parameters of the function being parsed (empty outside a function)
    scope: Vec<String>,
    /// functions within functions (a guard against a function calling itself)
    depth: usize,
}

type R<T> = Result<T, String>;

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok {
        &self.t[self.i]
    }
    fn next(&mut self) -> Tok {
        let t = self.t[self.i].clone();
        if self.i + 1 < self.t.len() {
            self.i += 1;
        }
        t
    }
    fn eat(&mut self, s: &str) -> bool {
        if matches!(self.peek(), Tok::Sym(x) if *x == s) {
            self.next();
            true
        } else {
            false
        }
    }
    fn eat_kw(&mut self, k: &str) -> bool {
        if matches!(self.peek(), Tok::Id(x) if x == k) {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, s: &str) -> R<()> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!("expected '{}' but found {}", s, show(self.peek())))
        }
    }
    fn need(&self, group: Option<&str>, what: &str) -> R<()> {
        if let Some(g) = group {
            if !self.nm.groups.iter().any(|x| x == g) {
                return Err(format!(
                    "'{}' needs the sense '{}', which this scenario does not give",
                    what, g
                ));
            }
        }
        Ok(())
    }
    /// The act `dock` exists only in scenarios with docks, whose groups
    /// include "docks" (see `Scenario::groups`).
    fn need_docks(&self) -> R<()> {
        if self.nm.groups.iter().any(|x| x == "docks") {
            Ok(())
        } else {
            Err("'dock' needs docks in the scenario (\"docks\"), which this scenario does not have".into())
        }
    }

    fn expr(&mut self) -> R<Node> {
        let c = self.or()?;
        if self.eat("?") {
            let a = self.expr()?;
            self.expect(":")?;
            let b = self.expr()?;
            return Ok(Node::Cond(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(c)
    }
    fn or(&mut self) -> R<Node> {
        let mut a = self.and()?;
        while self.eat("||") || self.eat_kw("or") {
            let b = self.and()?;
            a = Node::Bin(Op::Or, Box::new(a), Box::new(b));
        }
        Ok(a)
    }
    fn and(&mut self) -> R<Node> {
        let mut a = self.not()?;
        while self.eat("&&") || self.eat_kw("and") {
            let b = self.not()?;
            a = Node::Bin(Op::And, Box::new(a), Box::new(b));
        }
        Ok(a)
    }
    fn not(&mut self) -> R<Node> {
        if self.eat("!") || self.eat_kw("not") {
            return Ok(Node::Not(Box::new(self.not()?)));
        }
        self.cmp()
    }
    fn cmp(&mut self) -> R<Node> {
        let mut a = self.add()?;
        loop {
            let op = match self.peek() {
                Tok::Sym("<") => Op::Lt,
                Tok::Sym("<=") => Op::Le,
                Tok::Sym(">") => Op::Gt,
                Tok::Sym(">=") => Op::Ge,
                Tok::Sym("==") => Op::Eq,
                Tok::Sym("!=") => Op::Ne,
                _ => return Ok(a),
            };
            self.next();
            let b = self.add()?;
            a = Node::Bin(op, Box::new(a), Box::new(b));
        }
    }
    fn add(&mut self) -> R<Node> {
        let mut a = self.mul()?;
        loop {
            let op = if self.eat("+") {
                Op::Add
            } else if self.eat("-") {
                Op::Sub
            } else {
                return Ok(a);
            };
            let b = self.mul()?;
            a = Node::Bin(op, Box::new(a), Box::new(b));
        }
    }
    fn mul(&mut self) -> R<Node> {
        let mut a = self.unary()?;
        loop {
            let op = if self.eat("*") {
                Op::Mul
            } else if self.eat("/") {
                Op::Div
            } else if self.eat("%") {
                Op::Mod
            } else {
                return Ok(a);
            };
            let b = self.unary()?;
            a = Node::Bin(op, Box::new(a), Box::new(b));
        }
    }
    fn unary(&mut self) -> R<Node> {
        if self.eat("-") {
            return Ok(Node::Neg(Box::new(self.unary()?)));
        }
        if self.eat("+") {
            return self.unary();
        }
        self.pow()
    }
    fn pow(&mut self) -> R<Node> {
        let a = self.primary()?;
        if self.eat("^") {
            let b = self.unary()?;
            return Ok(Node::Bin(Op::Pow, Box::new(a), Box::new(b)));
        }
        Ok(a)
    }
    fn primary(&mut self) -> R<Node> {
        match self.next() {
            Tok::Num(x) => Ok(Node::Num(x)),
            Tok::Sym("(") => {
                let e = self.expr()?;
                self.expect(")")?;
                Ok(e)
            }
            Tok::Id(name) => {
                if self.eat("(") {
                    self.call(&name)
                } else {
                    self.ident(&name)
                }
            }
            t => Err(format!("expected a value but found {}", show(&t))),
        }
    }
    fn args(&mut self) -> R<Vec<Node>> {
        let mut v = Vec::new();
        if self.eat(")") {
            return Ok(v);
        }
        loop {
            v.push(self.expr()?);
            if self.eat(")") {
                return Ok(v);
            }
            self.expect(",")?;
        }
    }
    fn call(&mut self, name: &str) -> R<Node> {
        if let Some(kind) = agg_of(name) {
            self.need(Some("neighbours"), name)?;
            if self.in_agg {
                return Err(format!("'{}' cannot be used inside another aggregate", name));
            }
            self.in_agg = true;
            let a = self.args();
            self.in_agg = false;
            let mut a = a?;
            let (lo, hi) = if kind == Agg::Count { (0, 1) } else { (1, 2) };
            if a.len() < lo || a.len() > hi {
                return Err(format!(
                    "'{}' takes {} argument(s), not {}",
                    name,
                    if lo == hi { lo.to_string() } else { format!("{} or {}", lo, hi) },
                    a.len()
                ));
            }
            let filt = if kind != Agg::Count && a.len() == 2 { a.pop().map(Box::new) } else { None };
            let e = a.pop().map(Box::new);
            return Ok(Node::Agg(kind, e, filt));
        }
        if let Some((f, lo, hi)) = func_of(name) {
            let a = self.args()?;
            if a.len() < lo || a.len() > hi {
                return Err(format!("'{}' takes {} to {} argument(s), not {}", name, lo, hi, a.len()));
            }
            return Ok(Node::Call(f, a));
        }
        if name == "random_walk" || name == "avoid" {
            return Err(format!("'{}' is an instruction, not a value", name));
        }
        Err(format!("unknown function '{}'", name))
    }
    fn ident(&mut self, name: &str) -> R<Node> {
        if let Some(k) = self.scope.iter().position(|p| p == name) {
            return Ok(Node::Local(k as u16));
        }
        match name {
            "true" => return Ok(Node::Num(1.0)),
            "false" => return Ok(Node::Num(0.0)),
            "pi" => return Ok(Node::Num(PI)),
            _ => {}
        }
        if KEYWORDS.contains(&name) {
            return Err(format!("unexpected '{}'", name));
        }
        if let Some(f) = name.strip_prefix("nb.") {
            if !self.in_agg {
                return Err(format!(
                    "'{}' can only be used inside count, sum, mean, nmin, nmax or nearest",
                    name
                ));
            }
            return match f {
                "dist" => Ok(Node::Nb(NbField::Dist)),
                "bearing" => Ok(Node::Nb(NbField::Bearing)),
                "led" => Ok(Node::Nb(NbField::Led)),
                "heading" => {
                    self.need(Some("neighbour_headings"), name)?;
                    Ok(Node::Nb(NbField::Heading))
                }
                _ => {
                    self.need(Some("messages"), name)?;
                    match self.nm.msgs.iter().position(|m| m == f) {
                        Some(k) => Ok(Node::Nb(NbField::Msg(k as u16))),
                        None => Err(format!(
                            "'{}': '{}' is not a declared message field (declared: {})",
                            name,
                            f,
                            list(self.nm.msgs)
                        )),
                    }
                }
            };
        }
        if let Some(f) = name.strip_prefix("msg.") {
            self.need(Some("messages"), name)?;
            return match self.nm.msgs.iter().position(|m| m == f) {
                Some(k) => Ok(Node::OwnMsg(k as u16)),
                None => Err(format!("'{}' is not a declared message field", name)),
            };
        }
        if let Some(k) = self.nm.params.iter().position(|p| p == name) {
            return Ok(Node::Param(k as u16));
        }
        if let Some(k) = self.nm.vars.iter().position(|p| p == name) {
            return Ok(Node::Var(k as u16));
        }
        if let Some((s, g)) = sense_of(name) {
            self.need(g, name)?;
            return Ok(Node::Sense(s));
        }
        if let Some(k) = tx_of(name) {
            self.need(Some("messages"), name)?;
            return Ok(Node::Tx(k));
        }
        match name {
            "deposit" => {
                self.need(Some("pheromone"), "deposit")?;
                return Ok(Node::Act(Act::Deposit));
            }
            "speed" => return Ok(Node::Act(Act::Speed)),
            "turn" => return Ok(Node::Act(Act::Turn)),
            "led" => return Ok(Node::Act(Act::Led)),
            "grip" => return Ok(Node::Act(Act::Grip)),
            "observe" => {
                self.need(Some("energy"), "observe")?;
                return Ok(Node::Act(Act::Observe));
            }
            "dock" => {
                self.need_docks()?;
                return Ok(Node::Act(Act::Dock));
            }
            _ => {}
        }
        Err(format!("unknown name '{}' (not a variable, parameter or sense)", name))
    }

    fn target(&mut self, name: &str) -> R<Target> {
        if let Some(f) = name.strip_prefix("msg.") {
            self.need(Some("messages"), name)?;
            return match self.nm.msgs.iter().position(|m| m == f) {
                Some(k) => Ok(Target::Msg(k as u16)),
                None => Err(format!("'{}' is not a declared message field", name)),
            };
        }
        if let Some(k) = self.nm.vars.iter().position(|p| p == name) {
            return Ok(Target::Var(k as u16));
        }
        if let Some(k) = tx_of(name) {
            self.need(Some("messages"), name)?;
            return Ok(Target::Tx(k));
        }
        match name {
            "deposit" => {
                self.need(Some("pheromone"), "deposit")?;
                return Ok(Target::Act(Act::Deposit));
            }
            "speed" => return Ok(Target::Act(Act::Speed)),
            "turn" => return Ok(Target::Act(Act::Turn)),
            "led" => {
                self.need(Some("led"), "led")?;
                return Ok(Target::Act(Act::Led));
            }
            "grip" => {
                self.need(Some("gripper"), "grip")?;
                return Ok(Target::Act(Act::Grip));
            }
            "observe" => {
                self.need(Some("energy"), "observe")?;
                return Ok(Target::Act(Act::Observe));
            }
            "dock" => {
                self.need_docks()?;
                return Ok(Target::Act(Act::Dock));
            }
            _ => {}
        }
        if self.nm.params.iter().any(|p| p == name) {
            return Err(format!("'{}' is a parameter and cannot be changed", name));
        }
        if sense_of(name).is_some() || name.starts_with("nb.") {
            return Err(format!("'{}' is a sense and cannot be written", name));
        }
        Err(format!("unknown name '{}': declare it under \"variables\"", name))
    }

    fn stmts(&mut self, closing: bool) -> R<Vec<Stmt>> {
        let mut v = Vec::new();
        loop {
            while self.eat(";") {}
            if *self.peek() == Tok::End || (closing && *self.peek() == Tok::Sym("}")) {
                return Ok(v);
            }
            v.push(self.stmt()?);
            if self.eat(";") {
                continue;
            }
            if *self.peek() == Tok::End || (closing && *self.peek() == Tok::Sym("}")) {
                return Ok(v);
            }
            return Err(format!("expected ';' between instructions but found {}", show(self.peek())));
        }
    }

    fn stmt(&mut self) -> R<Stmt> {
        if self.eat("{") {
            let b = self.stmts(true)?;
            self.expect("}")?;
            return Ok(Stmt::Block(b));
        }
        if self.eat_kw("if") {
            let c = self.expr()?;
            if !self.eat_kw("then") {
                return Err(format!("expected 'then' but found {}", show(self.peek())));
            }
            let a = self.stmt()?;
            let b = if self.eat_kw("else") { Some(Box::new(self.stmt()?)) } else { None };
            return Ok(Stmt::If(c, Box::new(a), b));
        }
        let name = match self.next() {
            Tok::Id(n) => n,
            t => return Err(format!("expected an instruction but found {}", show(&t))),
        };
        if let Some(f) = self.nm.funcs.iter().find(|f| f.name == name) {
            self.expect("(")?;
            let a = self.args()?;
            if a.len() != f.params.len() {
                return Err(format!("'{}' takes {} argument(s) ({}), not {}", name, f.params.len(), f.params.join(", "), a.len()));
            }
            if self.depth >= 8 {
                return Err(format!("functions call each other more than 8 deep (at '{}': does it call itself?)", name));
            }
            let mut p = Parser { t: lex(&f.body)?, i: 0, nm: self.nm, in_agg: false, scope: f.params.clone(), depth: self.depth + 1 };
            let body = p.stmts(false).map_err(|e| format!("in function '{}': {}", name, e))?;
            if *p.peek() != Tok::End {
                return Err(format!("in function '{}': unexpected {}", name, show(p.peek())));
            }
            return Ok(Stmt::Call(a, body));
        }
        if name == "random_walk" || name == "avoid" {
            self.expect("(")?;
            let mut a = self.args()?;
            if name == "avoid" {
                self.need(Some("proximity"), "avoid")?;
                if a.len() > 1 {
                    return Err("'avoid' takes at most 1 argument (the reading above which it reacts)".into());
                }
                return Ok(Stmt::Avoid(a.pop()));
            }
            if a.len() > 2 {
                return Err("'random_walk' takes at most 2 arguments (speed, mean time between turns)".into());
            }
            let tau = if a.len() == 2 { a.pop() } else { None };
            let v = a.pop();
            return Ok(Stmt::RandomWalk(v, tau));
        }
        let t = self.target(&name)?;
        let op = match self.next() {
            Tok::Sym("=") => None,
            Tok::Sym("+=") => Some(Op::Add),
            Tok::Sym("-=") => Some(Op::Sub),
            Tok::Sym("*=") => Some(Op::Mul),
            Tok::Sym("/=") => Some(Op::Div),
            t => return Err(format!("expected '=' after '{}' but found {}", name, show(&t))),
        };
        let e = self.expr()?;
        Ok(Stmt::Assign(t, op, e))
    }
}

fn show(t: &Tok) -> String {
    match t {
        Tok::Num(x) => format!("'{}'", x),
        Tok::Id(s) => format!("'{}'", s),
        Tok::Sym(s) => format!("'{}'", s),
        Tok::End => "the end".to_string(),
    }
}

fn list(v: &[String]) -> String {
    if v.is_empty() {
        "none".into()
    } else {
        v.join(", ")
    }
}

pub fn parse_expr(src: &str, nm: &Names) -> R<Node> {
    let mut p = Parser { t: lex(src)?, i: 0, nm, in_agg: false, scope: Vec::new(), depth: 0 };
    let e = p.expr()?;
    if *p.peek() != Tok::End {
        return Err(format!("unexpected {} after the formula", show(p.peek())));
    }
    Ok(e)
}

pub fn parse_stmts(src: &str, nm: &Names) -> R<Vec<Stmt>> {
    let mut p = Parser { t: lex(src)?, i: 0, nm, in_agg: false, scope: Vec::new(), depth: 0 };
    let v = p.stmts(false)?;
    if *p.peek() != Tok::End {
        return Err(format!("unexpected {}", show(p.peek())));
    }
    Ok(v)
}

// ---------------------------------------------------------------- evaluation

/// Everything a formula can read or write for one robot at one tick.
pub struct Ctx<'a> {
    pub vars: &'a mut [f64],
    pub own_msg: &'a mut [f64],
    pub acts: &'a mut [f64; N_ACTS],
    /// What the robot sends (see N_TX)
    pub tx: &'a mut [f64; N_TX],
    pub rw_target: &'a mut f64,
    /// Time of the last call to random_walk: a walk that resumes after a
    /// pause starts straight ahead.
    pub rw_last: &'a mut f64,
    pub params: &'a [f64],
    pub s: &'a Senses,
    pub nbs: &'a [NbRec],
    pub nb_msgs: &'a [f64],
    pub nf: usize,
    pub cur: usize,
    pub t_state: f64,
    pub true_heading: f64,
    pub rng: &'a mut Rng,
    /// The parameters of the functions being run (`frame`: where the current one's start)
    pub locals: Vec<f64>,
    pub frame: usize,
}

#[inline]
fn b2f(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

pub fn clean(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(-1e12, 1e12)
    }
}

fn binop(op: Op, x: f64, y: f64) -> f64 {
    match op {
        Op::Add => x + y,
        Op::Sub => x - y,
        Op::Mul => x * y,
        Op::Div => x / y,
        Op::Mod => x.rem_euclid(y),
        Op::Pow => x.powf(y),
        Op::Lt => b2f(x < y),
        Op::Le => b2f(x <= y),
        Op::Gt => b2f(x > y),
        Op::Ge => b2f(x >= y),
        Op::Eq => b2f(x == y),
        Op::Ne => b2f(x != y),
        Op::And => b2f(x != 0.0 && y != 0.0),
        Op::Or => b2f(x != 0.0 || y != 0.0),
    }
}

fn sense(c: &Ctx, s: Sense) -> f64 {
    let v = c.s;
    match s {
        Sense::T => v.t,
        Sense::Dt => v.dt,
        Sense::TState => c.t_state,
        Sense::Id => v.id,
        Sense::Type => v.typ,
        Sense::Prox(k) => v.prox[k as usize],
        Sense::ProxX => v.prox_x,
        Sense::ProxY => v.prox_y,
        Sense::ProxMax => v.prox_max,
        Sense::Heading => v.heading,
        Sense::Pheromone => v.pheromone,
        Sense::PheromoneDir => v.pheromone_dir,
        Sense::Ground => v.ground,
        Sense::GroundValue => v.ground_value,
        Sense::Light => v.light,
        Sense::Noise => v.noise,
        Sense::Noise2 => v.noise2,
        Sense::LightDir => v.light_dir,
        Sense::Vmax => v.vmax,
        Sense::Wmax => v.wmax,
        Sense::NbRange => v.nb_range,
        Sense::Carrying => v.carrying,
        Sense::OdoD => v.odo_d,
        Sense::OdoDth => v.odo_dth,
        Sense::ObjCount => v.obj_count,
        Sense::ObjDist => v.obj_dist,
        Sense::ObjRange => v.obj_range,
        Sense::LoadRange => v.load_range,
        Sense::ObjBearing => v.obj_bearing,
        Sense::LoadSeen => v.load_seen,
        Sense::LoadDist => v.load_dist,
        Sense::LoadBearing => v.load_bearing,
        Sense::Field(k) => v.fields[k as usize],
        Sense::Battery => v.battery,
        Sense::Pad => v.pad,
        Sense::Radio(k) => v.radio[k as usize],
        Sense::RabInt(k) => v.rab_int[k as usize],
    }
}

pub fn eval(n: &Node, c: &mut Ctx) -> f64 {
    match n {
        Node::Num(x) => *x,
        Node::Local(i) => c.locals[c.frame + *i as usize],
        Node::Var(i) => c.vars[*i as usize],
        Node::Param(i) => c.params[*i as usize],
        Node::Sense(s) => sense(c, *s),
        Node::Act(a) => c.acts[*a as usize],
        Node::OwnMsg(i) => c.own_msg[*i as usize],
        Node::Tx(k) => c.tx[*k as usize],
        Node::Nb(f) => {
            let k = c.cur;
            match f {
                NbField::Dist => c.nbs[k].dist,
                NbField::Bearing => c.nbs[k].bearing,
                NbField::Led => c.nbs[k].led,
                NbField::Heading => c.nbs[k].heading,
                NbField::Msg(m) => c.nb_msgs[k * c.nf + *m as usize],
            }
        }
        Node::Neg(a) => -eval(a, c),
        Node::Not(a) => b2f(eval(a, c) == 0.0),
        Node::Bin(op, a, b) => match op {
            Op::And => b2f(eval(a, c) != 0.0 && eval(b, c) != 0.0),
            Op::Or => b2f(eval(a, c) != 0.0 || eval(b, c) != 0.0),
            _ => {
                let x = eval(a, c);
                let y = eval(b, c);
                binop(*op, x, y)
            }
        },
        Node::Cond(k, a, b) => {
            if eval(k, c) != 0.0 {
                eval(a, c)
            } else {
                eval(b, c)
            }
        }
        Node::Call(f, a) => call(*f, a, c),
        Node::Agg(kind, e, filt) => agg(*kind, e.as_deref(), filt.as_deref(), c),
    }
}

fn call(f: Func, a: &[Node], c: &mut Ctx) -> f64 {
    match f {
        Func::Rand => return c.rng.f64(),
        Func::Randn => return c.rng.normal(),
        Func::Min => {
            let mut m = f64::INFINITY;
            for x in a {
                m = m.min(eval(x, c));
            }
            return m;
        }
        Func::Max => {
            let mut m = f64::NEG_INFINITY;
            for x in a {
                m = m.max(eval(x, c));
            }
            return m;
        }
        _ => {}
    }
    let x = eval(&a[0], c);
    match f {
        Func::Abs => x.abs(),
        Func::Sqrt => x.sqrt(),
        Func::Exp => x.exp(),
        Func::Log => x.ln(),
        Func::Sin => x.sin(),
        Func::Cos => x.cos(),
        Func::Tan => x.tan(),
        Func::Atan2 => {
            let y = eval(&a[1], c);
            x.atan2(y)
        }
        Func::Floor => x.floor(),
        Func::Ceil => x.ceil(),
        Func::Round => x.round(),
        Func::Clamp => {
            let lo = eval(&a[1], c);
            let hi = eval(&a[2], c);
            x.max(lo).min(hi)
        }
        Func::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Func::Wrap => wrap_angle(x),
        Func::Logistic => 1.0 / (1.0 + (-x).exp()),
        Func::Hypot => {
            let y = eval(&a[1], c);
            x.hypot(y)
        }
        Func::Rand | Func::Randn | Func::Min | Func::Max => unreachable!(),
    }
}

fn agg(kind: Agg, e: Option<&Node>, filt: Option<&Node>, c: &mut Ctx) -> f64 {
    let saved = c.cur;
    let n = c.nbs.len();
    let out = match kind {
        Agg::Count => {
            let mut k = 0usize;
            for j in 0..n {
                c.cur = j;
                if match e {
                    Some(cond) => eval(cond, c) != 0.0,
                    None => true,
                } {
                    k += 1;
                }
            }
            k as f64
        }
        Agg::Nearest => {
            let mut best = usize::MAX;
            let mut bd = f64::INFINITY;
            for j in 0..n {
                c.cur = j;
                if let Some(f) = filt {
                    if eval(f, c) == 0.0 {
                        continue;
                    }
                }
                if c.nbs[j].dist < bd {
                    bd = c.nbs[j].dist;
                    best = j;
                }
            }
            if best == usize::MAX {
                0.0
            } else {
                c.cur = best;
                eval(e.unwrap(), c)
            }
        }
        _ => {
            let mut acc = match kind {
                Agg::Min => f64::INFINITY,
                Agg::Max => f64::NEG_INFINITY,
                _ => 0.0,
            };
            let mut k = 0usize;
            for j in 0..n {
                c.cur = j;
                if let Some(f) = filt {
                    if eval(f, c) == 0.0 {
                        continue;
                    }
                }
                let v = eval(e.unwrap(), c);
                k += 1;
                match kind {
                    Agg::Sum | Agg::Mean => acc += v,
                    Agg::Min => acc = acc.min(v),
                    Agg::Max => acc = acc.max(v),
                    _ => unreachable!(),
                }
            }
            match kind {
                Agg::Mean => {
                    if k > 0 {
                        acc / k as f64
                    } else {
                        0.0
                    }
                }
                Agg::Min | Agg::Max => {
                    if k > 0 {
                        acc
                    } else {
                        0.0
                    }
                }
                _ => acc,
            }
        }
    };
    c.cur = saved;
    out
}

fn read_target(t: Target, c: &Ctx) -> f64 {
    match t {
        Target::Var(i) => c.vars[i as usize],
        Target::Msg(i) => c.own_msg[i as usize],
        Target::Act(a) => c.acts[a as usize],
        Target::Tx(k) => c.tx[k as usize],
    }
}

fn write_target(t: Target, v: f64, c: &mut Ctx) {
    match t {
        Target::Var(i) => c.vars[i as usize] = v,
        Target::Msg(i) => c.own_msg[i as usize] = v,
        Target::Act(Act::Speed) => c.acts[0] = v.clamp(-c.s.vmax, c.s.vmax),
        Target::Act(Act::Turn) => c.acts[1] = v.clamp(-c.s.wmax, c.s.wmax),
        Target::Act(Act::Led) => c.acts[2] = v.round().clamp(0.0, 3.0),
        Target::Act(Act::Grip) => c.acts[3] = if v >= 0.5 { 1.0 } else { 0.0 },
        Target::Act(Act::Observe) => c.acts[4] = if v >= 0.5 { 1.0 } else { 0.0 },
        Target::Act(Act::Deposit) => c.acts[6] = v.max(0.0),
        Target::Act(Act::Dock) => c.acts[5] = if v >= 0.5 { 1.0 } else { 0.0 },
        Target::Tx(k) => c.tx[k as usize] = v.clamp(-1.0, 1.0),
    }
}

/// Whether instructions send on the local message channel (assign `msg` or `msg_outK`), directly or in the
/// functions they call.
pub fn sends(stmts: &[Stmt]) -> bool {
    writes(stmts, |target| matches!(target, Target::Tx(_)))
}

pub fn deposits(stmts: &[Stmt]) -> bool {
    writes(stmts, |target| matches!(target, Target::Act(Act::Deposit)))
}

fn writes(stmts: &[Stmt], matches: fn(&Target) -> bool) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Assign(target, _, _) => matches(target),
        Stmt::If(_, a, b) => writes(std::slice::from_ref(a.as_ref()), matches)
            || b.as_ref().is_some_and(|b| writes(std::slice::from_ref(b.as_ref()), matches)),
        Stmt::Block(v) | Stmt::Call(_, v) => writes(v, matches),
        _ => false,
    })
}

pub fn exec(stmts: &[Stmt], c: &mut Ctx) {
    for s in stmts {
        exec_one(s, c);
    }
}

fn exec_one(s: &Stmt, c: &mut Ctx) {
    match s {
        Stmt::Assign(t, op, e) => {
            let v = eval(e, c);
            let nv = match op {
                None => v,
                Some(o) => binop(*o, read_target(*t, c), v),
            };
            write_target(*t, clean(nv), c);
        }
        Stmt::If(k, a, b) => {
            if eval(k, c) != 0.0 {
                exec_one(a, c);
            } else if let Some(b) = b {
                exec_one(b, c);
            }
        }
        Stmt::Block(v) => exec(v, c),
        Stmt::RandomWalk(v, tau) => {
            let vmax = c.s.vmax;
            let v = match v {
                Some(e) => clean(eval(e, c)).clamp(-vmax, vmax),
                None => vmax,
            };
            let tau = match tau {
                Some(e) => clean(eval(e, c)).max(c.s.dt),
                None => 5.0,
            };
            if c.s.t - *c.rw_last > 1.5 * c.s.dt {
                *c.rw_target = c.true_heading;
            }
            *c.rw_last = c.s.t;
            if c.rng.f64() < 1.0 - (-c.s.dt / tau).exp() {
                *c.rw_target = c.true_heading + c.rng.range(-PI, PI);
            }
            let err = wrap_angle(*c.rw_target - c.true_heading);
            c.acts[1] = (3.0 * err).clamp(-c.s.wmax, c.s.wmax);
            c.acts[0] = v * err.cos().max(0.0);
        }
        Stmt::Call(args, body) => {
            let vals: Vec<f64> = args.iter().map(|a| clean(eval(a, c))).collect();
            let (frame, len) = (c.frame, c.locals.len());
            c.locals.extend(vals);
            c.frame = len;
            exec(body, c);
            c.locals.truncate(len);
            c.frame = frame;
        }
        Stmt::Avoid(th) => {
            let th = match th {
                Some(e) => clean(eval(e, c)).clamp(0.0, 0.99),
                None => AVOID_THRESHOLD,
            };
            let p = c.s.prox;
            let front = p[7].max(p[0]).max(p[1]);
            if front > th {
                let side = (p[1] + p[2]) - (p[7] + p[6]);
                let dir = if side > 0.0 {
                    -1.0
                } else if side < 0.0 {
                    1.0
                } else if c.acts[1] != 0.0 {
                    c.acts[1].signum()
                } else {
                    1.0
                };
                c.acts[1] = dir * c.s.wmax;
                c.acts[0] *= ((1.0 - front) / (1.0 - th)).clamp(0.0, 1.0);
                *c.rw_target = c.true_heading + dir * PI / 2.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names<'a>(p: &'a [String], v: &'a [String], m: &'a [String], g: &'a [String]) -> Names<'a> {
        Names { params: p, vars: v, msgs: m, groups: g, funcs: &[] }
    }

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    fn run(src: &str, nbs: &[NbRec]) -> f64 {
        let (p, v, m) = (s(&["k"]), s(&["x"]), s(&["h"]));
        let g: Vec<String> = SENSE_GROUPS.iter().map(|x| x.to_string()).collect();
        let nm = names(&p, &v, &m, &g);
        let e = parse_expr(src, &nm).unwrap();
        let mut vars = [2.0];
        let mut own = [0.5];
        let mut acts = [0.0; N_ACTS];
        let mut rw = 0.0;
        let mut rwl = -1e9;
        let sn = Senses { vmax: 0.12, wmax: 4.0, dt: 0.1, ..Default::default() };
        let msgs: Vec<f64> = nbs.iter().enumerate().map(|(i, _)| i as f64).collect();
        let mut rng = Rng::new(1);
        let mut c = Ctx {
            vars: &mut vars,
            own_msg: &mut own,
            acts: &mut acts,
            tx: &mut [0.0; N_TX],
            rw_target: &mut rw,
            rw_last: &mut rwl,
            params: &[3.0],
            s: &sn,
            nbs,
            nb_msgs: &msgs,
            nf: 1,
            cur: 0,
            t_state: 7.0,
            true_heading: 0.0,
            rng: &mut rng,
            locals: Vec::new(),
            frame: 0,
        };
        eval(&e, &mut c)
    }

    /// Run instructions (with functions) on given proximity readings and a starting turn; the actuators after.
    fn act_with(src: &str, funcs: &[UserFn], prox: [f64; 8], turn0: f64, seed: u64) -> [f64; N_ACTS] {
        let g: Vec<String> = SENSE_GROUPS.iter().map(|x| x.to_string()).collect();
        let nm = Names { params: &[], vars: &[], msgs: &[], groups: &g, funcs };
        let st = parse_stmts(src, &nm).unwrap();
        let mut acts = [0.0; N_ACTS];
        acts[0] = 0.1;
        acts[1] = turn0;
        let (mut rw, mut rwl) = (0.0, -1e9);
        let sn = Senses { vmax: 0.12, wmax: 4.0, dt: 0.1, prox, ..Default::default() };
        let mut rng = Rng::new(seed);
        let mut c = Ctx {
            vars: &mut [],
            own_msg: &mut [],
            acts: &mut acts,
            tx: &mut [0.0; N_TX],
            rw_target: &mut rw,
            rw_last: &mut rwl,
            params: &[],
            s: &sn,
            nbs: &[],
            nb_msgs: &[],
            nf: 0,
            cur: 0,
            t_state: 0.0,
            true_heading: 0.0,
            rng: &mut rng,
            locals: Vec::new(),
            frame: 0,
        };
        exec(&st, &mut c);
        acts
    }

    /// The avoidance the library's teachers carry (lab: library/teacher/*/v2), written in the language.
    const AVOID: &str = "if max(prox7, prox0, prox1) > clamp(th, 0, 0.99) then { turn = ((prox1 + prox2) - (prox7 + prox6) > 0) ? -wmax : (((prox1 + prox2) - (prox7 + prox6) < 0) ? wmax : ((turn < 0) ? -wmax : wmax)); speed = speed * clamp((1 - max(prox7, prox0, prox1)) / (1 - clamp(th, 0, 0.99)), 0, 1) }";

    #[test]
    fn a_function_avoid_does_exactly_what_the_built_in_did() {
        let f = [UserFn { name: "avoid".into(), params: vec!["th".into()], body: AVOID.into() }];
        let mut rng = Rng::new(5);
        let mut differ = 0;
        for k in 0..20000 {
            let mut prox = [0.0; 8];
            for p in prox.iter_mut() {
                // often exactly 0 or equal on both sides (the ties), otherwise anywhere in [0, 1]
                *p = match rng.below(4) {
                    0 => 0.0,
                    1 => 0.5,
                    _ => rng.f64(),
                };
            }
            let turn0 = [0.0, 1.5, -2.0][k % 3];
            for th in ["0.05", "2 / 3", "0.3", "1.5", "-1"] {
                let a = act_with(&format!("avoid({})", th), &[], prox, turn0, 1);
                let b = act_with(&format!("avoid({})", th), &f, prox, turn0, 1);
                if a[0].to_bits() != b[0].to_bits() || a[1].to_bits() != b[1].to_bits() {
                    differ += 1;
                }
            }
            // the built-in's default threshold is 2/3
            let a = act_with("avoid()", &[], prox, turn0, 1);
            let b = act_with("avoid(2 / 3)", &f, prox, turn0, 1);
            assert_eq!((a[0].to_bits(), a[1].to_bits()), (b[0].to_bits(), b[1].to_bits()), "prox {:?} turn {}", prox, turn0);
        }
        assert_eq!(differ, 0);
    }

    #[test]
    fn functions_evaluate_arguments_once_and_check_their_calls() {
        let f = [UserFn { name: "both".into(), params: vec!["x".into()], body: "speed = 0.1 * x; turn = 0.1 * x".into() }];
        let a = act_with("both(rand())", &f, [0.0; 8], 0.0, 3);
        assert!(a[0] > 0.0 && a[0] < 0.1);
        assert_eq!(a[0], a[1], "one draw for both uses (speed is kept within the top speed, 0.12)");
        // a function inside a function, its own parameters apart
        let g = [
            UserFn { name: "outer".into(), params: vec!["x".into()], body: "inner(x * 2); speed = x".into() },
            UserFn { name: "inner".into(), params: vec!["x".into()], body: "turn = x".into() },
        ];
        let a = act_with("outer(0.05)", &g, [0.0; 8], 0.0, 1);
        assert_eq!((a[0], a[1]), (0.05, 0.1));
        let gr: Vec<String> = SENSE_GROUPS.iter().map(|x| x.to_string()).collect();
        let nm = Names { params: &[], vars: &[], msgs: &[], groups: &gr, funcs: &f };
        assert!(parse_stmts("both(1, 2)", &nm).unwrap_err().contains("takes 1 argument"));
        let me = [UserFn { name: "me".into(), params: vec![], body: "me()".into() }];
        let nm = Names { params: &[], vars: &[], msgs: &[], groups: &gr, funcs: &me };
        assert!(parse_stmts("me()", &nm).unwrap_err().contains("more than 8 deep"));
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(run("1 + 2 * 3", &[]), 7.0);
        assert_eq!(run("-2 ^ 2", &[]), -4.0);
        assert_eq!(run("2 ^ 3 ^ 2", &[]), 512.0);
        assert_eq!(run("x * k + t_state", &[]), 13.0);
        assert_eq!(run("x > 1 and k < 2 ? 10 : 20", &[]), 20.0);
        assert_eq!(run("not (x == 2) || false", &[]), 0.0);
        assert_eq!(run("max(1, x, k) + min(4, 5)", &[]), 7.0);
        assert_eq!(run("clamp(5, 0, 1) + logistic(0)", &[]), 1.5);
        assert_eq!(run("msg.h * 2", &[]), 1.0);
        assert!((run("wrap(3 * pi)", &[]) - PI).abs() < 1e-12);
    }

    #[test]
    fn aggregates_over_neighbours() {
        let nbs = [
            NbRec { dist: 0.3, bearing: 0.1, led: 1.0, heading: 0.0 },
            NbRec { dist: 0.1, bearing: -0.2, led: 0.0, heading: 0.0 },
            NbRec { dist: 0.2, bearing: 0.4, led: 1.0, heading: 0.0 },
        ];
        assert_eq!(run("count()", &nbs), 3.0);
        assert_eq!(run("count(nb.dist < 0.25)", &nbs), 2.0);
        assert!((run("sum(nb.dist)", &nbs) - 0.6).abs() < 1e-12);
        assert!((run("mean(nb.bearing, nb.led == 1)", &nbs) - 0.25).abs() < 1e-12);
        assert_eq!(run("nearest(nb.h)", &nbs), 1.0);
        assert_eq!(run("nearest(nb.h, nb.led == 1)", &nbs), 2.0);
        assert_eq!(run("nmax(nb.dist) + nmin(nb.dist)", &nbs), 0.4);
        assert_eq!(run("mean(nb.dist)", &[]), 0.0);
    }

    #[test]
    fn errors_are_reported() {
        let (p, v, m) = (s(&["k"]), s(&["x"]), s(&[]));
        let g = s(&["neighbours"]);
        let nm = names(&p, &v, &m, &g);
        assert!(parse_expr("nb.dist", &nm).unwrap_err().contains("only be used inside"));
        assert!(parse_expr("heading", &nm).unwrap_err().contains("compass"));
        assert!(parse_expr("y + 1", &nm).unwrap_err().contains("unknown name"));
        assert!(parse_expr("count(count())", &nm).unwrap_err().contains("another aggregate"));
        assert!(parse_stmts("k = 1", &nm).unwrap_err().contains("parameter"));
        assert!(parse_stmts("led = 1", &nm).unwrap_err().contains("led"));
        assert!(parse_stmts("x = 1 y = 2", &nm).is_err());
        assert!(parse_stmts("x = 1; if x > 0 then { x += 1; speed = 0.1 } else turn = 1", &nm).is_ok());
    }
}

//! A native neural-network controller.
//! A `Net` is the network that evolution builds (from tagged modules, grown or directly encoded). Each robot keeps
//! a value buffer in its `Mind::vars`: the sources first (what the robot senses this tick), then one value per
//! neuron. Neurons are computed in order, in place; a link from a neuron that comes later in the order therefore
//! reads that neuron's value of the previous tick, which is the network's only memory (`Net::recurrent`).

use crate::expr::{NbRec, Senses};
use crate::rng::Rng;

/// The sources every network may read, in this order.
pub const SOURCES: [&str; N_SRC] = [
    "bias", "random", "prox0", "prox1", "prox2", "prox3", "prox4", "prox5", "prox6", "prox7", "light",
    "light_x", "light_y", "on_area", "area_value", "carrying", "neighbours", "rab45", "rab135", "rab225",
    "rab315", "align_x", "align_y", "obj_near", "obj_x", "obj_y", "load_seen", "load_x", "load_y",
    "random2", "nb_x", "nb_y", "nb_near", "light_ux", "light_uy", "prox_max",
];
/// The order of the sources is fixed. `random2` (a second random number, from `random` by mix_noise),
/// `nb_x` and `nb_y` (the unit vector toward the neighbours, each weighted by 1 / (distance + 5 cm); 0 when none)
/// and `nb_near` (the number of neighbours within 25 cm, / 5). Untyped ports match only the first N_SRC_LEGACY
/// sources. `light_ux`, `light_uy`: the
/// unit vector toward the light (0 when it is not sensed), a direction on the same scale as `nb_x`, `nb_y`.
/// `prox_max`: the largest of the 8 proximity readings (how near the nearest obstacle is), as the controller
/// language's `prox_max`.
pub const N_SRC: usize = 36;
pub const N_SRC_LEGACY: usize = 29;

/// What a robot reads of the local messages it received this tick (scenario section "messages", sense "messages"),
/// filled by the world in `Senses::radio`; a network reads them only if it names them (they follow its other
/// values, so that networks without them are laid out in the same way). msg_count: n / (n + 5); msg_mean, msg_max: of
/// the values received (0 when none); msg_x, msg_y: the mean of value x the unit vector toward each sender (with
/// bearing; 0 otherwise); msg0..msg7: the raw values, as the obstacle sensors: with bearing, the value of the
/// nearest sender in each of 8 sectors (0 ahead, counterclockwise), otherwise those of the 8 nearest senders,
/// nearest first (0 where there is none).
pub const MSG_SOURCES: [&str; N_MSG] = [
    "msg_count", "msg_mean", "msg_max", "msg_x", "msg_y", "msg0", "msg1", "msg2", "msg3", "msg4", "msg5", "msg6", "msg7",
];
pub const N_MSG: usize = 13;

/// The LEDs a robot sees (scenario section "leds", with the sense "neighbours"), filled by the world in
/// `Senses::leds`; a network reads them only if it names them (after the messages' block). For each colour k (1 to
/// 3): `ledk`, how many robots it sees showing it, n / (n + 5); `ledk_x`, `ledk_y`, the mean of the unit vectors
/// toward them (x ahead, y to the left; 0 when none).
pub const LED_SOURCES: [&str; N_LED] = ["led1", "led2", "led3", "led1_x", "led1_y", "led2_x", "led2_y", "led3_x", "led3_y"];
pub const N_LED: usize = 9;

/// What drives a clock (scenario section "clock"), filled by the world in `Senses::clock`, after the LEDs' block:
/// `clock_rate`, the trial's pulses per 10 s at signal 0; `clock_signal`, this robot's signal now. 0 without the
/// section.
pub const CLOCK_SOURCES: [&str; N_CLK] = ["clock_rate", "clock_signal"];
pub const N_CLK: usize = 2;

/// With the board (scenario section "messages", "board": true), the intensity of the message decoded in each of
/// the 8 sectors (0 ahead, counterclockwise, as the obstacle sensors), 1 at contact and falling with the square of
/// the distance, 0 where none; filled by the world in `Senses::rab_int`. After the clock's block, so that networks
/// without them are laid out in the same way.
pub const RAB_SOURCES: [&str; N_RAB] = ["msg_int0", "msg_int1", "msg_int2", "msg_int3", "msg_int4", "msg_int5", "msg_int6", "msg_int7"];
pub const N_RAB: usize = 8;

/// Optional sources, after the other blocks.
pub const PHEROMONE_SOURCES: [&str; 4] = ["pheromone", "pheromone_dir", "pheromone_x", "pheromone_y"];
pub const PHEROMONE_START: usize = N_SRC + N_MSG + N_LED + N_CLK + N_RAB;
pub const PHEROMONE_UNIT_SOURCES: [&str; 2] = ["pheromone_ux", "pheromone_uy"];
pub const PHEROMONE_UNIT_START: usize = PHEROMONE_START + PHEROMONE_SOURCES.len();

/// A source by name: its index in SOURCES, or N_SRC + its index in MSG_SOURCES, or N_SRC + N_MSG + its index in
/// LED_SOURCES.
pub fn source_index(name: &str) -> Option<usize> {
    SOURCES
        .iter()
        .position(|s| *s == name)
        .or_else(|| MSG_SOURCES.iter().position(|s| *s == name).map(|k| N_SRC + k))
        .or_else(|| LED_SOURCES.iter().position(|s| *s == name).map(|k| N_SRC + N_MSG + k))
        .or_else(|| CLOCK_SOURCES.iter().position(|s| *s == name).map(|k| N_SRC + N_MSG + N_LED + k))
        .or_else(|| RAB_SOURCES.iter().position(|s| *s == name).map(|k| N_SRC + N_MSG + N_LED + N_CLK + k))
        .or_else(|| PHEROMONE_SOURCES.iter().position(|s| *s == name).map(|k| PHEROMONE_START + k))
        .or_else(|| PHEROMONE_UNIT_SOURCES.iter().position(|s| *s == name).map(|k| PHEROMONE_UNIT_START + k))
}

/// The name of source `i` (as `source_index` numbers them).
pub fn source_name(i: usize) -> &'static str {
    if i < N_SRC {
        SOURCES[i]
    } else if i < N_SRC + N_MSG {
        MSG_SOURCES[i - N_SRC]
    } else if i < N_SRC + N_MSG + N_LED {
        LED_SOURCES[i - N_SRC - N_MSG]
    } else if i < N_SRC + N_MSG + N_LED + N_CLK {
        CLOCK_SOURCES[i - N_SRC - N_MSG - N_LED]
    } else if i < PHEROMONE_START {
        RAB_SOURCES[i - N_SRC - N_MSG - N_LED - N_CLK]
    } else if i < PHEROMONE_UNIT_START {
        PHEROMONE_SOURCES[i - PHEROMONE_START]
    } else {
        PHEROMONE_UNIT_SOURCES[i - PHEROMONE_UNIT_START]
    }
}

/// The second random number: 2 frac(9973 u) - 1 with u = (x + 1) / 2, uniform and, at any scale a
/// network can use, independent of x.
#[inline]
pub fn mix_noise(x: f64) -> f64 {
    let u = (x + 1.0) / 2.0;
    2.0 * (u * 9973.0).fract() - 1.0
}

/// The sense groups a network may read, as bits of `Senses::granted`.
pub const GROUPS: [&str; 11] = [
    "proximity", "light", "light_direction", "ground", "gripper", "neighbours", "neighbour_headings", "objects", "load", "messages", "pheromone",
];

pub fn granted_mask(senses: &[String]) -> u32 {
    let mut m = 0;
    for (k, g) in GROUPS.iter().enumerate() {
        if senses.iter().any(|s| s == g) {
            m |= 1 << k;
        }
    }
    m
}

/// Whether source `i` is readable under the `granted` mask.
pub fn source_granted(i: usize, granted: u32) -> bool {
    match group_of(i) {
        None => true,
        Some(g) => granted & (1 << g) != 0,
    }
}

/// The group each source belongs to (None: always readable).
fn group_of(i: usize) -> Option<usize> {
    match i {
        0 | 1 => None,
        2..=9 => Some(0),
        10 => Some(1),
        11 | 12 => Some(2),
        13 | 14 => Some(3),
        15 => Some(4),
        16..=20 => Some(5),
        21 | 22 => Some(6),
        23..=25 => Some(7),
        26..=28 => Some(8),
        29 => None,
        30..=32 => Some(5),
        35 => Some(0),
        PHEROMONE_START.. => Some(10),
        _ => Some(2),
    }
}

/// The actuators a network drives: speed, turn, led, grip.
pub const ACTUATORS: [&str; N_OUT] = ["speed", "turn", "led", "grip"];
pub const N_OUT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Tanh,
    Sigmoid,
    Relu,
    Linear,
    Step,
    Gauss,
    /// 0 when |x| <= DEAD_ZONE, otherwise x moved toward 0 by DEAD_ZONE and clipped to [-1, 1], so that an
    /// output can be exactly 0 (a robot that stops does not creep).
    DeadZone,
    /// Level 0: a random neuron, 1 with probability logistic(x), else 0, drawn each tick from the robot's
    /// generator (code 7; used in the wiring, see evo's WNode).
    Random,
    /// An accumulator, its value the previous one plus its input, kept in [0, 1] (code 8). The engine adds the
    /// previous value before the activation; `f` keeps the sum in [0, 1].
    Accumulate,
    /// A product unit, as NEAT's aggregation "product". Its sum is its bias plus the product of its weighted
    /// inputs (w1 x1 × w2 x2 ×...) over its links of non-zero weight, 0 when it has none (see `multiply_sum`);
    /// `f` keeps it in [-10, 10], as a linear neuron. No code: evolution does not draw it.
    Multiply,
}

/// What a multiply neuron sums: its bias plus the product of its weighted inputs over its links of non-zero weight
/// (0 when it has none).
#[inline]
pub fn multiply_sum(bias: f64, links: &[(u32, f64)], v: &[f64]) -> f64 {
    let mut p = 1.0;
    let mut any = false;
    for &(i, w) in links {
        if w != 0.0 {
            p *= w * v[i as usize];
            any = true;
        }
    }
    bias + if any { p } else { 0.0 }
}

pub const DEAD_ZONE: f64 = 0.1;

impl Act {
    pub fn from_u8(k: u8) -> Act {
        if k == 6 {
            return Act::DeadZone;
        }
        if k == 7 {
            return Act::Random;
        }
        if k == 8 {
            return Act::Accumulate;
        }
        // codes 0 to 5 (evolution draws only these)
        match k % 6 {
            0 => Act::Tanh,
            1 => Act::Sigmoid,
            2 => Act::Relu,
            3 => Act::Linear,
            4 => Act::Step,
            _ => Act::Gauss,
        }
    }
    #[inline]
    pub fn f(self, x: f64) -> f64 {
        match self {
            Act::Tanh => x.tanh(),
            Act::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Act::Relu => x.max(0.0).min(10.0),
            Act::Linear => x.clamp(-10.0, 10.0),
            Act::Step => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Act::Gauss => (-x * x).exp(),
            Act::Random => 1.0 / (1.0 + (-x).exp()),
            Act::Accumulate => x.clamp(0.0, 1.0),
            Act::Multiply => x.clamp(-10.0, 10.0),
            Act::DeadZone => {
                if x.abs() <= DEAD_ZONE {
                    0.0
                } else {
                    (x - DEAD_ZONE * x.signum()).clamp(-1.0, 1.0)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Neuron {
    pub bias: f64,
    pub act: Act,
    /// (index in the value buffer, weight)
    pub links: Vec<(u32, f64)>,
    /// The module the neuron belongs to (for measures and lesions).
    pub module: u16,
}

/// One contribution to an actuator.
#[derive(Clone, Debug)]
pub struct OutLink {
    pub actuator: u8,
    /// index in the value buffer
    pub from: u32,
    pub weight: f64,
    pub module: u16,
}

/// The gate of a module: its contributions are scaled by
/// logistic(a * value[src] + b).
#[derive(Clone, Debug)]
pub struct Gate {
    pub src: u32,
    pub a: f64,
    pub b: f64,
}

#[derive(Clone, Debug)]
pub struct Net {
    pub neurons: Vec<Neuron>,
    pub outs: Vec<OutLink>,
    /// One per module; None means always open.
    pub gates: Vec<Option<Gate>>,
    /// Per actuator: false = sum of the gated contributions, true = only the
    /// contribution of the module whose gate is the most open counts.
    pub wta: [bool; N_OUT],
    pub recurrent: bool,
    /// Modules switched off (lesions): their contributions count 0.
    pub lesioned: Vec<bool>,
}

impl Net {
    pub fn buffer_len(&self) -> usize {
        N_SRC + self.neurons.len()
    }

    /// Fill the sources from what the robot senses.
    pub fn sense(v: &mut [f64], s: &Senses, nbs: &[NbRec], rng: &mut Rng) {
        v[0] = 1.0;
        v[1] = rng.range(-1.0, 1.0);
        v[2..10].copy_from_slice(&s.prox);
        v[10] = s.light;
        v[11] = s.light * s.light_dir.cos();
        v[12] = s.light * s.light_dir.sin();
        v[13] = if s.ground != 0.0 { 1.0 } else { 0.0 };
        v[14] = s.ground_value;
        v[15] = s.carrying;
        let n = nbs.len() as f64;
        v[16] = n / (n + 5.0);
        // range and bearing: V = mean of w(r) * (cos b, sin b), w = 1 / (1 + r / 0.1);
        // (1, 0) when no neighbour is perceived, as in Hasselmann et al. 2021
        let (mut vx, mut vy, mut ax, mut ay) = (0.0, 0.0, 0.0, 0.0);
        for nb in nbs {
            let w = 1.0 / (1.0 + nb.dist / 0.1);
            vx += w * nb.bearing.cos();
            vy += w * nb.bearing.sin();
            ax += nb.heading.cos();
            ay += nb.heading.sin();
        }
        if nbs.is_empty() {
            vx = 1.0;
        } else {
            vx /= n;
            vy /= n;
            ax /= n;
            ay /= n;
        }
        const C: f64 = std::f64::consts::FRAC_1_SQRT_2;
        v[17] = C * (vx + vy);
        v[18] = C * (-vx + vy);
        v[19] = C * (-vx - vy);
        v[20] = C * (vx - vy);
        v[21] = ax;
        v[22] = ay;
        // the second random number, the direction toward the neighbours, the near count
        v[29] = mix_noise(v[1]);
        let (mut sx, mut sy, mut near) = (0.0, 0.0, 0.0);
        for nb in nbs {
            sx += nb.bearing.cos() / (nb.dist + 0.05);
            sy += nb.bearing.sin() / (nb.dist + 0.05);
            if nb.dist < 0.25 {
                near += 1.0;
            }
        }
        let norm = (sx * sx + sy * sy).sqrt();
        v[30] = if norm > 0.0 { sx / norm } else { 0.0 };
        v[31] = if norm > 0.0 { sy / norm } else { 0.0 };
        v[32] = near / 5.0;
        v[33] = if s.light > 0.0 { s.light_dir.cos() } else { 0.0 };
        v[34] = if s.light > 0.0 { s.light_dir.sin() } else { 0.0 };
        v[35] = s.prox.iter().cloned().fold(0.0, f64::max);
        // the nearest object on the floor within the object range, and the load: a vector
        // toward it, longer when nearer (0 when none is sensed)
        if s.obj_count > 0.0 {
            let w = 1.0 / (1.0 + s.obj_dist / 0.05);
            v[23] = 1.0;
            v[24] = w * s.obj_bearing.cos();
            v[25] = w * s.obj_bearing.sin();
        } else {
            v[23] = 0.0;
            v[24] = 0.0;
            v[25] = 0.0;
        }
        if s.load_seen > 0.0 {
            let w = 1.0 / (1.0 + s.load_dist / 0.3);
            v[26] = 1.0;
            v[27] = w * s.load_bearing.cos();
            v[28] = w * s.load_bearing.sin();
        } else {
            v[26] = 0.0;
            v[27] = 0.0;
            v[28] = 0.0;
        }
        // what the scenario does not grant reads 0
        for i in 2..N_SRC {
            if let Some(g) = group_of(i) {
                if s.granted & (1 << g) == 0 {
                    v[i] = 0.0;
                }
            }
        }
    }

    /// One tick: sense, compute, write the actuators (speed, turn, led, grip).
    pub fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, nbs: &[NbRec], rng: &mut Rng) {
        Net::sense(v, s, nbs, rng);
        for (k, n) in self.neurons.iter().enumerate() {
            let x = if n.act == Act::Multiply {
                multiply_sum(n.bias, &n.links, v)
            } else {
                let mut x = n.bias;
                for &(i, w) in &n.links {
                    x += w * v[i as usize];
                }
                x
            };
            let y = if n.act == Act::Random {
                if rng.f64() < 1.0 / (1.0 + (-x).exp()) { 1.0 } else { 0.0 }
            } else {
                n.act.f(x)
            };
            v[N_SRC + k] = if y.is_finite() { y } else { 0.0 };
        }
        let mut gate = [1.0f64; 64];
        let ng = self.gates.len().min(64);
        for m in 0..ng {
            if let Some(g) = &self.gates[m] {
                gate[m] = 1.0 / (1.0 + (-(g.a * v[g.src as usize] + g.b)).exp());
            }
            if self.lesioned.get(m).copied().unwrap_or(false) {
                gate[m] = 0.0;
            }
        }
        let mut sum = [0.0f64; N_OUT];
        let mut best = [f64::NEG_INFINITY; N_OUT];
        let mut best_mod = [u16::MAX; N_OUT];
        for o in &self.outs {
            let a = o.actuator as usize;
            let g = if (o.module as usize) < ng { gate[o.module as usize] } else { 1.0 };
            if self.wta[a] {
                // a lesioned module cannot win (otherwise it could, with its full weight, when no
                // other module had a more open gate)
                if self.lesioned.get(o.module as usize).copied().unwrap_or(false) {
                    continue;
                }
                if g > best[a] || (g == best[a] && o.module < best_mod[a]) {
                    best[a] = g;
                    best_mod[a] = o.module;
                }
            } else {
                sum[a] += g * o.weight * v[o.from as usize];
            }
        }
        for o in &self.outs {
            let a = o.actuator as usize;
            if self.wta[a] && o.module == best_mod[a] {
                sum[a] += o.weight * v[o.from as usize];
            }
        }
        acts[0] = s.vmax * sum[0].tanh();
        acts[1] = s.wmax * sum[1].tanh();
        acts[2] = (1.5 + 1.5 * sum[2].tanh()).round().clamp(0.0, 3.0);
        acts[3] = if sum[3] > 0.0 { 1.0 } else { 0.0 };
    }

    /// From a robot's value buffer after a step, each module's gate (1 when it has none; 0 when lesioned),
    /// each module's raw contribution to each actuator (sum of weight x value of its output links), and the
    /// module that wins each winner-take-all actuator (-1 for summed actuators).
    pub fn explain(&self, v: &[f64]) -> (Vec<f64>, Vec<[f64; N_OUT]>, [i32; N_OUT]) {
        let nm = self.gates.len();
        let gates: Vec<f64> = (0..nm)
            .map(|m| {
                if self.lesioned.get(m).copied().unwrap_or(false) {
                    0.0
                } else {
                    self.gates[m].as_ref().map_or(1.0, |g| 1.0 / (1.0 + (-(g.a * v[g.src as usize] + g.b)).exp()))
                }
            })
            .collect();
        let mut contrib = vec![[0.0f64; N_OUT]; nm];
        let mut best = [f64::NEG_INFINITY; N_OUT];
        let mut win = [-1i32; N_OUT];
        for o in &self.outs {
            let (m, a) = (o.module as usize, o.actuator as usize);
            if m < nm {
                contrib[m][a] += o.weight * v[o.from as usize];
                if self.wta[a] && !self.lesioned.get(m).copied().unwrap_or(false) && (gates[m] > best[a] || (gates[m] == best[a] && (m as i32) < win[a])) {
                    best[a] = gates[m];
                    win[a] = m as i32;
                }
            }
        }
        (gates, contrib, win)
    }

    /// The sources the network reads, among those `granted` (the constant bias excluded), through a link of
    /// weight above 1e-6 or a gate.
    pub fn inputs_used(&self, granted: u32) -> Vec<usize> {
        let mut used = [false; N_SRC];
        for n in &self.neurons {
            for &(i, w) in &n.links {
                if (i as usize) < N_SRC && w.abs() > 1e-6 {
                    used[i as usize] = true;
                }
            }
        }
        for o in &self.outs {
            if (o.from as usize) < N_SRC && o.weight.abs() > 1e-6 {
                used[o.from as usize] = true;
            }
        }
        for g in self.gates.iter().flatten() {
            if (g.src as usize) < N_SRC {
                used[g.src as usize] = true;
            }
        }
        (1..N_SRC).filter(|&i| used[i] && source_granted(i, granted)).collect()
    }

    /// The actuators driven by a link of weight above 1e-6.
    pub fn outputs_used(&self) -> usize {
        let mut used = [false; N_OUT];
        for o in &self.outs {
            if o.weight.abs() > 1e-6 {
                used[o.actuator as usize] = true;
            }
        }
        used.iter().filter(|&&u| u).count()
    }

    /// Number of links (neuron links, output links and gates).
    pub fn n_links(&self) -> usize {
        self.neurons.iter().map(|n| n.links.len()).sum::<usize>()
            + self.outs.len()
            + self.gates.iter().filter(|g| g.is_some()).count()
    }
}

//! Scenarios: the arena, the robots, what they sense, the noise, and how the
//! collective behaviour is measured.

use crate::expr::SENSE_GROUPS;
use crate::json::Json;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub enum Shape {
    /// Centre and radius.
    Circle(f64, f64, f64),
    /// Centre, width and height.
    Rect(f64, f64, f64, f64),
    /// Centre, outer radius and inner radius: a disc with a round hole at its
    /// centre (as an arena: a circular arena around a round pillar).
    Ring(f64, f64, f64, f64),
}

impl Shape {
    pub fn contains(&self, px: f64, py: f64) -> bool {
        match *self {
            Shape::Circle(x, y, r) => (px - x).powi(2) + (py - y).powi(2) <= r * r,
            Shape::Rect(x, y, w, h) => (px - x).abs() <= w / 2.0 && (py - y).abs() <= h / 2.0,
            Shape::Ring(x, y, r, hole) => {
                let d2 = (px - x).powi(2) + (py - y).powi(2);
                d2 <= r * r && d2 >= hole * hole
            }
        }
    }

    /// Inside the shape grown by `margin` on every side.
    pub fn contains_with_margin(&self, px: f64, py: f64, margin: f64) -> bool {
        match *self {
            Shape::Circle(x, y, r) => (px - x).powi(2) + (py - y).powi(2) <= (r + margin).powi(2),
            Shape::Rect(x, y, w, h) => (px - x).abs() <= w / 2.0 + margin && (py - y).abs() <= h / 2.0 + margin,
            Shape::Ring(x, y, r, hole) => {
                let d2 = (px - x).powi(2) + (py - y).powi(2);
                d2 <= (r + margin).powi(2) && d2 >= (hole - margin).max(0.0).powi(2)
            }
        }
    }

    /// Uniform point inside the shape, at least `margin` from its edge.
    pub fn sample(&self, rng: &mut Rng, margin: f64) -> (f64, f64) {
        match *self {
            Shape::Circle(x, y, r) => {
                let rr = (r - margin).max(0.0);
                let a = rng.range(-std::f64::consts::PI, std::f64::consts::PI);
                let d = rr * rng.f64().sqrt();
                (x + d * a.cos(), y + d * a.sin())
            }
            Shape::Rect(x, y, w, h) => {
                let hw = (w / 2.0 - margin).max(0.0);
                let hh = (h / 2.0 - margin).max(0.0);
                (x + rng.range(-hw, hw), y + rng.range(-hh, hh))
            }
            Shape::Ring(x, y, r, hole) => {
                let lo = hole + margin;
                let hi = (r - margin).max(lo);
                let a = rng.range(-std::f64::consts::PI, std::f64::consts::PI);
                let d = (lo * lo + (hi * hi - lo * lo) * rng.f64()).sqrt();
                (x + d * a.cos(), y + d * a.sin())
            }
        }
    }

    /// Half the side of a square centred on the origin that holds the shape.
    pub fn half_extent(&self) -> f64 {
        match *self {
            Shape::Circle(x, y, r) => x.abs().max(y.abs()) + r,
            Shape::Rect(x, y, w, h) => (x.abs() + w / 2.0).max(y.abs() + h / 2.0),
            Shape::Ring(x, y, r, _) => x.abs().max(y.abs()) + r,
        }
    }

    pub fn area(&self) -> f64 {
        match *self {
            Shape::Circle(_, _, r) => std::f64::consts::PI * r * r,
            Shape::Rect(_, _, w, h) => w * h,
            Shape::Ring(_, _, r, hole) => std::f64::consts::PI * (r * r - hole * hole),
        }
    }

    pub fn to_json(&self) -> Json {
        match *self {
            Shape::Circle(x, y, r) => Json::Obj(vec![(
                "circle".into(),
                Json::Arr(vec![x.into(), y.into(), r.into()]),
            )]),
            Shape::Rect(x, y, w, h) => Json::Obj(vec![(
                "rect".into(),
                Json::Arr(vec![x.into(), y.into(), w.into(), h.into()]),
            )]),
            Shape::Ring(x, y, r, hole) => Json::Obj(vec![
                ("circle".into(), Json::Arr(vec![x.into(), y.into(), r.into()])),
                ("hole".into(), hole.into()),
            ]),
        }
    }
}

pub fn shape_of(v: &Json, ctx: &str) -> Result<Shape, String> {
    let nums = |key: &str, n: usize| -> Result<Vec<f64>, String> {
        let a = v.get(key).and_then(|x| x.as_arr()).ok_or_else(|| format!("{}: bad shape", ctx))?;
        let out: Vec<f64> = a.iter().filter_map(|x| x.as_f64()).collect();
        if out.len() != n {
            return Err(format!("{}: '{}' takes {} numbers", ctx, key, n));
        }
        Ok(out)
    };
    if v.get("circle").is_some() {
        let a = nums("circle", 3)?;
        if let Some(h) = v.get("hole") {
            let hole = h.as_f64().ok_or_else(|| format!("{}: 'hole' must be a number", ctx))?;
            if hole <= 0.0 || hole >= a[2] {
                return Err(format!("{}: 'hole' must be between 0 and the circle's radius", ctx));
            }
            return Ok(Shape::Ring(a[0], a[1], a[2], hole));
        }
        Ok(Shape::Circle(a[0], a[1], a[2]))
    } else if v.get("rect").is_some() {
        let a = nums("rect", 4)?;
        Ok(Shape::Rect(a[0], a[1], a[2], a[3]))
    } else {
        Err(format!("{}: a shape is {{\"circle\": [x, y, r]}} (with an optional \"hole\": radius) or {{\"rect\": [x, y, width, height]}}", ctx))
    }
}

/// Sources with a stock that regrows (see `Scenario::stocks`).
#[derive(Clone, Debug)]
pub struct Stocks {
    pub areas: Vec<f64>,
    pub capacity: f64,
    /// the stock at the start, as a share of the capacity
    pub start: f64,
    pub growth: (f64, f64),
}

#[derive(Clone, Debug)]
pub struct Area {
    pub id: f64,
    pub value: f64,
    /// What a robot's ground sensor reads on this area (default: the id).
    /// Areas that read the same cannot be told apart by the robots.
    pub sensed: f64,
    /// 0 plain, 1 source (robots can pick items up there), 2 nest (items
    /// released there are delivered).
    pub kind: u8,
    pub shape: Shape,
    /// For a source paired with a nest: the id of that nest. An item from this source counts as delivered only
    /// when released in that nest; anywhere else it is lost.
    pub nest: Option<f64>,
    /// Noise on the robots' readings of this area's value: `noise`, the standard deviation of an absolute
    /// noise drawn at each reading; `bias`, the standard deviation of an error of each robot, drawn once per
    /// run and the same at every reading (a sensor's calibration). Both 0 by default. A robot can average its
    /// noise away over time, not its bias.
    pub noise: f64,
    pub bias: f64,
    /// The area (a circle) is centred on the lamp, wherever the lamp is placed in this run.
    pub at_light: bool,
}

/// Objects lying on the floor, which robots with a gripper can pick up (when
/// they stand on one) and put down where they stand.
#[derive(Clone, Debug)]
pub struct Objects {
    pub n: usize,
    /// Robots with the sense "objects" perceive the objects on the floor
    /// within this distance of their centre (m).
    pub range: f64,
    /// Where the objects lie at the start (default: the whole arena).
    pub placement: Option<Shape>,
}

/// Task areas with a demand: the value of each of these areas, between 0 and 1, grows by `rate` x its need per
/// second and falls by `rate` x the share of the robots standing on it. At the time of change the needs are
/// exchanged (their list is reversed). With `per_item`, the listed areas are sources whose demand falls with the
/// items delivered from them instead of with the robots standing on them: it grows by `rate` x its need per second
/// and falls by `per_item` for each item taken from the area and delivered to a nest.
#[derive(Clone, Debug)]
pub struct Demand {
    /// Indices of the task areas in `Scenario::areas`.
    pub areas: Vec<usize>,
    /// For each task area, the share of the swarm that holds its demand steady.
    pub need: Vec<f64>,
    pub rate: f64,
    /// The time of the change is drawn uniformly between these two (s).
    pub change: (f64, f64),
    /// If set: the demand falls by this much for each item from the area
    /// delivered to a nest, and no longer with the robots standing on it.
    pub per_item: Option<f64>,
    /// A schedule of changes, in place of `change`: at a time drawn between two bounds for each entry, in
    /// order, the needs become the entry's.
    pub schedule: Vec<((f64, f64), Vec<f64>)>,
}

/// Robots that fail during the run: `n` robots drawn at random, each at its
/// own time drawn uniformly between the two bounds (s). A failed robot's
/// controller stops for good: its wheels stop and its LED stays as it was.
#[derive(Clone, Debug)]
pub struct Faults {
    pub n: usize,
    pub time: (f64, f64),
    /// "stuck" instead of a stop: the robot keeps working, but from its failure its readings of every field
    /// are stuck at a value drawn per robot between these two bounds.
    pub stuck: Option<(f64, f64)>,
    /// With stuck faults: a value drawn for each field separately, instead of
    /// one for all of them.
    pub per_field: bool,
}

/// A round load that robots push: it starts within `spread` of (x, y).
/// Each robot touching it pushes with a strength between 0 and 1 (its
/// commanded forward speed projected on the direction of the load's centre,
/// over the top speed); the pushes add as vectors to a net push P. The load
/// stays put while |P| <= `weight` and otherwise moves along P at
/// vmax x (1 - weight / |P|). Robots with the sense "load" perceive it within
/// `range` of its centre.
#[derive(Clone, Debug)]
pub struct Load {
    pub x: f64,
    pub y: f64,
    pub spread: f64,
    pub radius: f64,
    pub weight: f64,
    pub range: f64,
    /// With this, the load starts at a point drawn at random in this shape
    /// (instead of within `spread` of (x, y)), at least `min_from_goal` from
    /// the scenario's light.
    pub placement: Option<Shape>,
    pub min_from_goal: f64,
}

#[derive(Clone, Debug)]
pub struct Light {
    pub x: f64,
    pub y: f64,
    /// With this, the lamp stands at a point drawn at random in this shape at
    /// the start of each run (instead of at (x, y)).
    pub placement: Option<Shape>,
    /// Intensity is exp(-d² / (2 falloff²)).
    pub falloff: f64,
    /// Robots between a robot and the light cast a shadow on it.
    pub shadows: bool,
    /// A choice between lights: the lamp's intensity (1 by default), further lamps (`"also"`: each its x, y or
    /// placement, and intensity; the same falloff and shadows), and `"turn"`: all the lamps turned by one
    /// random angle around the arena's centre at the start of each run. A robot senses the lamp that lights it
    /// most: `light` is its intensity there, `light_dir` its bearing.
    pub intensity: f64,
    pub also: Vec<(f64, f64, Option<Shape>, f64)>,
    pub turn: bool,
}

/// A scalar field: a background level plus Gaussian bumps, value base + sum of h exp(-d^2 / (2 w^2)) at d m from
/// each bump. Bumps are given, or drawn at random in a region at the start of each run. Robots with the sense
/// "fields" read it as field1..4.
#[derive(Clone, Debug)]
pub struct Field {
    pub base: f64,
    /// Fixed bumps: (x, y, height, width).
    pub bumps: Vec<(f64, f64, f64, f64)>,
    pub random: Option<RandomBumps>,
    /// Events: bumps that appear during the run and vanish (see `EventKind`).
    pub events: Vec<EventKind>,
    /// A change of the map: at a time drawn between these two bounds, the random bumps are drawn again.
    pub change: Option<(f64, f64)>,
    /// An absolute noise (standard deviation) added to every reading of the field after the relative noise:
    /// the floor of a real sensor.
    pub noise_floor: f64,
}

/// A kind of event on a field: bumps that appear at random times (a Poisson process of `rate` per second) at
/// random places in a region, with a height, width and lifetime drawn between bounds. `interesting` is seen only
/// by the measures.
#[derive(Clone, Debug)]
pub struct EventKind {
    pub rate: f64,
    pub h: (f64, f64),
    pub w: (f64, f64),
    pub duration: (f64, f64),
    pub placement: Shape,
    pub interesting: bool,
}

/// Batteries. Each tick, a robot that is alive and not docked loses dt x (motion x max(|speed| / vmax, |turn| /
/// wmax) + observe x (1 while it observes) + idle), from the wheel commands its controller set, plus `message` in
/// each tick in which what it broadcasts differs from what it broadcast at the previous tick. A robot whose
/// battery reaches 0 is dead for good.
#[derive(Clone, Debug)]
pub struct Energy {
    pub capacity: f64,
    /// Units per second at full wheel command (the scenario's "move").
    pub motion: f64,
    pub observe: f64,
    pub message: f64,
    pub idle: f64,
    /// The charge at the start, as a fraction of the capacity, drawn per
    /// robot between the two bounds.
    pub start: (f64, f64),
}

/// Dock pads: `n` discs of `radius` placed at the start of each run in a region (default: the arena), not
/// overlapping, within the arena. A robot that has set dock = 1 with its centre on a free pad and its battery
/// below capacity docks: it is frozen and charges at `charge` units per second until full.
#[derive(Clone, Debug)]
pub struct Docks {
    pub n: usize,
    pub radius: f64,
    pub placement: Option<Shape>,
    /// The smallest distance between two pads' centres (m; default 0: they
    /// only may not overlap).
    pub spacing: f64,
    pub charge: f64,
    /// A beacon: a bump (height, width) added at each pad to a field (index
    /// 0-based), so that robots can find the docks by climbing that field.
    pub beacon: Option<(usize, f64, f64)>,
    /// `"at_light": true`: the one pad stands where the scenario's lamp stands in the run, so that robots can
    /// head for it by the light's direction.
    pub at_light: bool,
    /// `"jam": {"radius": r, "count": k}`: a pad does not charge while more than k robots, alive and not
    /// docked, have their centre within r of it.
    pub jam: Option<(f64, usize)>,
}

/// Local messages. Each tick a robot whose controller sends one (a network with an output `msg`) broadcasts one
/// number in [-1, 1] (or one bit, -1 or 1, with `bits: 1`); a robot receives, the next tick, the messages of the
/// senders within `range` of its centre, unless another robot's disc crosses the line between the two centres
/// (`occlusion`, on by default), each lost with probability `loss` (a message received corrupted is rejected, as
/// by a CRC). With `bearing`, the receiver knows where each came from (with the scenario's bearing noise). A dead
/// or docked robot sends nothing.
#[derive(Clone, Debug)]
pub struct Messages {
    pub range: f64,
    pub occlusion: bool,
    pub loss: f64,
    pub bearing: bool,
    /// 0: a number in [-1, 1]; 1: one bit (the sign: -1 or 1)
    pub bits: u32,
    /// true: a robot whose message is 0 sends nothing (its neighbours do not receive it, nor count it); false
    /// (the default): a network sends every tick, 0 when quiet
    pub silent_zero: bool,
    /// With `board`, each robot carries 8 infrared transceivers at k x 45 degrees (0 ahead, counterclockwise),
    /// each covering a 45-degree sector. A robot sends on all 8 (`msg` in the language, the output `msg` of a
    /// network) or on one (`msg_out0`... `msg_out7`); 0 is silence. A copy sent by emitter j reaches the
    /// robots inside j's sector; it arrives at the receiver facing the sender, with the intensity (2 r / d)^2
    /// cos(e) cos(a) (d the distance between the centres, 2 r at contact; e and a the angles off the emitter's
    /// and the receiver's axes), and is decoded only above the receiver's sensitivity, the intensity on axis
    /// at `range`. Another robot's disc on the line blocks it (`occlusion`). Each receiver decodes one message
    /// per tick, the strongest (the others are masked); a decoded message is lost with probability `loss`; its
    /// intensity is read with the light's relative noise. Without `board`, the channel is simple (one value
    /// to every robot within `range`, `bearing` optional).
    pub board: bool,
}

/// A message put into one robot. From `first` (s), every `every` s, a robot drawn at random sends `value` for
/// `ticks` ticks in place of its own message (scenario section "messages" needed).
#[derive(Clone, Debug)]
pub struct Inject {
    pub first: f64,
    /// the interval: `every` s, or drawn each time between `every` and `every_hi`
    pub every: f64,
    pub every_hi: f64,
    pub value: f64,
    pub ticks: u32,
}

/// What drives a clock. Each trial draws a rate (pulses per 10 s at signal 0) in `rate`; each robot's signal is
/// drawn in `signal`, again every `every` s on average (at random moments). The clock it should keep: frequency =
/// rate / 10 + `slope` x signal (Hz). Networks read `clock_rate` and `clock_signal` (net::CLOCK_SOURCES); the
/// measure `pulse_timing` scores pulses against it.
#[derive(Clone, Debug)]
pub struct ClockDrive {
    pub rate: (f64, f64),
    pub signal: (f64, f64),
    pub every: f64,
    pub slope: f64,
    /// A sync task: each robot's start, drawn between these two times (s); before it, its rate reads 0
    pub start: (f64, f64),
}

/// LEDs seen by networks. With this section, a network reads, for each colour 1 to 3, how many robots it sees
/// showing it and the direction toward them (net::LED_SOURCES), from the robots whose centre is within `range` of
/// its own (the neighbour range by default), unless another robot's disc crosses the line between the two centres
/// (`occlusion`, on by default); the LEDs as they were at the end of the previous tick, as for the controller
/// language (which sees them without occlusion, unchanged). `colours`: how many colours an LED can show (3 by
/// default; with 1, any lit LED shows colour 1: one signal).
#[derive(Clone, Debug)]
pub struct Leds {
    pub range: f64,
    pub occlusion: bool,
    pub colours: u32,
    /// A network's LED lit (colour 1) when its output is above this value, off otherwise, in place of
    /// round(1.5 + 1.5 tanh(output)) (where an output of 0 lights it); None: the default rule
    pub lit_above: Option<f64>,
}

/// Bumps drawn at the start of each run: their number, height and width
/// between two bounds, their centres in a region.
#[derive(Clone, Debug)]
pub struct RandomBumps {
    pub n: (usize, usize),
    pub h: (f64, f64),
    pub w: (f64, f64),
    pub placement: Shape,
}

/// Noise levels: standard deviations, and a probability of loss.
#[derive(Clone, Debug)]
pub struct Noise {
    /// Relative error on neighbour distances.
    pub distance: f64,
    /// Error on bearings (rad).
    pub bearing: f64,
    /// Error on the compass (rad).
    pub heading: f64,
    /// Relative error on light and ground values.
    pub light: f64,
    /// Probability that a neighbour's broadcast is lost in a tick.
    pub loss: f64,
    /// Relative error on each wheel's speed.
    pub wheels: f64,
    /// Spread between robots of a constant relative difference between the two wheels (standard deviation).
    /// Each robot keeps its own for the whole run, so that no robot drives perfectly straight.
    pub wheel_bias: f64,
    /// Error on proximity readings.
    pub proximity: f64,
}

impl Noise {
    pub fn none() -> Noise {
        Noise { distance: 0.0, bearing: 0.0, heading: 0.0, light: 0.0, loss: 0.0, wheels: 0.0, wheel_bias: 0.0, proximity: 0.0 }
    }
    pub fn standard() -> Noise {
        Noise {
            distance: 0.10,
            bearing: 10f64.to_radians(),
            heading: 5f64.to_radians(),
            light: 0.10,
            loss: 0.10,
            wheels: 0.05,
            wheel_bias: 0.01,
            proximity: 0.05,
        }
    }
    pub fn hard() -> Noise {
        Noise {
            distance: 0.20,
            bearing: 20f64.to_radians(),
            heading: 10f64.to_radians(),
            light: 0.20,
            loss: 0.30,
            wheels: 0.10,
            wheel_bias: 0.02,
            proximity: 0.10,
        }
    }
    fn update(&mut self, v: &Json, ctx: &str) -> Result<(), String> {
        for k in v.keys() {
            let x = v.get(k).and_then(|x| x.as_f64()).ok_or_else(|| format!("{}.{} must be a number", ctx, k))?;
            match k {
                "distance" => self.distance = x,
                "bearing_deg" => self.bearing = x.to_radians(),
                "heading_deg" => self.heading = x.to_radians(),
                "light" => self.light = x,
                "loss" => self.loss = x,
                "wheels" => self.wheels = x,
                "wheel_bias" if (0.0..=0.2).contains(&x) => self.wheel_bias = x,
                "wheel_bias" => return Err(format!("{}.wheel_bias must be between 0 and 0.2", ctx)),
                "proximity" => self.proximity = x,
                _ => return Err(format!("{}: unknown noise '{}'", ctx, k)),
            }
        }
        Ok(())
    }
    pub fn to_json(&self) -> Json {
        crate::json::obj(vec![
            ("distance", self.distance.into()),
            ("bearing_deg", crate::json::round(self.bearing.to_degrees(), 3)),
            ("heading_deg", crate::json::round(self.heading.to_degrees(), 3)),
            ("light", self.light.into()),
            ("loss", self.loss.into()),
            ("wheels", self.wheels.into()),
            ("wheel_bias", self.wheel_bias.into()),
            ("proximity", self.proximity.into()),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct MeasureSpec {
    pub name: String,
    pub params: Json,
    /// Seconds at the end of the run over which the measure is averaged.
    pub window: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// The name the results give this measure (default: its name); lets a scenario use one measure twice.
    pub label: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SourceSchedule {
    pub before: Vec<f64>,
    pub after: Vec<f64>,
    pub fraction: (f64, f64),
}

#[derive(Clone, Debug)]
pub struct Scenario {
    /// A seeded choice of initial regions, independent of the physics and placement streams.
    pub placements: Vec<Shape>,
    /// Changes only pickup availability. Robots cannot sense this schedule.
    pub source_schedule: Option<SourceSchedule>,
    pub name: String,
    pub description: String,
    pub duration: f64,
    pub dt: f64,
    pub arena: Shape,
    pub n: usize,
    /// Fraction of robots of each type (type k is 0, 1, ...).
    pub types: Vec<f64>,
    pub placement: Option<Shape>,
    pub robot_radius: f64,
    /// Coulomb friction between touching robots. 0.4 unless the scenario says otherwise, and the two wheels of
    /// a robot differ by 1% (Noise::standard). 0: they slide past each other freely.
    pub friction: f64,
    /// Sample the floor one body radius ahead. Area membership still uses the centre.
    pub front_ground_sensor: bool,
    pub vmax: f64,
    pub axle: f64,
    pub senses: Vec<String>,
    pub nb_range: f64,
    pub prox_range: f64,
    pub areas: Vec<Area>,
    pub light: Option<Light>,
    /// Scalar fields (see `Field`), at most four.
    pub fields: Vec<Field>,
    pub noise_standard: Noise,
    pub noise_hard: Noise,
    pub measures: Vec<MeasureSpec>,
    /// A robot that has been off every area for longer than this (s) forgets
    /// everything: its controller restarts from its initial states.
    pub forget_off_site: Option<f64>,
    /// At the start of each run, the values of these areas (by id) are
    /// permuted at random among them and multiplied by one factor drawn
    /// uniformly between the two bounds.
    pub randomize_values: Option<(Vec<f64>, f64, f64)>,
    /// Sources with a stock of items that regrows logistically, dS/dt = r S (1 - S / capacity), with r drawn
    /// per source and per run between `growth` bounds (per second); a robot picks an item only when the stock
    /// holds at least one, which takes one away; the area's value (what the ground sensor reads) is S /
    /// capacity. Harvesting faster than the regrowth drains a source, which then recovers slowly (an empty
    /// source does not regrow).
    pub stocks: Option<Stocks>,
    /// The listed areas (circles) are placed at random in each run: their angle around the arena's centre is
    /// turned by one random rotation, and each one's distance to the centre is drawn between the bounds.
    pub place_areas: Option<(Vec<f64>, f64, f64)>,
    /// With place_areas: around the lamp (wherever it is in this run) rather than the arena's centre.
    pub place_around_light: bool,
    /// With place_areas: the least gap between a placed area and the wall (m; default 0.05).
    pub place_margin: f64,
    /// `randomize_values.again`: at a time drawn between these two bounds (s), the values of those areas are
    /// dealt again among them, so that another area has the highest value.
    pub redeal: Option<(f64, f64)>,
    /// With this, `nb.heading` is the heading a neighbour had one tick ago,
    /// when it set the message and LED now perceived (relative to the
    /// robot's current heading): what is needed to convert a vector that the
    /// neighbour broadcast in its own frame.
    pub heading_lag: bool,
    /// Each robot's clock runs at its own rate, between 1 - clock_skew and 1
    /// times real time: it misses that share of its control cycles (wheels
    /// and LED keep their values), and its `t` counts only its own cycles.
    pub clock_skew: f64,
    pub objects: Option<Objects>,
    pub demand: Option<Demand>,
    pub faults: Option<Faults>,
    pub load: Option<Load>,
    pub energy: Option<Energy>,
    pub docks: Option<Docks>,
    /// Local messages between robots (see `Messages`); none without the section "messages".
    pub messages: Option<Messages>,
    /// LEDs seen by networks (see `Leds`); none without the section "leds".
    pub leds: Option<Leds>,
    /// A message put into a random robot at times (see `Inject`); none without the section "inject".
    pub inject: Option<Inject>,
    /// What drives a clock (see `ClockDrive`); none without the section "clock".
    pub clock: Option<ClockDrive>,
    /// Pick one item on contact with a source and release only at its nest.
    pub automatic_transfer: bool,
    pub pheromone: Option<crate::pheromone::Config>,
    /// The least distance between two robots' centres when they are placed (robots.spacing; by default their
    /// diameter + 2 mm: no overlap).
    pub spacing: Option<f64>,
    /// Seconds between the points of the measures over time (none: only the final values).
    pub series: Option<f64>,
}

pub(crate) fn check_keys(v: &Json, allowed: &[&str], ctx: &str) -> Result<(), String> {
    for k in v.keys() {
        if !allowed.contains(&k) {
            return Err(format!("{}: unknown key '{}' (allowed: {})", ctx, k, allowed.join(", ")));
        }
    }
    Ok(())
}

pub(crate) fn num(v: &Json, key: &str, default: Option<f64>, ctx: &str) -> Result<f64, String> {
    match v.get(key) {
        Some(x) => x.as_f64().ok_or_else(|| format!("{}.{} must be a number", ctx, key)),
        None => default.ok_or_else(|| format!("{}: '{}' is required", ctx, key)),
    }
}

impl Scenario {
    pub fn from_json(v: &Json) -> Result<Scenario, String> {
        check_keys(
            v,
            &[
                "name", "description", "comment", "duration", "dt", "arena", "robots", "senses",
                "neighbour_range", "proximity_range", "ground_sensor", "areas", "light", "noise", "measures",
                "forget_off_site", "randomize_values", "stocks", "place_areas", "heading_lag", "clock_skew", "objects", "demand",
                "faults", "load", "fields", "energy", "docks", "messages", "leds", "inject", "clock", "pheromone", "automatic_transfer", "source_schedule",
                // the task's parameters and the fitness functions it selects (read by the
                // program, ignored here)
                "parameters", "fitness",
                "series",
            ],
            "scenario",
        )?;
        let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("unnamed").to_string();
        let description = v.get("description").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let duration = num(v, "duration", None, "scenario")?;
        let dt = num(v, "dt", Some(0.1), "scenario")?;
        let arena = shape_of(v.get("arena").ok_or("scenario: 'arena' is required")?, "arena")?;
        let r = v.get("robots").ok_or("scenario: 'robots' is required")?;
        check_keys(r, &["n", "types", "placement", "placements", "radius", "vmax", "axle", "spacing", "friction"], "robots")?;
        let n = num(r, "n", None, "robots")? as usize;
        let types: Vec<f64> = match r.get("types").and_then(|x| x.as_arr()) {
            Some(a) => a.iter().filter_map(|x| x.as_f64()).collect(),
            None => vec![1.0],
        };
        let placement = match r.get("placement") {
            Some(p) => Some(shape_of(p, "robots.placement")?),
            None => None,
        };
        let placements = match r.get("placements") {
            None => Vec::new(),
            Some(v) => {
                let choices = v.as_arr().ok_or("robots.placements must be a list of shapes")?;
                if placement.is_some() || choices.is_empty() {
                    return Err("give either one robots.placement or a nonempty robots.placements list".into());
                }
                choices.iter().map(|s| shape_of(s, "robots.placements")).collect::<Result<Vec<_>, _>>()?
            }
        };
        let robot_radius = num(r, "radius", Some(0.035), "robots")?;
        let front_ground_sensor = match v.get("ground_sensor") {
            None => false,
            Some(s) if s.as_str() == Some("center") => false,
            Some(s) if s.as_str() == Some("front") => true,
            _ => return Err("ground_sensor must be 'center' or 'front'".into()),
        };
        let spacing = match r.get("spacing") {
            None => None,
            Some(x) => {
                let d = x.as_f64().ok_or("robots.spacing must be a number (m)")?;
                if d < 2.0 * robot_radius {
                    return Err(format!("robots.spacing ({} m) is less than a robot's diameter ({} m)", d, 2.0 * robot_radius));
                }
                Some(d)
            }
        };
        let friction = num(r, "friction", Some(0.4), "robots")?;
        if !(0.0..=2.0).contains(&friction) {
            return Err("robots.friction must be between 0 and 2".into());
        }
        let vmax = num(r, "vmax", Some(0.12), "robots")?;
        let axle = num(r, "axle", Some(0.053), "robots")?;
        let senses: Vec<String> = match v.get("senses").and_then(|x| x.as_arr()) {
            Some(a) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
            None => Vec::new(),
        };
        for s in &senses {
            if !SENSE_GROUPS.contains(&s.as_str()) {
                return Err(format!("scenario: unknown sense '{}' (known: {})", s, SENSE_GROUPS.join(", ")));
            }
        }
        let nb_range = num(v, "neighbour_range", Some(0.5), "scenario")?;
        let prox_range = num(v, "proximity_range", Some(0.15), "scenario")?;
        let mut areas = Vec::new();
        if let Some(a) = v.get("areas").and_then(|x| x.as_arr()) {
            for (k, x) in a.iter().enumerate() {
                let ctx = format!("areas[{}]", k);
                check_keys(x, &["id", "value", "sensed", "kind", "nest", "noise", "bias", "at_light", "circle", "hole", "rect", "comment"], &ctx)?;
                let id = num(x, "id", None, &ctx)?;
                let kind = match x.get("kind").and_then(|k| k.as_str()) {
                    None => 0,
                    Some("source") => 1,
                    Some("nest") => 2,
                    Some(other) => return Err(format!("{}: kind '{}' is not source or nest", ctx, other)),
                };
                areas.push(Area {
                    id,
                    value: num(x, "value", Some(0.0), &ctx)?,
                    sensed: num(x, "sensed", Some(id), &ctx)?,
                    kind,
                    shape: shape_of(x, &ctx)?,
                    nest: match x.get("nest") {
                        None => None,
                        Some(n) => Some(n.as_f64().ok_or_else(|| format!("{}: 'nest' must be the id of a nest", ctx))?),
                    },
                    noise: num(x, "noise", Some(0.0), &ctx)?,
                    bias: num(x, "bias", Some(0.0), &ctx)?,
                    at_light: x.get("at_light").and_then(|b| b.as_bool()).unwrap_or(false),
                });
            }
        }
        // a source paired with a nest: the source must be a source, and the nest a nest
        for a in &areas {
            if let Some(id) = a.nest {
                if a.kind != 1 {
                    return Err(format!("areas: area {} has a 'nest' but is not a source", a.id));
                }
                if !areas.iter().any(|b| b.id == id && b.kind == 2) {
                    return Err(format!("areas: the nest of source {} (id {}) is not a nest area", a.id, id));
                }
            }
        }
        let light = match v.get("light") {
            Some(l) => {
                check_keys(l, &["x", "y", "placement", "falloff", "shadows", "intensity", "also", "turn", "comment"], "light")?;
                let mut also = Vec::new();
                if let Some(a) = l.get("also") {
                    let items = a.as_arr().ok_or("light.also: a list of lamps is required")?;
                    for (k, m) in items.iter().enumerate() {
                        let ctx = format!("light.also[{}]", k + 1);
                        check_keys(m, &["x", "y", "placement", "intensity", "comment"], &ctx)?;
                        let pl = match m.get("placement") {
                            Some(p) => Some(shape_of(p, &ctx)?),
                            None => None,
                        };
                        let at = if pl.is_some() { Some(0.0) } else { None };
                        also.push((num(m, "x", at, &ctx)?, num(m, "y", at, &ctx)?, pl, num(m, "intensity", Some(1.0), &ctx)?));
                    }
                }
                let placement = match l.get("placement") {
                    Some(p) => Some(shape_of(p, "light.placement")?),
                    None => None,
                };
                let at = if placement.is_some() { Some(0.0) } else { None };
                Some(Light {
                    x: num(l, "x", at, "light")?,
                    y: num(l, "y", at, "light")?,
                    placement,
                    falloff: num(l, "falloff", None, "light")?,
                    shadows: l.get("shadows").and_then(|x| x.as_bool()).unwrap_or(false),
                    intensity: num(l, "intensity", Some(1.0), "light")?,
                    also,
                    turn: l.get("turn").and_then(|x| x.as_bool()).unwrap_or(false),
                })
            }
            None => None,
        };
        let mut fields = Vec::new();
        let pair = |x: &Json, ctx: &str| -> Result<(f64, f64), String> {
            match x.as_arr() {
                Some(a) if a.len() == 2 && a[0].as_f64().is_some() && a[1].as_f64().is_some() => Ok((a[0].as_f64().unwrap(), a[1].as_f64().unwrap())),
                _ => Err(format!("{}: two numbers are required", ctx)),
            }
        };
        if let Some(fs) = v.get("fields") {
            let list = fs.as_arr().ok_or("fields: a list is required")?;
            if list.len() > 4 {
                return Err("fields: at most four".into());
            }
            for (k, f) in list.iter().enumerate() {
                let ctx = format!("fields[{}]", k);
                check_keys(f, &["base", "bumps", "random", "events", "change", "noise_floor", "name", "comment"], &ctx)?;
                let mut events = Vec::new();
                if let Some(es) = f.get("events").and_then(|e| e.as_arr()) {
                    for e in es {
                        check_keys(e, &["rate", "h", "w", "duration", "placement", "interesting", "comment"], &ctx)?;
                        let rate = num(e, "rate", None, &ctx)?;
                        let h = pair(e.get("h").ok_or(format!("{}: events need 'h'", ctx))?, "fields.events.h")?;
                        let w = pair(e.get("w").ok_or(format!("{}: events need 'w'", ctx))?, "fields.events.w")?;
                        let duration = pair(e.get("duration").ok_or(format!("{}: events need 'duration'", ctx))?, "fields.events.duration")?;
                        if rate < 0.0 || w.0 <= 0.0 || duration.0 <= 0.0 {
                            return Err(format!("{}: events need a rate >= 0, and positive widths and durations", ctx));
                        }
                        let placement = shape_of(e.get("placement").ok_or(format!("{}: events need 'placement'", ctx))?, "fields.events.placement")?;
                        events.push(EventKind { rate, h, w, duration, placement, interesting: e.get("interesting").and_then(|x| x.as_bool()).unwrap_or(true) });
                    }
                }
                let mut bumps = Vec::new();
                if let Some(bs) = f.get("bumps").and_then(|b| b.as_arr()) {
                    for b in bs {
                        check_keys(b, &["x", "y", "h", "w", "comment"], &ctx)?;
                        let w = num(b, "w", None, &ctx)?;
                        if w <= 0.0 {
                            return Err(format!("{}: a bump's width 'w' must be positive", ctx));
                        }
                        bumps.push((num(b, "x", None, &ctx)?, num(b, "y", None, &ctx)?, num(b, "h", None, &ctx)?, w));
                    }
                }
                let random = match f.get("random") {
                    None => None,
                    Some(r) => {
                        check_keys(r, &["n", "h", "w", "placement", "comment"], &ctx)?;
                        let n = match r.get("n") {
                            Some(x) if x.as_f64().is_some() => {
                                let k = x.as_f64().unwrap() as usize;
                                (k, k)
                            }
                            Some(x) => {
                                let (a, b) = pair(x, "fields.random.n")?;
                                (a as usize, b as usize)
                            }
                            None => return Err(format!("{}: random.n is required", ctx)),
                        };
                        let h = pair(r.get("h").ok_or(format!("{}: random.h is required", ctx))?, "fields.random.h")?;
                        let w = pair(r.get("w").ok_or(format!("{}: random.w is required", ctx))?, "fields.random.w")?;
                        if w.0 <= 0.0 {
                            return Err(format!("{}: random widths must be positive", ctx));
                        }
                        let placement = shape_of(r.get("placement").ok_or(format!("{}: random.placement is required", ctx))?, "fields.random.placement")?;
                        Some(RandomBumps { n, h, w, placement })
                    }
                };
                // a change of the map: at a time drawn between two bounds, the random bumps are drawn again
                let change = match f.get("change") {
                    None => None,
                    Some(c) => {
                        check_keys(c, &["at", "comment"], &format!("{}.change", ctx))?;
                        if random.is_none() {
                            return Err(format!("{}: 'change' draws the random bumps again, and this field has no 'random'", ctx));
                        }
                        let at = c.get("at").ok_or(format!("{}: change.at (a number or [low, high]) is required", ctx))?;
                        let (lo, hi) = match at.as_f64() {
                            Some(t) => (t, t),
                            None => pair(at, "fields.change.at")?,
                        };
                        if hi < lo {
                            return Err(format!("{}: change.at must be [low, high]", ctx));
                        }
                        Some((lo, hi))
                    }
                };
                let noise_floor = num(f, "noise_floor", Some(0.0), &ctx)?;
                if noise_floor < 0.0 {
                    return Err(format!("{}: 'noise_floor' must not be negative", ctx));
                }
                fields.push(Field { base: f.get("base").and_then(|x| x.as_f64()).unwrap_or(0.0), bumps, random, events, change, noise_floor });
            }
        }
        let mut noise_standard = Noise::standard();
        let mut noise_hard = Noise::hard();
        if let Some(nz) = v.get("noise") {
            check_keys(nz, &["standard", "hard"], "noise")?;
            if let Some(s) = nz.get("standard") {
                noise_standard.update(s, "noise.standard")?;
            }
            if let Some(s) = nz.get("hard") {
                noise_hard.update(s, "noise.hard")?;
            }
        }
        let mut measures = Vec::new();
        if let Some(a) = v.get("measures").and_then(|x| x.as_arr()) {
            for (k, x) in a.iter().enumerate() {
                let ctx = format!("measures[{}]", k);
                let name = x.get("name").and_then(|s| s.as_str()).ok_or_else(|| format!("{}: 'name' is required", ctx))?;
                measures.push(MeasureSpec {
                    name: name.to_string(),
                    params: x.clone(),
                    window: num(x, "window", Some(60.0), &ctx)?,
                    min: x.get("min").and_then(|y| y.as_f64()),
                    max: x.get("max").and_then(|y| y.as_f64()),
                    label: x.get("label").and_then(|y| y.as_str()).map(|s| s.to_string()),
                });
            }
        }
        let pair = |x: &Json, ctx: &str| -> Result<(f64, f64), String> {
            if let Some(t) = x.as_f64() {
                return Ok((t, t));
            }
            let a: Vec<f64> = x.as_arr().map(|a| a.iter().filter_map(|y| y.as_f64()).collect()).unwrap_or_default();
            if a.len() != 2 || a[1] < a[0] {
                return Err(format!("{} must be a number or [low, high]", ctx));
            }
            Ok((a[0], a[1]))
        };
        let objects = match v.get("objects") {
            None => None,
            Some(o) => {
                check_keys(o, &["n", "range", "placement", "comment"], "objects")?;
                Some(Objects {
                    n: num(o, "n", None, "objects")? as usize,
                    range: num(o, "range", Some(0.2), "objects")?,
                    placement: match o.get("placement") {
                        Some(p) => Some(shape_of(p, "objects.placement")?),
                        None => None,
                    },
                })
            }
        };
        let demand = match v.get("demand") {
            None => None,
            Some(d) => {
                check_keys(d, &["areas", "need", "rate", "change", "per_item", "schedule", "comment"], "demand")?;
                let list = |key: &str| -> Vec<f64> {
                    d.get(key).and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default()
                };
                let (ids, need) = (list("areas"), list("need"));
                if ids.is_empty() || need.len() != ids.len() {
                    return Err("demand: 'areas' (ids) and 'need' (one share of the swarm per area) are required".into());
                }
                let mut idx = Vec::new();
                for id in &ids {
                    idx.push(areas.iter().position(|a| a.id == *id).ok_or_else(|| format!("demand: no area with id {}", id))?);
                }
                let change = match d.get("change") {
                    Some(x) => pair(x, "demand.change")?,
                    None => (f64::INFINITY, f64::INFINITY),
                };
                let per_item = match d.get("per_item") {
                    None => None,
                    Some(x) => match x.as_f64() {
                        Some(p) if p > 0.0 => Some(p),
                        _ => return Err("demand.per_item: a positive number is required".into()),
                    },
                };
                if per_item.is_some() {
                    for &k in &idx {
                        if areas[k].kind != 1 {
                            return Err(format!("demand.per_item: area {} is not a source (\"kind\": \"source\")", areas[k].id));
                        }
                    }
                }
                // a schedule of changes, in place of `change`: times in increasing order, one need per area
                let mut schedule = Vec::new();
                if let Some(s) = d.get("schedule") {
                    if d.get("change").is_some() {
                        return Err("demand: give 'change' or 'schedule', not both".into());
                    }
                    let entries = s.as_arr().ok_or("demand.schedule: a list of {\"at\": ..., \"need\": [...]} is required")?;
                    for (k, e) in entries.iter().enumerate() {
                        let ctx = format!("demand.schedule[{}]", k);
                        check_keys(e, &["at", "need", "comment"], &ctx)?;
                        let at = pair(e.get("at").ok_or(format!("{}: 'at' is required", ctx))?, &format!("{}.at", ctx))?;
                        let need: Vec<f64> = e.get("need").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                        if need.len() != idx.len() {
                            return Err(format!("{}: 'need' must give one share per area of the demand ({})", ctx, idx.len()));
                        }
                        if let Some(((_, prev), _)) = schedule.last() {
                            if at.0 < *prev {
                                return Err(format!("{}: its times overlap those of the entry before, or come before them", ctx));
                            }
                        }
                        schedule.push((at, need));
                    }
                }
                Some(Demand { areas: idx, need, rate: num(d, "rate", None, "demand")?, change, per_item, schedule })
            }
        };
        let faults = match v.get("faults") {
            None => None,
            Some(f) => {
                check_keys(f, &["n", "time", "kind", "value", "per_field", "comment"], "faults")?;
                let time = pair(f.get("time").ok_or("faults: 'time' (a number or [earliest, latest]) is required")?, "faults.time")?;
                let stuck = match f.get("kind").map(|k| k.as_str()) {
                    None | Some(Some("stop")) => {
                        if f.get("value").is_some() {
                            return Err("faults: 'value' is for faults of kind \"stuck\"".into());
                        }
                        None
                    }
                    Some(Some("stuck")) => {
                        Some(pair(f.get("value").ok_or("faults: kind \"stuck\" needs 'value' (a number or [low, high])")?, "faults.value")?)
                    }
                    _ => return Err("faults: 'kind' is \"stop\" or \"stuck\"".into()),
                };
                let per_field = match f.get("per_field") {
                    None => false,
                    Some(p) => p.as_bool().ok_or("faults: 'per_field' must be true or false")?,
                };
                if per_field && stuck.is_none() {
                    return Err("faults: 'per_field' is for faults of kind \"stuck\"".into());
                }
                Some(Faults { n: num(f, "n", None, "faults")? as usize, time, stuck, per_field })
            }
        };
        let load = match v.get("load") {
            None => None,
            Some(l) => {
                check_keys(l, &["x", "y", "spread", "placement", "min_from_goal", "radius", "weight", "range", "comment"], "load")?;
                let placement = match l.get("placement") {
                    Some(p) => Some(shape_of(p, "load.placement")?),
                    None => None,
                };
                let at = if placement.is_some() { Some(0.0) } else { None };
                let ld = Load {
                    x: num(l, "x", at, "load")?,
                    y: num(l, "y", at, "load")?,
                    placement,
                    min_from_goal: num(l, "min_from_goal", Some(0.0), "load")?,
                    spread: num(l, "spread", Some(0.0), "load")?,
                    radius: num(l, "radius", None, "load")?,
                    weight: num(l, "weight", None, "load")?,
                    range: num(l, "range", Some(1.0), "load")?,
                };
                if ld.radius <= 0.0 || ld.weight < 0.0 || ld.spread < 0.0 {
                    return Err("load: 'radius' must be positive, 'weight' and 'spread' not negative".into());
                }
                Some(ld)
            }
        };
        let energy = match v.get("energy") {
            None => None,
            Some(e) => {
                check_keys(e, &["capacity", "move", "observe", "message", "idle", "start", "comment"], "energy")?;
                let start = match e.get("start") {
                    Some(x) => pair(x, "energy.start")?,
                    None => (1.0, 1.0),
                };
                let en = Energy {
                    capacity: num(e, "capacity", None, "energy")?,
                    motion: num(e, "move", Some(10.0), "energy")?,
                    observe: num(e, "observe", Some(2.0), "energy")?,
                    message: num(e, "message", Some(0.05), "energy")?,
                    idle: num(e, "idle", Some(0.0), "energy")?,
                    start,
                };
                if en.capacity <= 0.0 || en.motion < 0.0 || en.observe < 0.0 || en.message < 0.0 || en.idle < 0.0 {
                    return Err("energy: 'capacity' must be positive and the costs not negative".into());
                }
                if start.0 < 0.0 || start.1 > 1.0 {
                    return Err("energy.start: fractions of the capacity, between 0 and 1, are required".into());
                }
                Some(en)
            }
        };
        let messages = match v.get("messages") {
            None => None,
            Some(m) => {
                check_keys(m, &["range", "occlusion", "loss", "bearing", "bits", "silent_zero", "board", "comment"], "messages")?;
                let ms = Messages {
                    range: num(m, "range", Some(0.5), "messages")?,
                    occlusion: match m.get("occlusion") {
                        None => true,
                        Some(b) => b.as_bool().ok_or("messages.occlusion must be true or false")?,
                    },
                    loss: num(m, "loss", Some(0.0), "messages")?,
                    bearing: match m.get("bearing") {
                        None => false,
                        Some(b) => b.as_bool().ok_or("messages.bearing must be true or false")?,
                    },
                    bits: num(m, "bits", Some(0.0), "messages")? as u32,
                    silent_zero: match m.get("silent_zero") {
                        None => false,
                        Some(b) => b.as_bool().ok_or("messages.silent_zero must be true or false")?,
                    },
                    board: match m.get("board") {
                        None => false,
                        Some(b) => b.as_bool().ok_or("messages.board must be true or false")?,
                    },
                };
                if ms.range <= 0.0 || !(0.0..=1.0).contains(&ms.loss) || ms.bits > 1 {
                    return Err("messages: 'range' must be positive, 'loss' between 0 and 1, 'bits' 0 (a number) or 1 (one bit)".into());
                }
                if ms.board && (m.get("bearing").is_some() || m.get("silent_zero").is_some()) {
                    return Err("messages: with 'board', 'bearing' and 'silent_zero' are implied (8 sectors; 0 is silence): leave them out".into());
                }
                Some(ms)
            }
        };
        let leds = match v.get("leds") {
            None => None,
            Some(m) => {
                check_keys(m, &["range", "occlusion", "colours", "lit_above", "comment"], "leds")?;
                let ls = Leds {
                    range: num(m, "range", Some(nb_range), "leds")?,
                    occlusion: match m.get("occlusion") {
                        None => true,
                        Some(b) => b.as_bool().ok_or("leds.occlusion must be true or false")?,
                    },
                    colours: num(m, "colours", Some(3.0), "leds")? as u32,
                    lit_above: m.get("lit_above").and_then(|x| x.as_f64()),
                };
                if ls.range <= 0.0 || !(1..=3).contains(&ls.colours) {
                    return Err("leds: 'range' must be positive and 'colours' 1, 2 or 3".into());
                }
                Some(ls)
            }
        };
        let inject = match v.get("inject") {
            None => None,
            Some(m) => {
                check_keys(m, &["first", "every", "value", "ticks", "comment"], "inject")?;
                if messages.is_none() {
                    return Err("inject: a message is put into a robot only with the section \"messages\"".into());
                }
                let ij = Inject {
                    first: num(m, "first", Some(5.0), "inject")?,
                    every: match m.get("every") {
                        Some(Json::Arr(_)) => pair(m.get("every").unwrap(), "inject.every")?.0,
                        _ => num(m, "every", Some(20.0), "inject")?,
                    },
                    every_hi: match m.get("every") {
                        Some(Json::Arr(_)) => pair(m.get("every").unwrap(), "inject.every")?.1,
                        _ => num(m, "every", Some(20.0), "inject")?,
                    },
                    value: num(m, "value", Some(1.0), "inject")?,
                    ticks: num(m, "ticks", Some(1.0), "inject")? as u32,
                };
                if ij.every <= 0.0 || ij.every_hi < ij.every || ij.ticks < 1 || !(-1.0..=1.0).contains(&ij.value) {
                    return Err("inject: 'every' must be positive, 'ticks' at least 1, 'value' in [-1, 1]".into());
                }
                Some(ij)
            }
        };
        let clock = match v.get("clock") {
            None => None,
            Some(m) => {
                check_keys(m, &["rate", "signal", "every", "slope", "start", "comment"], "clock")?;
                let cd = ClockDrive {
                    rate: match m.get("rate") { Some(x) => pair(x, "clock.rate")?, None => (1.0, 1.0) },
                    signal: match m.get("signal") { Some(x) => pair(x, "clock.signal")?, None => (0.0, 0.0) },
                    every: num(m, "every", Some(15.0), "clock")?,
                    slope: num(m, "slope", Some(0.02), "clock")?,
                    start: match m.get("start") { Some(x) => pair(x, "clock.start")?, None => (0.0, 0.0) },
                };
                if cd.rate.0 <= 0.0 || cd.rate.1 < cd.rate.0 || cd.signal.1 < cd.signal.0 || cd.every <= 0.0 {
                    return Err("clock: 'rate' [low, high] above 0, 'signal' [low, high], 'every' above 0".into());
                }
                Some(cd)
            }
        };
        if energy.is_none() && senses.iter().any(|s| s == "energy") {
            return Err("scenario: the sense 'energy' needs the section \"energy\"".into());
        }
        let docks = match v.get("docks") {
            None => None,
            Some(d) => {
                check_keys(d, &["n", "radius", "placement", "spacing", "charge", "beacon", "at_light", "jam", "comment"], "docks")?;
                if energy.is_none() {
                    return Err("docks: the scenario needs \"energy\" too".into());
                }
                let beacon = match d.get("beacon") {
                    None => None,
                    Some(b) => {
                        check_keys(b, &["field", "h", "w", "comment"], "docks.beacon")?;
                        let k = num(b, "field", None, "docks.beacon")?;
                        if k < 1.0 || k > fields.len() as f64 || k.fract() != 0.0 {
                            return Err(format!("docks.beacon: 'field' must be one of the scenario's fields (1 to {})", fields.len()));
                        }
                        let w = num(b, "w", None, "docks.beacon")?;
                        if w <= 0.0 {
                            return Err("docks.beacon: the width 'w' must be positive".into());
                        }
                        Some((k as usize - 1, num(b, "h", Some(1.0), "docks.beacon")?, w))
                    }
                };
                let dk = Docks {
                    n: num(d, "n", None, "docks")? as usize,
                    radius: num(d, "radius", Some(1.0), "docks")?,
                    placement: match d.get("placement") {
                        Some(p) => Some(shape_of(p, "docks.placement")?),
                        None => None,
                    },
                    spacing: num(d, "spacing", Some(0.0), "docks")?,
                    charge: num(d, "charge", None, "docks")?,
                    beacon,
                    jam: match d.get("jam") {
                        None => None,
                        Some(j) => {
                            check_keys(j, &["radius", "count", "comment"], "docks.jam")?;
                            let r = num(j, "radius", None, "docks.jam")?;
                            let k = num(j, "count", None, "docks.jam")?;
                            if r <= 0.0 || k < 0.0 || k.fract() != 0.0 {
                                return Err("docks.jam: 'radius' must be positive and 'count' a whole number, not negative".into());
                            }
                            Some((r, k as usize))
                        }
                    },
                    at_light: match d.get("at_light") {
                        None => false,
                        Some(x) => x.as_bool().ok_or("docks.at_light must be true or false")?,
                    },
                };
                if dk.at_light && (dk.n != 1 || dk.placement.is_some()) {
                    return Err("docks.at_light: one pad (n = 1), without 'placement'".into());
                }
                if dk.at_light && v.get("light").is_none() {
                    return Err("docks.at_light needs a light in the scenario".into());
                }
                if dk.radius <= 0.0 || dk.charge <= 0.0 || dk.spacing < 0.0 {
                    return Err("docks: 'radius' and 'charge' must be positive, 'spacing' not negative".into());
                }
                Some(dk)
            }
        };
        if n == 0 {
            return Err("robots.n must be at least 1".into());
        }
        if dt <= 0.0 || duration <= 0.0 {
            return Err("dt and duration must be positive".into());
        }
        let automatic_transfer = match v.get("automatic_transfer") {
            Some(b) => b.as_bool().ok_or("automatic_transfer must be true or false")?,
            None => false,
        };
        if automatic_transfer {
            if !areas.iter().any(|a| a.kind == 1) || !areas.iter().any(|a| a.kind == 2) {
                return Err("automatic_transfer requires a source and a nest".into());
            }
            if objects.is_some() {
                return Err("automatic_transfer is for source areas, incompatible with loose objects".into());
            }
        }
        let pheromone = v.get("pheromone").map(|p| crate::pheromone::Config::parse(p, &arena)).transpose()?;
        if pheromone.is_some() != senses.iter().any(|g| g == "pheromone") {
            return Err("include both the pheromone section and the pheromone sense group".into());
        }
        let source_schedule = match v.get("source_schedule") {
            None => None,
            Some(Json::Obj(items)) if items.is_empty() => None,
            Some(schedule) => {
                check_keys(schedule, &["before", "after", "fraction"], "source_schedule")?;
                if !automatic_transfer {
                    return Err("source_schedule requires automatic_transfer".into());
                }
                let list = |key| -> Result<Vec<f64>, String> {
                    let mut out = Vec::new();
                    for entry in schedule.get(key).and_then(|a| a.as_arr()).ok_or("source_schedule requires before and after source lists")? {
                        let id = entry.as_f64().ok_or("source_schedule entries must be numeric source ids")?;
                        if !areas.iter().any(|a| a.kind == 1 && a.id == id) || out.contains(&id) {
                            return Err(format!("source_schedule: unknown or repeated source {}", id));
                        }
                        out.push(id);
                    }
                    Ok(out)
                };
                let fraction = pair(schedule.get("fraction").ok_or("source_schedule requires fraction")?, "source_schedule.fraction")?;
                if !(fraction.0 > 0.0 && fraction.0 <= fraction.1 && fraction.1 < 1.0) {
                    return Err("source_schedule.fraction must satisfy 0 < low <= high < 1".into());
                }
                Some(SourceSchedule { before: list("before")?, after: list("after")?, fraction })
            }
        };
        Ok(Scenario {
            source_schedule,
            placements,
            automatic_transfer,
            pheromone,
            name,
            description,
            duration,
            dt,
            arena,
            n,
            types,
            placement,
            robot_radius,
            friction,
            front_ground_sensor,
            vmax,
            axle,
            senses,
            nb_range,
            prox_range,
            areas,
            light,
            fields,
            noise_standard,
            noise_hard,
            series: v.get("series").and_then(|x| x.as_f64()).filter(|&s| s > 0.0),
            measures,
            objects,
            demand,
            faults,
            load,
            energy,
            docks,
            messages,
            leds,
            inject,
            clock,
            spacing,
            forget_off_site: v.get("forget_off_site").and_then(|x| x.as_f64()),
            clock_skew: v.get("clock_skew").and_then(|x| x.as_f64()).unwrap_or(0.0),
            heading_lag: v.get("heading_lag").and_then(|x| x.as_bool()).unwrap_or(false),
            redeal: match v.get("randomize_values").and_then(|r| r.get("again")) {
                None => None,
                Some(x) => Some(pair(x, "randomize_values.again")?),
            },
            stocks: match v.get("stocks") {
                None => None,
                Some(r) => {
                    check_keys(r, &["areas", "capacity", "start", "growth", "comment"], "stocks")?;
                    let ids: Vec<f64> = r.get("areas").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    let g: Vec<f64> = r.get("growth").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    if ids.is_empty() || g.len() != 2 {
                        return Err("stocks: 'areas' (ids) and 'growth' ([low, high] per second) are required".into());
                    }
                    Some(Stocks { areas: ids, capacity: num(r, "capacity", Some(10.0), "stocks")?, start: num(r, "start", Some(1.0), "stocks")?, growth: (g[0], g[1]) })
                }
            },
            place_areas: match v.get("place_areas") {
                None => None,
                Some(r) => {
                    check_keys(r, &["areas", "radius", "around", "margin", "comment"], "place_areas")?;
                    let ids: Vec<f64> = r.get("areas").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    let rr: Vec<f64> = r.get("radius").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    if ids.is_empty() || rr.len() != 2 {
                        return Err("place_areas: 'areas' (ids) and 'radius' ([low, high]) are required".into());
                    }
                    Some((ids, rr[0], rr[1]))
                }
            },
            place_margin: v.get("place_areas").and_then(|r| r.get("margin")).and_then(|m| m.as_f64()).unwrap_or(0.05),
            place_around_light: v.get("place_areas").and_then(|r| r.get("around")).and_then(|a| a.as_str()) == Some("light"),
            randomize_values: match v.get("randomize_values") {
                None => None,
                Some(r) => {
                    check_keys(r, &["areas", "scale", "again", "comment"], "randomize_values")?;
                    let ids: Vec<f64> = r.get("areas").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    let sc: Vec<f64> = r.get("scale").and_then(|a| a.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_else(|| vec![1.0, 1.0]);
                    if ids.is_empty() || sc.len() != 2 {
                        return Err("randomize_values: 'areas' (ids) and 'scale' ([low, high]) are required".into());
                    }
                    Some((ids, sc[0], sc[1]))
                }
            },
        })
    }

    pub fn wmax(&self) -> f64 {
        2.0 * self.vmax / self.axle
    }

    /// The groups a controller may use: the scenario's senses, and "docks"
    /// when it has docks (for the act `dock`).
    pub fn groups(&self) -> Vec<String> {
        let mut g = self.senses.clone();
        if self.docks.is_some() {
            g.push("docks".into());
        }
        g
    }

    /// The area under a point: (id, value), or (0, 0).
    pub fn area_at(&self, x: f64, y: f64) -> (f64, f64) {
        for a in &self.areas {
            if a.shape.contains(x, y) {
                return (a.id, a.value);
            }
        }
        (0.0, 0.0)
    }

    /// Index of the area under a point.
    pub fn area_index_at(&self, x: f64, y: f64) -> Option<usize> {
        self.areas.iter().position(|a| a.shape.contains(x, y))
    }

    /// What the ground sensor reads at a point: (reading, value), or (0, 0).
    pub fn ground_at(&self, x: f64, y: f64) -> (f64, f64) {
        for a in &self.areas {
            if a.shape.contains(x, y) {
                return (a.sensed, a.value);
            }
        }
        (0.0, 0.0)
    }

    pub fn light_at(&self, x: f64, y: f64) -> f64 {
        match &self.light {
            Some(l) => {
                let d2 = (x - l.x).powi(2) + (y - l.y).powi(2);
                (-d2 / (2.0 * l.falloff * l.falloff)).exp()
            }
            None => 0.0,
        }
    }
}

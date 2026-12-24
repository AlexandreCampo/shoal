//! Measures of collective behaviour, computed from the true state of the
//! world (not from what robots sense). Most are sampled once per second over
//! the last `window` seconds of a run and averaged.

use crate::json::Json;
use crate::scenario::{MeasureSpec, Scenario};
use crate::world::World;
use std::f64::consts::PI;

pub const NAMES: &[&str] = &[
    "largest_cluster",
    "groups_of_size",
    "groups_formed",
    "count_match",
    "fuller_area_share",
    "even_split",
    "area_fraction",
    "best_area_share",
    "coverage",
    "lattice",
    "segregation",
    "chain",
    "polarisation",
    "milling",
    "centroid_progress",
    "visited",
    "visit_uniformity",
    "covered_area",
    "mean_speed",
    "ring",
    "fuller_ring",
    "ring_uniformity",
    "led_fraction",
    "led_density_match",
    "flash_sync",
    "flash_rate",
    "flash_spread",
    "flash_regularity",
    "wave_reach",
    "wave_echo",
    "wave_once",
    "pulse_timing",
    "velocity_order",
    "delivery_rate",
    "items_delivered",
    "total_delivered_value",
    "sustained_delivery_rate",
    "search_coverage",
    "harvest_share",
    "delivered_value",
    "best_source_share",
    "main_source_share",
    "centroid_travel",
    "wall_contact",
    "largest_pile",
    "demand_before",
    "dock_crowding",
    "led_area_count_error",
    "led_spacing",
    "demand_after",
    "fault_detection",
    "false_alarm",
    "wall",
    "wall_share",
    "load_to_goal",
    "field_match",
    "event_response",
    "event_distraction",
    "alive",
    "active",
    "estimate_error",
    "area_after_light",
    "trail_discovery",
    "trail_retention",
    "trail_progress",
];

/// One bit per quarter in each eligible cell. A swarm gets one visit per
/// cell per quarter, irrespective of how many robots use the same path.
struct SearchGrid {
    cell: f64,
    side: usize,
    mask: Vec<u8>,
    available: usize,
    visits: usize,
}

fn quarter(elapsed: f64, seconds: f64) -> usize {
    // Right-closed intervals agree with the trace's cumulative delivery counts.
    ((4.0 * (elapsed - 1e-9) / seconds).floor() as usize).min(3)
}

impl SearchGrid {
    fn new(sc: &Scenario, cell: f64) -> Result<Self, String> {
        let side = (2.0 * sc.arena.half_extent() / cell).ceil() as usize;
        if !cell.is_finite() || !(1..=1024).contains(&side) {
            return Err("search coverage needs a positive cell size and at most 1024 cells per axis".into());
        }
        Ok(Self { cell, side, mask: Vec::new(), available: 0, visits: 0 })
    }

    fn observe(&mut self, w: &World, q: usize) {
        let in_nest = |x: f64, y: f64| {
            w.sc.areas.iter().zip(&w.area_off).any(|(a, &(dx, dy))| {
                a.kind == 2 && a.shape.contains(x - dx, y - dy)
            })
        };
        let half = self.side as f64 * self.cell * 0.5;
        if self.mask.is_empty() {
            // Area offsets are known only after the trial has been initialized.
            self.mask = vec![0xff; self.side * self.side];
            for (i, bits) in self.mask.iter_mut().enumerate() {
                let x = (0.5 + (i % self.side) as f64) * self.cell - half;
                let y = (0.5 + (i / self.side) as f64) * self.cell - half;
                if w.sc.arena.contains_with_margin(x, y, -w.sc.robot_radius) && !in_nest(x, y) {
                    *bits = 0;
                    self.available += 1;
                }
            }
        }
        let bit = 1 << q;
        for i in 0..w.n {
            let (x, y) = (w.x[i], w.y[i]);
            if w.carrying[i] >= 0 || w.holds[i] || in_nest(x, y) {
                continue;
            }
            let col = ((x + half) / self.cell).floor() as usize;
            let row = ((y + half) / self.cell).floor() as usize;
            if row < self.side && col < self.side {
                let bits = &mut self.mask[row * self.side + col];
                if *bits & bit == 0 {
                    *bits |= bit;
                    self.visits += 1;
                }
            }
        }
    }

    fn fraction(&self) -> f64 {
        self.visits as f64 / (4 * self.available.max(1)) as f64
    }
}

pub struct Meter {
    pub spec: MeasureSpec,
    sum: f64,
    samples: usize,
    // parameters
    link: f64,
    radius: f64,
    tolerance: f64,
    size: f64,
    count: f64,
    value_of: f64,
    margin: f64,
    areas: Vec<f64>,
    // state
    cells: Vec<(f64, f64)>,
    visited: Vec<bool>,
    /// visit_uniformity: robot-ticks per cell over the window
    visits: Vec<f64>,
    /// mean_speed: the robots' positions at the previous tick
    prev_pos: Vec<(f64, f64)>,
    cell: f64,
    half: f64,
    nx: usize,
    d0: f64,
    prev_led: Vec<f64>,
    flashes: Vec<(usize, f64)>,
    prev_x: Vec<f64>,
    prev_y: Vec<f64>,
    prev_ok: bool,
    window_secs: f64,
    seen: usize,
    items: f64,
    items_best: f64,
    items_value: f64,
    quarters: [f64; 4],
    search: Option<SearchGrid>,
    coverage_weight: f64,
    c0: Option<(f64, f64, f64)>,
    c1: (f64, f64, f64),
    vmax: f64,
    delay: f64,
    // fault_detection: each failed robot detected in time; area_after_light: each robot has been within `radius` of the lamp
    flags: Vec<bool>,
    width: f64,
    sectors: usize,
    // field_match: which field, the robots counted per cell over the window, the field's weight per cell
    field_k: usize,
    skip_events: f64,
    counts: Vec<f64>,
    weights: Vec<f64>,
    // event_response: seconds in a row with enough robots at each event, and whether each was observed
    hold: f64,
    ev_run: Vec<f64>,
    ev_ok: Vec<bool>,
    ev_mask: Vec<bool>,
    // field_match, event_response: count only the robots that observe (observe = 1, alive, not docked)
    observing: bool,
    // delivery_rate, delivered_value, best_source_share: count only the items from these sources (ids; empty: all)
    sources: Vec<f64>,
    // fault_detection, false_alarm: the LED colour of the alarm and how near a failed robot it counts (m)
    alarm_led: f64,
    alarm_range: f64,
    // field_match on a field that changes: the normalised maps in force, summed sample by sample (as many
    // times as robots were counted), and the number of changes of maps already taken into account
    changing: bool,
    acc: Vec<f64>,
    map_seen: usize,
    // estimate_error: the message field holding each robot's estimate
    message: String,
    /// With `round` (a number of decimals), the value is rounded to that many decimals before it is compared
    /// with `min` and `max`
    round: Option<i32>,
    /// count_match: the controller's variable read (a module's output as shown in traces, e.g. "n.size") and
    /// its scale; then, in order, the other variables it may be read from instead ("or": [{"var", "scale"}]):
    /// the first the controller shows is read
    var_name: String,
    var_scale: f64,
    var_or: Vec<(String, f64)>,
    // led_area_count_error: the number wanted; best_area_share with before_change: the window ends at the re-deal
    target: f64,
    before_change: bool,
    // wave_reach, wave_echo: how long a wave may take (s), what counts as sending or hearing, the waves under
    // way, the share of robots each wave reached
    wave_len: f64,
    threshold: f64,
    waves: Vec<Wave>,
    wave_scores: Vec<f64>,
    // wave_once: when each robot started sending (what its own network sends), whether it was sending at the last tick,
    // and every wave (when, from which robot, which robots it can reach)
    onsets: Vec<Vec<f64>>,
    sending: Vec<bool>,
    all_waves: Vec<(f64, usize, Vec<bool>)>,
    every: Option<f64>,
    duration: f64,
    // pulse_timing: the longest a pulse may stay lit (s; None: any), and each robot's lit stretches (start, end) in the window
    pulse_max: Option<f64>,
    lit_runs: Vec<Vec<(f64, f64)>>,
    // wave_once with `burst`: the longest a relay may last (s), and each robot's sending stretches (start, end)
    burst: Option<f64>,
    send_runs: Vec<Vec<(f64, f64)>>,
    // pulse_timing: the clock each robot should keep (copied from the world at the first tick)
    clock_plan: Option<crate::world::ClockPlan>,
}

/// A message put into a robot (scenario section "inject"), followed while it may spread: when, from which robot, which
/// robots it can reach through others (within the messages' range, not hidden), which have heard it.
struct Wave {
    t: f64,
    src: usize,
    reach: Vec<bool>,
    heard: Vec<bool>,
}

/// The robots a message from `src` can reach, robot to robot: two robots are linked when their centres are within
/// `range` and (with occlusion) no other robot's disc crosses the line between them.
fn reachable(w: &World, src: usize, range: f64, occlusion: bool) -> Vec<bool> {
    let n = w.n;
    let r = w.sc.robot_radius;
    let link = |i: usize, j: usize| -> bool {
        let (dx, dy) = (w.x[j] - w.x[i], w.y[j] - w.y[i]);
        if dx * dx + dy * dy > range * range {
            return false;
        }
        !occlusion || !(0..n).any(|k| k != i && k != j && crate::world::segment_gap(dx, dy, w.x[k] - w.x[i], w.y[k] - w.y[i]) < r)
    };
    let mut seen = vec![false; n];
    seen[src] = true;
    let mut stack = vec![src];
    while let Some(i) = stack.pop() {
        for j in 0..n {
            if !seen[j] && link(i, j) {
                seen[j] = true;
                stack.push(j);
            }
        }
    }
    seen
}

fn p(spec: &MeasureSpec, key: &str, default: Option<f64>) -> Result<f64, String> {
    match spec.params.get(key) {
        Some(x) => x.as_f64().ok_or_else(|| format!("measure {}: '{}' must be a number", spec.name, key)),
        None => default.ok_or_else(|| format!("measure {}: '{}' is required", spec.name, key)),
    }
}

impl Meter {
    pub fn new(spec: &MeasureSpec, sc: &Scenario) -> Result<Meter, String> {
        if !NAMES.contains(&spec.name.as_str()) {
            return Err(format!("unknown measure '{}' (known: {})", spec.name, NAMES.join(", ")));
        }
        let areas: Vec<f64> = match spec.params.get("areas").and_then(|x| x.as_arr()) {
            Some(a) => a.iter().filter_map(|x| x.as_f64()).collect(),
            None => Vec::new(),
        };
        if matches!(spec.name.as_str(), "sustained_delivery_rate" | "search_coverage") && spec.window <= 0.0 {
            return Err(format!("{} requires a positive window", spec.name));
        }
        let coverage_weight = p(spec, "coverage_weight", Some(0.0))?;
        if !(0.0..=1.0).contains(&coverage_weight) || (coverage_weight != 0.0 && spec.name != "sustained_delivery_rate") {
            return Err("coverage_weight must be between 0 and 1 and applies only to sustained_delivery_rate".into());
        }
        let search = if coverage_weight > 0.0 || spec.name == "search_coverage" {
            Some(SearchGrid::new(sc, p(spec, "cell", Some(0.2))?)?)
        } else {
            None
        };
        let link_default = 2.0 * sc.robot_radius + 0.03;
        let mut m = Meter {
            spec: spec.clone(),
            sum: 0.0,
            samples: 0,
            link: p(spec, "link", Some(link_default))?,
            radius: p(spec, "radius", Some(0.0))?,
            tolerance: p(spec, "tolerance", Some(0.0))?,
            size: p(spec, "size", Some(0.0))?,
            count: p(spec, "count", Some(0.0))?,
            value_of: p(spec, "led", Some(p(spec, "area", Some(0.0))?))?,
            margin: p(spec, "margin", Some(0.0))?,
            areas,
            cells: Vec::new(),
            visited: Vec::new(),
            visits: Vec::new(),
            prev_pos: Vec::new(),
            cell: p(spec, "cell", Some(0.1))?,
            half: sc.arena.half_extent(),
            nx: 0,
            d0: -1.0,
            prev_led: vec![0.0; sc.n],
            flashes: Vec::new(),
            prev_x: Vec::new(),
            prev_y: Vec::new(),
            prev_ok: false,
            window_secs: spec.window.min(sc.duration),
            seen: 0,
            items: 0.0,
            items_best: 0.0,
            items_value: 0.0,
            quarters: [0.0; 4],
            search,
            coverage_weight,
            c0: None,
            c1: (0.0, 0.0, 0.0),
            vmax: sc.vmax,
            delay: p(spec, "delay", Some(60.0))?,
            flags: vec![false; sc.n],
            width: p(spec, "width", Some(0.0))?,
            sectors: p(spec, "sectors", Some(36.0))?.max(1.0) as usize,
            field_k: (p(spec, "field", Some(1.0))?.max(1.0) as usize) - 1,
            skip_events: p(spec, "skip_events", Some(0.0))?,
            counts: Vec::new(),
            weights: Vec::new(),
            hold: p(spec, "hold", Some(20.0))?,
            ev_run: Vec::new(),
            ev_ok: Vec::new(),
            ev_mask: Vec::new(),
            observing: match spec.params.get("observing") {
                None => false,
                Some(x) => x.as_bool().ok_or_else(|| format!("measure {}: 'observing' must be true or false", spec.name))?,
            },
            sources: match spec.params.get("sources") {
                None => Vec::new(),
                Some(x) => x.as_arr().map(|a| a.iter().filter_map(|y| y.as_f64()).collect()).unwrap_or_default(),
            },
            alarm_led: p(spec, "led", Some(2.0))?,
            alarm_range: p(spec, "range", Some(sc.nb_range))?,
            changing: false,
            acc: Vec::new(),
            map_seen: 0,
            message: String::new(),
            round: match spec.params.get("round") {
                None => None,
                Some(x) => match x.as_f64() {
                    Some(d) if (0.0..=9.0).contains(&d) && d.fract() == 0.0 => Some(d as i32),
                    _ => return Err(format!("measure {}: 'round' must be a whole number of decimals, 0 to 9", spec.name)),
                },
            },
            var_name: spec.params.get("var").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            var_scale: p(spec, "scale", Some(1.0))?,
            var_or: match spec.params.get("or") {
                None => Vec::new(),
                Some(x) => {
                    let a = x.as_arr().ok_or(format!("measure {}: 'or' must be a list of {{\"var\", \"scale\"}}", spec.name))?;
                    let mut v = Vec::new();
                    for e in a {
                        let nm = e.get("var").and_then(|y| y.as_str()).ok_or(format!("measure {}: each item of 'or' needs 'var'", spec.name))?;
                        let sc = match e.get("scale") {
                            None => 1.0,
                            Some(y) => y.as_f64().ok_or(format!("measure {}: 'scale' in 'or' must be a number", spec.name))?,
                        };
                        v.push((nm.to_string(), sc));
                    }
                    v
                }
            },
            target: p(spec, "target", Some(f64::NAN))?,
            before_change: match spec.params.get("before_change") {
                None => false,
                Some(x) => x.as_bool().ok_or_else(|| format!("measure {}: 'before_change' must be true or false", spec.name))?,
            },
            wave_len: p(spec, "wave", Some(3.0))?,
            threshold: p(spec, "threshold", Some(0.1))?,
            waves: Vec::new(),
            wave_scores: Vec::new(),
            onsets: vec![Vec::new(); sc.n],
            sending: vec![false; sc.n],
            all_waves: Vec::new(),
            every: sc.inject.as_ref().map(|j| j.every),
            duration: sc.duration,
            pulse_max: match spec.params.get("pulse") {
                None => None,
                Some(x) => Some(x.as_f64().ok_or_else(|| format!("measure {}: 'pulse' must be a number (s)", spec.name))?),
            },
            lit_runs: vec![Vec::new(); sc.n],
            burst: match spec.params.get("burst") {
                None => None,
                Some(x) => Some(x.as_f64().ok_or_else(|| format!("measure {}: 'burst' must be a number (s)", spec.name))?),
            },
            send_runs: vec![Vec::new(); sc.n],
            clock_plan: None,
        };
        if spec.params.get("sources").is_some() {
            if !matches!(spec.name.as_str(), "delivery_rate" | "items_delivered" | "total_delivered_value" | "sustained_delivery_rate" | "delivered_value" | "best_source_share" | "main_source_share") {
                return Err(format!("measure {}: 'sources' is for delivery_rate, items_delivered, total_delivered_value, sustained_delivery_rate, delivered_value, best_source_share and main_source_share", spec.name));
            }
            if m.sources.is_empty() || m.sources.iter().any(|id| !sc.areas.iter().any(|a| a.id == *id && a.kind == 1)) {
                return Err(format!("measure {}: 'sources' must list the ids of source areas", spec.name));
            }
        }
        match spec.name.as_str() {
            "trail_discovery" | "trail_retention" | "trail_progress" => {
                if sc.pheromone.as_ref().and_then(|cfg| cfg.trail.as_ref()).is_none() {
                    return Err(format!("measure {} needs pheromone.trail", spec.name));
                }
                if spec.window <= 0.0 {
                    return Err("trail measures need a positive window in seconds".into());
                }
                if spec.name == "trail_progress" {
                    m.prev_x = vec![f64::NAN; sc.n];
                }
            }
            "fuller_area_share" | "even_split" | "chain" => {
                if m.areas.len() != 2 {
                    return Err(format!("measure {}: 'areas' must list two area ids", spec.name));
                }
            }
            "coverage" | "visited" | "visit_uniformity" => {
                let nx = ((2.0 * m.half / m.cell).ceil() as usize).max(1);
                m.nx = nx;
                for cy in 0..nx {
                    for cx in 0..nx {
                        let x = -m.half + (cx as f64 + 0.5) * m.cell;
                        let y = -m.half + (cy as f64 + 0.5) * m.cell;
                        if sc.arena.contains(x, y) {
                            m.cells.push((x, y));
                        }
                    }
                }
                m.visited = vec![false; nx * nx];
                m.visits = vec![0.0; nx * nx];
            }
            "centroid_progress" | "ring" | "fuller_ring" | "ring_uniformity" => {
                if sc.light.is_none() {
                    return Err(format!("measure {} needs a light in the scenario", spec.name));
                }
            }
            "lattice" | "led_density_match" | "segregation" if m.radius <= 0.0 => {
                return Err(format!("measure {}: 'radius' is required", spec.name));
            }
            "groups_of_size" | "groups_formed" if m.size <= 0.0 => {
                return Err(format!("measure {}: 'size' is required", spec.name));
            }
            "count_match" if m.var_name.is_empty() || m.tolerance <= 0.0 => {
                return Err("measure count_match: 'var' (a variable the controller shows, e.g. n.size) and 'tolerance' are required".into());
            }
            "largest_pile" => {
                if sc.objects.is_none() {
                    return Err("measure largest_pile needs objects in the scenario".into());
                }
                m.link = p(spec, "link", Some(0.1))?;
            }
            "demand_before" | "demand_after" if sc.demand.is_none() => {
                return Err(format!("measure {} needs 'demand' in the scenario", spec.name));
            }
            "fault_detection" | "false_alarm" if sc.faults.is_none() => {
                return Err(format!("measure {} needs 'faults' in the scenario", spec.name));
            }
            "dock_crowding" => {
                if sc.docks.is_none() {
                    return Err("measure dock_crowding needs 'docks' in the scenario".into());
                }
                if m.radius <= 0.0 {
                    return Err("measure dock_crowding: 'radius' is required".into());
                }
            }
            "led_area_count_error" => {
                if m.areas.len() != 1 || !m.target.is_finite() || spec.params.get("led").is_none() {
                    return Err("measure led_area_count_error: 'areas' (one area id), 'led' and 'target' are required".into());
                }
            }
            "led_spacing" => {
                if m.radius <= 0.0 || spec.params.get("led").is_none() {
                    return Err("measure led_spacing: 'led' and 'radius' are required".into());
                }
            }
            "best_area_share" if m.before_change && sc.redeal.is_none() => {
                return Err("measure best_area_share: 'before_change' needs randomize_values.again in the scenario".into());
            }
            _ if m.before_change && spec.name != "best_area_share" => {
                return Err(format!("measure {}: 'before_change' is for best_area_share", spec.name));
            }
            "alive" | "active" if sc.energy.is_none() => {
                return Err(format!("measure {} needs 'energy' in the scenario", spec.name));
            }
            "field_match" => {
                if m.field_k >= sc.fields.len() {
                    return Err(format!("measure field_match: the scenario has no field {}", m.field_k + 1));
                }
                if spec.params.get("cell").is_none() {
                    m.cell = 0.3;
                }
                let nx = ((2.0 * m.half / m.cell).ceil() as usize).max(1);
                m.nx = nx;
                m.counts = vec![0.0; nx * nx];
                m.changing = sc.fields[m.field_k].change.is_some();
                if m.changing {
                    m.acc = vec![0.0; nx * nx];
                }
            }
            "estimate_error" => {
                if m.field_k >= sc.fields.len() {
                    return Err(format!("measure estimate_error: the scenario has no field {}", m.field_k + 1));
                }
                m.message = spec.params.get("message").and_then(|x| x.as_str()).map(|s| s.to_string()).ok_or("measure estimate_error: 'message' (the name of a message field) is required")?;
            }
            "event_response" | "event_distraction" => {
                if m.field_k >= sc.fields.len() {
                    return Err(format!("measure {}: the scenario has no field {}", spec.name, m.field_k + 1));
                }
                if m.radius <= 0.0 {
                    m.radius = 0.3;
                }
                if m.count <= 0.0 {
                    m.count = 3.0;
                }
            }
            "load_to_goal" if sc.load.is_none() || sc.light.is_none() => {
                return Err("measure load_to_goal needs a load and a light (the goal) in the scenario".into());
            }
            "wall" | "wall_share" => {
                if sc.objects.is_none() || sc.light.is_none() {
                    return Err(format!("measure {} needs objects and a light in the scenario", spec.name));
                }
                if m.radius <= 0.0 || m.width <= 0.0 {
                    return Err(format!("measure {}: 'radius' and 'width' are required", spec.name));
                }
            }
            "pulse_timing" => {
                if sc.clock.is_none() {
                    return Err("measure pulse_timing needs the section \"clock\" (what drives the clocks)".into());
                }
            }
            "wave_reach" | "wave_echo" | "wave_once" => {
                if sc.inject.is_none() {
                    return Err(format!("measure {} needs the section \"inject\" (a message put into a robot)", spec.name));
                }
            }
            // the order 'light, then shelter'
            "area_after_light" => {
                if sc.light.is_none() {
                    return Err("measure area_after_light needs a light in the scenario".into());
                }
                if !sc.areas.iter().any(|a| a.id == m.value_of) {
                    return Err(format!("measure area_after_light: the scenario has no area with id {} ('area')", m.value_of));
                }
                if m.radius <= 0.0 {
                    return Err("measure area_after_light: 'radius' (m, above 0) is required".into());
                }
            }
            _ => {}
        }
        if spec.name == "flash_sync" && m.tolerance <= 0.0 {
            m.tolerance = 0.3;
        }
        Ok(m)
    }

    /// Called after every tick.
    pub fn observe(&mut self, w: &World) {
        let sc = w.sc;
        let in_window = w.t >= sc.duration - self.spec.window - 1e-9;
        if let Some(grid) = &mut self.search {
            let elapsed = w.t - (sc.duration - self.window_secs);
            let per = (1.0 / sc.dt).round().max(1.0) as u64;
            if elapsed > 1e-9 && w.tick % per == 0 {
                grid.observe(w, quarter(elapsed, self.window_secs));
            }
        }
        match self.spec.name.as_str() {
            "search_coverage" => return,
            // The original trail is the target even when it evaporates or robots add drops.
            // Discovery is the mean fraction already found, so earlier visits count more.
            "trail_discovery" | "trail_retention" | "trail_progress" => {
                let field = w.pheromone.as_ref().unwrap();
                for i in 0..w.n {
                    let pos = field.position(w.x[i], w.y[i]);
                    self.flags[i] |= pos.is_some();
                    let score = match self.spec.name.as_str() {
                        "trail_discovery" => Some(self.flags[i] as u8 as f64),
                        "trail_retention" => self.flags[i].then_some(pos.is_some() as u8 as f64),
                        _ => {
                            let last = self.prev_x[i];
                            self.prev_x[i] = pos.unwrap_or(f64::NAN);
                            // Both directions count. Cap jumps between nearby non-adjacent segments.
                            Some(match pos {
                                Some(x) if last.is_finite() => ((x-last).abs() / sc.dt).min(sc.vmax),
                                _ => 0.0,
                            })
                        }
                    };
                    if let Some(v) = score.filter(|_| in_window) {
                        self.sum += v;
                        self.samples += 1;
                    }
                }
                return;
            }
            // A still perimeter: the robots' mean speed (m/s) over the window
            "mean_speed" => {
                if in_window && self.prev_pos.len() == w.n {
                    for i in 0..w.n {
                        self.sum += ((w.x[i] - self.prev_pos[i].0).powi(2) + (w.y[i] - self.prev_pos[i].1).powi(2)).sqrt() / sc.dt;
                        self.samples += 1;
                    }
                }
                self.prev_pos = (0..w.n).map(|i| (w.x[i], w.y[i])).collect();
                return;
            }
            // the area (m2) within `radius` of at least one robot, once per second over the window,
            // averaged
            "covered_area" => {
                if in_window && (w.t / sc.dt).round() as u64 % ((1.0 / sc.dt).round().max(1.0) as u64) == 0 {
                    let r = self.radius;
                    let c = self.cell;
                    let (x0, y0) = (w.x.iter().cloned().fold(f64::INFINITY, f64::min) - r, w.y.iter().cloned().fold(f64::INFINITY, f64::min) - r);
                    let (x1, y1) = (w.x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + r, w.y.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + r);
                    let nx = ((x1 - x0) / c).ceil().max(1.0) as usize;
                    let ny = ((y1 - y0) / c).ceil().max(1.0) as usize;
                    let mut grid = vec![false; nx * ny];
                    let k = (r / c).ceil() as i64;
                    for i in 0..w.n {
                        let ci = ((w.x[i] - x0) / c).floor() as i64;
                        let cj = ((w.y[i] - y0) / c).floor() as i64;
                        for dj in -k..=k {
                            for di in -k..=k {
                                let (a, b) = (ci + di, cj + dj);
                                if a < 0 || b < 0 || a as usize >= nx || b as usize >= ny {
                                    continue;
                                }
                                let (cx, cy) = (x0 + (a as f64 + 0.5) * c, y0 + (b as f64 + 0.5) * c);
                                if (cx - w.x[i]).powi(2) + (cy - w.y[i]).powi(2) <= r * r && sc.arena.contains(cx, cy) {
                                    grid[b as usize * nx + a as usize] = true;
                                }
                            }
                        }
                    }
                    self.sum += grid.iter().filter(|&&g| g).count() as f64 * c * c;
                    self.samples += 1;
                }
                return;
            }
            // how evenly the robots' visits spread over the arena's cells during the window (the
            // explore primitive's score, for the swarm)
            "visit_uniformity" => {
                if in_window {
                    for i in 0..w.n {
                        let cx = ((w.x[i] + self.half) / self.cell).floor();
                        let cy = ((w.y[i] + self.half) / self.cell).floor();
                        if cx >= 0.0 && cy >= 0.0 && (cx as usize) < self.nx && (cy as usize) < self.nx {
                            self.visits[cy as usize * self.nx + cx as usize] += 1.0;
                        }
                    }
                }
                return;
            }
            "visited" => {
                for i in 0..w.n {
                    let cx = ((w.x[i] + self.half) / self.cell).floor();
                    let cy = ((w.y[i] + self.half) / self.cell).floor();
                    if cx >= 0.0 && cy >= 0.0 && (cx as usize) < self.nx && (cy as usize) < self.nx {
                        self.visited[cy as usize * self.nx + cx as usize] = true;
                    }
                }
                return;
            }
            "delivery_rate" | "items_delivered" | "total_delivered_value" | "sustained_delivery_rate" | "delivered_value" | "best_source_share" | "main_source_share" | "harvest_share" => {
                self.sum = w.stock_msy;
                // with `sources`, only the items from those sources count, and the best source is one of them
                let mut best = usize::MAX;
                for (k, a) in sc.areas.iter().enumerate() {
                    let counted = self.sources.is_empty() || self.sources.contains(&a.id);
                    if a.kind == 1 && counted && (best == usize::MAX || w.values[k] > w.values[best]) {
                        best = k;
                    }
                }
                for d in &w.deliveries[self.seen..] {
                    if !self.sources.is_empty() && !self.sources.contains(&sc.areas[d.1].id) {
                        continue;
                    }
                    if d.0 >= sc.duration - self.spec.window - 1e-9 {
                        self.items += 1.0;
                        self.items_value += d.2;
                        if self.spec.name == "sustained_delivery_rate" {
                            let elapsed = d.0 - (sc.duration - self.window_secs);
                            self.quarters[quarter(elapsed, self.window_secs)] += d.2;
                        }
                        if d.1 == best {
                            self.items_best += 1.0;
                        }
                        if self.spec.name == "main_source_share" {
                            self.counts.resize(sc.areas.len(), 0.0);
                            self.counts[d.1] += 1.0;
                        }
                    }
                }
                self.seen = w.deliveries.len();
                return;
            }
            "field_match" => {
                // where the robots are, cell by cell, once per second over the window; the field's
                // weight of each cell (its value at the cell's centre, 0 outside the arena)
                // a field that changes: its weights again after each change of a map
                if self.weights.is_empty() || (self.changing && self.map_seen != w.field_changes.len()) {
                    self.map_seen = w.field_changes.len();
                    let nx = self.nx;
                    self.weights = vec![0.0; nx * nx];
                    for cy in 0..nx {
                        for cx in 0..nx {
                            let x = -self.half + (cx as f64 + 0.5) * self.cell;
                            let y = -self.half + (cy as f64 + 0.5) * self.cell;
                            if sc.arena.contains(x, y) {
                                self.weights[cy * nx + cx] = w.field_value(self.field_k, x, y);
                            }
                        }
                    }
                }
                let per = (1.0 / sc.dt).round().max(1.0) as u64;
                if in_window && w.tick % per == 0 {
                    let mut counted = 0.0;
                    for i in 0..w.n {
                        // with skip_events, robots within that distance of an interesting event under way
                        // (of any field) are observing it, and are left out
                        if self.skip_events > 0.0
                            && w.events.iter().any(|&(_, t0, t1, ex, ey, _, _, interesting)| {
                                interesting && w.t >= t0 && w.t < t1 && (w.x[i] - ex).hypot(w.y[i] - ey) < self.skip_events
                            })
                        {
                            continue;
                        }
                        // a robot with a stuck fault does not count as observing
                        if self.observing && (!w.observing(i) || w.stuck(i)) {
                            continue;
                        }
                        let cx = ((w.x[i] + self.half) / self.cell).floor();
                        let cy = ((w.y[i] + self.half) / self.cell).floor();
                        if cx >= 0.0 && cy >= 0.0 && (cx as usize) < self.nx && (cy as usize) < self.nx {
                            self.counts[cy as usize * self.nx + cx as usize] += 1.0;
                            counted += 1.0;
                        }
                    }
                    // a field that changes: the map in force at this sample, normalised, as many times as
                    // robots were counted (for a constant map this gives the map itself)
                    if self.changing {
                        let sw: f64 = self.weights.iter().sum();
                        if sw > 0.0 {
                            for (a, q) in self.acc.iter_mut().zip(&self.weights) {
                                *a += counted * q / sw;
                            }
                        }
                    }
                }
                return;
            }
            "estimate_error" => {
                // once per second over the window: |broadcast estimate - true value| of the robots at work
                let per = (1.0 / sc.dt).round().max(1.0) as u64;
                if in_window && w.tick % per == 0 {
                    let (s, k) = self.estimate_now(w);
                    self.sum += s;
                    self.samples += k;
                }
                return;
            }
            "event_response" | "event_distraction" => {
                // once per second over the whole run: robots within `radius` of each event while it lasts
                let per = (1.0 / sc.dt).round().max(1.0) as u64;
                if w.tick % per != 0 {
                    return;
                }
                if self.ev_run.len() != w.events.len() {
                    self.ev_run = vec![0.0; w.events.len()];
                    self.ev_ok = vec![false; w.events.len()];
                    // the events that count: interesting ones of this field that last, within the run,
                    // at least `hold` seconds plus 60 s to gather
                    self.ev_mask = w
                        .events
                        .iter()
                        .map(|e| e.0 == self.field_k && e.7 && e.2.min(sc.duration) - e.1 >= self.hold + 60.0)
                        .collect();
                }
                let r2 = self.radius * self.radius;
                // a robot with a stuck fault is not counted at an event: its observation is wrong
                let observing = self.observing;
                let near = |e: &(usize, f64, f64, f64, f64, f64, f64, bool)| {
                    (0..w.n)
                        .filter(|&i| (w.x[i] - e.3).powi(2) + (w.y[i] - e.4).powi(2) <= r2 && (!observing || w.observing(i)) && !w.stuck(i))
                        .count()
                };
                if self.spec.name == "event_response" {
                    for (j, e) in w.events.iter().enumerate() {
                        if e.0 != self.field_k || !e.7 || w.t < e.1 || w.t >= e.2 || self.ev_ok[j] {
                            continue;
                        }
                        self.ev_run[j] = if near(e) as f64 >= self.count { self.ev_run[j] + 1.0 } else { 0.0 };
                        if self.ev_run[j] >= self.hold {
                            self.ev_ok[j] = true;
                        }
                    }
                } else {
                    let mut busy = vec![false; w.n];
                    for e in w.events.iter().filter(|e| e.0 == self.field_k && !e.7 && w.t >= e.1 && w.t < e.2) {
                        for i in 0..w.n {
                            if (w.x[i] - e.3).powi(2) + (w.y[i] - e.4).powi(2) <= r2 {
                                busy[i] = true;
                            }
                        }
                    }
                    self.sum += busy.iter().filter(|&&b| b).count() as f64;
                    self.samples += w.n;
                }
                return;
            }
            "alive" => {
                // the share of robots alive at the end of the run: the last value is kept
                self.sum = self.sample(w);
                self.samples = 1;
                return;
            }
            "wall_contact" => {
                // share of robot-time spent against the wall (within 5 mm of it)
                if in_window {
                    for i in 0..w.n {
                        if w.wall_gap(i) <= 0.005 {
                            self.sum += 1.0;
                        }
                    }
                    self.samples += w.n;
                }
                return;
            }
            "fault_detection" => {
                // a failed robot is detected when, within `delay` seconds of its failure, a working (not
                // failed) robot within `range` of it (default: the neighbour range) shows LED colour `led` (default 2)
                let r2 = self.alarm_range * self.alarm_range;
                self.seen = w.fail_time.iter().filter(|&&t| t < sc.duration).count();
                for j in 0..w.n {
                    if !w.failed[j] || self.flags[j] || w.t > w.fail_time[j] + self.delay + 1e-9 {
                        continue;
                    }
                    self.flags[j] = (0..w.n).any(|i| {
                        !w.failed[i] && w.minds[i].acts[2] == self.alarm_led && (w.x[i] - w.x[j]).powi(2) + (w.y[i] - w.y[j]).powi(2) <= r2
                    });
                }
                return;
            }
            "false_alarm" => {
                // over the whole run: working-robot time showing LED colour `led` with no failed robot within `range`
                let r2 = self.alarm_range * self.alarm_range;
                for i in 0..w.n {
                    if w.failed[i] {
                        continue;
                    }
                    self.samples += 1;
                    if w.minds[i].acts[2] == self.alarm_led
                        && !(0..w.n).any(|j| w.failed[j] && (w.x[i] - w.x[j]).powi(2) + (w.y[i] - w.y[j]).powi(2) <= r2)
                    {
                        self.sum += 1.0;
                    }
                }
                return;
            }
            "demand_before" => {
                // the higher of the task areas' demands, over the last `window` seconds before the change
                let per = (1.0 / sc.dt).round().max(1.0) as u64;
                let end = w.change_time.min(sc.duration);
                if w.tick % per == 0 && w.t <= end + 1e-9 && w.t >= end - self.spec.window - 1e-9 {
                    self.sum += highest_demand(w);
                    self.samples += 1;
                }
                return;
            }
            "centroid_travel" => {
                // straight-line distance covered by the centroid over the window, over what the top speed allows
                if in_window {
                    let (cx, cy) = centroid(w);
                    if self.c0.is_none() {
                        self.c0 = Some((cx, cy, w.t));
                    }
                    self.c1 = (cx, cy, w.t);
                }
                return;
            }
            "velocity_order" => {
                // length of the mean velocity vector over one-second steps, over the top speed
                let per = (1.0 / sc.dt).round().max(1.0) as u64;
                if w.tick % per == 0 {
                    if self.prev_ok && in_window {
                        let (mut sx, mut sy) = (0.0, 0.0);
                        for i in 0..w.n {
                            sx += w.x[i] - self.prev_x[i];
                            sy += w.y[i] - self.prev_y[i];
                        }
                        self.sum += (sx * sx + sy * sy).sqrt() / (w.n as f64 * sc.vmax * per as f64 * sc.dt);
                        self.samples += 1;
                    }
                    self.prev_x.clone_from(&w.x);
                    self.prev_y.clone_from(&w.y);
                    self.prev_ok = true;
                }
                return;
            }
            // A wave: a message put into a robot (section "inject"). wave_reach: for each wave started
            // in the window and over (`wave` s after it started, 3 by default), the share of the robots
            // it can reach through others (but its source) that heard a value above `threshold` (0.1 by
            // default) meanwhile; the mean over the waves (0 when none). wave_echo: over the window, at
            // the ticks when no wave is under way, the share of the robots sending a value beyond
            // `threshold` (a message that keeps going round, or one sent for nothing). between a
            // message put into a robot and the next (section "inject", every `every` s), each robot the
            // message can reach (but its source) should start sending exactly once, and its source at
            // most once; a start is what the robot's own network sends rising beyond `threshold` (0.1
            // by default) from a tick at or below it (the message put into the source is not its own).
            // A wave scores the share of those robots that did; the measure is the mean over the waves
            // started in the window whose interval ended within the run. It asks everything at once: a
            // robot that does not relay, relays twice, or sends between waves fails that wave.
            "wave_once" => {
                let (range, occlusion) = sc.messages.as_ref().map_or((0.0, true), |m| (m.range, m.occlusion));
                while self.seen < w.injections.len() {
                    let (t, src) = w.injections[self.seen];
                    self.seen += 1;
                    self.all_waves.push((t, src, reachable(w, src, range, occlusion)));
                }
                for i in 0..w.n {
                    let on = w.sending(i).map_or(false, |v| v.abs() > self.threshold);
                    if on && !self.sending[i] {
                        self.onsets[i].push(w.t);
                        self.send_runs[i].push((w.t, f64::INFINITY));
                    }
                    if !on && self.sending[i] {
                        if let Some(r) = self.send_runs[i].last_mut() {
                            r.1 = w.t;
                        }
                    }
                    self.sending[i] = on;
                }
                return;
            }
            "wave_reach" | "wave_echo" => {
                let (range, occlusion) = sc.messages.as_ref().map_or((0.0, true), |m| (m.range, m.occlusion));
                while self.seen < w.injections.len() {
                    let (t, src) = w.injections[self.seen];
                    self.seen += 1;
                    self.waves.push(Wave { t, src, reach: reachable(w, src, range, occlusion), heard: vec![false; w.n] });
                }
                for wv in self.waves.iter_mut() {
                    for i in 0..w.n {
                        if w.radio_heard[i] > self.threshold {
                            wv.heard[i] = true;
                        }
                    }
                }
                let start = sc.duration - self.spec.window - 1e-9;
                let mut k = 0;
                while k < self.waves.len() {
                    if w.t > self.waves[k].t + self.wave_len + 1e-9 {
                        let wv = self.waves.remove(k);
                        if wv.t >= start {
                            let others: Vec<usize> = (0..w.n).filter(|&i| i != wv.src && wv.reach[i]).collect();
                            self.wave_scores.push(if others.is_empty() {
                                1.0
                            } else {
                                others.iter().filter(|&&i| wv.heard[i]).count() as f64 / others.len() as f64
                            });
                        }
                    } else {
                        k += 1;
                    }
                }
                if self.spec.name == "wave_echo" && in_window && self.waves.is_empty() {
                    let sending = (0..w.n).filter(|&i| w.radio_prev[i].map_or(false, |v| v.abs() > self.threshold)).count();
                    self.sum += sending as f64 / w.n as f64;
                    self.samples += 1;
                }
                return;
            }
            "flash_sync" | "flash_rate" | "flash_spread" | "flash_regularity" | "pulse_timing" => {
                if self.clock_plan.is_none() {
                    self.clock_plan = w.clock_plan.clone();
                }
                for i in 0..w.n {
                    let led = w.minds[i].acts[2];
                    if in_window && led > 0.0 && self.prev_led[i] == 0.0 {
                        self.flashes.push((i, w.t));
                        self.lit_runs[i].push((w.t, f64::INFINITY));
                    }
                    if led == 0.0 && self.prev_led[i] > 0.0 {
                        if let Some(r) = self.lit_runs[i].last_mut() {
                            if r.1.is_infinite() {
                                r.1 = w.t;
                            }
                        }
                    }
                    self.prev_led[i] = led;
                }
                return;
            }
            "centroid_progress" if self.d0 < 0.0 => {
                self.d0 = centroid_dist(w);
            }
            // the order 'light, then shelter' at every tick from the start: the robots within
            // `radius` of the lamp (where it stands in this run) are marked for the rest of the run;
            // then sampled over the window as usual
            "area_after_light" => {
                let (gx, gy) = w.lamp.unwrap();
                let r2 = self.radius * self.radius;
                for i in 0..w.n {
                    if (w.x[i] - gx).powi(2) + (w.y[i] - gy).powi(2) <= r2 {
                        self.flags[i] = true;
                    }
                }
            }
            _ => {}
        }
        let per = (1.0 / sc.dt).round().max(1.0) as u64;
        // best_area_share with before_change: the `window` seconds before the values are dealt again
        let in_window = if self.before_change { w.t <= w.redeal_time + 1e-9 && w.t >= w.redeal_time - self.spec.window - 1e-9 } else { in_window };
        if !in_window || w.tick % per != 0 {
            return;
        }
        let v = self.sample(w);
        self.sum += v;
        self.samples += 1;
    }

    fn sample(&self, w: &World) -> f64 {
        let sc = w.sc;
        let n = w.n;
        let nf = n as f64;
        // a robot is in an area when its centre is within `margin` of it
        let in_area = |id: f64| -> Vec<bool> {
            // at the areas' placed positions (place_areas, at_light): offsets are 0 otherwise
            let shapes: Vec<(&crate::scenario::Shape, (f64, f64))> =
                sc.areas.iter().enumerate().filter(|(_, a)| a.id == id).map(|(k, a)| (&a.shape, w.area_off[k])).collect();
            (0..n).map(|i| shapes.iter().any(|(s, o)| s.contains_with_margin(w.x[i] - o.0, w.y[i] - o.1, self.margin))).collect()
        };
        match self.spec.name.as_str() {
            "largest_cluster" => {
                let sizes = components(w, self.link);
                *sizes.iter().max().unwrap_or(&0) as f64 / nf
            }
            "groups_of_size" => {
                let sizes = components(w, self.link);
                let ok: usize = sizes.iter().filter(|&&s| (s as f64 - self.size).abs() <= self.tolerance).sum();
                ok as f64 / nf
            }
            // the groups (robots within `link`) whose size is within `tolerance` of `size`, as a share
            // of the most the swarm can make, floor(n / size); at most 1
            "groups_formed" => {
                let sizes = components(w, self.link);
                let ok = sizes.iter().filter(|&&s| (s as f64 - self.size).abs() <= self.tolerance).count() as f64;
                (ok / (nf / self.size).floor().max(1.0)).min(1.0)
            }
            // a group counting itself: the share of the robots whose variable `var` (a value the
            // controller shows, e.g. a counter module's output), times `scale`, is within `tolerance`
            // of the size of their own group (robots within `link`)
            "count_match" => {
                let (k, scale) = match self.count_var(&w.ctrl.var_names) {
                    Some((k, s)) => (w.ctrl.var_index(k), s),
                    None => return 0.0,
                };
                let lab = labels(w, self.link);
                let mut size = vec![0usize; n];
                for &l in &lab {
                    size[l] += 1;
                }
                (0..n).filter(|&i| (w.minds[i].vars[k] * scale - size[lab[i]] as f64).abs() <= self.tolerance).count() as f64 / nf
            }
            "fuller_area_share" | "even_split" => {
                let a = in_area(self.areas[0]).iter().filter(|&&b| b).count() as f64;
                let b = in_area(self.areas[1]).iter().filter(|&&b| b).count() as f64;
                if self.spec.name == "even_split" {
                    2.0 * a.min(b) / nf
                } else {
                    a.max(b) / nf
                }
            }
            "area_fraction" => in_area(self.value_of).iter().filter(|&&b| b).count() as f64 / nf,
            // the order 'light, then shelter': the share of the robots on the area (as
            // area_fraction) that have been within `radius` of the lamp earlier in the run
            "area_after_light" => {
                let on = in_area(self.value_of);
                (0..n).filter(|&i| on[i] && self.flags[i]).count() as f64 / nf
            }
            "dock_crowding" => {
                // the share of the robots, alive and not docked, whose centre is within `radius` of a dock pad's centre
                let r2 = self.radius * self.radius;
                (0..n).filter(|&i| !w.dead[i] && !w.docked[i] && w.pads.iter().any(|&(px, py)| (w.x[i] - px).powi(2) + (w.y[i] - py).powi(2) < r2)).count() as f64 / nf
            }
            "led_area_count_error" => {
                // |the number of robots on the area showing LED `led` - target|
                let on = in_area(self.areas[0]);
                let k = (0..n).filter(|&i| on[i] && !w.dead[i] && w.minds[i].acts[2] == self.alarm_led).count() as f64;
                (k - self.target).abs()
            }
            "led_spacing" => {
                // the share of the robots showing LED `led` that have another one within `radius` (0 when none shows it)
                let lit: Vec<usize> = (0..n).filter(|&i| !w.dead[i] && w.minds[i].acts[2] == self.alarm_led).collect();
                if lit.is_empty() {
                    0.0
                } else {
                    let r2 = self.radius * self.radius;
                    lit.iter().filter(|&&i| lit.iter().any(|&j| j != i && (w.x[i] - w.x[j]).powi(2) + (w.y[i] - w.y[j]).powi(2) < r2)).count() as f64 / lit.len() as f64
                }
            }
            "best_area_share" => {
                // the share of the robots on the area of highest value in this run (values may be dealt at random)
                let mut best: Option<usize> = None;
                for k in 0..sc.areas.len() {
                    if best.map_or(true, |b| w.values[k] > w.values[b]) {
                        best = Some(k);
                    }
                }
                match best {
                    Some(b) => in_area(sc.areas[b].id).iter().filter(|&&x| x).count() as f64 / nf,
                    None => 0.0,
                }
            }
            "coverage" => {
                let r2 = self.radius * self.radius;
                let covered = self
                    .cells
                    .iter()
                    .filter(|(cx, cy)| (0..n).any(|i| (w.x[i] - cx).powi(2) + (w.y[i] - cy).powi(2) <= r2))
                    .count();
                covered as f64 / self.cells.len().max(1) as f64
            }
            "lattice" => {
                // hexatic order of each robot's neighbours within 1.3 L, times
                // the share of those neighbours at L ± tolerance
                let l = self.radius;
                let reach2 = (1.3 * l).powi(2);
                let mut total = 0.0;
                let mut good = 0usize;
                let mut all = 0usize;
                for i in 0..n {
                    let (mut re, mut im, mut k) = (0.0, 0.0, 0usize);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let (dx, dy) = (w.x[j] - w.x[i], w.y[j] - w.y[i]);
                        let d2 = dx * dx + dy * dy;
                        if d2 <= reach2 {
                            let a = dy.atan2(dx);
                            re += (6.0 * a).cos();
                            im += (6.0 * a).sin();
                            k += 1;
                            all += 1;
                            if (d2.sqrt() - l).abs() <= self.tolerance {
                                good += 1;
                            }
                        }
                    }
                    if k > 0 {
                        total += (re * re + im * im).sqrt() / k as f64;
                    }
                }
                let psi = total / nf;
                let regular = if all > 0 { good as f64 / all as f64 } else { 0.0 };
                psi * regular
            }
            "segregation" => {
                let r2 = self.radius * self.radius;
                let mut acc = 0.0;
                let mut k = 0usize;
                for i in 0..n {
                    let (mut same, mut tot) = (0usize, 0usize);
                    for j in 0..n {
                        if j != i && (w.x[j] - w.x[i]).powi(2) + (w.y[j] - w.y[i]).powi(2) <= r2 {
                            tot += 1;
                            if w.typ[j] == w.typ[i] {
                                same += 1;
                            }
                        }
                    }
                    if tot > 0 {
                        acc += same as f64 / tot as f64;
                        k += 1;
                    }
                }
                if k == 0 {
                    0.0
                } else {
                    // 0 for a well-mixed swarm of two equal types, 1 for full segregation
                    ((acc / k as f64) - 0.5).max(0.0) / 0.5
                }
            }
            "chain" => {
                let a = in_area(self.areas[0]);
                let b = in_area(self.areas[1]);
                let labels = labels(w, self.link);
                let connected = (0..n).any(|i| a[i] && (0..n).any(|j| b[j] && labels[j] == labels[i]));
                if connected {
                    1.0
                } else {
                    0.0
                }
            }
            "polarisation" => {
                let (sx, sy) = (0..n).fold((0.0, 0.0), |(sx, sy), i| (sx + w.th[i].cos(), sy + w.th[i].sin()));
                (sx * sx + sy * sy).sqrt() / nf
            }
            "milling" => {
                let (cx, cy) = centroid(w);
                let (mut num, mut den) = (0.0, 0.0);
                for i in 0..n {
                    let (rx, ry) = (w.x[i] - cx, w.y[i] - cy);
                    num += rx * w.th[i].sin() - ry * w.th[i].cos();
                    den += (rx * rx + ry * ry).sqrt();
                }
                if den > 0.0 {
                    num.abs() / den
                } else {
                    0.0
                }
            }
            "centroid_progress" => {
                if self.d0 <= 0.0 {
                    0.0
                } else {
                    1.0 - centroid_dist(w) / self.d0
                }
            }
            "ring" => {
                let (gx, gy) = w.lamp.unwrap();
                (0..n)
                    .filter(|&i| (((w.x[i] - gx).powi(2) + (w.y[i] - gy).powi(2)).sqrt() - self.radius).abs() <= self.tolerance)
                    .count() as f64
                    / nf
            }
            // with several lamps, the share of robots in the ring of the lamp that has the most
            "fuller_ring" => w
                .lamps
                .iter()
                .map(|&(gx, gy, _)| (0..n).filter(|&i| (((w.x[i] - gx).powi(2) + (w.y[i] - gy).powi(2)).sqrt() - self.radius).abs() <= self.tolerance).count())
                .max()
                .unwrap_or(0) as f64
                / nf,
            "ring_uniformity" => {
                let (gx, gy) = w.lamp.unwrap();
                let mut ang: Vec<f64> = (0..n)
                    .filter(|&i| (((w.x[i] - gx).powi(2) + (w.y[i] - gy).powi(2)).sqrt() - self.radius).abs() <= self.tolerance)
                    .map(|i| (w.y[i] - gy).atan2(w.x[i] - gx))
                    .collect();
                if ang.len() < 2 {
                    return 0.0;
                }
                ang.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mut gmax = ang[0] + 2.0 * PI - ang[ang.len() - 1];
                for k in 1..ang.len() {
                    gmax = gmax.max(ang[k] - ang[k - 1]);
                }
                (2.0 * PI / ang.len() as f64) / gmax
            }
            "led_fraction" => (0..n).filter(|&i| w.minds[i].acts[2] == self.value_of).count() as f64 / nf,
            // share of robots alive; share alive and not docked
            "alive" => (0..n).filter(|&i| !w.dead[i]).count() as f64 / nf,
            "active" => (0..n).filter(|&i| !w.dead[i] && !w.docked[i]).count() as f64 / nf,
            "largest_pile" => largest_pile(w, self.link),
            "load_to_goal" => {
                // distance (m) between the load's centre and the light, where it stands in this run
                let (gx, gy) = w.lamp.unwrap();
                let (x, y) = w.load.unwrap_or((gx, gy));
                ((x - gx).powi(2) + (y - gy).powi(2)).sqrt()
            }
            "wall" | "wall_share" => {
                // the wall is a ring around the light, where it stands in this run: the objects on
                // the floor within width / 2 of its radius
                let (gx, gy) = w.lamp.unwrap();
                let mut held = vec![false; self.sectors];
                let mut inside = 0usize;
                for k in 0..w.obj_x.len() {
                    let (dx, dy) = (w.obj_x[k] - gx, w.obj_y[k] - gy);
                    if ((dx * dx + dy * dy).sqrt() - self.radius).abs() <= self.width / 2.0 {
                        inside += 1;
                        let a = (dy.atan2(dx) + PI) / (2.0 * PI) * self.sectors as f64;
                        held[(a.floor() as usize).min(self.sectors - 1)] = true;
                    }
                }
                if self.spec.name == "wall" {
                    held.iter().filter(|&&b| b).count() as f64 / self.sectors as f64
                } else {
                    let total = w.obj_x.len() + w.holds.iter().filter(|&&h| h).count();
                    if total == 0 {
                        0.0
                    } else {
                        inside as f64 / total as f64
                    }
                }
            }
            "demand_after" => highest_demand(w),
            "led_density_match" => {
                let r2 = self.radius * self.radius;
                let ok = (0..n)
                    .filter(|&i| {
                        let k = (0..n)
                            .filter(|&j| j != i && (w.x[j] - w.x[i]).powi(2) + (w.y[j] - w.y[i]).powi(2) <= r2)
                            .count() as f64;
                        (w.minds[i].acts[2] > 0.0) == (k >= self.count)
                    })
                    .count();
                ok as f64 / nf
            }
            _ => 0.0,
        }
    }

    pub fn value(&self) -> f64 {
        match self.spec.name.as_str() {
            "event_response" => self.event_share(),
            "event_distraction" => {
                if self.samples == 0 {
                    0.0
                } else {
                    self.sum / self.samples as f64
                }
            }
            "field_match" => {
                // 1 - total variation distance between where the robots were and the field (for a field that
                // changes, the maps in force summed sample by sample)
                let weights = if self.changing { &self.acc } else { &self.weights };
                let (sc, sw): (f64, f64) = (self.counts.iter().sum(), weights.iter().sum());
                if sc <= 0.0 || sw <= 0.0 {
                    return 0.0;
                }
                1.0 - 0.5 * self.counts.iter().zip(weights).map(|(c, q)| (c / sc - q / sw).abs()).sum::<f64>()
            }
            // the mean error of the robots' estimates; 1e9 when no robot at work was ever sampled
            "estimate_error" => {
                if self.samples == 0 {
                    1e9
                } else {
                    self.sum / self.samples as f64
                }
            }
            "covered_area" | "mean_speed" => {
                if self.samples == 0 {
                    0.0
                } else {
                    self.sum / self.samples as f64
                }
            }
            // 1 - the total variation distance between the visits and a uniform spread over the arena's cells
            "visit_uniformity" => {
                let nx = self.nx;
                let idx: Vec<usize> = self
                    .cells
                    .iter()
                    .map(|&(x, y)| ((y + self.half) / self.cell).floor() as usize * nx + ((x + self.half) / self.cell).floor() as usize)
                    .collect();
                let total: f64 = idx.iter().map(|&k| self.visits[k]).sum();
                if total <= 0.0 || idx.is_empty() {
                    return 0.0;
                }
                let u = 1.0 / idx.len() as f64;
                1.0 - 0.5 * idx.iter().map(|&k| (self.visits[k] / total - u).abs()).sum::<f64>()
            }
            "visited" => {
                let nx = self.nx;
                let mut seen = 0usize;
                for &(x, y) in &self.cells {
                    let cx = ((x + self.half) / self.cell).floor() as usize;
                    let cy = ((y + self.half) / self.cell).floor() as usize;
                    if self.visited[cy * nx + cx] {
                        seen += 1;
                    }
                }
                seen as f64 / self.cells.len().max(1) as f64
            }
            // items (or their summed value) delivered per robot per minute over the window
            "items_delivered" => self.items,
            "total_delivered_value" => self.items_value,
            "search_coverage" => self.search.as_ref().unwrap().fraction(),
            "sustained_delivery_rate" => {
                let worst = self.quarters.iter().copied().fold(f64::INFINITY, f64::min);
                let rate = (0.5 * self.items_value + 2.0 * worst) * 60.0 / self.window_secs;
                let coverage = self.search.as_ref().map_or(0.0, SearchGrid::fraction);
                rate * (1.0 + self.coverage_weight * coverage)
            }
            "delivery_rate" => self.items / self.prev_led.len() as f64 / (self.window_secs / 60.0),
            // the items delivered in the window over what the stocks could yield at most sustainably in
            // that time (the sum of r x capacity / 4 over the sources)
            "harvest_share" => {
                if self.sum > 0.0 {
                    self.items / (self.sum * self.window_secs)
                } else {
                    0.0
                }
            }
            "delivered_value" => self.items_value / self.prev_led.len() as f64 / (self.window_secs / 60.0),
            // share of the delivered items that came from the source of highest value
            "best_source_share" => {
                if self.items > 0.0 {
                    self.items_best / self.items
                } else {
                    0.0
                }
            }
            // the largest share of the items that came from a single source, whichever it is (0 without
            // items)
            "main_source_share" => {
                if self.items > 0.0 {
                    self.counts.iter().copied().fold(0.0, f64::max) / self.items
                } else {
                    0.0
                }
            }
            "centroid_travel" => match self.c0 {
                Some((x0, y0, t0)) if self.c1.2 > t0 => {
                    ((self.c1.0 - x0).powi(2) + (self.c1.1 - y0).powi(2)).sqrt() / (self.vmax * (self.c1.2 - t0))
                }
                _ => 0.0,
            },
            // share of the robots that fail during the run whose failure was detected in time
            "fault_detection" => {
                if self.seen == 0 {
                    1.0
                } else {
                    self.flags.iter().filter(|&&b| b).count() as f64 / self.seen as f64
                }
            }
            "flash_rate" => {
                // flashes per robot per 10 s over the window
                self.flashes.len() as f64 / self.prev_led.len() as f64 / self.window_secs * 10.0
            }
            // a flash is an LED lighting up (any colour, from off), as for flash_sync. flash_spread:
            // the flashes of all the robots in the window, in time order; the intervals between
            // successive ones; 1 / (1 + their coefficient of variation (standard deviation / mean)): 1
            // when the flashes follow one another at equal intervals, about 0.5 at random times, less
            // when they bunch (n robots flashing together: 1 / (1 + sqrt(n - 1))); 0 with fewer than 3
            // flashes. (First written as 1 - the coefficient, at least 0: flashes together and at
            // random both scored 0, which gave evolution nothing to rank.) with `burst` (evolved relays
            // sent a value nearly all the time and "started" once per interval, all at the same moment,
            // timed rather than heard): an interval runs from a message put in to the next; a robot
            // passes it when it sends in it exactly one stretch, begun in it and lasting at most
            // `burst` s, and nothing else (its source: that, or nothing)
            "wave_once" if self.burst.is_some() => {
                let burst = self.burst.unwrap_or(f64::INFINITY);
                let start = self.duration - self.spec.window - 1e-9;
                let mut scores = Vec::new();
                for k in 0..self.all_waves.len().saturating_sub(1) {
                    let (t0, src, reach) = &self.all_waves[k];
                    let t1 = self.all_waves[k + 1].0;
                    if *t0 < start {
                        continue;
                    }
                    let who: Vec<usize> = (0..reach.len()).filter(|&i| reach[i]).collect();
                    let ok = who
                        .iter()
                        .filter(|&&i| {
                            let inside: Vec<&(f64, f64)> = self.send_runs[i].iter().filter(|r| r.0 < t1 && r.1 > *t0).collect();
                            let good = inside.len() == 1 && inside[0].0 > *t0 && inside[0].1.min(self.duration) - inside[0].0 <= burst + 1e-9;
                            good || (i == *src && inside.is_empty())
                        })
                        .count();
                    scores.push(ok as f64 / who.len().max(1) as f64);
                }
                if scores.is_empty() {
                    0.0
                } else {
                    scores.iter().sum::<f64>() / scores.len() as f64
                }
            }
            "wave_once" => {
                let Some(every) = self.every else { return 0.0 };
                let (start, end) = (self.duration - self.spec.window - 1e-9, self.duration + 1e-9);
                let scores: Vec<f64> = self
                    .all_waves
                    .iter()
                    .filter(|(t, _, _)| *t >= start && *t + every <= end)
                    .map(|(t, src, reach)| {
                        let who: Vec<usize> = (0..reach.len()).filter(|&i| reach[i]).collect();
                        let ok = who
                            .iter()
                            .filter(|&&i| {
                                let k = self.onsets[i].iter().filter(|&&u| u > *t && u <= *t + every).count();
                                if i == *src { k <= 1 } else { k == 1 }
                            })
                            .count();
                        ok as f64 / who.len().max(1) as f64
                    })
                    .collect();
                if scores.is_empty() {
                    0.0
                } else {
                    scores.iter().sum::<f64>() / scores.len() as f64
                }
            }
            "wave_reach" => {
                if self.wave_scores.is_empty() {
                    0.0
                } else {
                    self.wave_scores.iter().sum::<f64>() / self.wave_scores.len() as f64
                }
            }
            // a clock's response: a pulse is an LED lighting up (as a flash). For each robot, each
            // interval between two of its pulses in the window should hold one cycle of the clock it
            // should keep (scenario section "clock": frequency rate / 10 + slope x its signal, which
            // may change meanwhile): the interval scores 1 - |cycles - 1|, at least 0 (half a cycle or
            // one and a half: 0.5); a robot scores the mean over its intervals (0 with fewer than 2
            // pulses); the measure is the mean over the robots.
            "pulse_timing" => {
                let n = self.prev_led.len();
                let Some(plan) = &self.clock_plan else { return 0.0 };
                if n == 0 {
                    return 0.0;
                }
                // with `pulse`: a pulse stays lit at most `pulse` s; an interval scores only
                // between two such pulses
                let short = |r: &(f64, f64)| self.pulse_max.map_or(true, |m| r.1.min(self.duration) - r.0 <= m + 1e-9);
                self.lit_runs
                    .iter()
                    .take(n)
                    .enumerate()
                    .map(|(i, runs)| {
                        if runs.len() < 2 {
                            return 0.0;
                        }
                        let sc: Vec<f64> = runs
                            .windows(2)
                            .map(|p| if short(&p[0]) && short(&p[1]) { (1.0 - (plan.cycles(i, p[0].0, p[1].0) - 1.0).abs()).max(0.0) } else { 0.0 })
                            .collect();
                        sc.iter().sum::<f64>() / sc.len() as f64
                    })
                    .sum::<f64>()
                    / n as f64
            }
            "flash_spread" => {
                let mut t: Vec<f64> = self.flashes.iter().map(|f| f.1).collect();
                if t.len() < 3 {
                    return 0.0;
                }
                t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let d: Vec<f64> = t.windows(2).map(|p| p[1] - p[0]).collect();
                1.0 / (1.0 + cv(&d))
            }
            // flash_regularity: for each robot, the intervals between its own flashes in the window, 1 / (1 + their
            // coefficient of variation) (0 with fewer than 3 flashes); the mean over the robots: 1 when every robot
            // flashes at equal intervals.
            "flash_regularity" => {
                let n = self.prev_led.len();
                if n == 0 {
                    return 0.0;
                }
                let mut own: Vec<Vec<f64>> = vec![Vec::new(); n];
                for &(i, t) in &self.flashes {
                    own[i].push(t);
                }
                own.iter()
                    .map(|t| {
                        if t.len() < 3 {
                            0.0
                        } else {
                            let d: Vec<f64> = t.windows(2).map(|p| p[1] - p[0]).collect();
                            1.0 / (1.0 + cv(&d))
                        }
                    })
                    .sum::<f64>()
                    / n as f64
            }
            "flash_sync" => {
                let n = self.prev_led.len();
                if self.flashes.is_empty() {
                    return 0.0;
                }
                let mut flashed = vec![false; n];
                let mut acc = 0.0;
                for &(i, t) in &self.flashes {
                    flashed[i] = true;
                    let mut together = vec![false; n];
                    for &(j, u) in &self.flashes {
                        if (u - t).abs() <= self.tolerance {
                            together[j] = true;
                        }
                    }
                    acc += together.iter().filter(|&&b| b).count() as f64 / n as f64;
                }
                let mean = acc / self.flashes.len() as f64;
                let share = flashed.iter().filter(|&&b| b).count() as f64 / n as f64;
                mean * share
            }
            _ => {
                if self.samples == 0 {
                    0.0
                } else {
                    self.sum / self.samples as f64
                }
            }
        }
    }

    /// event_response: the share of the interesting events of the field (lasting at least `hold` + 60 s
    /// within the run) at which `count` robots stayed within `radius` for `hold` seconds in a row; 1 when
    /// there was none.
    fn event_share(&self) -> f64 {
        let (mut n, mut ok) = (0usize, 0usize);
        for (j, &f) in self.ev_ok.iter().enumerate() {
            if self.ev_mask.get(j).copied().unwrap_or(false) {
                n += 1;
                if f {
                    ok += 1;
                }
            }
        }
        if n == 0 {
            1.0
        } else {
            ok as f64 / n as f64
        }
    }

    /// estimate_error now: the summed |broadcast estimate - true value of the field where the robot
    /// stands (the map in force, events left out)| over the robots alive, not docked and not failed, and
    /// their number.
    fn estimate_now(&self, w: &World) -> (f64, usize) {
        let k = match w.ctrl.msg_names.iter().position(|m| *m == self.message) {
            Some(k) => k,
            None => return (0.0, 0),
        };
        let (mut s, mut n) = (0.0, 0usize);
        for i in 0..w.n {
            if w.dead[i] || w.docked[i] || w.failed[i] {
                continue;
            }
            s += (w.minds[i].msg[k] - w.field_value(self.field_k, w.x[i], w.y[i])).abs();
            n += 1;
        }
        (s, n)
    }

    /// count_match: the position (among the controller's shown variables) and the scale of the first of `var` and the
    /// `or` alternatives that the controller shows.
    fn count_var(&self, names: &[String]) -> Option<(usize, f64)> {
        std::iter::once((&self.var_name, self.var_scale))
            .chain(self.var_or.iter().map(|(v, s)| (v, *s)))
            .find_map(|(v, s)| names.iter().position(|x| x == v).map(|k| (k, s)))
    }

    /// Checks that need the controller: estimate_error needs its message field.
    pub fn check_controller(&self, ctrl: &crate::controller::Controller) -> Result<(), String> {
        if self.spec.name == "count_match" && self.count_var(&ctrl.var_names).is_none() {
            return Err(format!(
                "measure count_match: the controller shows no variable '{}' (shown: {})",
                std::iter::once(self.var_name.clone()).chain(self.var_or.iter().map(|(v, _)| v.clone())).collect::<Vec<_>>().join("' or '"),
                if ctrl.var_names.is_empty() { "none".to_string() } else { ctrl.var_names.join(", ") }
            ));
        }
        if self.spec.name == "estimate_error" && !ctrl.msg_names.contains(&self.message) {
            return Err(format!(
                "measure estimate_error: the controller declares no message field '{}' (declared: {})",
                self.message,
                if ctrl.msg_names.is_empty() { "none".to_string() } else { ctrl.msg_names.join(", ") }
            ));
        }
        Ok(())
    }

    /// The measure's value at this instant, for those that have one (the
    /// others are counts or rates over a window).
    pub fn instant(&self, w: &World) -> Option<f64> {
        match self.spec.name.as_str() {
            "trail_discovery" | "trail_retention" | "trail_progress" | "visited" => Some(self.value()),
            "estimate_error" => {
                let (s, k) = self.estimate_now(w);
                if k == 0 {
                    None
                } else {
                    Some(s / k as f64)
                }
            }
            "wall_contact" => Some((0..w.n).filter(|&i| w.wall_gap(i) <= 0.005).count() as f64 / w.n as f64),
            "demand_before" | "demand_after" => Some(highest_demand(w)),
            "fault_detection" | "false_alarm" | "event_response" | "event_distraction" => Some(self.value()),
            "delivery_rate" | "items_delivered" | "total_delivered_value" | "sustained_delivery_rate" | "search_coverage" | "harvest_share" | "visit_uniformity" | "covered_area" | "mean_speed" | "delivered_value" | "best_source_share" | "main_source_share" | "centroid_travel" | "velocity_order"
            | "flash_sync" | "flash_rate" | "flash_spread" | "flash_regularity" | "wave_reach" | "wave_echo" | "wave_once" | "pulse_timing" | "field_match" => None,
            _ => Some(self.sample(w)),
        }
    }

    pub fn passed(&self) -> bool {
        let mut v = self.value();
        // with `round`, the value rounded first: a share added up sample by sample can fall a hair below a bound it
        // meets exactly (24 of 30 robots throughout a 61-sample window: 0.7999999999999993)
        if let Some(d) = self.round {
            let f = 10f64.powi(d);
            v = (v * f).round() / f;
        }
        self.spec.min.map_or(true, |m| v >= m) && self.spec.max.map_or(true, |m| v <= m)
    }

    pub fn describe(&self) -> Json {
        let mut items = vec![("name".to_string(), Json::from(self.spec.name.as_str()))];
        if let Some(l) = &self.spec.label {
            items.push(("label".into(), Json::from(l.as_str())));
        }
        if let Some(m) = self.spec.min {
            items.push(("min".into(), m.into()));
        }
        if let Some(m) = self.spec.max {
            items.push(("max".into(), m.into()));
        }
        if self.spec.params.get("optimize_mean").and_then(|b| b.as_bool()).unwrap_or(false) {
            items.push(("optimize_mean".into(), true.into()));
        }
        if self.spec.name == "wall" || self.spec.name == "wall_share" {
            // where the wall is, for the replay pages
            items.push(("radius".into(), self.radius.into()));
            items.push(("width".into(), self.width.into()));
        }
        Json::Obj(items)
    }
}

/// The highest demand among the task areas (0 to 1).
fn highest_demand(w: &World) -> f64 {
    match &w.sc.demand {
        Some(d) => d.areas.iter().map(|&k| w.values[k]).fold(0.0, f64::max),
        None => 0.0,
    }
}

/// Share of all the objects (those in a gripper included) that lie in the
/// largest pile: two objects on the floor are in one pile when they are at
/// most `link` apart.
fn largest_pile(w: &World, link: f64) -> f64 {
    let m = w.obj_x.len();
    let total = m + w.holds.iter().filter(|&&h| h).count();
    if total == 0 {
        return 0.0;
    }
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(p: &mut Vec<usize>, mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let l2 = link * link;
    for i in 0..m {
        for j in (i + 1)..m {
            if (w.obj_x[j] - w.obj_x[i]).powi(2) + (w.obj_y[j] - w.obj_y[i]).powi(2) <= l2 {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }
    let mut sizes = vec![0usize; m];
    for i in 0..m {
        let r = find(&mut parent, i);
        sizes[r] += 1;
    }
    sizes.into_iter().max().unwrap_or(0) as f64 / total as f64
}

fn centroid(w: &World) -> (f64, f64) {
    let n = w.n as f64;
    (w.x.iter().sum::<f64>() / n, w.y.iter().sum::<f64>() / n)
}

fn centroid_dist(w: &World) -> f64 {
    let (gx, gy) = w.lamp.unwrap();
    let (cx, cy) = centroid(w);
    ((cx - gx).powi(2) + (cy - gy).powi(2)).sqrt()
}

/// Connected-component label of each robot, two robots being linked when
/// their centres are at most `link` apart.
fn labels(w: &World, link: f64) -> Vec<usize> {
    let n = w.n;
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let l2 = link * link;
    for i in 0..n {
        for j in (i + 1)..n {
            if (w.x[j] - w.x[i]).powi(2) + (w.y[j] - w.y[i]).powi(2) <= l2 {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

fn components(w: &World, link: f64) -> Vec<usize> {
    let lab = labels(w, link);
    let mut sizes = vec![0usize; w.n];
    for l in lab {
        sizes[l] += 1;
    }
    sizes.into_iter().filter(|&s| s > 0).collect()
}

/// The coefficient of variation of positive values: standard deviation / mean (0 for fewer than 2 values or a mean of 0).
fn cv(d: &[f64]) -> f64 {
    if d.len() < 2 {
        return 0.0;
    }
    let m = d.iter().sum::<f64>() / d.len() as f64;
    if m <= 0.0 {
        return 0.0;
    }
    let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / d.len() as f64;
    var.sqrt() / m
}

#[cfg(test)]
mod tests {
    use super::*;

    // 24 of 30 robots in groups of the right size at each of a window's 61 samples, added one by one, give
    // 0.7999999999999993: a failure against min 0.8 without rounding, a success with round 2; 27 of 30 against
    // min 0.9 the same; an invalid round is refused
    #[test]
    fn round_lets_a_share_exactly_at_its_bound_pass() {
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 120, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 30},
            "measures": [{"name": "groups_of_size", "size": 10, "tolerance": 2, "link": 0.15, "min": 0.8},
                         {"name": "groups_of_size", "size": 10, "tolerance": 2, "link": 0.15, "min": 0.8, "round": 2},
                         {"name": "groups_of_size", "size": 10, "tolerance": 2, "link": 0.15, "min": 0.9},
                         {"name": "groups_of_size", "size": 10, "tolerance": 2, "link": 0.15, "min": 0.9, "round": 2},
                         {"name": "groups_of_size", "size": 10, "tolerance": 2, "link": 0.15, "min": 0.9, "round": 2}]}"#).unwrap()).unwrap();
        let filled = |k: usize, robots: f64| {
            let mut m = Meter::new(&sc.measures[k], &sc).unwrap();
            for _ in 0..61 {
                m.sum += robots / 30.0;
                m.samples += 1;
            }
            m
        };
        let (a, b) = (filled(0, 24.0), filled(1, 24.0));
        assert!(a.value() < 0.8 && a.value() == b.value());
        assert!(!a.passed() && b.passed());
        assert!(!filled(2, 27.0).passed() && filled(3, 27.0).passed());
        assert!(!filled(4, 26.0).passed()); // 0.87 stays below 0.9
        for bad in ["2.5", "-1", "10", "\"2\""] {
            let s = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 120, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 30}},
                "measures": [{{"name": "groups_of_size", "size": 10, "min": 0.8, "round": {}}}]}}"#, bad)).unwrap()).unwrap();
            assert!(Meter::new(&s.measures[0], &s).is_err(), "round {} accepted", bad);
        }
    }
}

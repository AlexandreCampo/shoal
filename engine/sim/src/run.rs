//! One run of a controller on a scenario, with its measures and, on request,
//! a trace for the viewer.

use crate::controller::Controller;
use crate::json::{obj, round, Json};
use crate::measure::Meter;
use crate::scenario::{Noise, Scenario};
use crate::world::World;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Outcome {
    pub seed: u64,
    pub trail: Option<(String, f64)>,
    pub values: Vec<f64>,
    pub passed: Vec<bool>,
    pub success: bool,
    /// Exact totals for automatic transfer, independent of the scoring window.
    pub food: Option<(u64, u64, f64)>,
    pub responses: Option<Box<[crate::pheromone::Response; 2]>>,
    pub collisions: u64,
    pub secs: f64,
    /// The measures over time, when the scenario asks for them ("series": seconds between points).
    pub series: Option<Json>,
}

/// What a batch keeps of the course of a trial. Measures that have a value at each instant are kept as they are;
/// items brought to a nest are kept as running totals per source.
struct Series {
    every: u64,
    t: Vec<f64>,
    values: Vec<Vec<f64>>,
    sources: Vec<(usize, f64)>,
    delivered: Vec<Vec<f64>>,
}

impl Series {
    fn new(seconds: f64, sc: &Scenario) -> Series {
        let sources: Vec<(usize, f64)> = sc.areas.iter().enumerate().filter(|(_, a)| a.kind as usize == 1).map(|(k, a)| (k, a.id)).collect();
        Series { every: ((seconds / sc.dt).round() as u64).max(1), t: vec![], values: vec![vec![]; sc.measures.len()], delivered: vec![vec![]; sources.len()], sources }
    }
    fn observe(&mut self, w: &World, meters: &[Meter]) {
        if w.tick % self.every != 0 {
            return;
        }
        self.t.push(w.t);
        for (k, m) in meters.iter().enumerate() {
            self.values[k].push(m.instant(w).unwrap_or(f64::NAN));
        }
        for (j, &(k, _)) in self.sources.iter().enumerate() {
            self.delivered[j].push(w.delivered_by.get(k).map_or(0.0, |&x| x as f64));
        }
    }
    fn json(self, meters: &[Meter]) -> Json {
        let list = |v: &[f64]| Json::Arr(v.iter().map(|&x| round(x, 4)).collect());
        let mut items: Vec<(String, Json)> = Vec::new();
        for (m, v) in meters.iter().zip(&self.values) {
            if v.iter().all(|x| x.is_finite()) {
                let d = m.describe();
                let name = d.get("label").or_else(|| d.get("name")).and_then(|x| x.as_str()).unwrap_or("").to_string();
                items.push((name, list(v)));
            }
        }
        for ((_, id), v) in self.sources.iter().zip(&self.delivered) {
            items.push((format!("Delivered from source {}", id), list(v)));
        }
        obj(vec![("t", list(&self.t)), ("values", Json::Obj(items))])
    }
}

/// Run one seed. With `trace_every` (seconds), also return a trace.
pub fn run_one(
    sc: &Scenario,
    ctrl: &Controller,
    noise: &Noise,
    seed: u64,
    trace_every: Option<f64>,
) -> Result<(Outcome, Option<Json>), String> {
    run_one_with_progress(sc, ctrl, noise, seed, trace_every, None)
}

/// A replay may report completed ticks. Keep this independent of sampling and random draws.
pub(crate) fn run_one_with_progress(
    sc: &Scenario,
    ctrl: &Controller,
    noise: &Noise,
    seed: u64,
    trace_every: Option<f64>,
    mut progress: Option<&mut dyn FnMut(u64, u64)>,
) -> Result<(Outcome, Option<Json>), String> {
    let t0 = Instant::now();
    let mut w = World::new(sc, ctrl, noise.clone(), seed)?;
    let mut meters: Vec<Meter> = sc.measures.iter().map(|m| Meter::new(m, sc)).collect::<Result<_, _>>()?;
    for m in &meters {
        m.check_controller(ctrl)?;
    }
    if trace_every.is_some() && sc.pheromone.as_ref().is_some_and(|p| p.drops.is_some()) {
        w.drop_trace = Some(Vec::new());
    }
    w.start();
    let ticks = (sc.duration / sc.dt).round() as u64;
    let stride = ticks.div_ceil(200).max(1);
    if let Some(report) = &mut progress {
        report(0, ticks);
    }
    let every = trace_every.map(|e| ((e / sc.dt).round() as u64).max(1));
    let mut series = sc.series.map(|s| Series::new(s, sc));
    let mut frames = Vec::new();
    if every.is_some() {
        frames.push(frame(&w, &meters));
    }
    for _ in 0..ticks {
        w.step();
        for m in meters.iter_mut() {
            m.observe(&w);
        }
        if let Some(s) = &mut series {
            s.observe(&w, &meters);
        }
        if let Some(k) = every {
            if let Some(report) = &mut progress {
                if w.tick == ticks || w.tick % stride == 0 {
                    report(w.tick, ticks);
                }
            }
            if w.tick % k == 0 {
                frames.push(frame(&w, &meters));
                w.led_peak.iter_mut().for_each(|v| *v = 0.0);
                w.radio_peak.iter_mut().for_each(|v| *v = 0.0);
            }
        }
    }
    let values: Vec<f64> = meters.iter().map(|m| m.value()).collect();
    let passed: Vec<bool> = meters.iter().map(|m| m.passed()).collect();
    let out = Outcome {
        seed,
        trail: w.pheromone.as_ref().and_then(|f| f.placement.as_ref()).map(|p| (p.name.clone(), p.length)),
        success: passed.iter().all(|&b| b),
        values,
        passed,
        food: sc.automatic_transfer.then_some((w.picks, w.deliveries.len() as u64, w.delivered_value)),
        responses: w.responses.take(),
        collisions: w.collisions,
        secs: t0.elapsed().as_secs_f64(),
        series: series.map(|s| s.json(&meters)),
    };
    let trace = if every.is_some() { Some(trace_json(&mut w, &meters, &out, frames)) } else { None };
    Ok((out, trace))
}

fn frame(w: &World, meters: &[Meter]) -> Json {
    let r3 = |v: &Vec<f64>| Json::Arr(v.iter().map(|&x| round(x, 3)).collect());
    let led = Json::Arr(w.minds.iter().map(|m| Json::from(m.acts[2])).collect());
    let st = Json::Arr(
        (0..w.ctrl.machines.len())
            .map(|k| Json::Arr(w.minds.iter().map(|m| Json::from(m.state[k])).collect()))
            .collect(),
    );
    let vars = Json::Arr(
        (0..w.ctrl.var_names.len())
            .map(|k| Json::Arr(w.minds.iter().map(|m| round(m.vars[w.ctrl.var_index(k)], 3)).collect()))
            .collect(),
    );
    let carry = (0..w.n).map(|i| Json::from(if w.carrying[i] >= 0 || w.holds[i] { 1.0 } else { 0.0 })).collect();
    // the value of each measure at this instant, or null for those that are counts or rates over a window
    let mv = meters.iter().map(|m| m.instant(w).map_or(Json::Null, |v| round(v, 4))).collect();
    let mut items = vec![
        ("t", round(w.t, 2)),
        ("vars", vars),
        ("x", r3(&w.x)),
        ("y", r3(&w.y)),
        ("th", Json::Arr(w.th.iter().map(|&x| round(x, 2)).collect())),
        ("led", led),
        ("ledmax", Json::Arr(w.led_peak.iter().map(|&v| Json::from(v)).collect())),
        ("carry", Json::Arr(carry)),
        ("st", st),
        ("mv", Json::Arr(mv)),
    ];
    if let Some(field) = &w.pheromone {
        // Sample at the displayed poses, without consuming any simulation noise draws.
        items.push(("head", Json::Arr((0..w.n).map(|i| {
            let (level, bearing) = field.sense(i, w.x[i], w.y[i], w.th[i]);
            Json::Arr(vec![round(level, 5), round(bearing, 5)])
        }).collect())));
    }
    if w.sc.messages.is_some() {
        // local messages: what each robot sends now (null: nothing)
        let bits = w.sc.messages.as_ref().map_or(0, |m| m.bits);
        let radio = (0..w.n)
            .map(|i| match w.ctrl.radio(&w.minds[i]) {
                Some(v) => round(if bits == 1 { if v > 0.0 { 1.0 } else { -1.0 } } else { v.clamp(-1.0, 1.0) }, 3),
                None => Json::Null,
            })
            .collect();
        items.push(("radio", Json::Arr(radio)));
        // the message of largest magnitude each robot sent since the last frame (0: none): a one-tick relay is not lost
        // between frames recorded once a second
        items.push(("radiomax", Json::Arr(w.radio_peak.iter().map(|&v| round(v, 3)).collect())));
    }
    if w.sc.objects.is_some() {
        // the objects lying on the floor
        let objs = (0..w.obj_x.len()).map(|k| Json::Arr(vec![round(w.obj_x[k], 3), round(w.obj_y[k], 3)])).collect();
        items.push(("obj", Json::Arr(objs)));
    }
    if w.sc.faults.is_some() {
        // 1 for the robots that have failed
        items.push(("fail", Json::Arr(w.failed.iter().map(|&f| Json::from(if f { 1.0 } else { 0.0 })).collect())));
    }
    if let Some((x, y)) = w.load {
        // where the centre of the load is
        items.push(("load", Json::Arr(vec![round(x, 3), round(y, 3)])));
    }
    if w.sc.demand.is_some() || w.sc.stocks.is_some() {
        // the value of every area now (the demand of the task areas changes during the run; a stock's share)
        items.push(("area_values", Json::Arr(w.values.iter().map(|&v| round(v, 4)).collect())));
    }
    if w.sc.stocks.is_some() || w.sc.automatic_transfer {
        items.push(("returned_value", round(w.delivered_value, 6)));
        // Source foraging: items picked and delivered so far, per area; where each robot is (area index + 1, 0 elsewhere)
        items.push(("picked", Json::Arr(w.picks_by.iter().map(|&v| Json::from(v as f64)).collect())));
        items.push(("delivered", Json::Arr(w.delivered_by.iter().map(|&v| Json::from(v as f64)).collect())));
        items.push(("where", Json::Arr((0..w.n).map(|i| Json::from(w.area_at(w.x[i], w.y[i]).map_or(0.0, |k| (k + 1) as f64))).collect())));
    }
    if let Some(e) = &w.sc.energy {
        // each robot's battery (a fraction of the capacity), whether it observes, is docked, is dead
        let flag = |b: bool| Json::from(if b { 1.0 } else { 0.0 });
        items.push(("bat", Json::Arr(w.battery.iter().map(|&b| round(b / e.capacity, 2)).collect())));
        items.push(("obs", Json::Arr((0..w.n).map(|i| flag(w.observing(i))).collect())));
        items.push(("dock", Json::Arr(w.docked.iter().map(|&b| flag(b)).collect())));
        items.push(("dead", Json::Arr(w.dead.iter().map(|&b| flag(b)).collect())));
    }
    obj(items)
}

fn trace_json(w: &mut World, meters: &[Meter], out: &Outcome, frames: Vec<Json>) -> Json {
    let sc = w.sc;
    let areas = Json::Arr(
        sc.areas
            .iter()
            .map(|a| {
                let k = sc.areas.iter().position(|b| std::ptr::eq(a, b)).unwrap_or(0);
                let kind = ["", "source", "nest"][a.kind as usize];
                let mut o = vec![
                    ("id".to_string(), a.id.into()),
                    ("value".to_string(), round(w.values[k], 3)),
                    ("kind".to_string(), kind.into()),
                ];
                if let Json::Obj(items) = a.shape.to_json() {
                    let (ox, oy) = w.area_off.get(k).copied().unwrap_or((0.0, 0.0));
                    for (key, val) in items {
                        // a circle placed at random in this run: its centre where it is
                        match (key.as_str(), &val) {
                            ("circle", Json::Arr(c)) if c.len() == 3 => {
                                let f = |j: usize| c[j].as_f64().unwrap_or(0.0);
                                o.push((key, Json::Arr(vec![round(f(0) + ox, 4), round(f(1) + oy, 4), round(f(2), 4)])));
                            }
                            _ => o.push((key, val)),
                        }
                    }
                }
                if let Some(g) = w.growth.get(k).filter(|_| !w.stock[k].is_nan()) {
                    o.push(("growth".to_string(), round(*g, 5)));
                }
                Json::Obj(o)
            })
            .collect(),
    );
    // the lamp where it stands in this run
    let light = match (&sc.light, w.lamp) {
        (Some(l), Some((gx, gy))) => {
            let mut items = vec![("x", gx.into()), ("y", gy.into()), ("falloff", l.falloff.into()), ("shadows", l.shadows.into())];
            if w.lamps.len() > 1 {
                // every lamp of the run (x, y, intensity)
                items.push(("lamps", Json::Arr(w.lamps.iter().map(|&(x, y, it)| Json::Arr(vec![x.into(), y.into(), it.into()])).collect())));
            }
            obj(items)
        }
        _ => Json::Null,
    };
    // the scalar fields of this run: background and bumps [x, y, height, width], as they were at the start
    let bumps_json = |bumps: &Vec<(f64, f64, f64, f64)>| Json::Arr(bumps.iter().map(|&(x, y, h, wd)| Json::Arr(vec![x.into(), y.into(), h.into(), wd.into()])).collect());
    let fields = Json::Arr(
        w.fields_start
            .as_ref()
            .unwrap_or(&w.field_bumps)
            .iter()
            .map(|(base, bumps)| {
                obj(vec![
                    ("base", (*base).into()),
                    ("bumps", bumps_json(bumps)),
                ])
            })
            .collect(),
    );
    // the events of this run: [field, start, end, x, y, height, width, interesting]
    let events = Json::Arr(
        w.events
            .iter()
            .map(|&(k, t0, t1, x, y, h, wd, i)| Json::Arr(vec![(k as f64).into(), t0.into(), t1.into(), x.into(), y.into(), h.into(), wd.into(), i.into()]))
            .collect(),
    );
    let machines = Json::Arr(
        w.ctrl
            .machines
            .iter()
            .map(|m| {
                obj(vec![
                    ("name", m.name.as_str().into()),
                    ("states", Json::Arr(m.states.iter().map(|s| Json::from(s.name.as_str())).collect())),
                ])
            })
            .collect(),
    );
    let measures = Json::Arr(
        meters
            .iter()
            .zip(out.values.iter().zip(out.passed.iter()))
            .map(|(m, (v, p))| {
                let mut d = m.describe();
                if let Json::Obj(items) = &mut d {
                    items.push(("value".into(), round(*v, 4)));
                    items.push(("passed".into(), (*p).into()));
                }
                d
            })
            .collect(),
    );
    let mut items = vec![
        ("scenario", sc.name.as_str().into()),
        ("description", sc.description.as_str().into()),
        ("seed", out.seed.into()),
        ("duration", sc.duration.into()),
        ("arena", sc.arena.to_json()),
        ("areas", areas),
        ("light", light),
        ("fields", fields),
        ("events", events),
        ("robot_radius", sc.robot_radius.into()),
        ("nb_range", sc.nb_range.into()),
        ("msg_range", sc.messages.as_ref().map_or(Json::Null, |m| m.range.into())),
        ("types", Json::Arr(w.typ.iter().map(|&t| Json::from(t)).collect())),
        ("machines", machines),
        ("variables", Json::Arr(w.ctrl.var_names.iter().map(|v| Json::from(v.as_str())).collect())),
        ("measures", measures),
        ("success", out.success.into()),
        ("deliveries", w.deliveries.len().into()),
        ("frames", Json::Arr(frames)),
    ];
    if let Some(j) = w.placement_index {
        items.push(("initial_region", sc.placements[j].to_json()));
    }
    if let Some(s) = &sc.source_schedule {
        let ids = |a: &[f64]| Json::Arr(a.iter().map(|&id| id.into()).collect());
        items.push(("source_schedule", obj(vec![
            ("time", w.source_change.into()), ("before", ids(&s.before)), ("after", ids(&s.after)),
        ])));
    }
    if sc.front_ground_sensor {
        items.push(("ground_sensor", "front".into()));
    }
    if sc.automatic_transfer {
        items.push(("automatic_transfer", Json::Bool(true)));
    }
    if sc.inject.is_some() {
        // each message put into a robot, [time, robot], for analyses and the replay's timeline
        items.push(("injections", Json::Arr(w.injections.iter().map(|&(t, i)| Json::Arr(vec![round(t, 2), (i as f64).into()])).collect())));
    }
    if let Some(l) = &sc.load {
        // the load's size, for the replay pages; its place is in each frame
        items.push(("load", obj(vec![("radius", l.radius.into()), ("weight", l.weight.into()), ("range", l.range.into())])));
    }
    if let (Some(field), Some(cfg)) = (&w.pheromone, &sc.pheromone) {
        if let (Some(d), Some(log)) = (&cfg.drops, w.drop_trace.take()) {
            items.push(("drops", obj(vec![
                ("sigma", d.sigma.into()), ("gain", d.gain.into()),
                ("radius", d.radius.into()), ("half_life", d.half_life.into()), ("saturation", cfg.saturation.into()),
                ("visibility", d.visibility.name().into()),
                ("events", Json::Arr(log)),
            ])));
        }
        if let (Some(t), Some(placement)) = (&cfg.trail, &field.placement) {
            items.push(("trail", placement.describe(t, cfg.saturation)));
        }
    }
    if sc.fields.iter().any(|f| f.change.is_some()) {
        // each change of a map: [field (0 for field1, as in events), time, the field's bumps from then on]
        let changes = w.field_changes.iter().map(|(k, t, b)| Json::Arr(vec![(*k as f64).into(), round(*t, 2), bumps_json(b)])).collect();
        items.push(("field_changes", Json::Arr(changes)));
    }
    if sc.energy.is_some() {
        // the dock pads of this run: [x, y, radius] (none without docks)
        let r = sc.docks.as_ref().map_or(0.0, |d| d.radius);
        items.push(("docks", Json::Arr(w.pads.iter().map(|&(x, y)| Json::Arr(vec![round(x, 3), round(y, 3), r.into()])).collect())));
    }
    obj(items)
}

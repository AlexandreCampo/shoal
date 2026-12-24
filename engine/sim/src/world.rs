//! The world: robots as discs with differential drive, moving kinematically.
//!
//! Each tick: every robot senses the world as it stands at the start of the
//! tick (neighbours' LEDs and messages as they were at the end of the previous
//! tick), then runs its controller; then all robots move, and overlaps are
//! removed by pushing discs apart. There are no forces.

use crate::controller::{Controller, Mind};
use crate::expr::{wrap_angle, NbRec, Senses, N_ACTS};
use crate::grid::Grid;
use crate::rng::Rng;
use crate::scenario::{Noise, RandomBumps, Scenario, Shape};
use std::f64::consts::PI;

pub struct World<'a> {
    pub sc: &'a Scenario,
    pub ctrl: &'a Controller,
    pub pheromone: Option<crate::pheromone::Field<'a>>,
    /// Optional deposit log for the replay, only allocated when tracing.
    pub drop_trace: Option<Vec<crate::json::Json>>,
    pub placement_index: Option<usize>,
    pub source_change: f64,
    /// Optional per-load response to marks left by other robots. No input to the controller.
    pub responses: Option<Box<[crate::pheromone::Response; 2]>>,
    pub noise: Noise,
    pub n: usize,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub th: Vec<f64>,
    pub typ: Vec<f64>,
    /// Each robot's own clock is the time since the start plus this offset:
    /// robots share no clock.
    pub clock0: Vec<f64>,
    pub minds: Vec<Mind>,
    pub t: f64,
    pub tick: u64,
    pub collisions: u64,
    /// Controller restarts caused by `forget_off_site`.
    pub resets: u64,
    /// The value of each area in this run (see `randomize_values`).
    pub values: Vec<f64>,
    /// The area index of the source of the item each robot carries, or -1.
    pub carrying: Vec<i32>,
    /// Items delivered to a nest: (time, source area index, value).
    pub deliveries: Vec<(f64, usize, f64)>,
    /// Per area, the stock (NaN where there is none), its growth rate (per second), and the area's shift from
    /// where the scenario puts it (random placement)
    pub stock: Vec<f64>,
    pub growth: Vec<f64>,
    pub area_off: Vec<(f64, f64)>,
    /// the summed maximum sustainable yields of the stocks (items per second)
    pub stock_msy: f64,
    /// items picked on each area, and delivered from each area (counts)
    pub picks_by: Vec<u64>,
    pub delivered_by: Vec<u64>,
    pub delivered_value: f64,
    pub picks: u64,
    /// The highest LED value each robot showed since the last trace frame.
    pub led_peak: Vec<f64>,
    /// With local messages: the message of largest magnitude each robot sent since the last trace frame (sign
    /// kept, as the trace writes it; 0 if none), so that a one-tick relay shows in traces recorded once a
    /// second.
    pub radio_peak: Vec<f64>,
    /// The objects lying on the floor.
    pub obj_x: Vec<f64>,
    pub obj_y: Vec<f64>,
    /// Whether each robot holds an object in its gripper.
    pub holds: Vec<bool>,
    /// When the needs of the task areas are exchanged in this run (see
    /// `demand`); with a schedule, the time of its first change.
    pub change_time: f64,
    /// When the areas' values are dealt again (`randomize_values.again`; infinite without), and whether it was done.
    pub redeal_time: f64,
    redealt: bool,
    redeal_rng: Option<Rng>,
    /// With a demand schedule: the time of each of its changes in this run.
    pub schedule_times: Vec<f64>,
    /// When each robot fails (see `faults`; infinite for those that never do),
    /// and whether it has.
    pub fail_time: Vec<f64>,
    pub failed: Vec<bool>,
    /// With faults of kind "stuck": the value at which each robot's reading of
    /// each field sticks once it has failed (empty otherwise).
    pub stuck_value: Vec<[f64; 4]>,
    /// Each robot's error in reading area values, in units of an area's `bias` (empty when no area has one).
    pub value_bias: Vec<f64>,
    /// Where the centre of the load is (see `load`), and the net push on it
    /// at the last tick.
    pub load: Option<(f64, f64)>,
    pub load_push: f64,
    /// Where the scenario's lamp stands in this run (see the light's `placement`).
    pub lamp: Option<(f64, f64)>,
    /// Every lamp of this run (x, y, intensity), the first being `lamp` (a choice between lights).
    pub lamps: Vec<(f64, f64, f64)>,
    /// The scalar fields of this run: background and bumps (x, y, height, width).
    pub field_bumps: Vec<(f64, Vec<(f64, f64, f64, f64)>)>,
    /// With fields that change: the maps at the start, and each change made
    /// (field, time, the field's bumps from then on).
    pub fields_start: Option<Vec<(f64, Vec<(f64, f64, f64, f64)>)>>,
    pub field_changes: Vec<(usize, f64, Vec<(f64, f64, f64, f64)>)>,
    /// The changes still to come (field, time, new random bumps), and where
    /// each field's random bumps lie in its list (first, how many).
    field_plan: Vec<Option<(usize, f64, Vec<(f64, f64, f64, f64)>)>>,
    field_random: Vec<(usize, usize)>,
    /// The events of this run, drawn at the start: (field, start, end, x, y, height, width, interesting).
    pub events: Vec<(usize, f64, f64, f64, f64, f64, f64, bool)>,
    /// Energy (see `energy` in the scenario): each robot's charge (units;
    /// empty without energy), whether it is dead, and whether it is docked.
    pub battery: Vec<f64>,
    pub dead: Vec<bool>,
    pub docked: Vec<bool>,
    /// The centres of the dock pads of this run (see `docks`), whether each
    /// holds a docked robot, and the pad of each docked robot.
    pub pads: Vec<(f64, f64)>,
    pad_busy: Vec<bool>,
    pad_of: Vec<usize>,
    /// The actuators of each docked robot when it docked, given back when it
    /// is released.
    saved_acts: Vec<[f64; N_ACTS]>,
    load_sense: bool,
    fields_sense: bool,
    obj_sense: bool,
    /// Draws of the features added after the generators above: the time of
    /// change of the demands, the objects and their sensing.
    rng_more: Rng,
    rng_noise: Rng,
    odo: Vec<(f64, f64)>,
    th_last: Vec<f64>,
    th_sent: Vec<f64>,
    rng_world: Rng,
    skip_p: Vec<f64>,
    cycles: Vec<u64>,
    gripper: bool,
    nb_headings: bool,
    granted: u32,
    off_site: Vec<f64>,
    forgot: Vec<bool>,
    grid: Grid,
    rng_sense: Rng,
    rng_ctrl: Rng,
    rng_phys: Rng,
    /// Each robot's constant relative difference between its wheels, right minus left.
    wheel_bias: Vec<f64>,
    /// Where each robot stood before it moved this tick (kept only with friction between robots).
    before: Vec<(f64, f64)>,
    msg_prev: Vec<f64>,
    led_prev: Vec<f64>,
    /// local messages (scenario section "messages"): what each robot sent at the end of the previous tick, None if
    /// nothing; and their own random stream (losses, noise), so that every other draw stays as it was
    pub radio_prev: Vec<Option<f64>>,
    /// The board (messages.board): what each of a robot's 8 emitters sent at the end of the previous tick (0:
    /// silence)
    pub rab_prev: Vec<[f64; 8]>,
    /// The largest value each robot received at its last sensing (0 when none)
    pub radio_heard: Vec<f64>,
    /// Scenario section "inject": each message put into a robot, (time, robot), and the next one
    pub injections: Vec<(f64, usize)>,
    inject_next: f64,
    inject_left: u32,
    inject_src: usize,
    rng_inject: Rng,
    /// Scenario section "clock": the trial's rate and each robot's signal over time
    pub clock_plan: Option<ClockPlan>,
    rng_radio: Rng,
    /// The bearing noise of the LEDs seen (scenario section "leds"), a stream of its own
    rng_leds: Rng,
    nbs: Vec<NbRec>,
    nb_msgs: Vec<f64>,
    order: Vec<usize>,
    pairs: Vec<(u32, u32)>,
    wmax: f64,
}

impl<'a> World<'a> {
    pub fn new(sc: &'a Scenario, ctrl: &'a Controller, noise: Noise, seed: u64) -> Result<World<'a>, String> {
        // a compiled controller with code modules: their programs checked against the senses this scenario
        // gives, as a hand-written controller is when it is read
        for p in ctrl.policy.iter().chain(ctrl.imitation.as_ref().and_then(|im| im.policy.as_ref())) {
            p.check(&sc.groups())?;
        }
        let mut root = Rng::new(seed);
        let mut rng_place = root.fork();
        let rng_sense = root.fork();
        let rng_ctrl = root.fork();
        let rng_phys = root.fork();
        let mut rng_world = root.fork();
        let mut rng_more = root.fork();
        // the `noise` sense: a stream of its own, not forked from the root, so that every other draw stays
        // as it was
        let rng_noise = Rng::new(seed ^ 0x6e6f_6973_6500_0001);
        // Its own stream, so that a run without bias stays identical to earlier ones.
        let wheel_bias = {
            let mut r = Rng::new(seed ^ 0x7768_6565_6c73_0009);
            (0..sc.n).map(|_| noise.wheel_bias * r.normal()).collect()
        };
        // energy and docks draw from a stream of their own, forked after the others and only when the
        // scenario has energy: every other draw stays as it was
        let mut rng_energy = if sc.energy.is_some() { Some(root.fork()) } else { None };
        // the times of a demand schedule likewise, from a stream forked last and only when there is one
        let schedule_times: Vec<f64> = match &sc.demand {
            Some(d) if !d.schedule.is_empty() => {
                let mut rg = root.fork();
                d.schedule.iter().map(|((lo, hi), _)| rg.range(*lo, *hi)).collect()
            }
            _ => Vec::new(),
        };
        // the value at which each robot's field readings stick if it fails (faults of kind "stuck"),
        // from a stream forked last and only for those faults
        // (one value for all its fields, or with `per_field` one for each field)
        let stuck_value: Vec<[f64; 4]> = match sc.faults.as_ref().and_then(|f| f.stuck.map(|s| (s, f.per_field))) {
            Some(((lo, hi), per_field)) => {
                let mut rg = root.fork();
                (0..sc.n)
                    .map(|_| {
                        if per_field {
                            [rg.range(lo, hi), rg.range(lo, hi), rg.range(lo, hi), rg.range(lo, hi)]
                        } else {
                            [rg.range(lo, hi); 4]
                        }
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        // the changes of the maps (fields with `change`): for each, its time and its new random bumps,
        // from a stream forked last and only when some field changes
        let mut field_plan: Vec<Option<(usize, f64, Vec<(f64, f64, f64, f64)>)>> = Vec::new();
        if sc.fields.iter().any(|f| f.change.is_some()) {
            let mut rg = root.fork();
            for (k, f) in sc.fields.iter().enumerate() {
                if let (Some((lo, hi)), Some(rb)) = (f.change, &f.random) {
                    let t = rg.range(lo, hi);
                    field_plan.push(Some((k, t, draw_bumps(rb, &mut rg))));
                }
            }
        }
        // each robot's bias in reading area values (areas with `bias`), from a stream forked last and only then
        let value_bias: Vec<f64> = if sc.areas.iter().any(|a| a.bias > 0.0) {
            let mut rg = root.fork();
            (0..sc.n).map(|_| rg.normal()).collect()
        } else {
            Vec::new()
        };
        // the time the values are dealt again, and the stream that deals them, forked after all others and only then
        let (redeal_time, redeal_rng) = match sc.redeal {
            Some((lo, hi)) => {
                let mut rg = root.fork();
                (rg.range(lo, hi), Some(rg))
            }
            None => (f64::INFINITY, None),
        };
        let mut values: Vec<f64> = sc.areas.iter().map(|a| a.value).collect();
        // stocks and random placement, from streams of their own (not forked from the root)
        let na = sc.areas.len();
        let (mut stock, mut growth, mut stock_msy) = (vec![f64::NAN; na], vec![0.0; na], 0.0);
        if let Some(st) = &sc.stocks {
            let mut rs = Rng::new(seed ^ 0x5707_c500_0000_0002);
            for k in 0..na {
                if st.areas.contains(&sc.areas[k].id) {
                    stock[k] = st.capacity * st.start;
                    growth[k] = rs.range(st.growth.0, st.growth.1);
                    stock_msy += growth[k] * st.capacity / 4.0;
                    values[k] = st.start;
                }
            }
        }
        if let Some((ids, lo, hi)) = &sc.randomize_values {
            let idx: Vec<usize> = (0..sc.areas.len()).filter(|&k| ids.contains(&sc.areas[k].id)).collect();
            let mut vals: Vec<f64> = idx.iter().map(|&k| values[k]).collect();
            for i in (1..vals.len()).rev() {
                let j = rng_world.below((i + 1) as u32) as usize;
                vals.swap(i, j);
            }
            let f = rng_world.range(*lo, *hi);
            for (k, v) in idx.iter().zip(vals) {
                values[*k] = v * f;
            }
        }
        let n = sc.n;
        let skip_p: Vec<f64> = (0..n).map(|_| if sc.clock_skew > 0.0 { rng_world.range(0.0, sc.clock_skew) } else { 0.0 }).collect();
        let r = sc.robot_radius;
        let change_time = match &sc.demand {
            Some(d) if d.change.0.is_finite() => rng_more.range(d.change.0, d.change.1),
            _ => schedule_times.first().copied().unwrap_or(f64::INFINITY),
        };
        let (mut obj_x, mut obj_y) = (Vec::new(), Vec::new());
        if let Some(o) = &sc.objects {
            let region = o.placement.clone().unwrap_or_else(|| sc.arena.clone());
            let mut tries = 0;
            while obj_x.len() < o.n {
                tries += 1;
                if tries > 200_000 {
                    return Err(format!("cannot place {} objects in the arena", o.n));
                }
                let (px, py) = region.sample(&mut rng_more, r);
                if inside_arena(&sc.arena, px, py, r) {
                    obj_x.push(px);
                    obj_y.push(py);
                }
            }
        }
        let mut fail_time = vec![f64::INFINITY; n];
        if let Some(f) = &sc.faults {
            // the first robots of a random order fail, each at its own time
            let mut who: Vec<usize> = (0..n).collect();
            for k in 0..f.n.min(n) {
                let j = k + rng_more.below((n - k) as u32) as usize;
                who.swap(k, j);
                fail_time[who[k]] = rng_more.range(f.time.0, f.time.1);
            }
        }
        let mut lamp = sc.light.as_ref().map(|l| match &l.placement {
            Some(region) => region.sample(&mut rng_more, 0.0),
            None => (l.x, l.y),
        });
        let load = match &sc.load {
            None => None,
            Some(l) => Some(match &l.placement {
                Some(region) => {
                    // a point of the region, far enough from the lamp; when the lamp is drawn too,
                    // the two are drawn again together until they are far enough apart
                    let mut tries = 0;
                    loop {
                        tries += 1;
                        if tries > 100_000 {
                            return Err("cannot place the load in its region at 'min_from_goal' from the light".into());
                        }
                        let (lx, ly) = region.sample(&mut rng_more, 0.0);
                        let far = lamp.map_or(true, |(gx, gy)| (lx - gx).powi(2) + (ly - gy).powi(2) >= l.min_from_goal * l.min_from_goal);
                        if far && inside_arena(&sc.arena, lx, ly, l.radius) {
                            break (lx, ly);
                        }
                        if let Some(Some(lamp_region)) = sc.light.as_ref().map(|g| g.placement.as_ref()) {
                            lamp = Some(lamp_region.sample(&mut rng_more, 0.0));
                        }
                    }
                }
                None => {
                    // a point drawn uniformly within `spread` of the load's place
                    let a = rng_more.range(-PI, PI);
                    let d = l.spread * rng_more.f64().sqrt();
                    let (mut lx, mut ly) = (l.x + d * a.cos(), l.y + d * a.sin());
                    clamp_inside(&sc.arena, &mut lx, &mut ly, l.radius);
                    (lx, ly)
                }
            }),
        };
        // further lamps, and all the lamps turned by one random angle; from a stream of their own
        let mut lamps: Vec<(f64, f64, f64)> = Vec::new();
        if let (Some(l), Some((gx, gy))) = (&sc.light, lamp) {
            lamps.push((gx, gy, l.intensity));
            if !l.also.is_empty() || l.turn {
                let mut rl = Rng::new(seed ^ 0x6c61_6d70_7300_0005);
                for (x, y, pl, it) in &l.also {
                    let (ax, ay) = match pl {
                        Some(region) => region.sample(&mut rl, 0.0),
                        None => (*x, *y),
                    };
                    lamps.push((ax, ay, *it));
                }
                if l.turn {
                    let (cx, cy) = match sc.arena {
                        Shape::Circle(cx, cy, _) | Shape::Ring(cx, cy, _, _) => (cx, cy),
                        _ => (0.0, 0.0),
                    };
                    let a = rl.range(-PI, PI);
                    for p in lamps.iter_mut() {
                        let (dx, dy) = (p.0 - cx, p.1 - cy);
                        *p = (cx + dx * a.cos() - dy * a.sin(), cy + dx * a.sin() + dy * a.cos(), p.2);
                    }
                    lamp = Some((lamps[0].0, lamps[0].1));
                }
            }
        }
        // areas centred on the lamp, and areas placed at random (around the arena's centre or the lamp: one
        // random rotation of their layout, each at a distance drawn between the bounds, inside the arena);
        // from streams of their own
        let mut area_off = vec![(0.0, 0.0); na];
        let (lgx, lgy) = lamp.unwrap_or((0.0, 0.0));
        for k in 0..na {
            if let (true, Shape::Circle(cx, cy, _)) = (sc.areas[k].at_light, &sc.areas[k].shape) {
                area_off[k] = (lgx - cx, lgy - cy);
            }
        }
        if let Some((ids, r0, r1)) = &sc.place_areas {
            let mut rp = Rng::new(seed ^ 0x91ac_e500_0000_0003);
            let rot = rp.range(0.0, 2.0 * std::f64::consts::PI);
            let (ox, oy) = if sc.place_around_light { (lgx, lgy) } else { (0.0, 0.0) };
            for k in 0..na {
                if let (true, Shape::Circle(cx, cy, cr)) = (ids.contains(&sc.areas[k].id), &sc.areas[k].shape) {
                    let base = cy.atan2(*cx) + rot;
                    let mut tries = 0;
                    let (px, py) = loop {
                        // the area's angle (with a little jitter when it must be drawn again) and a distance
                        let ang = base + if tries > 0 { rp.range(-0.3, 0.3) } else { 0.0 };
                        let rad = rp.range(*r0, *r1);
                        let (px, py) = (ox + rad * ang.cos(), oy + rad * ang.sin());
                        tries += 1;
                        if inside_arena(&sc.arena, px, py, cr + sc.place_margin) || tries > 200 {
                            break (px, py);
                        }
                    };
                    area_off[k] = (px - cx, py - cy);
                }
            }
        }
        // Independent streams keep same-seed initial positions identical across source schedules.
        let placement_index = (!sc.placements.is_empty()).then(|| {
            Rng::new(seed ^ 0x726567696f6e).below(sc.placements.len() as u32) as usize
        });
        let region = placement_index.map(|j| &sc.placements[j]).or(sc.placement.as_ref()).unwrap_or(&sc.arena);
        let source_change = sc.source_schedule.as_ref().map_or(f64::INFINITY, |s| {
            let time = Rng::new(seed ^ 0x737769746368).range(s.fraction.0, s.fraction.1) * sc.duration;
            (time / sc.dt).ceil() * sc.dt
        });
        let mut x: Vec<f64> = Vec::with_capacity(n);
        let mut y: Vec<f64> = Vec::with_capacity(n);
        let mut tries = 0;
        while x.len() < n {
            tries += 1;
            if tries > 200_000 {
                return Err(format!("cannot place {} robots without overlap in the placement region", n));
            }
            let (px, py) = region.sample(&mut rng_place, r);
            if !inside_arena(&sc.arena, px, py, r) {
                continue;
            }
            if let (Some((lx, ly)), Some(l)) = (load, &sc.load) {
                if (px - lx).powi(2) + (py - ly).powi(2) < (l.radius + r + 0.002).powi(2) {
                    continue; // no robot starts inside the load
                }
            }
            let gap = sc.spacing.unwrap_or(2.0 * r + 0.002);
            let ok = (0..x.len()).all(|j| (x[j] - px).powi(2) + (y[j] - py).powi(2) >= gap * gap);
            if ok {
                x.push(px);
                y.push(py);
            }
        }
        let th: Vec<f64> = (0..n).map(|_| rng_place.range(-PI, PI)).collect();
        let clock0: Vec<f64> = (0..n).map(|_| rng_place.range(0.0, 1000.0)).collect();
        // types: the first round(f_k n) robots of a random order get type k
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng_place.below((i + 1) as u32) as usize;
            perm.swap(i, j);
        }
        let mut typ = vec![0.0; n];
        let total: f64 = sc.types.iter().sum();
        let mut k0 = 0usize;
        let mut acc = 0.0;
        for (k, f) in sc.types.iter().enumerate() {
            acc += f / total;
            let k1 = ((acc * n as f64).round() as usize).min(n);
            for &i in &perm[k0..k1] {
                typ[i] = k as f64;
            }
            k0 = k1;
        }
        // the scalar fields: fixed bumps, and those drawn for this run (after every other draw)
        let mut field_bumps = Vec::new();
        let mut field_random = Vec::new();
        for f in &sc.fields {
            let mut bumps = f.bumps.clone();
            if let Some(rb) = &f.random {
                let k = if rb.n.1 > rb.n.0 { rb.n.0 + rng_more.below((rb.n.1 - rb.n.0 + 1) as u32) as usize } else { rb.n.0 };
                for _ in 0..k {
                    let (bx, by) = rb.placement.sample(&mut rng_more, 0.0);
                    bumps.push((bx, by, rng_more.range(rb.h.0, rb.h.1), rng_more.range(rb.w.0, rb.w.1)));
                }
            }
            // where the random bumps lie in the list (a change replaces them)
            field_random.push((f.bumps.len(), bumps.len() - f.bumps.len()));
            field_bumps.push((f.base, bumps));
        }
        // the events of the run: for each kind, a Poisson process over the whole duration
        let mut events = Vec::new();
        for (k, f) in sc.fields.iter().enumerate() {
            for ev in &f.events {
                if ev.rate <= 0.0 {
                    continue;
                }
                let mut t = 0.0;
                loop {
                    t += -(1.0 - rng_more.f64()).ln() / ev.rate;
                    if t >= sc.duration {
                        break;
                    }
                    let (ex, ey) = ev.placement.sample(&mut rng_more, 0.0);
                    let h = rng_more.range(ev.h.0, ev.h.1);
                    let wd = rng_more.range(ev.w.0, ev.w.1);
                    let d = rng_more.range(ev.duration.0, ev.duration.1);
                    events.push((k, t, t + d, ex, ey, h, wd, ev.interesting));
                }
            }
        }
        // the batteries' charge at the start, and the dock pads of the run (with their beacons)
        let mut battery = Vec::new();
        let mut pads: Vec<(f64, f64)> = Vec::new();
        if let (Some(e), Some(rg)) = (&sc.energy, rng_energy.as_mut()) {
            battery = (0..n).map(|_| e.capacity * rg.range(e.start.0, e.start.1)).collect();
            if let Some(d) = &sc.docks {
                let region = d.placement.clone().unwrap_or_else(|| sc.arena.clone());
                let mut tries = 0;
                // centres at least `spacing` apart, and the pads not overlapping
                let apart_by = d.spacing.max(2.0 * d.radius);
                if d.at_light {
                    pads.push(lamp.ok_or("docks.at_light: the scenario has no lamp")?);
                }
                while pads.len() < d.n {
                    tries += 1;
                    if tries > 200_000 {
                        return Err(format!(
                            "the docks do not fit: cannot place {} pads of radius {} at least {} m apart in their region and the arena",
                            d.n, d.radius, apart_by
                        ));
                    }
                    let (px, py) = region.sample(rg, d.radius);
                    let apart = pads.iter().all(|&(qx, qy)| (qx - px).powi(2) + (qy - py).powi(2) >= apart_by * apart_by);
                    if apart && inside_arena(&sc.arena, px, py, d.radius) {
                        pads.push((px, py));
                    }
                }
                if let Some((k, h, wd)) = d.beacon {
                    for &(px, py) in &pads {
                        field_bumps[k].1.push((px, py, h, wd));
                    }
                }
            }
        }
        // the maps at the start, kept for the trace when they change during the run
        let fields_start = if field_plan.is_empty() { None } else { Some(field_bumps.clone()) };
        let pad_busy = vec![false; pads.len()];
        let half = sc.arena.half_extent() + 0.5;
        let cell = sc.nb_range.max(2.0 * r + sc.prox_range).max(0.05);
        let nf = ctrl.msg_names.len();
        Ok(World {
            placement_index,
            source_change,
            sc,
            ctrl,
            noise,
            n,
            x,
            y,
            th,
            typ,
            clock0,
            minds: (0..n).map(|_| ctrl.new_mind()).collect(),
            t: 0.0,
            tick: 0,
            collisions: 0,
            resets: 0,
            values,
            carrying: vec![-1; n],
            deliveries: Vec::new(),
            stock,
            growth,
            area_off,
            stock_msy,
            picks_by: vec![0; sc.areas.len()],
            delivered_by: vec![0; sc.areas.len()],
            delivered_value: 0.,
            picks: 0,
            led_peak: vec![0.0; n],
            radio_peak: vec![0.0; n],
            obj_x,
            obj_y,
            holds: vec![false; n],
            change_time,
            redeal_time,
            redealt: false,
            redeal_rng,
            schedule_times,
            fail_time,
            failed: vec![false; n],
            stuck_value,
            value_bias,
            load,
            load_push: 0.0,
            lamp,
            lamps,
            drop_trace: None,
            responses: sc.pheromone.as_ref().and_then(|p| p.drops.as_ref())
                .filter(|d| d.visibility == crate::pheromone::Visibility::Audit)
                .map(|_| Box::default()),
            pheromone: sc.pheromone.as_ref().map(|p| crate::pheromone::Field::new(p, &sc.arena, sc.dt, seed, sc.robot_radius, n)).transpose()?,
            fields_sense: !sc.fields.is_empty() && sc.senses.iter().any(|g| g == "fields"),
            field_bumps,
            fields_start,
            field_changes: Vec::new(),
            field_plan,
            field_random,
            events,
            battery,
            dead: vec![false; n],
            docked: vec![false; n],
            pads,
            pad_busy,
            pad_of: vec![usize::MAX; n],
            saved_acts: vec![[0.0; N_ACTS]; n],
            load_sense: sc.load.is_some() && sc.senses.iter().any(|g| g == "load"),
            obj_sense: sc.objects.is_some() && sc.senses.iter().any(|g| g == "objects"),
            rng_more,
            rng_noise,
            odo: vec![(0.0, 0.0); n],
            th_last: Vec::new(),
            th_sent: Vec::new(),
            rng_world,
            skip_p,
            cycles: vec![0; n],
            gripper: sc.senses.iter().any(|g| g == "gripper"),
            nb_headings: sc.senses.iter().any(|g| g == "neighbour_headings"),
            granted: crate::net::granted_mask(&sc.senses),
            off_site: vec![0.0; n],
            forgot: vec![false; n],
            grid: Grid::new(half, cell),
            rng_sense,
            rng_ctrl,
            rng_phys,
            wheel_bias,
            before: Vec::new(),
            msg_prev: vec![0.0; n * nf],
            led_prev: vec![0.0; n],
            radio_prev: vec![None; n],
            rab_prev: vec![[0.0; 8]; n],
            radio_heard: vec![0.0; n],
            injections: Vec::new(),
            inject_next: sc.inject.as_ref().map_or(f64::INFINITY, |j| j.first),
            inject_left: 0,
            inject_src: 0,
            rng_inject: Rng::new(seed ^ 0x696e_6a65_6374_0007),
            clock_plan: sc.clock.as_ref().map(|c| ClockPlan::draw(c, n, sc.duration, &mut Rng::new(seed ^ 0x636c_6f63_6b00_0008))),
            rng_radio: Rng::new(seed ^ 0x7261_6469_6f00_0004),
            rng_leds: Rng::new(seed ^ 0x6c65_6473_0000_0006),
            nbs: Vec::new(),
            nb_msgs: Vec::new(),
            order: Vec::new(),
            pairs: Vec::new(),
            wmax: sc.wmax(),
        })
    }

    fn snapshot(&mut self) {
        let nf = self.ctrl.msg_names.len();
        for i in 0..self.n {
            self.led_prev[i] = self.minds[i].acts[2];
            // a dead or docked robot broadcasts nothing: its neighbours read 0
            let silent = self.dead[i] || self.docked[i];
            for k in 0..nf {
                self.msg_prev[i * nf + k] = if silent { 0.0 } else { self.minds[i].msg[k] };
            }
            if let Some(m) = &self.sc.messages {
                if m.board {
                    // the board: each emitter's value, 0 being silence
                    self.rab_prev[i] = if silent || self.failed[i] && self.stuck_value.is_empty() {
                        [0.0; 8]
                    } else {
                        let mut e = self.ctrl.emitters(&self.minds[i]);
                        for x in e.iter_mut() {
                            *x = if *x == 0.0 { 0.0 } else if m.bits == 1 { if *x > 0.0 { 1.0 } else { -1.0 } } else { x.clamp(-1.0, 1.0) };
                        }
                        e
                    };
                } else {
                    self.radio_prev[i] = if silent || self.failed[i] && self.stuck_value.is_empty() {
                        None
                    } else {
                        self.ctrl.radio(&self.minds[i]).filter(|&v| !(m.silent_zero && v == 0.0))
                            .map(|v| if m.bits == 1 { if v > 0.0 { 1.0 } else { -1.0 } } else { v.clamp(-1.0, 1.0) })
                    };
                }
            }
        }
        // a message put into a robot drawn at random, in place of its own (scenario section "inject")
        if let Some(ij) = &self.sc.inject {
            if self.inject_left == 0 && self.t >= self.inject_next - 1e-9 {
                self.inject_src = self.rng_inject.below(self.n as u32) as usize;
                self.inject_left = ij.ticks;
                self.injections.push((self.t, self.inject_src));
                self.inject_next += if ij.every_hi > ij.every { self.rng_inject.range(ij.every, ij.every_hi) } else { ij.every };
            }
            if self.inject_left > 0 {
                self.radio_prev[self.inject_src] = Some(ij.value);
                if self.sc.messages.as_ref().map_or(false, |m| m.board) {
                    self.rab_prev[self.inject_src] = [ij.value; 8];
                }
                self.inject_left -= 1;
            }
        }
        self.grid.rebuild(&self.x, &self.y);
        if self.sc.heading_lag {
            // headings at the start of the previous tick, when the messages now delivered were set
            if self.th_last.is_empty() {
                self.th_last = self.th.clone();
            }
            self.th_sent.clone_from(&self.th_last);
            self.th_last.clone_from(&self.th);
        }
    }

    /// Initial values and initial states, from what each robot senses at t = 0.
    pub fn start(&mut self) {
        if self.sc.automatic_transfer {
            self.grip();
        }
        self.snapshot();
        for i in 0..self.n {
            let s = self.sense(i);
            let (nbs, msgs) = (std::mem::take(&mut self.nbs), std::mem::take(&mut self.nb_msgs));
            self.ctrl.start(&mut self.minds[i], &s, &nbs, &msgs, &mut self.rng_ctrl, self.th[i], &mut self.order);
            self.nbs = nbs;
            self.nb_msgs = msgs;
        }
    }

    /// Deal the values of the areas of `randomize_values` again among them, until another area has the highest.
    fn redeal(&mut self) {
        self.redealt = true;
        let ids = match &self.sc.randomize_values {
            Some((ids, _, _)) => ids.clone(),
            None => return,
        };
        let idx: Vec<usize> = (0..self.sc.areas.len()).filter(|&k| ids.contains(&self.sc.areas[k].id)).collect();
        let argmax = |v: &Vec<f64>| -> usize {
            let mut b = 0;
            for (j, &k) in idx.iter().enumerate() {
                if v[k] > v[idx[b]] {
                    b = j;
                }
            }
            b
        };
        let best = argmax(&self.values);
        let rg = self.redeal_rng.as_mut().expect("redeal stream");
        let vals: Vec<f64> = idx.iter().map(|&k| self.values[k]).collect();
        for _ in 0..1000 {
            let mut v = vals.clone();
            for i in (1..v.len()).rev() {
                let j = rg.below((i + 1) as u32) as usize;
                v.swap(i, j);
            }
            for (k, x) in idx.iter().zip(&v) {
                self.values[*k] = *x;
            }
            if idx.len() < 2 || argmax(&self.values) != best {
                break;
            }
        }
    }

    /// The area under (x, y), with the areas where this run placed them.
    pub fn area_at(&self, x: f64, y: f64) -> Option<usize> {
        self.sc.areas.iter().enumerate().position(|(k, a)| a.shape.contains(x - self.area_off[k].0, y - self.area_off[k].1))
    }

    pub fn step(&mut self) {
        if !self.redealt && self.t >= self.redeal_time {
            self.redeal();
        }
        if !self.field_plan.is_empty() {
            self.change_fields();
        }
        self.snapshot();
        let stuck = !self.stuck_value.is_empty();
        for i in 0..self.n {
            if self.failed[i] && !stuck {
                continue;
            }
            if !self.failed[i] && self.t >= self.fail_time[i] {
                self.failed[i] = true;
                if !stuck {
                    // a failure: the controller stops for good, the wheels stop, the LED stays as it is
                    self.minds[i].acts[0] = 0.0;
                    self.minds[i].acts[1] = 0.0;
                    continue;
                }
                // a stuck robot keeps working: only its field readings are wrong from now on
            }
            if self.dead[i] || self.docked[i] {
                continue; // a dead robot's controller no longer runs; a docked robot's is suspended
            }
            if self.skip_p[i] > 0.0 && self.rng_world.f64() < self.skip_p[i] {
                continue; // a missed control cycle: this robot's clock falls behind
            }
            let s = self.sense(i);
            self.cycles[i] += 1;
            let (nbs, msgs) = (std::mem::take(&mut self.nbs), std::mem::take(&mut self.nb_msgs));
            let mut restart = false;
            if let Some(limit) = self.sc.forget_off_site {
                if self.sc.area_at(self.x[i], self.y[i]).0 != 0.0 {
                    self.off_site[i] = 0.0;
                    self.forgot[i] = false;
                } else {
                    self.off_site[i] += self.sc.dt;
                    if self.off_site[i] > limit && !self.forgot[i] {
                        self.forgot[i] = true;
                        restart = true;
                    }
                }
            }
            if restart {
                self.resets += 1;
                self.minds[i] = self.ctrl.new_mind();
                self.ctrl.start(&mut self.minds[i], &s, &nbs, &msgs, &mut self.rng_ctrl, self.th[i], &mut self.order);
            } else {
                // On an audited tick replay the decision without peers' marks. Keep the
                // pose, load, sensor noise, controller memory and random draws identical.
                let mut alternative = None;
                if let Some(stats) = &mut self.responses {
                    let stat = &mut stats[(s.carrying > 0.) as usize];
                    stat.cycles += 1;
                    if s.pheromone > 0. {
                        stat.detections += 1;
                        let own = self.pheromone.as_ref().unwrap().own_reading(i, self.x[i], self.y[i], self.th[i]);
                        if own.0 == 0. {
                            stat.peer_required += 1;
                        }
                        if (own.0 - s.pheromone).abs() > 1e-8 || own.1 != s.pheromone_dir {
                            stat.signal_changed += 1;
                            let mut mind = self.minds[i].clone();
                            let mut senses = s.clone();
                            (senses.pheromone, senses.pheromone_dir) = own;
                            self.ctrl.step(&mut mind, &senses, &nbs, &msgs, &mut self.rng_ctrl.clone(), self.th[i], &mut self.order.clone());
                            alternative = Some((mind.acts[0], mind.acts[1], own.0 == 0.));
                        }
                    }
                }
                self.ctrl.step(&mut self.minds[i], &s, &nbs, &msgs, &mut self.rng_ctrl, self.th[i], &mut self.order);
                if let Some(stats) = &mut self.responses {
                    let stat = &mut stats[(s.carrying > 0.) as usize];
                    let a = &self.minds[i].acts;
                    if let Some((speed, turn, required)) = alternative {
                        let delta = a[1] - turn;
                        if (a[0] - speed).abs() > 1e-6 || delta.abs() > 1e-6 {
                            stat.motor_changed += 1;
                        }
                        // Direction is attributable when own marks alone are below threshold.
                        if required && s.pheromone_dir != 0. && delta.abs() > 1e-6 {
                            if delta * s.pheromone_dir > 0. { stat.toward += 1 } else { stat.away += 1 }
                        }
                    }
                    if a[6] > 0. {
                        stat.marked += 1;
                        stat.amount += a[6].min(self.sc.pheromone.as_ref().unwrap().saturation);
                    }
                }
            }
            self.nbs = nbs;
            self.nb_msgs = msgs;
        }
        // All controllers have sensed the same field. New deposits appear next tick.
        if let Some(field) = &mut self.pheromone {
            field.advance();
            if let Some(cfg) = self.sc.pheromone.as_ref().filter(|cfg| cfg.drops.is_some()) {
                for i in 0..self.n {
                    // Consume each pulse once, even if the robot skips its next cycle.
                    let command = std::mem::take(&mut self.minds[i].acts[6]);
                    let amount = (command * cfg.drops.as_ref().unwrap().gain).min(cfg.saturation);
                    if amount > 0.0 {
                        let (x, y) = (self.x[i], self.y[i]);
                        field.deposit(i, (x, y), amount);
                        if let Some(log) = &mut self.drop_trace {
                            use crate::json::{round, Json};
                            log.push(Json::Arr(vec![round(self.t + self.sc.dt, 6), round(x, 5), round(y, 5), round(amount, 6), i.into()]));
                        }
                    }
                }
            }
        }
        if self.sc.energy.is_some() {
            self.energy();
        }
        if self.gripper && !self.sc.automatic_transfer {
            self.grip();
        }
        if let Some(st) = &self.sc.stocks {
            // logistic regrowth of the stocks
            let dt = self.sc.dt;
            for k in 0..self.stock.len() {
                if !self.stock[k].is_nan() {
                    let s = self.stock[k];
                    self.stock[k] = (s + self.growth[k] * s * (1.0 - s / st.capacity) * dt).clamp(0.0, st.capacity);
                    self.values[k] = self.stock[k] / st.capacity;
                }
            }
        }
        if let Some(l) = &self.sc.leds {
            // an LED shows at most `colours` colours (with 1, any lit LED shows colour 1)
            let top = l.colours as f64;
            for i in 0..self.n {
                if self.minds[i].acts[2] > top {
                    self.minds[i].acts[2] = top;
                }
            }
        }
        for i in 0..self.n {
            if self.minds[i].acts[2] > self.led_peak[i] {
                self.led_peak[i] = self.minds[i].acts[2];
            }
        }
        if let Some(m) = &self.sc.messages {
            for i in 0..self.n {
                // with the board, the strongest of the emitters' values (what replays show)
                let sent = if m.board {
                    self.ctrl.emitters(&self.minds[i]).iter().copied().filter(|x| *x != 0.0).fold(None, |a: Option<f64>, x| match a {
                        Some(y) if y.abs() >= x.abs() => Some(y),
                        _ => Some(x),
                    })
                } else {
                    self.ctrl.radio(&self.minds[i])
                };
                if let Some(v) = sent {
                    let v = if m.bits == 1 { if v > 0.0 { 1.0 } else { -1.0 } } else { v.clamp(-1.0, 1.0) };
                    if v.abs() > self.radio_peak[i].abs() {
                        self.radio_peak[i] = v;
                    }
                }
            }
        }
        if self.load.is_some() {
            self.move_load();
        }
        if self.sc.friction > 0.0 {
            self.move_with_friction();
        } else {
            self.motion();
            self.resolve_collisions();
        }
        if self.sc.demand.is_some() {
            self.update_demand();
        }
        self.tick += 1;
        self.t = self.tick as f64 * self.sc.dt;
        // Transfer at the resolved pose, before scoring and before the next sensing cycle.
        if self.sc.automatic_transfer {
            self.grip();
        }
    }

    /// What robot i senses now; its neighbours go to `self.nbs` and their
    /// messages to `self.nb_msgs`.
    /// The value of field k (0-based) at a point, without noise and without
    /// its events: the fixed part.
    pub fn field_value(&self, k: usize, x: f64, y: f64) -> f64 {
        match self.field_bumps.get(k) {
            None => 0.0,
            Some((base, bumps)) => {
                base + bumps.iter().map(|&(bx, by, h, w)| h * (-((x - bx).powi(2) + (y - by).powi(2)) / (2.0 * w * w)).exp()).sum::<f64>()
            }
        }
    }

    /// The value of field k at a point now, its events included.
    pub fn field_now(&self, k: usize, x: f64, y: f64) -> f64 {
        self.field_value(k, x, y) + self.event_part(k, x, y)
    }

    /// Whether robot i observes now: observe = 1, alive and not docked
    /// (without energy in the scenario, every robot observes).
    pub fn observing(&self, i: usize) -> bool {
        self.minds[i].acts[4] != 0.0 && !self.dead[i] && !self.docked[i]
    }

    /// The maps whose time of change has come: their random bumps are replaced
    /// by those drawn for the change (given bumps and beacons stay).
    fn change_fields(&mut self) {
        for p in self.field_plan.iter_mut() {
            if !matches!(p, Some((_, t, _)) if self.t >= *t) {
                continue;
            }
            let (k, _, new) = p.take().unwrap();
            let (first, count) = self.field_random[k];
            self.field_bumps[k].1.splice(first..first + count, new.iter().copied());
            self.field_random[k] = (first, new.len());
            self.field_changes.push((k, self.t, self.field_bumps[k].1.clone()));
        }
    }

    /// Whether robot i has failed with a stuck fault: it works, but its field
    /// readings are wrong.
    pub fn stuck(&self, i: usize) -> bool {
        self.failed[i] && !self.stuck_value.is_empty()
    }

    /// The dock pad under a point, if any (pads do not overlap).
    pub fn pad_at(&self, x: f64, y: f64) -> Option<usize> {
        let r = self.sc.docks.as_ref().map_or(0.0, |d| d.radius);
        self.pads.iter().position(|&(px, py)| (x - px).powi(2) + (y - py).powi(2) <= r * r)
    }

    fn event_part(&self, k: usize, x: f64, y: f64) -> f64 {
        self.events
            .iter()
            .filter(|e| e.0 == k && self.t >= e.1 && self.t < e.2)
            .map(|&(_, _, _, ex, ey, h, w, _)| h * (-((x - ex).powi(2) + (y - ey).powi(2)) / (2.0 * w * w)).exp())
            .sum::<f64>()
    }

    /// The local messages robot i receives now (scenario section "messages"), read as net::MSG_SOURCES: from the
    /// robots within range whose message was sent at the end of the previous tick, unless another robot's disc
    /// crosses the line between the two centres (occlusion), each lost with the section's probability.
    pub fn receive(&mut self, i: usize) -> ([f64; crate::net::N_MSG], [f64; crate::net::N_RAB]) {
        if self.sc.messages.as_ref().map_or(false, |m| m.board) {
            return self.receive_board(i);
        }
        (self.receive_radio(i), [0.0; crate::net::N_RAB])
    }

    /// The board (scenario section "messages" with "board": true; see scenario::Messages::board), as robot i reads it
    /// now: for each of its 8 receivers (sector k centred on k x 45 degrees, counterclockwise from ahead), the strongest
    /// copy among those arriving there, sent at the end of the previous tick by the emitter of the sender that faces i,
    /// with intensity (2 r / d)^2 cos(e) cos(a), decoded above the sensitivity (2 r / range)^2 and unless another
    /// robot's disc crosses the line between the centres (occlusion); then lost with probability `loss`, its intensity
    /// read with the light's relative noise. Read as net::MSG_SOURCES (msg0..msg7: the value decoded in each sector;
    /// msg_count n / (n + 5), msg_mean and msg_max over them; msg_x, msg_y: the intensity-weighted mean of value x the
    /// sector's direction) and net::RAB_SOURCES (the intensities read).
    fn receive_board(&mut self, i: usize) -> ([f64; crate::net::N_MSG], [f64; crate::net::N_RAB]) {
        let mut out = [0.0; crate::net::N_MSG];
        let mut int = [0.0; crate::net::N_RAB];
        let m = match &self.sc.messages {
            Some(m) => m,
            None => return (out, int),
        };
        let r = self.sc.robot_radius;
        let d0 = 2.0 * r;
        let sensitivity = (d0 / m.range).powi(2);
        let sector = PI / 4.0;
        let (xi, yi, thi) = (self.x[i], self.y[i], self.th[i]);
        let mut cand: Vec<(usize, f64, f64, f64)> = Vec::new();
        let (xs, ys) = (&self.x, &self.y);
        let reach = m.range + r;
        self.grid.for_each(xi, yi, reach, |j| {
            if j == i {
                return;
            }
            let (dx, dy) = (xs[j] - xi, ys[j] - yi);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= reach {
                cand.push((j, dx, dy, d));
            }
        });
        // in each receiver's sector, the strongest copy (value, intensity): the others are masked
        let mut best: [Option<(f64, f64)>; 8] = [None; 8];
        for &(j, dx, dy, d) in &cand {
            if d > m.range || d <= 0.0 {
                continue;
            }
            let be = wrap_angle((-dy).atan2(-dx) - self.th[j]); // where i is, seen from j
            let ke = ((be / sector).round() as i64).rem_euclid(8) as usize;
            let v = self.rab_prev[j][ke];
            if v == 0.0 {
                continue;
            }
            let br = wrap_angle(dy.atan2(dx) - thi); // where j is, seen from i
            let kr = ((br / sector).round() as i64).rem_euclid(8) as usize;
            let inten = (d0 / d).powi(2).min(1.0) * wrap_angle(be - ke as f64 * sector).cos() * wrap_angle(br - kr as f64 * sector).cos();
            if inten < sensitivity {
                continue;
            }
            if m.occlusion && cand.iter().any(|&(k, kx, ky, _)| k != j && segment_gap(dx, dy, kx, ky) < r) {
                continue;
            }
            if best[kr].map_or(true, |(_, b)| inten > b) {
                best[kr] = Some((v, inten));
            }
        }
        let light_noise = self.noise.light;
        let rg = &mut self.rng_radio;
        let (mut n, mut sum, mut mx, mut wx, mut wy, mut wi) = (0.0, 0.0, f64::NEG_INFINITY, 0.0, 0.0, 0.0);
        for (k, b) in best.iter().enumerate() {
            if let Some((v, inten)) = *b {
                if m.loss > 0.0 && rg.f64() < m.loss {
                    continue; // lost, or received corrupted and rejected
                }
                let read = (inten * (1.0 + light_noise * rg.normal())).clamp(0.0, 1.0);
                out[5 + k] = v;
                int[k] = read;
                n += 1.0;
                sum += v;
                mx = mx.max(v);
                let a = k as f64 * sector;
                wx += read * v * a.cos();
                wy += read * v * a.sin();
                wi += read;
            }
        }
        out[0] = n / (n + 5.0);
        if n > 0.0 {
            out[1] = sum / n;
            out[2] = mx;
            if wi > 0.0 {
                out[3] = wx / wi;
                out[4] = wy / wi;
            }
        }
        (out, int)
    }

    /// The channel without the board: see `receive`.
    fn receive_radio(&mut self, i: usize) -> [f64; crate::net::N_MSG] {
        let mut out = [0.0; crate::net::N_MSG];
        let m = match &self.sc.messages {
            Some(m) => m,
            None => return out,
        };
        let r = self.sc.robot_radius;
        let (xi, yi, thi) = (self.x[i], self.y[i], self.th[i]);
        // the robots near enough to send, or to stand between a sender and i
        let mut cand: Vec<(usize, f64, f64, f64)> = Vec::new();
        let (xs, ys) = (&self.x, &self.y);
        let reach = m.range + r;
        self.grid.for_each(xi, yi, reach, |j| {
            if j == i {
                return;
            }
            let (dx, dy) = (xs[j] - xi, ys[j] - yi);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= reach {
                cand.push((j, dx, dy, d));
            }
        });
        let nz = &self.noise;
        let rg = &mut self.rng_radio;
        let mut got: Vec<(f64, f64, f64)> = Vec::new(); // value, bearing, distance as sensed
        for &(j, dx, dy, d) in &cand {
            let v = match self.radio_prev[j] {
                Some(v) if d <= m.range => v,
                _ => continue,
            };
            if m.occlusion && cand.iter().any(|&(k, kx, ky, _)| k != j && segment_gap(dx, dy, kx, ky) < r) {
                continue;
            }
            if m.loss > 0.0 && rg.f64() < m.loss {
                continue; // lost, or received corrupted and rejected
            }
            let dist = (d * (1.0 + nz.distance * rg.normal())).max(0.0);
            let bearing = if m.bearing { wrap_angle(dy.atan2(dx) - thi + nz.bearing * rg.normal()) } else { 0.0 };
            got.push((v, bearing, dist));
        }
        let n = got.len() as f64;
        out[0] = n / (n + 5.0);
        if got.is_empty() {
            return out;
        }
        out[1] = got.iter().map(|g| g.0).sum::<f64>() / n;
        out[2] = got.iter().map(|g| g.0).fold(f64::NEG_INFINITY, f64::max);
        if m.bearing {
            out[3] = got.iter().map(|g| g.0 * g.1.cos()).sum::<f64>() / n;
            out[4] = got.iter().map(|g| g.0 * g.1.sin()).sum::<f64>() / n;
            // the nearest sender's value in each of 8 sectors, as the obstacle sensors (0 ahead, counterclockwise)
            let mut best = [f64::INFINITY; 8];
            for &(v, b, d) in &got {
                let k = (((b / (PI / 4.0)).round() as i64).rem_euclid(8)) as usize;
                if d < best[k] {
                    best[k] = d;
                    out[5 + k] = v;
                }
            }
        } else {
            got.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
            for (k, g) in got.iter().take(8).enumerate() {
                out[5 + k] = g.0;
            }
        }
        out
    }

    /// The LEDs robot i sees now (scenario section "leds"), read as net::LED_SOURCES: the robots whose centre is within
    /// range, unless another robot's disc crosses the line between the two centres (occlusion), with their LED as it was
    /// at the end of the previous tick; for each colour, how many (n / (n + 5)) and the mean unit vector toward them
    /// (with the scenario's bearing noise).
    pub fn see_leds(&mut self, i: usize) -> [f64; crate::net::N_LED] {
        let mut out = [0.0; crate::net::N_LED];
        let l = match &self.sc.leds {
            Some(l) => l,
            None => return out,
        };
        let r = self.sc.robot_radius;
        let (xi, yi, thi) = (self.x[i], self.y[i], self.th[i]);
        let mut cand: Vec<(usize, f64, f64)> = Vec::new();
        let (xs, ys) = (&self.x, &self.y);
        let reach = l.range + r;
        self.grid.for_each(xi, yi, reach, |j| {
            if j == i {
                return;
            }
            let (dx, dy) = (xs[j] - xi, ys[j] - yi);
            if dx * dx + dy * dy <= reach * reach {
                cand.push((j, dx, dy));
            }
        });
        let nz = &self.noise;
        let rg = &mut self.rng_leds;
        let mut n = [0.0f64; 3];
        let mut ux = [0.0f64; 3];
        let mut uy = [0.0f64; 3];
        for &(j, dx, dy) in &cand {
            let c = self.led_prev[j].round();
            if c < 1.0 || dx * dx + dy * dy > l.range * l.range {
                continue;
            }
            if l.occlusion && cand.iter().any(|&(k, kx, ky)| k != j && segment_gap(dx, dy, kx, ky) < r) {
                continue;
            }
            let k = (c.min(3.0) as usize) - 1;
            let b = wrap_angle(dy.atan2(dx) - thi + nz.bearing * rg.normal());
            n[k] += 1.0;
            ux[k] += b.cos();
            uy[k] += b.sin();
        }
        for k in 0..3 {
            out[k] = n[k] / (n[k] + 5.0);
            if n[k] > 0.0 {
                out[3 + 2 * k] = ux[k] / n[k];
                out[4 + 2 * k] = uy[k] / n[k];
            }
        }
        out
    }

    fn sense(&mut self, i: usize) -> Senses {
        // local messages: read only when the scenario grants the sense "messages" (as every other group)
        let (radio, rab_int) = if self.sc.messages.is_some() && self.granted & (1 << 9) != 0 { self.receive(i) } else { ([0.0; crate::net::N_MSG], [0.0; crate::net::N_RAB]) };
        self.radio_heard[i] = if radio[0] > 0.0 { radio[2] } else { 0.0 };
        let clock = match &self.clock_plan {
            Some(p) => [p.rate_at(i, self.t), p.signal(i, self.t)],
            None => [0.0; crate::net::N_CLK],
        };
        // the LEDs seen, with the sense "neighbours" (as the controller language sees them)
        let leds = if self.sc.leds.is_some() && self.granted & (1 << 5) != 0 { self.see_leds(i) } else { [0.0; crate::net::N_LED] };
        let sc = self.sc;
        let shadow = match (&sc.light, self.lamp) {
            (Some(l), Some((gx, gy))) => (l.shadows && self.shadowed(i, gx, gy)) || self.hidden_by_load(i, gx, gy),
            _ => false,
        };
        // the further lamps' shadows (none without shadows)
        let more_shadow: Vec<bool> = match &sc.light {
            Some(l) if l.shadows && self.lamps.len() > 1 => self.lamps[1..].iter().map(|&(ax, ay, _)| self.shadowed(i, ax, ay)).collect(),
            _ => Vec::new(),
        };
        // the battery, without noise, and whether the robot stands on a free dock pad
        let (mut battery, mut pad) = (0.0, 0.0);
        if let Some(e) = &sc.energy {
            battery = self.battery[i] / e.capacity;
            if let Some(k) = self.pad_at(self.x[i], self.y[i]) {
                if !self.pad_busy[k] {
                    pad = 1.0;
                }
            }
        }
        let nz = &self.noise;
        let rng = &mut self.rng_sense;
        let (xi, yi, thi) = (self.x[i], self.y[i], self.th[i]);
        let r = sc.robot_radius;
        let nf = self.ctrl.msg_names.len();
        self.nbs.clear();
        self.nb_msgs.clear();
        let mut prox = [0.0f64; 8];
        let reach = sc.nb_range.max(2.0 * r + sc.prox_range);
        let (xs, ys) = (&self.x, &self.y);
        let ths = if sc.heading_lag { &self.th_sent } else { &self.th };
        let nb_headings = self.nb_headings;
        let nbs = &mut self.nbs;
        let nb_msgs = &mut self.nb_msgs;
        let msg_prev = &self.msg_prev;
        let led_prev = &self.led_prev;
        let nb_range2 = sc.nb_range * sc.nb_range;
        let prox_reach = 2.0 * r + sc.prox_range;
        self.grid.for_each(xi, yi, reach, |j| {
            if j == i {
                return;
            }
            let dx = xs[j] - xi;
            let dy = ys[j] - yi;
            let d2 = dx * dx + dy * dy;
            if d2 > reach * reach {
                return;
            }
            let d = d2.sqrt();
            let rel = wrap_angle(dy.atan2(dx) - thi);
            if d <= prox_reach {
                let gap = (d - 2.0 * r).max(0.0);
                let a = 1.0 - gap / sc.prox_range;
                let k = (((rel / (PI / 4.0)).round() as i64).rem_euclid(8)) as usize;
                if a > prox[k] {
                    prox[k] = a;
                }
            }
            if d2 <= nb_range2 {
                if nz.loss > 0.0 && rng.f64() < nz.loss {
                    return;
                }
                let dist = (d * (1.0 + nz.distance * rng.normal())).max(0.0);
                let bearing = wrap_angle(rel + nz.bearing * rng.normal());
                let heading = if nb_headings { wrap_angle(ths[j] - thi + nz.heading * rng.normal()) } else { 0.0 };
                nbs.push(NbRec { dist, bearing, led: led_prev[j], heading });
                for k in 0..nf {
                    nb_msgs.push(msg_prev[j * nf + k]);
                }
            }
        });
        // walls
        match sc.arena {
            Shape::Circle(cx, cy, ra) => {
                let dx = xi - cx;
                let dy = yi - cy;
                let rc = (dx * dx + dy * dy).sqrt();
                let gap = ra - rc - r;
                if gap <= sc.prox_range {
                    let rel = wrap_angle(dy.atan2(dx) - thi);
                    wall_hit(&mut prox, rel, gap, sc.prox_range);
                }
            }
            Shape::Ring(cx, cy, ra, hole) => {
                // the outer wall, seen outwards, and the pillar, seen towards the centre
                let dx = xi - cx;
                let dy = yi - cy;
                let rc = (dx * dx + dy * dy).sqrt();
                let out = ra - rc - r;
                if out <= sc.prox_range {
                    wall_hit(&mut prox, wrap_angle(dy.atan2(dx) - thi), out, sc.prox_range);
                }
                let inn = rc - hole - r;
                if inn <= sc.prox_range {
                    wall_hit(&mut prox, wrap_angle((-dy).atan2(-dx) - thi), inn, sc.prox_range);
                }
            }
            Shape::Rect(cx, cy, w, h) => {
                let walls = [
                    ((cx + w / 2.0) - xi - r, 0.0),
                    (xi - (cx - w / 2.0) - r, PI),
                    ((cy + h / 2.0) - yi - r, PI / 2.0),
                    (yi - (cy - h / 2.0) - r, -PI / 2.0),
                ];
                for (gap, dir) in walls {
                    if gap <= sc.prox_range {
                        wall_hit(&mut prox, wrap_angle(dir - thi), gap, sc.prox_range);
                    }
                }
            }
        }
        // the load, read like a wall
        if let (Some((lx, ly)), Some(l)) = (self.load, &sc.load) {
            let (dx, dy) = (lx - xi, ly - yi);
            let gap = (dx * dx + dy * dy).sqrt() - l.radius - r;
            if gap <= sc.prox_range {
                wall_hit(&mut prox, wrap_angle(dy.atan2(dx) - thi), gap, sc.prox_range);
            }
        }
        if nz.proximity > 0.0 {
            for p in prox.iter_mut() {
                if *p > 0.0 {
                    *p = (*p + nz.proximity * rng.normal()).clamp(0.0, 1.0);
                }
            }
        }
        let mut px = 0.0;
        let mut py = 0.0;
        let mut pm = 0.0f64;
        for (k, p) in prox.iter().enumerate() {
            let a = k as f64 * PI / 4.0;
            px += p * a.cos();
            py += p * a.sin();
            pm = pm.max(*p);
        }
        // The floor sensor rotates with the chassis, independently of compass noise.
        let (gx, gy) = if sc.front_ground_sensor {
            let (sin, cos) = thi.sin_cos();
            (xi + r * cos, yi + r * sin)
        } else {
            (xi, yi)
        };
        let here = {
            let off = &self.area_off;
            sc.areas.iter().enumerate().position(|(k, a)| a.shape.contains(gx - off[k].0, gy - off[k].1))
        };
        let (gid, gval, garea) = match here {
            Some(k) => (sc.areas[k].sensed, self.values[k], Some(k)),
            None => (0.0, 0.0, None),
        };
        // objects on the floor within the object range; like a neighbour, each
        // may be missed, and its distance and bearing are read with an error
        let (mut obj_count, mut obj_dist, mut obj_bearing) = (0.0, 0.0, 0.0);
        if self.obj_sense {
            let range = sc.objects.as_ref().map_or(0.0, |o| o.range);
            let rg = &mut self.rng_more;
            let mut best = f64::INFINITY;
            for k in 0..self.obj_x.len() {
                let (dx, dy) = (self.obj_x[k] - xi, self.obj_y[k] - yi);
                let d2 = dx * dx + dy * dy;
                if d2 > range * range {
                    continue;
                }
                if nz.loss > 0.0 && rg.f64() < nz.loss {
                    continue;
                }
                obj_count += 1.0;
                let dist = (d2.sqrt() * (1.0 + nz.distance * rg.normal())).max(0.0);
                let bearing = wrap_angle(dy.atan2(dx) - thi + nz.bearing * rg.normal());
                if dist < best {
                    best = dist;
                    obj_dist = dist;
                    obj_bearing = bearing;
                }
            }
        }
        // the load within its range; like a neighbour, it may be missed, and its
        // distance and bearing are read with an error
        let (mut load_seen, mut load_dist, mut load_bearing) = (0.0, 0.0, 0.0);
        if self.load_sense {
            let (lx, ly) = self.load.unwrap_or((0.0, 0.0));
            let range = sc.load.as_ref().map_or(0.0, |l| l.range);
            let (dx, dy) = (lx - xi, ly - yi);
            let d = (dx * dx + dy * dy).sqrt();
            let rg = &mut self.rng_more;
            if d <= range && !(nz.loss > 0.0 && rg.f64() < nz.loss) {
                load_seen = 1.0;
                load_dist = (d * (1.0 + nz.distance * rg.normal())).max(0.0);
                load_bearing = wrap_angle(dy.atan2(dx) - thi + nz.bearing * rg.normal());
            }
        }
        let mut light = 0.0;
        let mut light_dir = 0.0;
        if let (Some(l), Some((mut gx, mut gy))) = (&sc.light, self.lamp) {
            let d2 = (xi - gx).powi(2) + (yi - gy).powi(2);
            let mut lit = (-d2 / (2.0 * l.falloff * l.falloff)).exp();
            if shadow {
                lit = 0.0;
            }
            if self.lamps.len() > 1 {
                // several lamps: the one that lights the robot most (its intensity, shadows included)
                lit *= l.intensity;
                for (k, &(ax, ay, it)) in self.lamps[1..].iter().enumerate() {
                    let mut li = it * (-((xi - ax).powi(2) + (yi - ay).powi(2)) / (2.0 * l.falloff * l.falloff)).exp();
                    if more_shadow.get(k).copied().unwrap_or(false) {
                        li = 0.0;
                    }
                    if li > lit {
                        lit = li;
                        gx = ax;
                        gy = ay;
                    }
                }
            }
            if lit > 0.0 {
                light = (lit * (1.0 + nz.light * rng.normal())).max(0.0);
                light_dir = wrap_angle((gy - yi).atan2(gx - xi) - thi + nz.bearing * rng.normal());
            }
        }
        let mut fields = [0.0f64; 4];
        // with energy, a robot that does not observe reads every field as 0
        let observing = sc.energy.is_none() || self.minds[i].acts[4] != 0.0;
        // a robot failed with a stuck fault reads its stuck value on every field, whatever is under it
        let stuck = if self.failed[i] { self.stuck_value.get(i).copied() } else { None };
        if self.fields_sense && observing {
            for k in 0..self.field_bumps.len().min(4) {
                let (base, bumps) = &self.field_bumps[k];
                let now = self.t;
                let v = if let Some(s) = stuck {
                    s[k]
                } else {
                    base
                    + bumps.iter().map(|&(bx, by, h, w)| h * (-((xi - bx).powi(2) + (yi - by).powi(2)) / (2.0 * w * w)).exp()).sum::<f64>()
                    + self
                        .events
                        .iter()
                        .filter(|e| e.0 == k && now >= e.1 && now < e.2)
                        .map(|&(_, _, _, ex, ey, h, w, _)| h * (-((xi - ex).powi(2) + (yi - ey).powi(2)) / (2.0 * w * w)).exp())
                        .sum::<f64>()
                };
                let mut r = v * (1.0 + nz.light * self.rng_more.normal());
                // the sensor's floor: an absolute noise, drawn only for fields that have one
                let floor = sc.fields[k].noise_floor;
                if floor > 0.0 {
                    r += floor * self.rng_more.normal();
                }
                fields[k] = r.max(0.0);
            }
        }
        let nz1 = self.rng_noise.range(-1.0, 1.0);
        let (pheromone, pheromone_dir) = self.pheromone.as_ref().map_or((0., 0.), |p| p.sense(i, xi, yi, thi));
        Senses {
            pheromone,
            pheromone_dir,
            t: self.clock0[i] + self.cycles[i] as f64 * sc.dt,
            dt: sc.dt,
            id: i as f64,
            typ: self.typ[i],
            prox,
            prox_x: px,
            prox_y: py,
            prox_max: pm,
            heading: wrap_angle(thi + nz.heading * rng.normal()),
            true_heading: thi,
            ground: gid,
            ground_value: if gid != 0.0 {
                let mut v = gval * (1.0 + nz.light * rng.normal());
                // an area's own noise and each robot's bias (draws made only when the area has them)
                if let Some(k) = garea {
                    let a = &sc.areas[k];
                    if a.noise > 0.0 {
                        v += a.noise * rng.normal();
                    }
                    if a.bias > 0.0 {
                        v += a.bias * self.value_bias[i];
                    }
                }
                v
            } else {
                0.0
            },
            light,
            light_dir,
            vmax: sc.vmax,
            wmax: self.wmax,
            nb_range: sc.nb_range,
            carrying: if self.carrying[i] >= 0 || self.holds[i] { 1.0 } else { 0.0 },
            odo_d: self.odo[i].0,
            odo_dth: self.odo[i].1,
            obj_count,
            obj_dist,
            obj_bearing,
            obj_range: sc.objects.as_ref().map_or(1.0, |o| o.range),
            load_range: sc.load.as_ref().map_or(1.0, |l| l.range),
            load_seen,
            load_dist,
            load_bearing,
            fields,
            battery,
            pad,
            granted: self.granted,
            noise: nz1,
            noise2: crate::net::mix_noise(nz1),
            radio,
            rab_int,
            leds,
            clock,
            led_above: sc.leds.as_ref().and_then(|l| l.lit_above),
        }
    }

    /// What robot i's own network sends now (its output `msg`, before any message put into it), None if nothing.
    pub fn sending(&self, i: usize) -> Option<f64> {
        if self.dead[i] || self.docked[i] {
            return None;
        }
        self.ctrl.radio(&self.minds[i])
    }

    /// Distance between robot i's body and the nearest wall.
    pub fn wall_gap(&self, i: usize) -> f64 {
        let r = self.sc.robot_radius;
        match self.sc.arena {
            Shape::Circle(cx, cy, ra) => ra - ((self.x[i] - cx).powi(2) + (self.y[i] - cy).powi(2)).sqrt() - r,
            Shape::Ring(cx, cy, ra, hole) => {
                let rc = ((self.x[i] - cx).powi(2) + (self.y[i] - cy).powi(2)).sqrt();
                (ra - rc - r).min(rc - hole - r)
            }
            Shape::Rect(cx, cy, w, h) => {
                let gx = w / 2.0 - (self.x[i] - cx).abs() - r;
                let gy = h / 2.0 - (self.y[i] - cy).abs() - r;
                gx.min(gy)
            }
        }
    }

    /// Whether another robot stands between robot i and the point (lx, ly).
    fn shadowed(&self, i: usize, lx: f64, ly: f64) -> bool {
        let (xi, yi) = (self.x[i], self.y[i]);
        let (ux, uy) = (lx - xi, ly - yi);
        let len2 = ux * ux + uy * uy;
        if len2 < 1e-12 {
            return false;
        }
        let r = self.sc.robot_radius;
        for j in 0..self.n {
            if j == i {
                continue;
            }
            let (wx, wy) = (self.x[j] - xi, self.y[j] - yi);
            let s = (wx * ux + wy * uy) / len2;
            if s <= 0.0 || s >= 1.0 {
                continue;
            }
            let (qx, qy) = (wx - s * ux, wy - s * uy);
            if qx * qx + qy * qy < r * r {
                return true;
            }
        }
        false
    }

    /// Whether the load stands between robot i and the point (lx, ly): the
    /// straight line from the robot to the point passes through the load.
    fn hidden_by_load(&self, i: usize, lx: f64, ly: f64) -> bool {
        let ((cx, cy), radius) = match (self.load, &self.sc.load) {
            (Some(c), Some(l)) => (c, l.radius),
            _ => return false,
        };
        let (xi, yi) = (self.x[i], self.y[i]);
        let (ux, uy) = (lx - xi, ly - yi);
        let len2 = ux * ux + uy * uy;
        let s = if len2 < 1e-12 { 0.0 } else { (((cx - xi) * ux + (cy - yi) * uy) / len2).clamp(0.0, 1.0) };
        let (qx, qy) = (xi + s * ux - cx, yi + s * uy - cy);
        qx * qx + qy * qy < radius * radius
    }

    /// The load moves when the robots touching it push hard enough together.
    /// A robot's push is its commanded forward speed projected on the
    /// direction of the load's centre, over the top speed (0 to 1); the pushes
    /// add as vectors to P. While |P| <= weight the load stays; beyond, it
    /// moves along P at vmax x (1 - weight / |P|). Walls stop it.
    fn move_load(&mut self) {
        let sc = self.sc;
        let (l, (lx, ly)) = match (&sc.load, self.load) {
            (Some(l), Some(c)) => (l, c),
            _ => return,
        };
        let touch = l.radius + sc.robot_radius + 0.005;
        let (mut px, mut py) = (0.0, 0.0);
        for i in 0..self.n {
            let (dx, dy) = (lx - self.x[i], ly - self.y[i]);
            let d = (dx * dx + dy * dy).sqrt();
            if d > touch || d < 1e-9 {
                continue;
            }
            let (ux, uy) = (dx / d, dy / d);
            let s = (self.minds[i].acts[0] * (self.th[i].cos() * ux + self.th[i].sin() * uy) / sc.vmax).clamp(0.0, 1.0);
            px += s * ux;
            py += s * uy;
        }
        let p = (px * px + py * py).sqrt();
        self.load_push = p;
        if p > l.weight && p > 0.0 {
            let v = sc.vmax * (1.0 - l.weight / p);
            let (mut nx, mut ny) = (lx + v * sc.dt * px / p, ly + v * sc.dt * py / p);
            clamp_inside(&sc.arena, &mut nx, &mut ny, l.radius);
            self.load = Some((nx, ny));
        }
    }

    /// Pick up on a source when the gripper closes; release when it opens:
    /// in a nest the item is delivered, elsewhere it is lost. With objects on
    /// the floor: a closing gripper takes the nearest object under the robot's
    /// body, and an opening one puts it down where the robot stands.
    fn grip(&mut self) {
        for i in 0..self.n {
            let here = self.area_at(self.x[i], self.y[i]);
            let closed = if self.sc.automatic_transfer {
                let Some(k) = here else { continue };
                let area = &self.sc.areas[k];
                if self.carrying[i] < 0 {
                    if area.kind != 1 { continue; }
                    if let Some(schedule) = &self.sc.source_schedule {
                        let active = if self.t + 1e-9 < self.source_change { &schedule.before } else { &schedule.after };
                        if !active.contains(&area.id) { continue; }
                    }
                    true
                } else {
                    let source = &self.sc.areas[self.carrying[i] as usize];
                    if area.kind != 2 || source.nest.is_some_and(|id| id != area.id) { continue; }
                    false
                }
            } else {
                self.minds[i].acts[3] >= 0.5
            };
            if self.holds[i] {
                if !closed {
                    self.obj_x.push(self.x[i]);
                    self.obj_y.push(self.y[i]);
                    self.holds[i] = false;
                }
                continue;
            }
            if closed && self.carrying[i] < 0 {
                if let Some(k) = here {
                    if self.sc.areas[k].kind == 1 {
                        // a source with a stock gives an item only when it holds one
                        if self.stock[k].is_nan() || self.stock[k] >= 1.0 {
                            if !self.stock[k].is_nan() {
                                self.stock[k] -= 1.0;
                                self.values[k] = self.stock[k] / self.sc.stocks.as_ref().map_or(1.0, |s| s.capacity);
                            }
                            self.carrying[i] = k as i32;
                            self.picks += 1;
                            self.picks_by[k] += 1;
                        }
                        continue;
                    }
                }
                let reach2 = self.sc.robot_radius * self.sc.robot_radius;
                let mut best: Option<(usize, f64)> = None;
                for k in 0..self.obj_x.len() {
                    let d2 = (self.obj_x[k] - self.x[i]).powi(2) + (self.obj_y[k] - self.y[i]).powi(2);
                    if d2 <= reach2 && best.map_or(true, |(_, b)| d2 < b) {
                        best = Some((k, d2));
                    }
                }
                if let Some((k, _)) = best {
                    self.obj_x.swap_remove(k);
                    self.obj_y.swap_remove(k);
                    self.holds[i] = true;
                }
            } else if !closed && self.carrying[i] >= 0 {
                let src = self.carrying[i] as usize;
                if let Some(k) = here {
                    // an item from a source paired with a nest is delivered only in that nest
                    let nest = &self.sc.areas[k];
                    if nest.kind == 2 && self.sc.areas[src].nest.map_or(true, |id| nest.id == id) {
                        self.deliveries.push((self.t, src, self.values[src]));
                        self.delivered_by[src] += 1;
                        self.delivered_value += self.values[src];
                        if let Some(d) = &self.sc.demand {
                            if let Some(p) = d.per_item {
                                if d.areas.contains(&src) {
                                    self.values[src] = (self.values[src] - p).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
                self.carrying[i] = -1;
            }
        }
    }

    /// The demand of each task area grows with its need and falls with the
    /// share of the robots standing on it; it stays between 0 and 1. With
    /// `per_item`, it only grows here: deliveries lower it (see `grip`). The
    /// needs are exchanged at the time of change, or, with a schedule, are
    /// those of its last entry whose time has come.
    fn update_demand(&mut self) {
        let sc = self.sc;
        let d = match &sc.demand {
            Some(d) => d,
            None => return,
        };
        let m = d.areas.len();
        let scheduled = self.schedule_times.iter().zip(&d.schedule).filter(|(t, _)| self.t >= **t).last().map(|(_, (_, need))| need);
        for (j, &k) in d.areas.iter().enumerate() {
            let need = match scheduled {
                Some(v) => v[j],
                None if d.schedule.is_empty() && self.t >= self.change_time => d.need[m - 1 - j],
                None => d.need[j],
            };
            if d.per_item.is_some() {
                self.values[k] = (self.values[k] + d.rate * need * sc.dt).clamp(0.0, 1.0);
                continue;
            }
            let shape = &sc.areas[k].shape;
            let (ox, oy) = self.area_off[k];
            let on = (0..self.n).filter(|&i| shape.contains(self.x[i] - ox, self.y[i] - oy)).count() as f64;
            let v = self.values[k] + d.rate * (need - on / self.n as f64) * sc.dt;
            self.values[k] = v.clamp(0.0, 1.0);
        }
    }

    /// The batteries, once per tick after the controllers have run. A robot
    /// alive and not docked pays for its wheel commands (the larger of
    /// |speed| / vmax and |turn| / wmax), for observing, for being on, and
    /// for one message when what it broadcasts differs from what it broadcast
    /// at the previous tick; at 0 it dies. One that has set dock = 1 with its
    /// centre on a free pad and its battery below capacity docks there. A
    /// docked robot charges, and is released when full.
    fn energy(&mut self) {
        let sc = self.sc;
        let e = match &sc.energy {
            Some(e) => e,
            None => return,
        };
        let dt = sc.dt;
        let nf = self.ctrl.msg_names.len();
        // with docks.jam: a pad crowded by more than `count` robots (alive, not docked) within `radius` does not charge
        let jammed: Vec<bool> = match sc.docks.as_ref().and_then(|d| d.jam) {
            Some((r, k)) => self
                .pads
                .iter()
                .map(|&(px, py)| (0..self.n).filter(|&j| !self.dead[j] && !self.docked[j] && (self.x[j] - px).powi(2) + (self.y[j] - py).powi(2) < r * r).count() > k)
                .collect(),
            None => Vec::new(),
        };
        for i in 0..self.n {
            if self.dead[i] {
                continue;
            }
            if self.docked[i] {
                if !jammed.is_empty() && jammed[self.pad_of[i]] {
                    continue;
                }
                self.battery[i] += sc.docks.as_ref().map_or(0.0, |d| d.charge) * dt;
                if self.battery[i] >= e.capacity {
                    // full: released; the controller resumes with the actuators it had, but dock = 0
                    self.battery[i] = e.capacity;
                    self.docked[i] = false;
                    self.pad_busy[self.pad_of[i]] = false;
                    self.pad_of[i] = usize::MAX;
                    self.minds[i].acts = self.saved_acts[i];
                    self.minds[i].acts[5] = 0.0;
                }
                continue;
            }
            let a = self.minds[i].acts;
            let effort = (a[0].abs() / sc.vmax).max(a[1].abs() / self.wmax);
            let mut cost = dt * (e.motion * effort + e.observe * a[4] + e.idle);
            if (0..nf).any(|k| self.minds[i].msg[k] != self.msg_prev[i * nf + k]) {
                cost += e.message;
            }
            self.battery[i] -= cost;
            if self.battery[i] <= 0.0 {
                // empty: dead for good; it stops, its LED goes off, it observes and broadcasts nothing
                self.battery[i] = 0.0;
                self.dead[i] = true;
                let m = &mut self.minds[i].acts;
                m[0] = 0.0;
                m[1] = 0.0;
                m[2] = 0.0;
                m[4] = 0.0;
                continue;
            }
            if a[5] != 0.0 && self.battery[i] < e.capacity {
                if let Some(k) = self.pad_at(self.x[i], self.y[i]) {
                    if !self.pad_busy[k] {
                        // docked: frozen with its LED off, its controller suspended until full
                        self.docked[i] = true;
                        self.pad_busy[k] = true;
                        self.pad_of[i] = k;
                        self.saved_acts[i] = a;
                        let m = &mut self.minds[i].acts;
                        m[0] = 0.0;
                        m[1] = 0.0;
                        m[2] = 0.0;
                    }
                }
            }
        }
    }

    fn motion(&mut self) {
        let sc = self.sc;
        let dt = sc.dt;
        let half_axle = sc.axle / 2.0;
        for i in 0..self.n {
            let a = self.minds[i].acts;
            let mut vl = a[0] - a[1] * half_axle;
            let mut vr = a[0] + a[1] * half_axle;
            let m = vl.abs().max(vr.abs());
            if m > sc.vmax {
                vl *= sc.vmax / m;
                vr *= sc.vmax / m;
            }
            // what the wheel encoders report: the commanded motion, before slip
            self.odo[i] = ((vl + vr) / 2.0 * dt, (vr - vl) / sc.axle * dt);
            if self.noise.wheels > 0.0 && (vl != 0.0 || vr != 0.0) {
                vl *= 1.0 + self.noise.wheels * self.rng_phys.normal();
                vr *= 1.0 + self.noise.wheels * self.rng_phys.normal();
            }
            vl *= 1.0 - self.wheel_bias[i] / 2.0;
            vr *= 1.0 + self.wheel_bias[i] / 2.0;
            let v = (vl + vr) / 2.0;
            let w = (vr - vl) / sc.axle;
            let mid = self.th[i] + w * dt / 2.0;
            self.x[i] += v * dt * mid.cos();
            self.y[i] += v * dt * mid.sin();
            self.th[i] = wrap_angle(self.th[i] + w * dt);
        }
    }

    /// Motion when touching robots rub. A robot turns more slowly while it is pressed: friction at its rim works
    /// against its wheels. The path of the tick is then covered in short steps, so that contacts are met where they are.
    fn move_with_friction(&mut self) {
        const STEPS: usize = 8;
        let held = self.held_turns();
        let asked: Vec<f64> = self.minds.iter().map(|m| m.acts[1]).collect();
        for i in 0..self.n {
            self.minds[i].acts[1] *= 1.0 - held[i];
        }
        let start: Vec<(f64, f64)> = self.x.iter().copied().zip(self.y.iter().copied()).collect();
        self.motion();
        for i in 0..self.n {
            self.minds[i].acts[1] = asked[i]; // the command stands: a controller may read it back
        }
        let path: Vec<(f64, f64)> = (0..self.n).map(|i| ((self.x[i] - start[i].0) / STEPS as f64, (self.y[i] - start[i].1) / STEPS as f64)).collect();
        for i in 0..self.n {
            (self.x[i], self.y[i]) = start[i];
        }
        let met = self.collisions;
        let mut most = 0;
        for _ in 0..STEPS {
            self.before.clear();
            self.before.extend(self.x.iter().copied().zip(self.y.iter().copied()));
            for i in 0..self.n {
                self.x[i] += path[i].0;
                self.y[i] += path[i].1;
            }
            let c = self.collisions;
            self.resolve_collisions();
            most = most.max(self.collisions - c);
        }
        self.collisions = met + most;
    }

    /// The share of its turning that friction takes from each robot, 0 to 1. Robots that touch are pressed together by
    /// the harder push of the two, a full push being all that the wheels can give. Friction acts at the rim (the
    /// radius), the wheels at half the axle, so that friction x push x radius / (axle / 2) is lost. The strength of the
    /// motors cancels out, since the same motors push and turn.
    fn held_turns(&mut self) -> Vec<f64> {
        let mut lost = vec![0.0; self.n];
        let reach = 2.0 * self.sc.robot_radius + 0.0005;
        self.grid.rebuild(&self.x, &self.y);
        // a motor held back gives its full force even at a low set speed; below a tenth of the top speed it fades out
        let push = |i: usize, ux: f64, uy: f64| {
            let v = self.minds[i].acts[0] / (0.1 * self.sc.vmax);
            (v.clamp(-1.0, 1.0) * (self.th[i].cos() * ux + self.th[i].sin() * uy)).max(0.0)
        };
        for i in 0..self.n {
            self.grid.for_each(self.x[i], self.y[i], reach, |j| {
                let (dx, dy) = (self.x[j] - self.x[i], self.y[j] - self.y[i]);
                let d = (dx * dx + dy * dy).sqrt();
                if j != i && d < reach && d > 1e-9 {
                    let (ux, uy) = (dx / d, dy / d);
                    lost[i] += push(i, ux, uy).max(push(j, -ux, -uy));
                }
            });
        }
        let lever = self.sc.friction * self.sc.robot_radius / (self.sc.axle / 2.0);
        lost.iter().map(|p| (lever * p).min(1.0)).collect()
    }

    /// Remove overlaps between robots and keep everyone inside the arena.
    /// A robot standing still holds its ground against a moving one.
    fn resolve_collisions(&mut self) {
        let n = self.n;
        let rr = self.sc.robot_radius;
        let min_d = 2.0 * rr;
        let min_d2 = (min_d - 1e-6) * (min_d - 1e-6);
        for iter in 0..4 {
            self.grid.rebuild(&self.x, &self.y);
            self.pairs.clear();
            {
                let (xs, ys) = (&self.x, &self.y);
                let pairs = &mut self.pairs;
                let grid = &self.grid;
                for i in 0..n {
                    grid.for_each(xs[i], ys[i], min_d, |j| {
                        if j > i {
                            let dx = xs[j] - xs[i];
                            let dy = ys[j] - ys[i];
                            if dx * dx + dy * dy < min_d2 {
                                pairs.push((i as u32, j as u32));
                            }
                        }
                    });
                }
            }
            if iter == 0 {
                self.collisions += self.pairs.len() as u64;
            }
            for k in 0..self.pairs.len() {
                let (i, j) = (self.pairs[k].0 as usize, self.pairs[k].1 as usize);
                let dx = self.x[j] - self.x[i];
                let dy = self.y[j] - self.y[i];
                let d2 = dx * dx + dy * dy;
                if d2 >= min_d2 {
                    continue;
                }
                let d = d2.sqrt();
                let (nx, ny) = if d > 1e-9 {
                    (dx / d, dy / d)
                } else {
                    let a = self.rng_phys.range(-PI, PI);
                    (a.cos(), a.sin())
                };
                let overlap = min_d - d;
                let si = self.minds[i].acts[0] == 0.0;
                let sj = self.minds[j].acts[0] == 0.0;
                // a docked robot is not moved at all
                let (di, dj) = (self.docked[i], self.docked[j]);
                let (wi, wj) = if di && !dj {
                    (0.0, 1.0)
                } else if dj && !di {
                    (1.0, 0.0)
                } else if si && !sj {
                    (0.0, 1.0)
                } else if sj && !si {
                    (1.0, 0.0)
                } else {
                    (0.5, 0.5)
                };
                self.x[i] -= nx * overlap * wi;
                self.y[i] -= ny * overlap * wi;
                self.x[j] += nx * overlap * wj;
                self.y[j] += ny * overlap * wj;
                if self.sc.friction > 0.0 {
                    // Coulomb: this tick's sliding along the contact is undone, up to friction x the push apart
                    let ((bix, biy), (bjx, bjy)) = (self.before[i], self.before[j]);
                    let (tx, ty) = (-ny, nx);
                    let slide = (self.x[j] - bjx - self.x[i] + bix) * tx + (self.y[j] - bjy - self.y[i] + biy) * ty;
                    let most = self.sc.friction * overlap;
                    let held = slide.clamp(-most, most);
                    self.x[i] += tx * held * wi;
                    self.y[i] += ty * held * wi;
                    self.x[j] -= tx * held * wj;
                    self.y[j] -= ty * held * wj;
                }
            }
            let mut clamped = false;
            if let (Some((lx, ly)), Some(l)) = (self.load, &self.sc.load) {
                // no robot inside the load: it is put back at the load's edge, on the line from the load's centre
                let lim = l.radius + rr;
                for i in 0..n {
                    let (dx, dy) = (self.x[i] - lx, self.y[i] - ly);
                    let d2 = dx * dx + dy * dy;
                    if d2 < (lim - 1e-6) * (lim - 1e-6) {
                        let d = d2.sqrt();
                        let (ux, uy) = if d > 1e-9 { (dx / d, dy / d) } else { (1.0, 0.0) };
                        self.x[i] = lx + ux * lim;
                        self.y[i] = ly + uy * lim;
                        clamped = true;
                    }
                }
            }
            for i in 0..n {
                if clamp_inside(&self.sc.arena, &mut self.x[i], &mut self.y[i], rr) {
                    clamped = true;
                }
            }
            if self.pairs.is_empty() && !clamped {
                break;
            }
        }
    }
}

fn wall_hit(prox: &mut [f64; 8], rel: f64, gap: f64, range: f64) {
    let a = (1.0 - gap.max(0.0) / range).clamp(0.0, 1.0);
    let k = (((rel / (PI / 4.0)).round() as i64).rem_euclid(8)) as usize;
    if a > prox[k] {
        prox[k] = a;
    }
}

/// Bumps drawn by a field's `random` part: their number, then for each its
/// place, height and width.
fn draw_bumps(rb: &RandomBumps, rg: &mut Rng) -> Vec<(f64, f64, f64, f64)> {
    let k = if rb.n.1 > rb.n.0 { rb.n.0 + rg.below((rb.n.1 - rb.n.0 + 1) as u32) as usize } else { rb.n.0 };
    (0..k)
        .map(|_| {
            let (bx, by) = rb.placement.sample(rg, 0.0);
            (bx, by, rg.range(rb.h.0, rb.h.1), rg.range(rb.w.0, rb.w.1))
        })
        .collect()
}

fn inside_arena(arena: &Shape, x: f64, y: f64, r: f64) -> bool {
    match *arena {
        Shape::Circle(cx, cy, ra) => ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() <= ra - r,
        Shape::Rect(cx, cy, w, h) => (x - cx).abs() <= w / 2.0 - r && (y - cy).abs() <= h / 2.0 - r,
        Shape::Ring(cx, cy, ra, hole) => {
            let rc = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            rc <= ra - r && rc >= hole + r
        }
    }
}

/// Move a point back inside the arena; true if it was outside.
fn clamp_inside(arena: &Shape, x: &mut f64, y: &mut f64, r: f64) -> bool {
    match *arena {
        Shape::Circle(cx, cy, ra) => {
            let (dx, dy) = (*x - cx, *y - cy);
            let rc = (dx * dx + dy * dy).sqrt();
            let lim = ra - r;
            if rc > lim {
                *x = cx + dx * lim / rc;
                *y = cy + dy * lim / rc;
                true
            } else {
                false
            }
        }
        Shape::Rect(cx, cy, w, h) => {
            let (hx, hy) = (w / 2.0 - r, h / 2.0 - r);
            let nx = (*x - cx).clamp(-hx, hx) + cx;
            let ny = (*y - cy).clamp(-hy, hy) + cy;
            let moved = nx != *x || ny != *y;
            *x = nx;
            *y = ny;
            moved
        }
        Shape::Ring(cx, cy, ra, hole) => {
            let (dx, dy) = (*x - cx, *y - cy);
            let rc = (dx * dx + dy * dy).sqrt();
            let (lo, hi) = (hole + r, ra - r);
            if rc > hi {
                *x = cx + dx * hi / rc;
                *y = cy + dy * hi / rc;
                true
            } else if rc < lo {
                // pushed out of the pillar, along the line from its centre
                let (ux, uy) = if rc > 1e-9 { (dx / rc, dy / rc) } else { (1.0, 0.0) };
                *x = cx + ux * lo;
                *y = cy + uy * lo;
                true
            } else {
                false
            }
        }
    }
}

/// What a clock should keep in one trial (scenario section "clock"): the rate drawn for the trial (pulses per 10 s at
/// signal 0), the slope (Hz per unit of signal), and each robot's signal as (from when, value), changing at random
/// moments (on average every `every` s).
#[derive(Clone, Debug)]
pub struct ClockPlan {
    pub rate: f64,
    pub slope: f64,
    pub sig: Vec<Vec<(f64, f64)>>,
    /// each robot's start: its rate reads 0 before it
    pub starts: Vec<f64>,
}

impl ClockPlan {
    pub fn draw(c: &crate::scenario::ClockDrive, n: usize, duration: f64, rng: &mut Rng) -> ClockPlan {
        let rate = rng.range(c.rate.0, c.rate.1 + 1e-12).min(c.rate.1);
        let sig = (0..n)
            .map(|_| {
                let mut v = Vec::new();
                let mut t = 0.0;
                while t <= duration {
                    v.push((t, rng.range(c.signal.0, c.signal.1 + 1e-12).min(c.signal.1)));
                    t += -c.every * (1.0 - rng.f64()).ln();
                }
                v
            })
            .collect();
        // the starts, drawn after everything else
        let starts = if c.start.1 > c.start.0 { (0..n).map(|_| rng.range(c.start.0, c.start.1)).collect() } else { vec![c.start.0; n] };
        ClockPlan { rate, slope: c.slope, sig, starts }
    }

    /// the rate robot i reads at time t: 0 before its start
    pub fn rate_at(&self, i: usize, t: f64) -> f64 {
        if t >= self.starts[i] {
            self.rate
        } else {
            0.0
        }
    }

    /// robot i's signal at time t
    pub fn signal(&self, i: usize, t: f64) -> f64 {
        self.sig[i].iter().take_while(|s| s.0 <= t).last().map_or(0.0, |s| s.1)
    }

    /// the cycles robot i's clock should complete between t0 and t1: the integral of rate / 10 + slope x signal
    pub fn cycles(&self, i: usize, t0: f64, t1: f64) -> f64 {
        let t0 = t0.max(self.starts[i]);
        if t1 <= t0 {
            return 0.0;
        }
        let segs = &self.sig[i];
        let mut acc = 0.0;
        for (k, &(a, v)) in segs.iter().enumerate() {
            let b = segs.get(k + 1).map_or(f64::INFINITY, |x| x.0);
            let (lo, hi) = (a.max(t0), b.min(t1));
            if hi > lo {
                acc += (self.rate / 10.0 + self.slope * v) * (hi - lo);
            }
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn groups() -> Vec<String> {
        crate::expr::SENSE_GROUPS.iter().map(|x| x.to_string()).collect()
    }

    /// A network stand-in for the tests of local messages: it stands still, sends `send`, and keeps what it read.
    #[derive(Debug)]
    struct Radio {
        send: f64,
    }
    impl crate::controller::Policy for Radio {
        fn buffer_len(&self) -> usize {
            crate::net::N_MSG
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            v.copy_from_slice(&s.radio);
            acts[0] = 0.0;
            acts[1] = 0.0;
        }
        fn radio(&self, _v: &[f64]) -> Option<f64> {
            Some(self.send)
        }
    }

    /// Drives straight ahead at full speed.
    #[derive(Debug)]
    struct Ahead;
    impl crate::controller::Policy for Ahead {
        fn buffer_len(&self) -> usize {
            1
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, _v: &mut [f64], acts: &mut [f64], _s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            acts[0] = 0.12;
            acts[1] = 0.0;
        }
    }

    /// Two robots drive at each other; at contact the line between them is `degrees` off their paths.
    /// How far the first has come after 5 s.
    fn meet(friction: f64, degrees: f64) -> f64 {
        let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}},
            "robots": {{"n": 2, "friction": {}}}}}"#, friction)).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Ahead), vec![]);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        let off = 0.07 * degrees.to_radians().sin() / 2.0;
        (w.x, w.y, w.th) = (vec![-0.1, 0.1], vec![-off, off], vec![0.0, PI]);
        for _ in 0..50 {
            w.step();
            assert!((w.x[0] + w.x[1]).abs() < 1e-9 && (w.y[0] + w.y[1]).abs() < 1e-9, "friction acts equally on both");
        }
        w.x[0] + 0.1
    }

    #[test]
    fn touching_robots_hold_each_other_back_as_coulomb_says() {
        let free = meet(0.0, 12.0);
        assert!(free > 0.4, "without friction they pass: {}", free);
        // Coulomb: below atan(friction) (16.7 and 45 degrees) they stop each other, beyond it they pass, but later
        assert!(meet(0.3, 14.0) < 0.1 && meet(0.4, 20.0) < 0.1 && meet(0.96, 41.0) < 0.1 && meet(0.96, 46.0) > 0.3);
        for (friction, degrees) in [(0.3, 20.0), (1.0, 50.0)] {
            let (slow, quick) = (meet(friction, degrees), meet(0.0, degrees));
            assert!(slow > 0.3 && slow < quick - 0.005, "they pass, but later: {} {}", slow, quick);
        }
    }

    /// Turns left at 1 rad/s while driving at the given speed.
    #[derive(Debug)]
    struct Spin(f64);
    impl crate::controller::Policy for Spin {
        fn buffer_len(&self) -> usize {
            1
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, _v: &mut [f64], acts: &mut [f64], _s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            acts[0] = self.0;
            acts[1] = 1.0;
        }
    }

    #[test]
    fn a_pressed_robot_turns_with_difficulty() {
        // two robots touch, face each other and try to turn left: how far the first turns in one step
        let turned = |friction: f64, speed: f64| {
            let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}},
                "robots": {{"n": 2, "friction": {}}}}}"#, friction)).unwrap()).unwrap();
            let ctrl = Controller::from_policy(Box::new(Spin(speed)), vec![]);
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            (w.x, w.y, w.th) = (vec![-0.035, 0.035], vec![0.0, 0.0], vec![0.0, PI]);
            w.step();
            w.th[0] / 0.1
        };
        assert!((turned(0.0, 0.05) - 1.0).abs() < 1e-9);
        // 0.4 x 3.5 cm / 2.65 cm: just over half is lost when pushing, nothing when both stop
        assert!((turned(0.4, 0.05) - (1.0 - 0.4 * 0.035 / 0.0265)).abs() < 1e-6, "{}", turned(0.4, 0.05));
        assert!((turned(0.4, 0.0) - 1.0).abs() < 1e-9);
        assert!(turned(0.96, 0.05).abs() < 1e-9);
    }

    /// Robots placed by hand, every robot sending `send`, one tick: what each read.
    fn radio_world(msgs: &str, pos: &[(f64, f64, f64)], send: f64) -> Vec<Vec<f64>> {
        let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}}, "robots": {{"n": {}}},
            "senses": ["proximity", "messages"], "messages": {}}}"#, pos.len(), msgs)).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Radio { send }), vec![]);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        for (i, &(x, y, th)) in pos.iter().enumerate() {
            w.x[i] = x;
            w.y[i] = y;
            w.th[i] = th;
        }
        w.start();
        w.step();
        (0..pos.len()).map(|i| w.minds[i].vars.clone()).collect()
    }

    #[test]
    fn a_zero_message_is_sent_unless_the_scenario_says_silent_zero() {
        // by default a robot sending 0 is received (counted); with "silent_zero" it sends nothing
        let c = |n: f64| n / (n + 5.0);
        let pos = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)];
        let r = radio_world(r#"{"range": 0.5}"#, &pos, 0.0);
        assert!((r[0][0] - c(1.0)).abs() < 1e-12, "{:?}", r[0]);
        let r = radio_world(r#"{"range": 0.5, "silent_zero": true}"#, &pos, 0.0);
        assert_eq!(r[0][0], 0.0, "{:?}", r[0]);
        let r = radio_world(r#"{"range": 0.5, "silent_zero": true}"#, &pos, 0.7);
        assert!((r[0][0] - c(1.0)).abs() < 1e-12 && (r[0][2] - 0.7).abs() < 1e-12, "a message other than 0 still goes: {:?}", r[0]);
    }

    #[test]
    fn messages_reach_the_robots_in_range_and_not_behind_another() {
        let c = |n: f64| n / (n + 5.0);
        // three in a line, 20 cm apart: the middle one hides the ends from each other
        let r = radio_world(r#"{"range": 0.5}"#, &[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.4, 0.0, 0.0)], 0.7);
        assert!((r[0][0] - c(1.0)).abs() < 1e-12 && (r[1][0] - c(2.0)).abs() < 1e-12 && (r[2][0] - c(1.0)).abs() < 1e-12, "{:?}", r);
        assert!((r[0][1] - 0.7).abs() < 1e-12 && (r[0][2] - 0.7).abs() < 1e-12, "mean and max of the values received");
        // without occlusion, both ends hear each other
        let r = radio_world(r#"{"range": 0.5, "occlusion": false}"#, &[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.4, 0.0, 0.0)], 0.7);
        assert!((r[0][0] - c(2.0)).abs() < 1e-12);
        // a robot beside the line (its disc off the line) does not hide
        let r = radio_world(r#"{"range": 0.5}"#, &[(0.0, 0.0, 0.0), (0.2, 0.08, 0.0), (0.4, 0.0, 0.0)], 0.7);
        assert!((r[0][0] - c(2.0)).abs() < 1e-12, "{:?}", r[0]);
        // out of range
        let r = radio_world(r#"{"range": 0.3}"#, &[(0.0, 0.0, 0.0), (0.4, 0.0, 0.0)], 0.7);
        assert_eq!(r[0][0], 0.0);
        assert_eq!(r[0][5], 0.0);
        // every message lost
        let r = radio_world(r#"{"range": 0.5, "loss": 1}"#, &[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)], 0.7);
        assert_eq!(r[0][0], 0.0);
        // one bit: the sign
        let r = radio_world(r#"{"range": 0.5, "bits": 1}"#, &[(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)], -0.3);
        assert_eq!(r[0][1], -1.0);
    }

    #[test]
    fn with_bearing_messages_come_by_sector_as_the_obstacle_sensors() {
        // robot 0 faces +x; one sender ahead, one to its left (sector 2), one to its right (sector 6)
        let r = radio_world(r#"{"range": 0.5, "bearing": true}"#, &[(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, -0.3, 0.0)], 0.5);
        let v = &r[0];
        assert_eq!((v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12]), (0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0), "{:?}", v);
        // the direction weighted by value: the left and right ones cancel, the one ahead remains
        assert!((v[3] - 0.5 / 3.0).abs() < 1e-9 && v[4].abs() < 1e-9, "{:?}", v);
        // without bearing: no direction, the nearest first
        let r = radio_world(r#"{"range": 0.5}"#, &[(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.0, 0.15, 0.0)], 0.5);
        assert_eq!((r[0][3], r[0][4], r[0][5], r[0][6], r[0][7]), (0.0, 0.0, 0.5, 0.5, 0.0));
    }

    /// A network stand-in for the tests of the board: it stands still, its emitters send what `sends` gives
    /// for its id, and it keeps its id, the messages read (net::MSG_SOURCES) and the intensities
    /// (net::RAB_SOURCES).
    #[derive(Debug)]
    struct Board {
        sends: Vec<[f64; 8]>,
    }
    impl crate::controller::Policy for Board {
        fn buffer_len(&self) -> usize {
            1 + crate::net::N_MSG + crate::net::N_RAB
        }
        fn start(&self, v: &mut [f64], s: &Senses, _rng: &mut Rng) {
            v[0] = s.id;
        }
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            v[0] = s.id;
            v[1..1 + crate::net::N_MSG].copy_from_slice(&s.radio);
            v[1 + crate::net::N_MSG..].copy_from_slice(&s.rab_int);
            acts[0] = 0.0;
            acts[1] = 0.0;
        }
        fn emitters(&self, v: &[f64]) -> Option<[f64; 8]> {
            Some(self.sends[v[0] as usize])
        }
    }

    /// Robots placed by hand (x, y, heading), each sending `sends[id]` on its 8 emitters, two ticks: what each read,
    /// as (messages, intensities).
    fn board_world(msgs: &str, pos: &[(f64, f64, f64)], sends: Vec<[f64; 8]>) -> Vec<(Vec<f64>, Vec<f64>)> {
        let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}}, "robots": {{"n": {}}},
            "senses": ["proximity", "messages", "identity"], "messages": {}}}"#, pos.len(), msgs)).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Board { sends }), vec![]);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        for (i, &(x, y, th)) in pos.iter().enumerate() {
            w.x[i] = x;
            w.y[i] = y;
            w.th[i] = th;
        }
        w.start();
        w.step();
        w.step();
        let nm = crate::net::N_MSG;
        (0..pos.len()).map(|i| (w.minds[i].vars[1..1 + nm].to_vec(), w.minds[i].vars[1 + nm..].to_vec())).collect()
    }

    #[test]
    fn the_board_receives_by_sector_with_an_intensity_falling_with_the_square_of_the_distance() {
        // robot 0 faces +x; senders 10 cm ahead, 10 cm to its left, 12 cm to its right, each facing robot 0, sending on all emitters
        let all = |v: f64| [v; 8];
        let pos = [(0.0, 0.0, 0.0), (0.10, 0.0, PI), (0.0, 0.10, -PI / 2.0), (0.0, -0.12, PI / 2.0)];
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &pos, vec![all(0.0), all(0.3), all(0.5), all(0.7)]);
        let (m, int) = &r[0];
        assert_eq!((m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12]), (0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 0.7, 0.0), "{:?}", m);
        let i10 = (0.07f64 / 0.10).powi(2);
        let i12 = (0.07f64 / 0.12).powi(2);
        assert!((int[0] - i10).abs() < 1e-9 && (int[2] - i10).abs() < 1e-9 && (int[6] - i12).abs() < 1e-9, "on axis, (2r/d)^2: {:?}", int);
        assert!((m[0] - 3.0 / 8.0).abs() < 1e-12 && (m[2] - 0.7).abs() < 1e-12 && (m[1] - 0.5).abs() < 1e-12, "count, mean, max: {:?}", m);
        // the distance follows from the intensity: 2 r / sqrt(I)
        assert!((0.07 / int[6].sqrt() - 0.12).abs() < 1e-9);
        // the sensitivity: on axis, decoded up to the range, not beyond
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &[(0.0, 0.0, 0.0), (0.149, 0.0, PI)], vec![all(0.0), all(0.3)]);
        assert_eq!(r[0].0[5], 0.3);
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &[(0.0, 0.0, 0.0), (0.151, 0.0, PI)], vec![all(0.0), all(0.3)]);
        assert_eq!(r[0].0[0], 0.0);
        // off the axes the intensity falls with cos(e) cos(a): a sender 20 degrees off robot 0's axis, facing it
        let a = 20f64.to_radians();
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &[(0.0, 0.0, 0.0), (0.1 * a.cos(), 0.1 * a.sin(), PI + a)], vec![all(0.0), all(0.3)]);
        assert!((r[0].1[0] - i10 * a.cos()).abs() < 1e-9, "{:?}", r[0].1);
    }

    #[test]
    fn the_board_masks_the_weaker_message_in_a_sector_and_sends_by_direction() {
        let all = |v: f64| [v; 8];
        // two senders in robot 0's front sector (-17 and +17 degrees), neither hiding the other: the nearer one is decoded
        let pos = [(0.0, 0.0, 0.0), (0.10, -0.03, PI), (0.13, 0.04, PI)];
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &pos, vec![all(0.0), all(0.3), all(0.8)]);
        let m = &r[0].0;
        assert_eq!((m[5], m[2]), (0.3, 0.3), "the stronger copy masks the other: {:?}", m);
        assert!((m[0] - 1.0 / 6.0).abs() < 1e-12, "one message decoded: {:?}", m);
        // occlusion: three in a line, 10 cm apart: the ends do not hear each other
        let r = board_world(r#"{"range": 0.25, "board": true}"#, &[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, PI)], vec![all(0.0), all(0.0), all(0.6)]);
        assert_eq!(r[0].0[0], 0.0, "{:?}", r[0].0);
        let r = board_world(r#"{"range": 0.25, "board": true, "occlusion": false}"#, &[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, PI)], vec![all(0.0), all(0.0), all(0.6)]);
        assert_eq!(r[0].0[5], 0.6, "{:?}", r[0].0);
        // by direction: robot 1, 10 cm ahead of robot 0 and facing away (+x), sends only behind it (emitter 4): robot 0
        // hears it; only ahead (emitter 0): robot 0 does not
        let mut back = [0.0; 8];
        back[4] = 0.4;
        let mut front = [0.0; 8];
        front[0] = 0.4;
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], vec![all(0.0), back]);
        assert_eq!(r[0].0[5], 0.4);
        let r = board_world(r#"{"range": 0.15, "board": true}"#, &[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], vec![all(0.0), front]);
        assert_eq!(r[0].0[0], 0.0);
        // every decoded message lost
        let r = board_world(r#"{"range": 0.15, "board": true, "loss": 1}"#, &[(0.0, 0.0, 0.0), (0.1, 0.0, PI)], vec![all(0.0), all(0.3)]);
        assert_eq!(r[0].0[0], 0.0);
        // with the board, bearing and silent_zero are implied
        let sc = Json::parse(r#"{"duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 2}, "senses": ["messages"], "messages": {"board": true, "bearing": true}}"#).unwrap();
        assert!(Scenario::from_json(&sc).is_err());
    }

    #[test]
    fn state_machines_send_and_read_the_messages_as_networks_do() {
        // teachers and networks use the same functions
        for msgs in [r#"{"range": 0.15, "board": true}"#, r#"{"range": 0.15}"#] {
            let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}}, "robots": {{"n": 3}},
                "senses": ["messages", "identity"], "messages": {}}}"#, msgs)).unwrap()).unwrap();
            let c = Json::parse(r#"{"variables": {"mx": 0, "n": 0, "front": 0, "fi": 0},
                "machines": [{"states": {"a": {"do": "mx = msg_max; n = msg_count; front = msg0; fi = msg_int0; if id == 1 then { msg = 0.6 } else { if id == 2 then { msg = 0.2; msg_out4 = 0.9 } }"}}}]}"#).unwrap();
            let ctrl = Controller::from_json(&c, &sc.groups(), &[]).unwrap();
            assert!(ctrl.sends);
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            // robot 0 at the origin facing +x; robot 1 10 cm ahead facing it; robot 2 10 cm to its left, facing +y (away)
            for (i, &(x, y, th)) in [(0.0, 0.0, 0.0), (0.1, 0.0, PI), (0.0, 0.1, PI / 2.0)].iter().enumerate() {
                w.x[i] = x;
                w.y[i] = y;
                w.th[i] = th;
            }
            w.start();
            w.step();
            w.step();
            let v = &w.minds[0].vars;
            if msgs.contains("board") {
                // robot 2's emitter 4 (behind it, toward robot 0) sends 0.9 in place of its msg 0.2
                assert!((v[0] - 0.9).abs() < 1e-12 && (v[1] - 2.0 / 7.0).abs() < 1e-12 && (v[2] - 0.6).abs() < 1e-12, "{:?}", v);
                assert!((v[3] - 0.49).abs() < 1e-9, "intensity ahead: {:?}", v);
            } else {
                // without the board: one value per robot, msg (msg_outK are the board's)
                assert!((v[0] - 0.6).abs() < 1e-12 && (v[1] - 2.0 / 7.0).abs() < 1e-12 && v[3] == 0.0, "{:?}", v);
            }
        }
        // a controller that does not send is silent
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 2}, "senses": ["messages"], "messages": {"range": 0.5}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"mx": 0}, "machines": [{"states": {"a": {"do": "mx = msg_count"}}}]}"#).unwrap(), &sc.groups(), &[]).unwrap();
        assert!(!ctrl.sends);
    }

    /// A network stand-in for the tests of LEDs: it stands still, shows colour `colour`, and keeps what it saw.
    #[derive(Debug)]
    struct Lamp {
        colour: f64,
    }
    impl crate::controller::Policy for Lamp {
        fn buffer_len(&self) -> usize {
            crate::net::N_LED
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            v.copy_from_slice(&s.leds);
            acts[0] = 0.0;
            acts[1] = 0.0;
            acts[2] = self.colour;
        }
    }

    /// Robots placed by hand, every robot showing `colour`, two ticks (the LEDs set at the first are seen at the
    /// second): what each saw.
    fn led_world(leds: &str, senses: &str, pos: &[(f64, f64, f64)], colour: f64) -> Vec<Vec<f64>> {
        let sc = Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 3]}}, "robots": {{"n": {}}},
            "senses": {}, "leds": {}}}"#, pos.len(), senses, leds)).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Lamp { colour }), vec![]);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        for (i, &(x, y, th)) in pos.iter().enumerate() {
            w.x[i] = x;
            w.y[i] = y;
            w.th[i] = th;
        }
        w.start();
        w.step();
        w.step();
        (0..pos.len()).map(|i| w.minds[i].vars.clone()).collect()
    }

    #[test]
    fn leds_are_seen_in_range_and_not_behind_another() {
        let c = |n: f64| n / (n + 5.0);
        let nb = r#"["neighbours"]"#;
        let line = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.4, 0.0, 0.0)];
        // three in a line, 20 cm apart, colour 2: the middle one hides the ends from each other
        let r = led_world(r#"{"range": 0.5}"#, nb, &line, 2.0);
        assert!(r[0][0] == 0.0 && (r[0][1] - c(1.0)).abs() < 1e-12 && r[0][2] == 0.0, "{:?}", r[0]);
        assert!((r[1][1] - c(2.0)).abs() < 1e-12, "{:?}", r[1]);
        // the direction: robot 0 faces +x and sees the middle one ahead; the middle one sees one ahead, one behind
        assert!((r[0][5] - 1.0).abs() < 1e-12 && r[0][6].abs() < 1e-12, "{:?}", r[0]);
        assert!(r[1][5].abs() < 1e-12 && r[1][6].abs() < 1e-12, "{:?}", r[1]);
        // without occlusion, the ends see each other
        let r = led_world(r#"{"range": 0.5, "occlusion": false}"#, nb, &line, 2.0);
        assert!((r[0][1] - c(2.0)).abs() < 1e-12);
        // out of range; a range of its own (not the neighbours')
        let r = led_world(r#"{"range": 0.15}"#, nb, &line, 2.0);
        assert_eq!(r[1][1], 0.0);
        // with one colour, colour 3 shows as 1
        let r = led_world(r#"{"range": 0.5, "colours": 1}"#, nb, &line, 3.0);
        assert!((r[1][0] - c(2.0)).abs() < 1e-12 && r[1][2] == 0.0, "{:?}", r[1]);
        // an LED off is not seen
        let r = led_world(r#"{"range": 0.5}"#, nb, &line, 0.0);
        assert!(r[1].iter().all(|&x| x == 0.0));
        // without the sense "neighbours", nothing
        let r = led_world(r#"{"range": 0.5}"#, r#"["proximity"]"#, &line, 1.0);
        assert!(r[1].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn robots_are_placed_at_least_the_spacing_apart() {
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]},
            "robots": {"n": 10, "placement": {"circle": [0, 0, 0.35]}, "spacing": 0.15}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Lamp { colour: 0.0 }), vec![]);
        for seed in 1..20 {
            let w = World::new(&sc, &ctrl, Noise::none(), seed).unwrap();
            for i in 0..10 {
                assert!((w.x[i] * w.x[i] + w.y[i] * w.y[i]).sqrt() <= 0.35 + 1e-9);
                for j in 0..i {
                    assert!(((w.x[i] - w.x[j]).powi(2) + (w.y[i] - w.y[j]).powi(2)).sqrt() >= 0.15 - 1e-12);
                }
            }
        }
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 2, "spacing": 0.05}}"#).unwrap()).is_err(),
            "a spacing less than a diameter is refused");
    }

    /// Flashes one tick in `period`, robot i `i * shift` ticks before robot 0 (counting its own ticks).
    #[derive(Debug)]
    struct Flasher {
        period: i64,
        shift: i64,
    }
    impl crate::controller::Policy for Flasher {
        fn buffer_len(&self) -> usize {
            1
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            // its own count of ticks (the robots' clocks are offset: s.t differs between robots)
            let tick = v[0] as i64;
            v[0] += 1.0;
            acts[0] = 0.0;
            acts[1] = 0.0;
            acts[2] = if (tick + s.id as i64 * self.shift).rem_euclid(self.period) == 0 { 1.0 } else { 0.0 };
        }
    }

    #[test]
    fn flashes_spread_evenly_or_not() {
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 30, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 5}}"#).unwrap()).unwrap();
        let spec = |name: &str| crate::scenario::MeasureSpec { name: name.into(), params: Json::parse("{}").unwrap(), window: 20.0, min: None, max: None, label: None };
        let run = |period: i64, shift: i64| -> (f64, f64) {
            let ctrl = Controller::from_policy(Box::new(Flasher { period, shift }), vec![]);
            let mut spread = crate::measure::Meter::new(&spec("flash_spread"), &sc).unwrap();
            let mut reg = crate::measure::Meter::new(&spec("flash_regularity"), &sc).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            w.start();
            while w.t < sc.duration - 1e-9 {
                w.step();
                spread.observe(&w);
                reg.observe(&w);
            }
            (spread.value(), reg.value())
        };
        // five robots, one flash each every 2 s, 0.4 s apart: equal intervals
        let (s, r) = run(20, 4);
        assert!((s - 1.0).abs() < 1e-9 && (r - 1.0).abs() < 1e-9, "{} {}", s, r);
        // all together: regular, bunched (intervals 0, 0, 0, 0, 2 s: coefficient of variation 2, so 1 / 3)
        let (s, r) = run(20, 0);
        assert!((s - 1.0 / 3.0).abs() < 0.02 && (r - 1.0).abs() < 1e-9, "{} {}", s, r);
        // 0.3 s apart (intervals 0.3, 0.3, 0.3, 0.3, 0.8: coefficient of variation 0.5): regular, 2 / 3
        let (s, r) = run(20, 3);
        assert!((s - 2.0 / 3.0).abs() < 0.02 && (r - 1.0).abs() < 1e-9, "{} {}", s, r); // the window cuts a cycle
        // 0.1 s apart (coefficient of variation 1.5): 0.4, below random times (about 0.5)
        let (s, _) = run(20, 1);
        assert!((s - 0.4).abs() < 0.02, "{}", s);
    }

    /// Relays: sends `value` when it hears more than 0.1 and has not sent for more than `rest` ticks (-1: never sends;
    /// `always`: sends 1 at every tick).
    #[derive(Debug)]
    struct Relay {
        rest: i64,
        always: bool,
    }
    impl crate::controller::Policy for Relay {
        fn buffer_len(&self) -> usize {
            2
        }
        fn start(&self, v: &mut [f64], _s: &Senses, _rng: &mut Rng) {
            v[0] = 1e9;
        }
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            acts[0] = 0.0;
            acts[1] = 0.0;
            let heard = s.radio[0] > 0.0 && s.radio[2] > 0.1;
            if self.always || (self.rest >= 0 && heard && v[0] > self.rest as f64) {
                v[1] = 1.0;
                v[0] = 0.0;
            } else {
                v[1] = 0.0;
                v[0] += 1.0;
            }
        }
        fn radio(&self, v: &[f64]) -> Option<f64> {
            Some(v[1])
        }
    }

    #[test]
    fn a_message_put_into_a_robot_spreads_and_is_measured() {
        // six robots in a line, 20 cm apart, messages within 25 cm: each hears its neighbours only
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 40, "arena": {"circle": [0, 0, 3]},
            "robots": {"n": 6, "placement": {"rect": [0, 0, 1.2, 0.001]}}, "senses": ["messages"],
            "messages": {"range": 0.25}, "inject": {"first": 1, "every": 4}}"#).unwrap()).unwrap();
        let spec = |name: &str| crate::scenario::MeasureSpec { name: name.into(), params: Json::parse("{}").unwrap(), window: 30.0, min: None, max: None, label: None };
        let run = |rest: i64, always: bool| -> (f64, f64, usize, f64) {
            let ctrl = Controller::from_policy(Box::new(Relay { rest, always }), vec![]);
            let mut reach = crate::measure::Meter::new(&spec("wave_reach"), &sc).unwrap();
            let mut echo = crate::measure::Meter::new(&spec("wave_echo"), &sc).unwrap();
            let mut once = crate::measure::Meter::new(&spec("wave_once"), &sc).unwrap();
            let burst_spec = crate::scenario::MeasureSpec { params: Json::parse(r#"{"burst": 0.2}"#).unwrap(), ..spec("wave_once") };
            let mut short = crate::measure::Meter::new(&burst_spec, &sc).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 3).unwrap();
            for i in 0..6 {
                w.x[i] = 0.2 * i as f64 - 0.5;
                w.y[i] = 0.0;
            }
            w.start();
            while w.t < sc.duration - 1e-9 {
                w.step();
                reach.observe(&w);
                echo.observe(&w);
                once.observe(&w);
                short.observe(&w);
            }
            if rest == 3 && !always {
                assert!((short.value() - 1.0).abs() < 1e-12, "one relay of one tick per interval: {}", short.value());
            }
            if always {
                assert_eq!(short.value(), 0.0, "sending all the time is no relay");
            }
            (reach.value(), echo.value(), w.injections.len(), once.value())
        };
        // a relay that rests 3 ticks after sending: every wave reaches all, and dies out
        let (r, e, k, o) = run(3, false);
        assert_eq!(k, 10, "a message put in at 1 s, then every 4 s");
        assert!((r - 1.0).abs() < 1e-12 && e == 0.0, "{} {}", r, e);
        assert!((o - 1.0).abs() < 1e-12, "each robot relays each wave once: {}", o);
        // without rest, the message goes back and forth for ever
        let (r, e, _, o) = run(0, false);
        assert!((r - 1.0).abs() < 1e-12 && e > 0.3, "{} {}", r, e);
        assert!(o < 0.5, "relaying again and again: {}", o);
        // never relaying: only the source's neighbours hear (1 or 2 of 5)
        let (r, e, _, o) = run(-1, false);
        assert!(r > 0.1 && r < 0.45 && e == 0.0, "{} {}", r, e);
        assert!(o < 0.2, "never relaying (only the source, at most once, passes): {}", o);
        // sending at every tick: heard by all, but all echo
        let (r, e, _, o) = run(-1, true);
        assert!((r - 1.0).abs() < 1e-12 && (e - 1.0).abs() < 1e-12, "{} {}", r, e);
        assert!(o < 0.2, "sending all the time starts once, at the beginning (only each wave's source passes: at most once): {}", o);
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 1]}, "robots": {"n": 2}, "inject": {}}"#).unwrap()).is_err(),
            "a message put in needs the section messages");
        // an interval drawn each time between its bounds
        let sr = Scenario::from_json(&Json::parse(r#"{"duration": 100, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 3},
            "senses": ["messages"], "messages": {"range": 0.25}, "inject": {"first": 1, "every": [4, 6]}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Relay { rest: 3, always: false }), vec![]);
        let mut w = World::new(&sr, &ctrl, Noise::none(), 2).unwrap();
        w.start();
        while w.t < sr.duration - 1e-9 {
            w.step();
        }
        let gaps: Vec<f64> = w.injections.windows(2).map(|p| p[1].0 - p[0].0).collect();
        assert!(gaps.len() > 10 && gaps.iter().all(|&g| g >= 4.0 - 0.11 && g <= 6.0 + 0.11), "{:?}", gaps);
        assert!(gaps.iter().any(|&g| (g - gaps[0]).abs() > 0.15), "not all alike: {:?}", gaps);
    }

    /// A clock: its phase grows by (rate / 10 + slope x signal) dt (`follow`: 1 follows the signal, 0 ignores it; `fixed`:
    /// a frequency of its own instead), and its LED lights one tick when the phase passes 1.
    #[derive(Debug)]
    struct Tick {
        follow: f64,
        fixed: Option<f64>,
    }
    impl crate::controller::Policy for Tick {
        fn buffer_len(&self) -> usize {
            1
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            let f = self.fixed.unwrap_or(s.clock[0] / 10.0 + self.follow * 0.05 * s.clock[1]);
            v[0] += f * s.dt;
            acts[0] = 0.0;
            acts[1] = 0.0;
            acts[2] = if v[0] >= 1.0 {
                v[0] -= 1.0;
                1.0
            } else {
                0.0
            };
        }
    }

    /// The clock of `Tick`, but lit all the time except two ticks after each cycle (a dark blink).
    #[derive(Debug)]
    struct Dark;
    impl crate::controller::Policy for Dark {
        fn buffer_len(&self) -> usize {
            2
        }
        fn start(&self, _v: &mut [f64], _s: &Senses, _rng: &mut Rng) {}
        fn step(&self, v: &mut [f64], acts: &mut [f64], s: &Senses, _nbs: &[NbRec], _rng: &mut Rng) {
            v[0] += (s.clock[0] / 10.0 + 0.05 * s.clock[1]) * s.dt;
            if v[0] >= 1.0 {
                v[0] -= 1.0;
                v[1] = 2.0;
            }
            acts[0] = 0.0;
            acts[1] = 0.0;
            acts[2] = if v[1] > 0.0 { 0.0 } else { 1.0 };
            if v[1] > 0.0 {
                v[1] -= 1.0;
            }
        }
    }

    #[test]
    fn a_clock_is_scored_against_the_one_it_should_keep() {
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 200, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 5},
            "clock": {"rate": [0.5, 2], "signal": [-1, 1], "every": 20, "slope": 0.05}}"#).unwrap()).unwrap();
        let spec = crate::scenario::MeasureSpec { name: "pulse_timing".into(), params: Json::parse("{}").unwrap(), window: 150.0, min: None, max: None, label: None };
        let run = |follow: f64, fixed: Option<f64>, seed: u64| -> f64 {
            let ctrl = Controller::from_policy(Box::new(Tick { follow, fixed }), vec![]);
            let mut m = crate::measure::Meter::new(&spec, &sc).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), seed).unwrap();
            w.start();
            while w.t < sc.duration - 1e-9 {
                w.step();
                m.observe(&w);
            }
            m.value()
        };
        for seed in 1..4 {
            let good = run(1.0, None, seed);
            let deaf = run(0.0, None, seed);
            let wrong = run(1.0, Some(1.0), seed);
            assert!(good > 0.97, "the clock it should keep: {}", good);
            assert!(deaf < good - 0.05, "ignoring the signal: {} against {}", deaf, good);
            assert!(wrong < 0.35, "a frequency of its own (1 Hz, against 0.05 to 0.25): {}", wrong);
        }
        // a clock that keeps time but stays lit, blinking dark two ticks a cycle: with `pulse` (the longest a pulse may stay
        // lit) it scores 0; without, each relighting counts as a pulse
        {
            let short = crate::scenario::MeasureSpec { name: "pulse_timing".into(), params: Json::parse(r#"{"pulse": 0.2}"#).unwrap(), window: 150.0, min: None, max: None, label: None };
            let ctrl = Controller::from_policy(Box::new(Dark), vec![]);
            let (mut with_pulse, mut without) = (crate::measure::Meter::new(&short, &sc).unwrap(), crate::measure::Meter::new(&spec, &sc).unwrap());
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            w.start();
            while w.t < sc.duration - 1e-9 {
                w.step();
                with_pulse.observe(&w);
                without.observe(&w);
            }
            assert!(without.value() > 0.9, "relightings counted as pulses: {}", without.value());
            assert_eq!(with_pulse.value(), 0.0, "lit stretches are not pulses");
            let ctrl = Controller::from_policy(Box::new(Tick { follow: 1.0, fixed: None }), vec![]);
            let mut good = crate::measure::Meter::new(&short, &sc).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            w.start();
            while w.t < sc.duration - 1e-9 {
                w.step();
                good.observe(&w);
            }
            assert!(good.value() > 0.97, "one-tick pulses keep their score: {}", good.value());
        }
        // the plan: a rate within its bounds, signals within theirs, a cycle count that adds up
        let ctrl = Controller::from_policy(Box::new(Tick { follow: 1.0, fixed: None }), vec![]);
        let w = World::new(&sc, &ctrl, Noise::none(), 7).unwrap();
        let p = w.clock_plan.as_ref().unwrap();
        assert!(p.rate >= 0.5 && p.rate <= 2.0);
        assert!(p.sig.iter().flatten().all(|x| x.1 >= -1.0 && x.1 <= 1.0));
        assert!((p.cycles(0, 0.0, 50.0) + p.cycles(0, 50.0, 120.0) - p.cycles(0, 0.0, 120.0)).abs() < 1e-9);
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 1]}, "robots": {"n": 1}, "measures": [{"name": "pulse_timing"}]}"#).unwrap())
            .and_then(|sc| crate::measure::Meter::new(&sc.measures[0], &sc)).is_err(), "pulse_timing needs the section clock");
    }

    #[test]
    fn a_world_without_messages_reads_none() {
        let sc = Scenario::from_json(&Json::parse(r#"{"duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 2}, "senses": ["proximity"]}"#).unwrap()).unwrap();
        let ctrl = Controller::from_policy(Box::new(Radio { send: 1.0 }), vec![]);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.x[0] = 0.0;
        w.x[1] = 0.1;
        w.y[0] = 0.0;
        w.y[1] = 0.0;
        w.start();
        w.step();
        assert!(w.minds[0].vars.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn identical_sites_read_the_same_and_robots_forget_off_site() {
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1, "placement": {"circle": [1.5, 0, 0.01]}},
            "senses": ["ground"], "forget_off_site": 1,
            "areas": [{"id": 1, "sensed": 1, "circle": [-1, 0, 0.3]}, {"id": 2, "sensed": 1, "circle": [0.5, 0, 0.3]}]}"#).unwrap()).unwrap();
        assert_eq!(sc.ground_at(-1.0, 0.0).0, 1.0);
        assert_eq!(sc.ground_at(0.5, 0.0).0, 1.0);
        assert_eq!(sc.area_at(0.5, 0.0).0, 2.0);
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"x": 0},
            "machines": [{"states": {"a": {"do": "x += 1", "transitions": [{"to": "b", "if": "x > 5"}]}, "b": {}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        for _ in 0..8 {
            w.step();
        }
        assert_eq!(w.minds[0].state[0], 1, "moved to b before forgetting");
        for _ in 0..5 {
            w.step();
        }
        assert_eq!(w.resets, 1);
        assert!(w.minds[0].vars[0] < 5.0, "variables restarted from their initial values");
        for _ in 0..50 {
            w.step();
        }
        assert_eq!(w.resets, 1, "forgets once per time off the sites");
    }

    #[test]
    fn objects_are_sensed_picked_up_and_put_down() {
        // one robot standing on three objects
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1, "placement": {"circle": [0, 0, 0.001]}},
            "senses": ["objects", "gripper"],
            "objects": {"n": 3, "range": 0.2, "placement": {"circle": [0, 0, 0.02]}}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"seen": 0, "left": 0, "far": 0},
            "machines": [{"states": {
              "a": {"do": "seen = obj_count; grip = 1", "transitions": [{"to": "b", "if": "carrying == 1"}]},
              "b": {"enter": "left = obj_count", "do": "speed = vmax; far = obj_dist", "transitions": [{"to": "c", "if": "t_state > 1"}]},
              "c": {"enter": "grip = 0; speed = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = crate::scenario::MeasureSpec {
            name: "largest_pile".into(),
            params: Json::parse(r#"{"link": 0.05}"#).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let pile = crate::measure::Meter::new(&spec, &sc).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        assert_eq!(w.obj_x.len(), 3);
        assert_eq!(pile.instant(&w), Some(1.0));
        w.step();
        assert_eq!(w.minds[0].vars[0], 3.0, "three objects sensed");
        assert!(w.holds[0], "the closing gripper took one");
        assert_eq!(w.obj_x.len(), 2);
        assert!((pile.instant(&w).unwrap() - 2.0 / 3.0).abs() < 1e-12, "a carried object is in no pile");
        w.step();
        assert_eq!(w.minds[0].vars[1], 2.0, "two left on the floor");
        for _ in 0..30 {
            w.step();
        }
        assert!(!w.holds[0]);
        assert_eq!(w.obj_x.len(), 3);
        // put down where the robot stood: about 1 s at 12 cm/s from the two others
        let d = (w.obj_x[2].powi(2) + w.obj_y[2].powi(2)).sqrt();
        assert!(d > 0.1 && d < 0.16, "{}", d);
        assert!((w.minds[0].vars[2] - d).abs() < 0.03, "distance to the nearest object: {} vs {}", w.minds[0].vars[2], d);
        assert!((pile.instant(&w).unwrap() - 2.0 / 3.0).abs() < 1e-12);
        // without the sense, the names are refused
        let no_sense = vec!["gripper".to_string()];
        let c = Json::parse(r#"{"machines": [{"states": {"a": {"do": "speed = obj_count"}}}]}"#).unwrap();
        assert!(Controller::from_json(&c, &no_sense, &[]).unwrap_err().contains("objects"));
    }

    #[test]
    fn fields_are_read_where_the_robot_stands() {
        // one fixed bump (height 1, width 0.5) at the origin over a background of 0.1, and a second field of random bumps
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1, "placement": {"circle": [0.5, 0, 0.000001]}},
            "senses": ["fields"],
            "fields": [{"base": 0.1, "bumps": [{"x": 0, "y": 0, "h": 1, "w": 0.5}]},
                       {"random": {"n": [2, 3], "h": [0.5, 1], "w": [0.2, 0.4], "placement": {"circle": [0, 0, 1]}}}]}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0, "b": 0},
            "machines": [{"states": {"s": {"do": "a = field1; b = field2"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 3).unwrap();
        w.start();
        w.step();
        let expect = 0.1 + (-0.25f64 / 0.5).exp();
        assert!((w.minds[0].vars[0] - expect).abs() < 1e-3, "{} against {}", w.minds[0].vars[0], expect);
        assert!((2..=3).contains(&w.field_bumps[1].1.len()), "random bumps drawn");
        assert!((w.minds[0].vars[1] - w.field_value(1, w.x[0], w.y[0])).abs() < 1e-3);
        // a field is a sense: without the group "fields" a controller may not read it
        let sc2 = Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1},
            "fields": [{"base": 0.1}]}"#).unwrap()).unwrap();
        assert!(Controller::from_json(&Json::parse(r#"{"variables": {"a": 0}, "machines": [{"states": {"s": {"do": "a = field1"}}}]}"#).unwrap(), &sc2.senses, &[]).is_err());
    }

    #[test]
    fn events_appear_and_vanish_on_a_field() {
        // events of one kind, frequent and short, over a field of background 0.1; a robot stands still
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 200, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1, "placement": {"circle": [0, 0, 0.000001]}},
            "senses": ["fields"],
            "fields": [{"base": 0.1, "events": [{"rate": 0.05, "h": [1, 1], "w": [0.5, 0.5], "duration": [10, 10], "placement": {"circle": [0, 0, 0.1]}, "interesting": true}]}],
            "measures": [{"name": "event_response", "count": 1, "radius": 0.3, "hold": 5}]}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0},
            "machines": [{"states": {"s": {"do": "a = field1; speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 5).unwrap();
        assert!(!w.events.is_empty(), "events drawn");
        let (_, t0, t1, ..) = w.events[0];
        assert!((t1 - t0 - 10.0).abs() < 1e-9);
        w.start();
        let mut seen_high = false;
        let mut seen_low_after = false;
        while w.t < 200.0 - 1e-9 {
            w.step();
            let inside = w.events.iter().any(|e| w.t - sc.dt >= e.1 + 0.2 && w.t - sc.dt < e.2 - 0.2);
            let a = w.minds[0].vars[0];
            if inside && a > 0.9 {
                seen_high = true;
            }
            if w.t > t1 + 1.0 && !w.events.iter().any(|e| w.t - sc.dt >= e.1 - 0.2 && w.t - sc.dt < e.2 + 0.2) && (a - 0.1).abs() < 1e-6 {
                seen_low_after = true;
            }
        }
        assert!(seen_high, "the robot reads the event while it lasts");
        assert!(seen_low_after, "and the background when it has gone");
    }

    #[test]
    fn front_ground_sensor_rotates_with_the_robot_and_does_not_move_transfer() {
        let scenario = |extra: &str| Scenario::from_json(&Json::parse(&format!(r#"{{
            "duration":10, "arena":{{"circle":[0,0,2]}}, "robots":{{"n":1,"radius":0.05}},
            "senses":["ground","gripper"], "automatic_transfer":true, {}
            "areas":[{{"id":1,"kind":"source","nest":3,"circle":[-1,0,0.2]}},
                     {{"id":3,"kind":"nest","sensed":7,"value":0.6,"circle":[0,0,0.3]}}]}}"#, extra)).unwrap());
        assert!(scenario(r#""ground_sensor":"back","#).is_err());
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines":[{"states":{"a":{"do":"speed = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        for setting in ["", r#""ground_sensor":"center","#, r#""ground_sensor":"front","#] {
            let sc = scenario(setting).unwrap();
            let front = setting.contains("front");
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            w.x[0] = -1.;
            w.y[0] = 0.;
            w.start();
            assert_eq!(w.carrying[0], 0);
            w.x[0] = 0.;
            w.y[0] = 0.34;
            w.th[0] = -PI / 2.;
            let s = w.sense(0);
            assert_eq!((s.ground, s.ground_value), if front { (7., 0.6) } else { (0., 0.) });
            w.step();
            assert_eq!(w.carrying[0], 0, "sensor alone cannot deliver");
            w.y[0] = 0.26;
            w.th[0] = PI / 2.;
            assert_eq!(w.sense(0).ground, if front { 0. } else { 7. });
            assert_eq!(w.area_at(w.x[0], w.y[0]), Some(1));
            w.step();
            assert_eq!(w.delivered_by, [1, 0], "the centre is inside even when the sensor is out");
            w.th[0] = -PI / 2.;
            assert_eq!(w.sense(0).ground, 7.);
            w.area_off[1] = (1., 0.);
            assert_eq!(w.sense(0).ground, 0.);
        }
    }

    #[test]
    fn automatic_transfer_keeps_one_item_until_its_nest() {
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena":{"circle":[0,0,2]}, "robots":{"n":1},
            "senses":["gripper"], "automatic_transfer":true,
            "areas":[{"id":1,"kind":"source","nest":3,"circle":[-1,0,0.2]},
                     {"id":2,"kind":"source","circle":[1,0,0.2]},
                     {"id":3,"kind":"nest","circle":[0,0,0.2]},
                     {"id":4,"kind":"nest","circle":[0,1,0.2]}]}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines":[{"states":{"a":{"do":"grip = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.x[0] = -1.;
        w.y[0] = 0.;
        w.start();
        assert_eq!(w.carrying[0], 0);
        for (x, y) in [(-1.,0.), (1.,0.), (0.5,0.), (0.,1.)] {
            w.x[0] = x;
            w.y[0] = y;
            w.step();
            assert_eq!(w.carrying[0], 0);
            assert_eq!(w.picks, 1);
            assert!(w.deliveries.is_empty());
        }
        w.y[0] = 0.;
        w.step();
        w.step();
        assert_eq!(w.carrying[0], -1);
        assert_eq!(w.delivered_by, [1,0,0,0]);
        w.x[0] = 1.;
        w.step();
        w.x[0] = 0.;
        w.step();
        assert_eq!(w.picks_by, [1,1,0,0]);
        assert_eq!(w.picks_by, w.delivered_by);
    }

    #[test]
    fn demand_per_item_falls_with_deliveries_from_the_source() {
        // one robot loads on source 1, drives to the nest and delivers; source 2 is left alone
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 30, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1, "placement": {"circle": [-1, 0, 0.01]}},
            "senses": ["ground", "gripper"],
            "areas": [{"id": 1, "kind": "source", "sensed": 2, "value": 0.5, "circle": [-1, 0, 0.3]},
                      {"id": 2, "kind": "source", "sensed": 2, "value": 0.5, "circle": [1, 1.5, 0.2]},
                      {"id": 3, "kind": "nest", "sensed": 1, "circle": [0, 0, 2]}],
            "demand": {"areas": [1, 2], "need": [0.5, 0.5], "rate": 0.01, "per_item": 0.2}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{
            "machines": [{"states": {"a": {"do": "grip = ground == 1 ? 0 : 1; turn = 0; speed = 0.05"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        for _ in 0..200 {
            w.step();
        }
        assert_eq!(w.deliveries.len(), 1, "one item delivered");
        // both grow by 0.01 x 0.5 per second for 20 s; source 1 lost 0.2 for its delivery
        assert!((w.values[1] - 0.6).abs() < 1e-6, "{}", w.values[1]);
        assert!((w.values[0] - 0.4).abs() < 1e-6, "{}", w.values[0]);
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1},
            "areas": [{"id": 1, "circle": [0, 0, 0.3]}], "demand": {"areas": [1], "need": [0.5], "rate": 0.1, "per_item": 0.1}}"#).unwrap()).is_err(),
            "per_item needs sources");
    }

    #[test]
    fn an_item_from_a_paired_source_is_delivered_only_in_its_nest() {
        // two robots load at source 1; type 0 drives east into nest 3, type 1 north into nest 2
        let scenario = |paired: bool| {
            let nest = if paired { r#", "nest": 3"# } else { "" };
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 12, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 2, "types": [1, 1]}}, "senses": ["ground", "gripper"],
                "areas": [{{"id": 1, "kind": "source", "sensed": 2, "circle": [-1, 0, 0.3]{}}},
                          {{"id": 2, "kind": "nest", "sensed": 1, "circle": [-1, 0.8, 0.2]}},
                          {{"id": 3, "kind": "nest", "sensed": 1, "circle": [-0.2, 0, 0.2]}},
                          {{"id": 4, "kind": "source", "sensed": 2, "circle": [1, 1, 0.2]}}]}}"#, nest)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{
            "machines": [{"states": {"a": {"do": "grip = ground == 1 ? 0 : 1; turn = 0; speed = 0.1"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let rate = |sources: &str| crate::scenario::MeasureSpec {
            name: "delivery_rate".into(),
            params: Json::parse(&format!(r#"{{{}}}"#, sources)).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let run = |sc: &Scenario| {
            let mut meters: Vec<crate::measure::Meter> =
                ["", r#""sources": [1]"#, r#""sources": [4]"#].iter().map(|s| crate::measure::Meter::new(&rate(s), sc).unwrap()).collect();
            let mut w = World::new(sc, &ctrl, Noise::none(), 1).unwrap();
            for i in 0..2 {
                w.x[i] = -1.0;
                w.y[i] = if w.typ[i] == 0.0 { -0.05 } else { 0.05 };
                w.th[i] = if w.typ[i] == 0.0 { 0.0 } else { PI / 2.0 };
            }
            w.start();
            for _ in 0..120 {
                w.step();
                meters.iter_mut().for_each(|m| m.observe(&w));
            }
            (w.deliveries.len(), meters.iter().map(|m| m.value()).collect::<Vec<f64>>())
        };
        // without pairing both items are delivered; paired, the one released in nest 2 is lost
        let (free, v_free) = run(&scenario(false));
        assert_eq!(free, 2);
        let (paired, v_paired) = run(&scenario(true));
        assert_eq!(paired, 1, "only the item released in nest 3");
        // per robot per minute over the 12 s of the run: 2 items are 2 / 2 / 0.2 = 5
        assert!((v_free[0] - 5.0).abs() < 1e-9 && (v_free[1] - 5.0).abs() < 1e-9 && v_free[2] == 0.0, "{:?}", v_free);
        assert!((v_paired[0] - 2.5).abs() < 1e-9 && (v_paired[1] - 2.5).abs() < 1e-9 && v_paired[2] == 0.0, "{:?}", v_paired);
        // a nest must be a nest, and 'sources' must list sources
        let bad = |areas: &str| Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 1, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 1}}, "areas": [{}]}}"#, areas)).unwrap()).is_err();
        assert!(bad(r#"{"id": 1, "kind": "source", "nest": 2, "circle": [0, 0, 0.2]}, {"id": 2, "circle": [1, 0, 0.2]}"#));
        assert!(bad(r#"{"id": 1, "kind": "nest", "nest": 2, "circle": [0, 0, 0.2]}, {"id": 2, "kind": "nest", "circle": [1, 0, 0.2]}"#));
        assert!(crate::measure::Meter::new(&rate(r#""sources": [3]"#), &scenario(true)).is_err());
    }

    #[test]
    fn a_demand_schedule_changes_the_needs_at_its_times() {
        // two task areas nobody stands on: each demand grows by rate x its need per second
        let scenario = |schedule: &str| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 3, "placement": {{"circle": [1.4, -1.0, 0.2]}}}}, "senses": ["ground"],
                "areas": [{{"id": 1, "circle": [-1, 0, 0.3]}}, {{"id": 2, "circle": [0, 1, 0.3]}}],
                "demand": {{"areas": [1, 2], "need": [0.5, 0.1], "rate": 0.1{}}}}}"#, schedule)).unwrap()).unwrap()
        };
        let sc = scenario(r#", "schedule": [{"at": [2, 3], "need": [0.2, 0.3]}, {"at": 5, "need": [0, 1]}]"#);
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": ["random_walk()"]}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let before = crate::scenario::MeasureSpec { name: "demand_before".into(), params: Json::parse("{}").unwrap(), window: 1.0, min: None, max: None, label: None };
        let mut m_before = crate::measure::Meter::new(&before, &sc).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::standard(), 3).unwrap();
        let (t1, t2) = (w.schedule_times[0], w.schedule_times[1]);
        assert!((2.0..3.0).contains(&t1) && t2 == 5.0 && w.change_time == t1, "{} {}", t1, t2);
        assert!(World::new(&sc, &ctrl, Noise::standard(), 4).unwrap().schedule_times[0] != t1, "another run, another time");
        // the same scenario without a schedule: robots move alike
        let plain = scenario("");
        let mut w0 = World::new(&plain, &ctrl, Noise::standard(), 3).unwrap();
        w.start();
        w0.start();
        let mut highest = Vec::new();
        for _ in 0..100 {
            w.step();
            w0.step();
            m_before.observe(&w);
            if w.tick % 10 == 0 && w.t <= t1 + 1e-9 && w.t >= t1 - 1.0 - 1e-9 {
                highest.push(w.values[0].max(w.values[1]));
            }
        }
        assert_eq!(w.x, w0.x, "a schedule leaves the other draws alone");
        // ticks before the first change, between the two, after the second (each tick adds rate x need x dt)
        let c1 = (0..100).filter(|&k| (k as f64) * 0.1 < t1).count() as f64;
        let expect0 = 0.01 * (0.5 * c1 + 0.2 * (50.0 - c1));
        let expect1 = 0.01 * (0.1 * c1 + 0.3 * (50.0 - c1) + 1.0 * 50.0);
        assert!((w.values[0] - expect0).abs() < 1e-9, "{} against {}", w.values[0], expect0);
        assert!((w.values[1] - expect1).abs() < 1e-9, "{} against {}", w.values[1], expect1);
        // demand_before: the window before the first scheduled change
        assert!(!highest.is_empty() && (m_before.value() - highest.iter().sum::<f64>() / highest.len() as f64).abs() < 1e-12);
        // errors: overlapping times, a need of the wrong length, both change and schedule
        let bad = |s: &str| Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 10, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 1}},
            "areas": [{{"id": 1, "circle": [-1, 0, 0.3]}}, {{"id": 2, "circle": [0, 1, 0.3]}}],
            "demand": {{"areas": [1, 2], "need": [0.5, 0.1], "rate": 0.1, {}}}}}"#, s)).unwrap()).is_err();
        assert!(bad(r#""schedule": [{"at": [2, 4], "need": [0, 1]}, {"at": [3, 5], "need": [1, 0]}]"#));
        assert!(bad(r#""schedule": [{"at": [2, 4], "need": [0, 1, 0]}]"#));
        assert!(bad(r#""change": 3, "schedule": [{"at": [2, 4], "need": [0, 1]}]"#));
        assert!(!bad(r#""schedule": [{"at": [2, 4], "need": [0, 1]}, {"at": [4, 5], "need": [1, 0]}]"#));
    }

    #[test]
    fn demand_grows_with_need_falls_with_work_and_the_needs_swap() {
        // two robots standing on area 1; nobody on area 2
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 2, "placement": {"circle": [-1, 0, 0.15]}},
            "senses": ["ground"],
            "areas": [{"id": 1, "sensed": 1, "value": 0.5, "circle": [-1, 0, 0.3]}, {"id": 2, "sensed": 1, "circle": [1, 0, 0.3]}],
            "demand": {"areas": [1, 2], "need": [0.75, 0.25], "rate": 0.1, "change": 5}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"g": 0},
            "machines": [{"states": {"a": {"do": "g = ground_value"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        assert_eq!(w.change_time, 5.0);
        for _ in 0..20 {
            w.step();
        }
        // area 1: 0.1 x (0.75 - 1) per second; area 2: 0.1 x 0.25 per second
        assert!((w.values[0] - 0.45).abs() < 1e-9, "{}", w.values[0]);
        assert!((w.values[1] - 0.05).abs() < 1e-9, "{}", w.values[1]);
        let before = w.values[0];
        w.step();
        assert_eq!(w.minds[0].vars[0], before, "the ground reads the demand of the area under the robot");
        for _ in 0..49 {
            w.step();
        }
        // 5 s with the first needs, then 2 s with the needs exchanged
        assert!((w.values[0] - (0.375 - 0.15)).abs() < 1e-9, "{}", w.values[0]);
        assert!((w.values[1] - (0.125 + 0.15)).abs() < 1e-9, "{}", w.values[1]);
        for _ in 0..30 {
            w.step();
        }
        assert_eq!(w.values[0], 0.0, "a demand does not fall below 0");
    }

    #[test]
    fn objects_and_demand_leave_the_other_draws_alone() {
        let base = r#"{"duration": 10, "arena": {"circle": [0, 0, 1]}, "robots": {"n": 5}, "senses": ["ground"],
            "areas": [{"id": 1, "circle": [0, 0, 0.3]}]"#;
        let plain = Scenario::from_json(&Json::parse(&format!("{}}}", base)).unwrap()).unwrap();
        let more = Scenario::from_json(&Json::parse(&format!(
            r#"{}, "objects": {{"n": 40}}, "demand": {{"areas": [1], "need": [0.5], "rate": 0.01, "change": [2, 8]}}}}"#, base)).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": ["random_walk()"]}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w0 = World::new(&plain, &ctrl, Noise::standard(), 7).unwrap();
        let mut w1 = World::new(&more, &ctrl, Noise::standard(), 7).unwrap();
        let w2 = World::new(&more, &ctrl, Noise::standard(), 8).unwrap();
        assert!(w1.change_time >= 2.0 && w1.change_time <= 8.0 && w2.change_time >= 2.0 && w2.change_time <= 8.0);
        assert!(w1.change_time != w2.change_time, "the time of change differs from run to run");
        assert_eq!(w1.obj_x.len(), 40);
        w0.start();
        w1.start();
        for _ in 0..50 {
            w0.step();
            w1.step();
        }
        assert_eq!(w0.x, w1.x, "robots start and move alike with and without the new features");
        assert_eq!(w0.th, w1.th);
    }

    #[test]
    fn a_failed_robot_stops_and_keeps_its_led_and_alarms_are_scored() {
        // three robots side by side; one of them fails at a time between 2 and 3 s
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 20, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 3, "placement": {"rect": [0, 0, 0.6, 0.05]}},
            "senses": ["neighbours", "led"], "faults": {"n": 1, "time": [2, 3]}}"#).unwrap()).unwrap();
        // every robot turns on the spot, counts its ticks and shows colour 1; from 5 s on it shows the alarm
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"k": 0},
            "machines": [{"states": {"a": {"do": "k += 1; turn = 1; led = k > 50 ? 2 : 1"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = |name: &str| crate::scenario::MeasureSpec {
            name: name.into(),
            params: Json::parse(r#"{"delay": 4}"#).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let mut detect = crate::measure::Meter::new(&spec("fault_detection"), &sc).unwrap();
        let mut alarm = crate::measure::Meter::new(&spec("false_alarm"), &sc).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 4).unwrap();
        let who = (0..3).find(|&i| w.fail_time[i].is_finite()).unwrap();
        assert_eq!(w.fail_time.iter().filter(|t| t.is_finite()).count(), 1);
        assert!(w.fail_time[who] >= 2.0 && w.fail_time[who] <= 3.0);
        assert!(World::new(&sc, &ctrl, Noise::none(), 5).unwrap().fail_time != w.fail_time, "another run, another failure");
        w.start();
        for _ in 0..60 {
            w.step();
            detect.observe(&w);
            alarm.observe(&w);
        }
        // at 6 s: the failed robot stopped counting when it failed, stands still, and still shows colour 1
        assert!(w.failed[who] && w.failed.iter().filter(|&&f| f).count() == 1);
        let ticks = w.minds[who].vars[0];
        assert!((ticks - (w.fail_time[who] / 0.1).ceil()).abs() <= 1.0, "{} ticks, failed at {}", ticks, w.fail_time[who]);
        assert_eq!(w.minds[who].acts[..4], [0.0, 0.0, 1.0, 0.0]);
        let other = (who + 1) % 3;
        assert_eq!(w.minds[other].vars[0], 60.0);
        assert_eq!(w.minds[other].acts[2], 2.0);
        // the alarm came 5 s after the start, within 4 s of the failure, from robots in range: detected, and no false alarm
        assert_eq!(detect.value(), 1.0);
        assert_eq!(alarm.value(), 0.0);
        // with one second to notice, the same alarm comes too late
        let mut late = crate::measure::Meter::new(
            &crate::scenario::MeasureSpec { params: Json::parse(r#"{"delay": 1}"#).unwrap(), ..spec("fault_detection") }, &sc).unwrap();
        let mut w2 = World::new(&sc, &ctrl, Noise::none(), 4).unwrap();
        w2.start();
        for _ in 0..60 {
            w2.step();
            late.observe(&w2);
        }
        assert_eq!(late.value(), 0.0);
        // a robot showing the alarm with no failed robot in range: every tick of it is a false alarm
        let far = Scenario::from_json(&Json::parse(r#"{
            "duration": 20, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 3, "placement": {"rect": [0, 0, 3.4, 0.05]}},
            "senses": ["neighbours", "led"], "neighbour_range": 0.1, "faults": {"n": 1, "time": [2, 3]}}"#).unwrap()).unwrap();
        let mut alarm = crate::measure::Meter::new(&spec("false_alarm"), &far).unwrap();
        let mut w3 = World::new(&far, &ctrl, Noise::none(), 4).unwrap();
        w3.start();
        for _ in 0..100 {
            w3.step();
            alarm.observe(&w3);
        }
        // two working robots show the alarm from tick 51 to tick 100, of about 3 x 100 - 75 working-robot ticks
        assert!(alarm.value() > 0.4 && alarm.value() < 0.5, "{}", alarm.value());
    }

    #[test]
    fn the_wall_measures_count_sectors_and_blocks_in_the_band() {
        let scenario = |x: f64| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"circle": [0, 0, 1.5]}}, "robots": {{"n": 1, "placement": {{"circle": [{x}, 0, 0.036]}}}},
                "senses": ["objects", "gripper", "light"], "light": {{"x": 0, "y": 0, "falloff": 0.6}},
                "objects": {{"n": 4, "placement": {{"circle": [{x}, 0, 0.036]}}}}}}"#, x = x)).unwrap()).unwrap()
        };
        let spec = |name: &str| crate::scenario::MeasureSpec {
            name: name.into(),
            params: Json::parse(r#"{"radius": 0.6, "width": 0.1, "sectors": 36}"#).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "grip = 1"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        // four blocks at 0.6 m from the lamp, all in one sector of 10 degrees
        let sc = scenario(0.6);
        let (wall, share) = (crate::measure::Meter::new(&spec("wall"), &sc).unwrap(), crate::measure::Meter::new(&spec("wall_share"), &sc).unwrap());
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        assert!((wall.instant(&w).unwrap() - 1.0 / 36.0).abs() < 1e-12);
        assert_eq!(share.instant(&w), Some(1.0));
        w.step();
        assert!(w.holds[0], "the robot took a block");
        assert!((share.instant(&w).unwrap() - 0.75).abs() < 1e-12, "a carried block is not in the wall");
        // the same blocks 0.3 m from the lamp: none in the band
        let sc = scenario(0.3);
        let (wall, share) = (crate::measure::Meter::new(&spec("wall"), &sc).unwrap(), crate::measure::Meter::new(&spec("wall_share"), &sc).unwrap());
        let w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        assert_eq!(wall.instant(&w), Some(0.0));
        assert_eq!(share.instant(&w), Some(0.0));
        // the trace tells the pages where the wall is
        assert!(wall.describe().get("radius").and_then(|x| x.as_f64()) == Some(0.6) && wall.describe().get("width").and_then(|x| x.as_f64()) == Some(0.1));
    }

    /// A world with n robots standing against a load at the origin, each at the
    /// given angle around it (rad) and facing its centre, driving at full speed.
    fn pushers(angles: &[f64]) -> (Scenario, Controller) {
        let sc = Scenario::from_json(&Json::parse(&format!(r#"{{
            "duration": 10, "arena": {{"rect": [0, 0, 4, 3]}}, "robots": {{"n": {}}},
            "senses": ["proximity", "load", "light", "light_direction"],
            "light": {{"x": 1.2, "y": 0, "falloff": 1000000}},
            "load": {{"x": 0, "y": 0, "radius": 0.15, "weight": 2.5, "range": 1.0}}}}"#, angles.len())).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"p": 0, "l": 0, "s": 0, "d": 0, "b": 0, "ld": 0},
            "machines": [{"states": {"a": {"do": "speed = vmax; turn = 0; p = prox0; l = light; s = load_seen; d = load_dist; b = load_bearing; ld = light_dir"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        (sc, ctrl)
    }

    fn place(w: &mut World, angles: &[f64]) {
        for (i, a) in angles.iter().enumerate() {
            w.x[i] = 0.185 * a.cos();
            w.y[i] = 0.185 * a.sin();
            w.th[i] = wrap_angle(a + PI);
        }
    }

    #[test]
    fn two_robots_cannot_move_the_load_three_move_it_slowly_and_opposite_pushes_cancel() {
        let side = 22f64.to_radians();
        // two robots side by side behind the load, pushing the same way
        let two = [PI - side / 2.0, PI + side / 2.0];
        let (sc, ctrl) = pushers(&two);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        assert_eq!(w.load, Some((0.0, 0.0)));
        place(&mut w, &two);
        w.start();
        w.step();
        assert!((w.load_push - 2.0 * (side / 2.0).cos()).abs() < 1e-9, "push {}", w.load_push);
        for i in 0..2 {
            assert!(w.minds[i].vars[0] > 0.99, "the proximity sensor in front reads the load: {}", w.minds[i].vars[0]);
            assert_eq!(w.minds[i].vars[1], 0.0, "behind the load the beacon is hidden");
            assert_eq!(w.minds[i].vars[5], 0.0, "and so is its direction");
            assert_eq!(w.minds[i].vars[2], 1.0);
            assert!((w.minds[i].vars[3] - 0.185).abs() < 1e-9 && w.minds[i].vars[4].abs() < 1e-9, "the load is 18.5 cm ahead");
        }
        for _ in 0..49 {
            w.step();
            assert!(w.load_push < 2.0, "two robots push with less than 2");
        }
        assert_eq!(w.load, Some((0.0, 0.0)), "two robots: the load does not move");
        for i in 0..2 {
            let d = (w.x[i].powi(2) + w.y[i].powi(2)).sqrt();
            assert!(d >= 0.185 - 1e-6, "robots cannot enter the load: {}", d);
        }
        // three robots: the push is 1 + 2 cos 22 = 2.85, just over the weight of 2.5
        let three = [PI, PI - side, PI + side];
        let (sc, ctrl) = pushers(&three);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        place(&mut w, &three);
        w.start();
        w.step();
        let p = 1.0 + 2.0 * side.cos();
        assert!((w.load_push - p).abs() < 1e-6);
        let v = 0.12 * (1.0 - 2.5 / p);
        let (lx, ly) = w.load.unwrap();
        assert!((lx - v * 0.1).abs() < 1e-9 && ly.abs() < 1e-9, "one tick at vmax (1 - W / P) = {} m/s: {}", v, lx);
        for _ in 0..49 {
            w.step();
        }
        let (lx, ly) = w.load.unwrap();
        assert!(lx > 0.04 && lx < 5.0 * v + 1e-6 && ly.abs() < 1e-3, "slow motion away from the pushers: {} {}", lx, ly);
        assert!(lx < 0.2 * 0.12 * 5.0, "less than a fifth of a robot's speed");
        // three robots on each side: the pushes cancel
        let six = [PI, PI - side, PI + side, 0.0, side, -side];
        let (sc, ctrl) = pushers(&six);
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        place(&mut w, &six);
        w.start();
        w.step();
        assert!(w.load_push < 1e-9, "opposite pushes cancel: {}", w.load_push);
        // the robot on the beacon's side sees it, straight behind
        assert!(w.minds[3].vars[1] > 0.999 && (w.minds[3].vars[5].abs() - PI).abs() < 1e-9, "{} {}", w.minds[3].vars[1], w.minds[3].vars[5]);
        for _ in 0..49 {
            w.step();
        }
        assert!(w.load_push < 0.1, "opposite pushes cancel: {}", w.load_push);
        assert_eq!(w.load, Some((0.0, 0.0)));
        // five robots that steer at the load push it to the wall, which stops it
        let five = [PI, PI - side, PI + side, PI - 2.0 * side, PI + 2.0 * side];
        let (sc, _) = pushers(&five);
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "speed = vmax; turn = clamp(3 * load_bearing, -wmax, wmax)"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        place(&mut w, &five);
        w.start();
        for _ in 0..1500 {
            w.step();
        }
        let (lx, ly) = w.load.unwrap();
        assert!((lx - (2.0 - 0.15)).abs() < 1e-6 && ly.abs() < 1.35 + 1e-9, "pushed for 150 s, the load stops at the wall: {} {}", lx, ly);
        // a robot standing against the load without driving at it does not push
        let (sc, _) = pushers(&[PI]);
        let still = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "speed = 0; turn = 1"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &still, Noise::none(), 1).unwrap();
        place(&mut w, &[PI]);
        w.start();
        w.step();
        assert_eq!(w.load_push, 0.0);
    }

    #[test]
    fn a_load_of_weight_4_needs_five_robots_side_by_side() {
        let side = 22f64.to_radians();
        let world = |angles: &[f64]| {
            let sc = Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"rect": [0, 0, 4, 3]}}, "robots": {{"n": {}}}, "senses": ["load"],
                "load": {{"x": 0, "y": 0, "radius": 0.15, "weight": 4}}}}"#, angles.len())).unwrap()).unwrap();
            let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "speed = vmax; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            place(&mut w, angles);
            w.start();
            w.step();
            (w.load_push, w.load.unwrap().0)
        };
        // four robots side by side push 2 (cos 11 + cos 33) = 3.64: the load stays
        let (push, x) = world(&[PI - side / 2.0, PI + side / 2.0, PI - 1.5 * side, PI + 1.5 * side]);
        assert!((push - 2.0 * ((side / 2.0).cos() + (1.5 * side).cos())).abs() < 1e-9 && push < 4.0 && x == 0.0, "{} {}", push, x);
        // five push 1 + 2 (cos 22 + cos 44) = 4.29: it moves at vmax (1 - 4 / 4.29), under 1 cm/s
        let (push, x) = world(&[PI, PI - side, PI + side, PI - 2.0 * side, PI + 2.0 * side]);
        let p = 1.0 + 2.0 * (side.cos() + (2.0 * side).cos());
        assert!((push - p).abs() < 1e-9 && push > 4.0);
        assert!((x - 0.12 * (1.0 - 4.0 / p) * 0.1).abs() < 1e-9 && x < 0.001, "{}", x);
    }

    #[test]
    fn the_lamp_and_the_load_can_be_placed_at_random_in_each_run() {
        // transport: both drawn in a rectangle 0.6 m inside the walls, at least 2 m apart
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"rect": [0, 0, 4, 3]}, "robots": {"n": 2}, "senses": ["load", "light", "light_direction"],
            "light": {"placement": {"rect": [0, 0, 2.8, 1.8]}, "falloff": 1000000},
            "load": {"placement": {"rect": [0, 0, 2.8, 1.8]}, "min_from_goal": 2.0, "radius": 0.15, "weight": 4}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = crate::scenario::MeasureSpec { name: "load_to_goal".into(), params: Json::parse("{}").unwrap(), window: 30.0, min: None, max: None, label: None };
        let goal = crate::measure::Meter::new(&spec, &sc).unwrap();
        let mut seen = Vec::new();
        for seed in 1..=40 {
            let w = World::new(&sc, &ctrl, Noise::none(), seed).unwrap();
            let ((gx, gy), (lx, ly)) = (w.lamp.unwrap(), w.load.unwrap());
            assert!(gx.abs() <= 1.4 && gy.abs() <= 0.9 && lx.abs() <= 1.4 && ly.abs() <= 0.9, "0.6 m from every wall");
            let d = ((gx - lx).powi(2) + (gy - ly).powi(2)).sqrt();
            assert!(d >= 2.0, "at least 2 m apart: {}", d);
            assert!((goal.instant(&w).unwrap() - d).abs() < 1e-12, "the measure uses the lamp of the run");
            seen.push((gx, gy, lx, ly));
        }
        assert!(seen.iter().all(|a| seen.iter().filter(|b| *b == a).count() == 1), "another run, other places");
        // construction: the wall is counted around the lamp of the run, and the light fades from there
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 1.5]}, "robots": {"n": 1, "placement": {"circle": [0.9, 0.2, 0.036]}},
            "senses": ["light", "objects", "gripper"], "light": {"placement": {"circle": [0.3, 0.2, 0.000001]}, "falloff": 0.6},
            "objects": {"n": 3, "placement": {"circle": [0.9, 0.2, 0.036]}}}"#).unwrap()).unwrap();
        let wall = crate::scenario::MeasureSpec {
            name: "wall_share".into(),
            params: Json::parse(r#"{"radius": 0.6, "width": 0.1}"#).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let share = crate::measure::Meter::new(&wall, &sc).unwrap();
        let read = Controller::from_json(&Json::parse(r#"{"variables": {"l": 0}, "machines": [{"states": {"a": {"do": "l = light"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &read, Noise::none(), 1).unwrap();
        let (gx, gy) = w.lamp.unwrap();
        assert!((gx - 0.3).abs() < 1e-5 && (gy - 0.2).abs() < 1e-5);
        assert_eq!(share.instant(&w), Some(1.0), "three blocks 0.6 m from the lamp of the run");
        w.start();
        w.step();
        assert!((w.minds[0].vars[0] - (-0.5f64).exp()).abs() < 2e-3, "light at 0.6 m from the lamp: {}", w.minds[0].vars[0]);
        // a lamp given by its place stays there
        let fixed = Scenario::from_json(&Json::parse(r#"{"duration": 10, "arena": {"circle": [0, 0, 1.5]}, "robots": {"n": 1},
            "light": {"x": 0.25, "y": -0.5, "falloff": 0.6}}"#).unwrap()).unwrap();
        assert_eq!(World::new(&fixed, &ctrl, Noise::none(), 3).unwrap().lamp, Some((0.25, -0.5)));
    }

    #[test]
    fn batteries_drain_with_the_wheel_commands_observing_and_idling() {
        // three robots far apart: one at full speed, one turning on the spot at full rate, one at half speed
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 3, "types": [1, 1, 1]}, "senses": ["energy"],
            "energy": {"capacity": 100, "move": 10, "observe": 2, "message": 0.05, "idle": 0.5}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"b": 0},
            "machines": [{"states": {"a": {"do": "b = battery; speed = type == 0 ? vmax : (type == 2 ? vmax / 2 : 0); turn = type == 1 ? wmax : 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 2).unwrap();
        assert_eq!(w.battery, vec![100.0; 3], "full at the start by default");
        w.start();
        for _ in 0..10 {
            w.step();
        }
        // one second: 10 x the larger of |speed| / vmax and |turn| / wmax, plus 2 for observing and 0.5 for idling
        for i in 0..3 {
            let expect = if w.typ[i] == 2.0 { 100.0 - 5.0 - 2.5 } else { 100.0 - 12.5 };
            assert!((w.battery[i] - expect).abs() < 1e-9, "robot of type {}: {} against {}", w.typ[i], w.battery[i], expect);
        }
        w.step();
        let i = (0..3).find(|&i| w.typ[i] == 0.0).unwrap();
        assert!((w.minds[i].vars[0] - 0.875).abs() < 1e-9, "the battery is read as a fraction of the capacity: {}", w.minds[i].vars[0]);
        // the start can be drawn per robot; the sense 'energy' needs the section, and observe needs the sense
        let drawn = Scenario::from_json(&Json::parse(r#"{"duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 20},
            "energy": {"capacity": 50, "start": [0.2, 0.6]}}"#).unwrap()).unwrap();
        let w2 = World::new(&drawn, &ctrl, Noise::none(), 2).unwrap();
        assert!(w2.battery.iter().all(|&b| (10.0..=30.0).contains(&b)) && w2.battery.iter().any(|&b| b != w2.battery[0]));
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 1}, "senses": ["energy"]}"#).unwrap()).is_err());
        let obs = Json::parse(r#"{"machines": [{"states": {"a": {"do": "observe = 0"}}}]}"#).unwrap();
        assert!(Controller::from_json(&obs, &["fields".to_string()], &[]).unwrap_err().contains("energy"));
    }

    #[test]
    fn a_message_costs_only_when_the_broadcast_changes() {
        // only messages cost; robot of type 0 changes its message every second, type 1 repeats one value
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 2, "types": [1, 1]}, "senses": ["messages", "energy"],
            "energy": {"capacity": 10, "move": 0, "observe": 0, "message": 0.05, "idle": 0}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"k": 0}, "messages": {"h": 0},
            "machines": [{"states": {"a": {"do": "k += 1; speed = vmax; msg.h = type == 0 ? floor(k / 10) : 3"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        for _ in 0..100 {
            w.step();
        }
        let (i0, i1) = if w.typ[0] == 0.0 { (0, 1) } else { (1, 0) };
        // ten changes (at k = 10, 20, ..., 100) against one (from 0 to 3, then the same value repeated)
        assert!((w.battery[i0] - (10.0 - 10.0 * 0.05)).abs() < 1e-9, "{}", w.battery[i0]);
        assert!((w.battery[i1] - (10.0 - 0.05)).abs() < 1e-9, "{}", w.battery[i1]);
    }

    #[test]
    fn an_empty_robot_dies_for_good_and_stays_a_silent_body() {
        // robot of type 0 drives at full speed with 1 unit (1 unit per second); robot of type 1 stands and listens
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 2, "types": [1, 1]}, "senses": ["neighbours", "messages", "led", "energy"],
            "energy": {"capacity": 2, "move": 1, "observe": 0, "message": 0, "idle": 0, "start": [0.5, 0.5]}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"k": 0, "c": 0, "h": 0, "l": 0, "d": 0}, "messages": {"h0": 0},
            "machines": [{"states": {"a": {"do": "k += 1; led = 1; msg.h0 = 7; speed = type == 0 ? vmax : 0; turn = 0; c = count(); h = nearest(nb.h0); l = nearest(nb.led); d = nearest(nb.dist)"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let alive = crate::scenario::MeasureSpec { name: "alive".into(), params: Json::parse("{}").unwrap(), window: 60.0, min: None, max: None, label: None };
        let active = crate::scenario::MeasureSpec { name: "active".into(), ..alive.clone() };
        let (mut m_alive, mut m_active) = (crate::measure::Meter::new(&alive, &sc).unwrap(), crate::measure::Meter::new(&active, &sc).unwrap());
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        let (i0, i1) = if w.typ[0] == 0.0 { (0, 1) } else { (1, 0) };
        // side by side, the mover heading away from the listener
        w.x = vec![0.0; 2];
        w.y = vec![0.0; 2];
        w.x[i1] = -0.2;
        w.th[i0] = 0.0;
        w.start();
        for _ in 0..9 {
            w.step();
        }
        assert!(!w.dead[i0]);
        assert_eq!(w.minds[i1].vars[2], 7.0, "its message is heard while it lives");
        let mut ticks = 9;
        while !w.dead[i0] {
            w.step();
            ticks += 1;
            assert!(ticks <= 11, "dead after 1 s");
        }
        assert_eq!(w.battery[i0], 0.0);
        let (k, x) = (w.minds[i0].vars[0], w.x[i0]);
        assert_eq!(&w.minds[i0].acts[..3], &[0.0, 0.0, 0.0], "stopped, LED off");
        for _ in 0..30 {
            w.step();
            m_alive.observe(&w);
            m_active.observe(&w);
        }
        assert_eq!(w.minds[i0].vars[0], k, "its controller no longer runs");
        assert_eq!(w.x[i0], x, "it no longer moves");
        assert!(!w.observing(i0));
        assert_eq!(w.minds[i1].vars[1], 1.0, "still perceived as a neighbour");
        assert!((w.minds[i1].vars[4] - (x + 0.2)).abs() < 1e-9, "at its range");
        assert_eq!(w.minds[i1].vars[2], 0.0, "it broadcasts nothing");
        assert_eq!(w.minds[i1].vars[3], 0.0, "its LED is off");
        assert_eq!(m_alive.value(), 0.5);
        assert_eq!(m_active.value(), 0.5);
        assert!(crate::measure::Meter::new(&alive, &Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 3]}, "robots": {"n": 1}}"#).unwrap()).unwrap()).is_err(), "alive needs energy");
    }

    #[test]
    fn a_docked_robot_is_frozen_charges_and_is_released_with_dock_reset() {
        // a pad at the origin with a beacon on field 1; robot of type 0 drives onto it from the left with dock = 1
        // (set once, when it starts); robot of type 1 stands on the pad's edge and does not dock
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 30, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 2, "types": [1, 1]},
            "senses": ["neighbours", "messages", "led", "fields", "energy"], "fields": [{"name": "beacon", "base": 0}],
            "energy": {"capacity": 10, "move": 1, "observe": 0, "message": 0, "idle": 0, "start": [0.5, 0.5]},
            "docks": {"n": 1, "radius": 0.2, "placement": {"circle": [0, 0, 0.000001]}, "charge": 2, "beacon": {"field": 1, "h": 1, "w": 0.5}}}"#).unwrap()).unwrap();
        let src = r#"{"variables": {"k": 0, "d": 0, "p": 0, "h": 0, "l": 0, "c": 0, "b": 0}, "messages": {"h0": 0},
            "machines": [{"states": {"go": {"enter": "dock = type == 0 ? 1 : 0",
              "do": "speed = type == 0 ? vmax : 0; turn = 0; led = 1; msg.h0 = 5; k += 1; d = dock; p = pad; h = nearest(nb.h0); l = nearest(nb.led); c = count(); b = field1"}}}]}"#;
        let ctrl = Controller::from_json(&Json::parse(src).unwrap(), &sc.groups(), &[]).unwrap();
        assert!(Controller::from_json(&Json::parse(src).unwrap(), &sc.senses, &[]).unwrap_err().contains("docks"), "dock needs docks");
        let active = crate::scenario::MeasureSpec { name: "active".into(), params: Json::parse("{}").unwrap(), window: 60.0, min: None, max: None, label: None };
        let m_active = crate::measure::Meter::new(&active, &sc).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        let (i0, i1) = if w.typ[0] == 0.0 { (0, 1) } else { (1, 0) };
        let (px, py) = w.pads[0];
        assert!(px.abs() < 1e-5 && py.abs() < 1e-5);
        assert_eq!(w.field_bumps[0].1, vec![(px, py, 1.0, 0.5)], "the beacon: a bump at the pad");
        w.x[i0] = -0.3;
        w.y[i0] = 0.0;
        w.th[i0] = 0.0;
        w.x[i1] = 0.1;
        w.y[i1] = 0.1;
        w.start();
        w.step();
        w.step();
        assert_eq!(w.minds[i1].vars[2], 1.0, "a free pad under the robot");
        assert_eq!(w.minds[i1].vars[3], 5.0);
        let expect = (-((0.1f64 - px).powi(2) + (0.1f64 - py).powi(2)) / (2.0 * 0.25)).exp();
        assert!((w.minds[i1].vars[6] - expect).abs() < 1e-9, "the beacon read on field 1: {} against {}", w.minds[i1].vars[6], expect);
        while !w.docked[i0] {
            w.step();
            assert!(w.t < 3.0, "docks on reaching the pad");
        }
        assert!(w.pad_at(w.x[i0], w.y[i0]) == Some(0) && w.x[i0] < -0.15, "docked as its centre reached the pad");
        let (b0, k0, x0) = (w.battery[i0], w.minds[i0].vars[0], w.x[i0]);
        assert_eq!(&w.minds[i0].acts[..3], &[0.0, 0.0, 0.0], "frozen, LED off");
        w.step();
        assert!((w.battery[i0] - (b0 + 0.2)).abs() < 1e-9, "charging at 2 units per second");
        assert_eq!(w.minds[i1].vars[2], 0.0, "the pad is taken");
        assert_eq!(w.minds[i1].vars[3], 0.0, "a docked robot broadcasts nothing");
        assert_eq!(w.minds[i1].vars[4], 0.0, "its LED is off");
        assert_eq!(w.minds[i1].vars[5], 1.0, "and it is still perceived");
        assert_eq!(m_active.instant(&w), Some(0.5));
        let mut ticks = 1;
        while w.docked[i0] {
            w.step();
            ticks += 1;
            assert_eq!(w.minds[i0].vars[0], k0, "its controller is suspended");
            if w.docked[i0] {
                assert_eq!(w.x[i0], x0, "it does not move");
            }
        }
        assert_eq!(w.battery[i0], 10.0, "released when full");
        assert!(((10.0 - b0) / 0.2 - ticks as f64).abs() <= 1.0, "{} ticks docked from {}", ticks, b0);
        assert_eq!(w.minds[i0].acts[5], 0.0, "dock reset");
        for _ in 0..10 {
            w.step();
        }
        assert!(!w.docked[i0], "it does not dock again");
        assert_eq!(w.minds[i0].vars[0], k0 + 10.0, "its controller resumed");
        assert_eq!(w.minds[i0].state[0], 0, "in the same state");
        assert_eq!(w.minds[i0].vars[1], 0.0, "and reads dock = 0");
        assert!(w.x[i0] > x0 + 0.1, "it drives on");
        assert_eq!(w.minds[i1].vars[2], 1.0, "the pad is free again");
        // docks need energy, and a beacon needs its field
        let base = r#""duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "fields": [{"base": 0}]"#;
        assert!(Scenario::from_json(&Json::parse(&format!(r#"{{{}, "docks": {{"n": 1, "charge": 1}}}}"#, base)).unwrap()).is_err());
        assert!(Scenario::from_json(&Json::parse(&format!(r#"{{{}, "energy": {{"capacity": 1}}, "docks": {{"n": 1, "radius": 0.1, "charge": 1, "beacon": {{"field": 2, "w": 1}}}}}}"#, base)).unwrap()).is_err());
    }

    #[test]
    fn a_robot_that_does_not_observe_reads_no_field_and_saves_energy() {
        // one robot on a field of 0.5 everywhere; it stops observing at its 10th tick and starts again at its 15th
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 10, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "senses": ["fields", "energy"],
            "fields": [{"base": 0.5}], "energy": {"capacity": 100, "move": 0, "observe": 2, "message": 0, "idle": 0}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"n": 0, "f": 0},
            "machines": [{"states": {"a": {"do": "n += 1; f = field1; observe = n < 10 or n >= 15"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.start();
        for n in 1..=20 {
            w.step();
            // a tick reads the field when the robot observed at the end of the previous one
            let expect = if (11..=15).contains(&n) { 0.0 } else { 0.5 };
            assert_eq!(w.minds[0].vars[1], expect, "tick {}", n);
            assert_eq!(w.observing(0), !(10..15).contains(&n));
        }
        // observing paid at 2 units per second during 15 of the 20 ticks
        assert!((w.battery[0] - (100.0 - 15.0 * 0.2)).abs() < 1e-9, "{}", w.battery[0]);
    }

    #[test]
    fn field_match_with_observing_counts_only_the_robots_that_observe() {
        // two robots standing still: the one of type 0 observes on the bump, the one of type 1 does not, far from it
        let scenario = |n: usize| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": {}, "types": [1, 1]}}, "senses": ["energy"],
                "fields": [{{"base": 0.1, "bumps": [{{"x": 1, "y": 0, "h": 1, "w": 0.3}}]}}],
                "energy": {{"capacity": 1000, "move": 0, "observe": 0}}}}"#, n)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "observe = type == 0; speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = |observing: bool| crate::scenario::MeasureSpec {
            name: "field_match".into(),
            params: Json::parse(&format!(r#"{{"field": 1, "cell": 0.3, "observing": {}}}"#, observing)).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let value = |n: usize, observing: bool| {
            let sc = scenario(n);
            let mut m = crate::measure::Meter::new(&spec(observing), &sc).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            for i in 0..n {
                w.x[i] = if w.typ[i] == 0.0 { 1.0 } else { -1.0 };
                w.y[i] = 0.0;
            }
            w.start();
            for _ in 0..100 {
                w.step();
                m.observe(&w);
            }
            m.value()
        };
        let (only, both, alone) = (value(2, true), value(2, false), value(1, false));
        assert_eq!(only, alone, "with observing, the robot that does not observe is not counted");
        // with one robot in each of two cells, the match is the sum of the two cells' shares of the field
        assert!(both > only + 1e-3, "without, it is counted: {} against {}", both, only);
    }

    #[test]
    fn energy_and_docks_leave_the_other_draws_alone() {
        let base = r#"{"duration": 10, "arena": {"circle": [0, 0, 1]}, "robots": {"n": 5}, "senses": ["proximity"], "fields": [{"base": 0}]"#;
        let plain = Scenario::from_json(&Json::parse(&format!("{}}}", base)).unwrap()).unwrap();
        let more = Scenario::from_json(&Json::parse(&format!(
            r#"{}, "energy": {{"capacity": 1000, "start": [0.5, 1]}}, "docks": {{"n": 2, "radius": 0.1, "charge": 1, "beacon": {{"field": 1, "w": 0.3}}}}}}"#, base)).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": ["random_walk()", "avoid()"]}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w0 = World::new(&plain, &ctrl, Noise::standard(), 7).unwrap();
        let mut w1 = World::new(&more, &ctrl, Noise::standard(), 7).unwrap();
        assert_eq!(w1.pads.len(), 2);
        let d = ((w1.pads[0].0 - w1.pads[1].0).powi(2) + (w1.pads[0].1 - w1.pads[1].1).powi(2)).sqrt();
        assert!(d >= 0.2 && w1.pads.iter().all(|&(x, y)| (x * x + y * y).sqrt() <= 0.9 + 1e-12), "pads apart and within the arena");
        assert_eq!(w0.clock0, w1.clock0);
        w0.start();
        w1.start();
        for _ in 0..50 {
            w0.step();
            w1.step();
        }
        assert_eq!(w0.x, w1.x, "robots start and move alike with and without energy and docks");
        assert_eq!(w0.th, w1.th);
        assert!(w1.battery.iter().all(|&b| b < 1000.0) && w1.dead.iter().all(|&d| !d));
    }

    #[test]
    fn a_stuck_robot_keeps_working_but_reads_its_stuck_value() {
        // three robots walking over two fields; one fails at 1 s with its readings stuck between 0.6 and 0.8
        let scenario = |kind: &str| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 30, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 3}}, "senses": ["fields"],
                "fields": [{{"base": 0.1, "bumps": [{{"x": 0, "y": 0, "h": 1, "w": 0.5}}]}}, {{"base": 0.05}}],
                "faults": {{"n": 1, "time": 1{}}}}}"#, kind)).unwrap()).unwrap()
        };
        let sc = scenario(r#", "kind": "stuck", "value": [0.6, 0.8]"#);
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0, "b": 0, "k": 0},
            "machines": [{"states": {"s": {"do": ["random_walk()", "a = field1; b = field2; k += 1"]}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 2).unwrap();
        let who = (0..3).find(|&i| w.fail_time[i].is_finite()).unwrap();
        let s = w.stuck_value[who][0];
        assert!((0.6..0.8).contains(&s) && w.stuck_value[who] == [s; 4], "one value for every field");
        // the stuck values come from a stream of their own: the same failures and starts as with stopping faults
        let stop = scenario("");
        let w_stop = World::new(&stop, &ctrl, Noise::none(), 2).unwrap();
        assert!(w_stop.stuck_value.is_empty() && w_stop.fail_time == w.fail_time && w_stop.x == w.x);
        w.start();
        let x0 = (w.x[who], w.y[who]);
        for _ in 0..100 {
            let (xs, ys) = (w.x.clone(), w.y.clone());
            w.step();
            for i in 0..3 {
                let (a, b) = (w.minds[i].vars[0], w.minds[i].vars[1]);
                if i == who && w.t > 1.05 {
                    assert!(w.failed[who] && a == s && b == s, "the failed robot reads {} and {}, stuck at {}", a, b, s);
                } else {
                    assert!((a - w.field_value(0, xs[i], ys[i])).abs() < 1e-12 && (b - 0.05).abs() < 1e-12, "robot {} reads the fields", i);
                }
            }
        }
        assert_eq!(w.minds[who].vars[2], 100.0, "its controller keeps running");
        assert!((w.x[who] - x0.0).hypot(w.y[who] - x0.1) > 0.5, "and it keeps moving");
        // with noise, the stuck reading carries the usual relative noise around the stuck value
        let mut w = World::new(&sc, &ctrl, Noise::standard(), 2).unwrap();
        w.start();
        let (mut sum, mut k, mut lo, mut hi) = (0.0, 0.0, f64::INFINITY, 0.0f64);
        for _ in 0..300 {
            w.step();
            if w.t > 1.05 {
                let a = w.minds[who].vars[0];
                sum += a;
                k += 1.0;
                lo = lo.min(a);
                hi = hi.max(a);
            }
        }
        assert!((sum / k - s).abs() < 0.02 * s && lo < hi && lo > 0.5 * s && hi < 1.5 * s, "mean {} against {}", sum / k, s);
        // a kind other than stop or stuck, a stuck fault without its value, a value for stopping faults: errors
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "faults": {"n": 1, "time": 1, "kind": "slow"}}"#).unwrap()).is_err());
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "faults": {"n": 1, "time": 1, "kind": "stuck"}}"#).unwrap()).is_err());
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "faults": {"n": 1, "time": 1, "value": 0.5}}"#).unwrap()).is_err());
    }

    #[test]
    fn fault_measures_take_the_alarm_colour_and_range() {
        // as in the test of failures: three robots side by side, one fails between 2 and 3 s; the others show colour 3 from 5 s
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 20, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 3, "placement": {"rect": [0, 0, 0.6, 0.05]}},
            "senses": ["neighbours", "led"], "faults": {"n": 1, "time": [2, 3]}}"#).unwrap()).unwrap();
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"k": 0},
            "machines": [{"states": {"a": {"do": "k += 1; turn = 1; led = k > 50 ? 3 : 1"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = |name: &str, params: &str| crate::scenario::MeasureSpec {
            name: name.into(),
            params: Json::parse(params).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let specs = [
            spec("fault_detection", r#"{"delay": 4}"#),
            spec("fault_detection", r#"{"delay": 4, "led": 3}"#),
            spec("fault_detection", r#"{"delay": 4, "led": 3, "range": 0.01}"#),
            spec("false_alarm", r#"{"led": 3}"#),
            spec("false_alarm", r#"{"led": 3, "range": 0.01}"#),
        ];
        let mut meters: Vec<crate::measure::Meter> = specs.iter().map(|s| crate::measure::Meter::new(s, &sc).unwrap()).collect();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 4).unwrap();
        w.start();
        for _ in 0..60 {
            w.step();
            meters.iter_mut().for_each(|m| m.observe(&w));
        }
        let v: Vec<f64> = meters.iter().map(|m| m.value()).collect();
        assert_eq!(v[0], 0.0, "colour 2 never shown");
        assert_eq!(v[1], 1.0, "colour 3 near the failed robot in time");
        assert_eq!(v[2], 0.0, "but nobody within 1 cm of it");
        assert_eq!(v[3], 0.0, "every colour 3 had the failed robot within the neighbour range");
        assert!(v[4] > 0.1, "none within 1 cm: every colour 3 is a false alarm ({})", v[4]);
    }

    #[test]
    fn a_stuck_robot_is_not_counted_as_observing() {
        // two robots standing still: the one that fails at the start stands at the bump, where the events appear;
        // the other far from it
        let scenario = |n: usize, faults: &str| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 400, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": {}}}, "senses": ["fields"],
                "fields": [{{"base": 0.1, "bumps": [{{"x": 0, "y": 0, "h": 1, "w": 0.3}}],
                  "events": [{{"rate": 0.01, "h": [1, 1], "w": [0.3, 0.3], "duration": [100, 100], "placement": {{"circle": [0, 0, 0.05]}}}}]}}]{}}}"#,
                n, faults)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {"do": "speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let spec = |name: &str, params: &str| crate::scenario::MeasureSpec {
            name: name.into(),
            params: Json::parse(params).unwrap(),
            window: 60.0,
            min: None,
            max: None,
            label: None,
        };
        let specs = [
            spec("event_response", r#"{"field": 1, "count": 1, "radius": 0.5, "hold": 5}"#),
            spec("event_response", r#"{"field": 1, "count": 1, "radius": 0.5, "hold": 5, "observing": true}"#),
            spec("field_match", r#"{"field": 1, "cell": 0.3, "observing": true}"#),
            spec("field_match", r#"{"field": 1, "cell": 0.3}"#),
        ];
        let run = |sc: &Scenario| {
            let mut meters: Vec<crate::measure::Meter> = specs.iter().map(|s| crate::measure::Meter::new(s, sc).unwrap()).collect();
            let mut w = World::new(sc, &ctrl, Noise::none(), 1).unwrap();
            for i in 0..w.n {
                w.x[i] = if w.fail_time[i].is_finite() { 0.0 } else { 1.5 };
                w.y[i] = 0.0;
            }
            assert!(w.n == 1 || w.events.iter().any(|e| e.2.min(400.0) - e.1 >= 65.0), "an event long enough to count");
            w.start();
            for _ in 0..4000 {
                w.step();
                meters.iter_mut().for_each(|m| m.observe(&w));
            }
            meters.iter().map(|m| m.value()).collect::<Vec<f64>>()
        };
        let stop = run(&scenario(2, r#", "faults": {"n": 1, "time": 0}"#));
        let stuck = run(&scenario(2, r#", "faults": {"n": 1, "time": 0, "kind": "stuck", "value": 0.5}"#));
        let alone = run(&scenario(1, ""));
        // a stopped robot at the events observes them; a stuck one is left out, with or without `observing`
        assert_eq!((stop[0], stop[1]), (1.0, 1.0));
        assert_eq!((stuck[0], stuck[1]), (0.0, 0.0));
        // field_match with observing counts only the robot that is not stuck; without observing, both
        assert_eq!(stuck[2], alone[2], "the stuck robot is not counted");
        assert!(stop[2] != stuck[2] && stuck[3] == stop[3]);
    }

    /// A scenario with two fields of random bumps (the first with one given bump too); `change` is added
    /// to the first.
    fn changing_fields(n: usize, base: f64, random: &str, change: &str) -> Scenario {
        Scenario::from_json(&Json::parse(&format!(r#"{{
            "duration": 20, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": {}}}, "senses": ["fields", "messages"],
            "fields": [{{"base": {}, "bumps": [{{"x": 1, "y": 1, "h": 0.5, "w": 0.2}}], "random": {}{}}},
                       {{"base": 0.1, "random": {{"n": [2, 3], "h": [0.4, 1], "w": [0.2, 0.4], "placement": {{"circle": [0, 0, 1.5]}}}}}}]}}"#,
            n, base, random, change)).unwrap()).unwrap()
    }

    #[test]
    fn a_field_map_changes_at_its_time_and_the_trace_records_it() {
        let random = r#"{"n": [2, 3], "h": [0.4, 1], "w": [0.2, 0.4], "placement": {"circle": [0, 0, 1.5]}}"#;
        let sc = changing_fields(2, 0.05, random, r#", "change": {"at": [5, 6]}"#);
        let plain = changing_fields(2, 0.05, random, "");
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0}, "machines": [{"states": {"s": {"do": ["random_walk()", "a = field1"]}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 2).unwrap();
        let mut w0 = World::new(&plain, &ctrl, Noise::none(), 2).unwrap();
        let t_change = w.field_plan[0].as_ref().unwrap().1;
        assert!((5.0..6.0).contains(&t_change));
        assert_eq!(w.field_bumps, w0.field_bumps, "the same maps at the start");
        let (before, other) = (w.field_bumps[0].1.clone(), w.field_bumps[1].clone());
        w.start();
        w0.start();
        while w.t < 7.0 {
            let (xs, ys) = (w.x.clone(), w.y.clone());
            w.step();
            w0.step();
            if w.t > t_change + 0.15 {
                // the robots read the new map
                assert!((w.minds[0].vars[0] - w.field_value(0, xs[0], ys[0])).abs() < 1e-12);
            }
        }
        assert_eq!(w.x, w0.x, "a change of map leaves the other draws alone");
        let after = &w.field_bumps[0].1;
        assert_eq!(after[0], (1.0, 1.0, 0.5, 0.2), "the given bump stays");
        assert!((3..=4).contains(&after.len()) && after[1..] != before[1..], "the random bumps are drawn again");
        assert_eq!(w.field_bumps[1], other, "the other field does not change");
        assert_eq!(w.field_changes.len(), 1);
        assert!(w.field_changes[0].0 == 0 && w.field_changes[0].1 >= t_change && w.field_changes[0].1 < t_change + 0.1 + 1e-9);
        // the trace: the maps at the start, and the change
        let (_, trace) = crate::run::run_one(&sc, &ctrl, &Noise::none(), 2, Some(1.0)).unwrap();
        let trace = trace.unwrap();
        let ch = trace.get("field_changes").and_then(|c| c.as_arr()).unwrap();
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].as_arr().unwrap()[2].as_arr().unwrap().len(), after.len());
        let start = trace.get("fields").and_then(|f| f.as_arr()).unwrap()[0].get("bumps").and_then(|b| b.as_arr()).unwrap().len();
        assert_eq!(start, before.len(), "fields: the maps at the start");
        let (_, plain_trace) = crate::run::run_one(&plain, &ctrl, &Noise::none(), 2, Some(1.0)).unwrap();
        assert!(plain_trace.unwrap().get("field_changes").is_none(), "nothing new without a change");
        // a change needs random bumps
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1},
            "fields": [{"base": 0.1, "change": {"at": 5}}]}"#).unwrap()).is_err());
    }

    #[test]
    fn field_match_follows_the_map_in_force() {
        let spec = |window: f64| crate::scenario::MeasureSpec {
            name: "field_match".into(),
            params: Json::parse(r#"{"field": 1, "cell": 0.3}"#).unwrap(),
            window,
            min: None,
            max: None,
            label: None,
        };
        // a change after the end of the run: summing the map sample by sample gives today's value
        let random = r#"{"n": [2, 3], "h": [0.4, 1], "w": [0.2, 0.4], "placement": {"circle": [0, 0, 1.5]}}"#;
        let walk = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"s": {"do": "random_walk()"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let value = |sc: &Scenario, window: f64, map: Option<&Vec<(f64, f64, f64, f64)>>, ctrl: &Controller, place: bool| {
            let mut m = crate::measure::Meter::new(&spec(window), sc).unwrap();
            let mut w = World::new(sc, ctrl, Noise::none(), 3).unwrap();
            if let Some(b) = map {
                w.field_bumps[0].1 = b.clone();
            }
            if place {
                w.x[0] = 0.4;
                w.y[0] = -0.3;
            }
            w.start();
            for _ in 0..200 {
                w.step();
                m.observe(&w);
            }
            m.value()
        };
        let late = changing_fields(5, 0.05, random, r#", "change": {"at": 100}"#);
        let plain = changing_fields(5, 0.05, random, "");
        let (a, b) = (value(&late, 20.0, None, &walk, false), value(&plain, 20.0, None, &walk, false));
        assert!((a - b).abs() < 1e-12, "{} against {}", a, b);
        // one robot standing still; the map changes at 5 s: over the last 10 s, the match is that of the new map
        let still = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"s": {"do": "speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let one = r#"{"n": 1, "h": [1, 1], "w": [0.2, 0.3], "placement": {"circle": [0, 0, 1.5]}}"#;
        let sc = changing_fields(1, 0.05, one, r#", "change": {"at": 5}"#);
        let plain = changing_fields(1, 0.05, one, "");
        let w = World::new(&sc, &still, Noise::none(), 3).unwrap();
        let mut new_map = sc.fields[0].bumps.clone();
        new_map.extend(w.field_plan[0].as_ref().unwrap().2.iter().copied());
        let (after, fixed) = (value(&sc, 10.0, None, &still, true), value(&plain, 10.0, Some(&new_map), &still, true));
        assert!((after - fixed).abs() < 1e-12, "{} against {}", after, fixed);
        // over the whole run, the first five seconds count against the old map
        let (whole, fixed_whole) = (value(&sc, 20.0, None, &still, true), value(&plain, 20.0, Some(&new_map), &still, true));
        assert!((whole - fixed_whole).abs() > 1e-6, "{} against {}", whole, fixed_whole);
    }

    #[test]
    fn estimate_error_compares_the_broadcast_with_the_true_value() {
        // three robots standing on a field of 0.5; one fails at the start (its message stays 0)
        let scenario = |faults: usize| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 3}}, "senses": ["fields", "messages"],
                "fields": [{{"base": 0.5}}], "faults": {{"n": {}, "time": 0}},
                "measures": [{{"name": "estimate_error", "message": "e", "field": 1}}]}}"#, faults)).unwrap()).unwrap()
        };
        let ctrl = |off: f64| {
            Controller::from_json(&Json::parse(r#"{"params": {"off": 0}, "messages": {"e": 0}, "machines": [{"states": {"s": {"do": "speed = 0; turn = 0; msg.e = field1 + off"}}}]}"#).unwrap(),
                &groups(), &[("off".to_string(), off)]).unwrap()
        };
        let value = |sc: &Scenario, c: &Controller| crate::run::run_one(sc, c, &Noise::none(), 1, None).map(|(o, _)| o.values[0]);
        let sc = scenario(1);
        assert!(value(&sc, &ctrl(0.0)).unwrap().abs() < 1e-12, "exact estimates, the failed robot left out");
        assert!((value(&sc, &ctrl(0.1)).unwrap() - 0.1).abs() < 1e-12);
        assert_eq!(value(&scenario(3), &ctrl(0.0)).unwrap(), 1e9, "no robot at work: 1e9");
        // a controller without the message field: the run stops with an error
        let other = Controller::from_json(&Json::parse(r#"{"messages": {"f": 0}, "machines": [{"states": {"s": {}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        assert!(value(&sc, &other).unwrap_err().contains("no message field 'e'"));
    }

    #[test]
    fn a_field_with_a_noise_floor_never_reads_exactly_its_value() {
        // one robot standing still on two fields, one exactly 0 and one exactly 1; the second has a floor of 0.05
        let scenario = |floor: &str| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 1000, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 1}}, "senses": ["fields"],
                "fields": [{{"base": 0{}}}, {{"base": 1, "noise_floor": 0.05}}]}}"#, floor)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0, "b": 0},
            "machines": [{"states": {"s": {"do": "a = field1; b = field2; speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let readings = |sc: &Scenario, noise: Noise| {
            let mut w = World::new(sc, &ctrl, noise, 1).unwrap();
            w.start();
            (0..5000)
                .map(|_| {
                    w.step();
                    (w.minds[0].vars[0], w.minds[0].vars[1])
                })
                .collect::<Vec<(f64, f64)>>()
        };
        // with relative noise only, a field of 0 reads exactly 0
        assert!(readings(&scenario(""), Noise::standard()).iter().all(|r| r.0 == 0.0));
        // with a floor of 0.05, half the readings are 0 (clipped) and the others positive: mean 0.05 / sqrt(2 pi)
        let r = readings(&scenario(r#", "noise_floor": 0.05"#), Noise::none());
        let zeros = r.iter().filter(|x| x.0 == 0.0).count() as f64 / 5000.0;
        let mean0 = r.iter().map(|x| x.0).sum::<f64>() / 5000.0;
        assert!((zeros - 0.5).abs() < 0.05 && (mean0 - 0.05 / (2.0 * PI).sqrt()).abs() < 0.002, "{} zeros, mean {}", zeros, mean0);
        // on the field of 1 (no relative noise here): mean 1, standard deviation 0.05
        let mean1 = r.iter().map(|x| x.1).sum::<f64>() / 5000.0;
        let sd1 = (r.iter().map(|x| (x.1 - mean1).powi(2)).sum::<f64>() / 5000.0).sqrt();
        assert!((mean1 - 1.0).abs() < 0.003 && (sd1 - 0.05).abs() < 0.004, "mean {}, sd {}", mean1, sd1);
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "fields": [{"base": 0, "noise_floor": -1}]}"#).unwrap()).is_err());
    }

    #[test]
    fn stuck_values_can_differ_from_field_to_field() {
        // one robot on three fields fails at the start, its readings stuck between 0.6 and 0.8
        let scenario = |extra: &str| {
            Scenario::from_json(&Json::parse(&format!(r#"{{
                "duration": 10, "arena": {{"circle": [0, 0, 2]}}, "robots": {{"n": 1}}, "senses": ["fields"],
                "fields": [{{"base": 0.1}}, {{"base": 0.2}}, {{"base": 0.3}}],
                "faults": {{"n": 1, "time": 0{}}}}}"#, extra)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"a": 0, "b": 0, "c": 0},
            "machines": [{"states": {"s": {"do": "a = field1; b = field2; c = field3; speed = 0; turn = 0"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let read = |sc: &Scenario| {
            let mut w = World::new(sc, &ctrl, Noise::none(), 1).unwrap();
            w.start();
            w.step();
            w.step();
            (w.minds[0].vars.clone(), w.stuck_value[0])
        };
        let (v, s) = read(&scenario(r#", "kind": "stuck", "value": [0.6, 0.8], "per_field": true"#));
        assert!(v.iter().all(|x| (0.6..0.8).contains(x)) && v[0] != v[1] && v[1] != v[2] && v[0] != v[2], "{:?}", v);
        assert_eq!(v, s[..3].to_vec(), "each field reads its own stuck value");
        let (v, _) = read(&scenario(r#", "kind": "stuck", "value": [0.6, 0.8]"#));
        assert!(v[0] == v[1] && v[1] == v[2], "by default one value for all the fields");
        assert!(Scenario::from_json(&Json::parse(r#"{"duration": 1, "arena": {"circle": [0, 0, 2]}, "robots": {"n": 1}, "faults": {"n": 1, "time": 0, "per_field": true}}"#).unwrap()).is_err());
    }

    #[test]
    fn dock_pads_keep_their_spacing_or_do_not_fit() {
        let scenario = |spacing: f64| {
            Scenario::from_json(&Json::parse(&format!(r#"{{"duration": 1, "arena": {{"circle": [0, 0, 10]}}, "robots": {{"n": 2}},
                "energy": {{"capacity": 10}}, "docks": {{"n": 5, "radius": 0.5, "spacing": {}, "charge": 1}}}}"#, spacing)).unwrap()).unwrap()
        };
        let ctrl = Controller::from_json(&Json::parse(r#"{"machines": [{"states": {"a": {}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let sc = scenario(6.0);
        for seed in 1..=30 {
            let w = World::new(&sc, &ctrl, Noise::none(), seed).unwrap();
            for a in 0..5 {
                for b in 0..a {
                    let d = ((w.pads[a].0 - w.pads[b].0).powi(2) + (w.pads[a].1 - w.pads[b].1).powi(2)).sqrt();
                    assert!(d >= 6.0, "seed {}: pads {} and {} are {} m apart", seed, a, b, d);
                }
            }
        }
        // five pads 30 m apart cannot fit in a disc of 10 m
        let err = World::new(&scenario(30.0), &ctrl, Noise::none(), 1).err().unwrap();
        assert!(err.contains("do not fit"), "{}", err);
    }

    #[test]
    fn a_ring_arena_keeps_robots_between_its_two_walls() {
        // a robot driving straight at the pillar from the right
        let sc = Scenario::from_json(&Json::parse(r#"{
            "duration": 30, "arena": {"circle": [0, 0, 1.5], "hole": 0.5}, "robots": {"n": 1, "placement": {"circle": [0.8, 0, 0.036]}},
            "senses": ["proximity"], "objects": {"n": 50}}"#).unwrap()).unwrap();
        assert!(matches!(sc.arena, Shape::Ring(_, _, ra, hole) if ra == 1.5 && hole == 0.5));
        assert!(!sc.arena.contains(0.0, 0.3) && sc.arena.contains(0.0, 1.0) && !sc.arena.contains(0.0, 1.6));
        let ctrl = Controller::from_json(&Json::parse(r#"{"variables": {"p": 0, "back": 0},
            "machines": [{"states": {"a": {"do": "speed = vmax; turn = 0; p = max(p, prox_max); back = max(back, prox4)"}}}]}"#).unwrap(), &groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 3).unwrap();
        w.th[0] = PI;
        w.start();
        for k in 0..50 {
            assert!((w.obj_x[k].powi(2) + w.obj_y[k].powi(2)).sqrt() >= 0.5 + 0.035 - 1e-12, "objects lie between the walls");
        }
        for _ in 0..100 {
            w.step();
            let rc = (w.x[0].powi(2) + w.y[0].powi(2)).sqrt();
            assert!(rc >= 0.5 + 0.035 - 1e-9 && rc <= 1.5 - 0.035 + 1e-9, "{}", rc);
        }
        let rc = (w.x[0].powi(2) + w.y[0].powi(2)).sqrt();
        assert!((rc - 0.535).abs() < 1e-6 && w.x[0] > 0.5 && w.y[0].abs() < 0.02, "stopped by the pillar: {} {}", w.x[0], w.y[0]);
        assert!(w.minds[0].vars[0] > 0.999, "the pillar is felt by the proximity sensors");
        assert_eq!(w.minds[0].vars[1], 0.0, "in front, not behind");
        assert!(w.wall_gap(0).abs() < 1e-6);
    }
}

/// The distance from the point (px, py) to the segment from (0, 0) to (ax, ay) (local messages: a robot whose centre
/// is nearer than its radius stands in the way).
pub fn segment_gap(ax: f64, ay: f64, px: f64, py: f64) -> f64 {
    let l2 = ax * ax + ay * ay;
    let t = if l2 > 0.0 { ((px * ax + py * ay) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (qx, qy) = (px - t * ax, py - t * ay);
    (qx * qx + qy * qy).sqrt()
}

//! A static reference trail and optional robot deposits on independent, decaying grids.
//! The trial seed controls placement without consuming any robot or physics draws.
use crate::json::{obj, Json};
use crate::rng::Rng;
use crate::scenario::{check_keys, num, Shape};
use std::f64::consts::PI;

type Point = (f64, f64);

#[derive(Clone, Debug)]
pub struct Config {
    pub cell: f64,
    pub saturation: f64,
    threshold: f64,
    advantage: f64,
    bearing_step: f64,
    noise: f64,
    pub trail: Option<Trail>,
    pub drops: Option<Drops>,
}
#[derive(Clone, Debug)]
pub struct Drops {
    /// Radius of the equivalent parabolic drop. Sigma > 0 selects a Gaussian.
    pub radius: f64,
    pub sigma: f64,
    pub gain: f64,
    pub half_life: f64,
    pub visibility: Visibility,
}

/// Which deposits reach a robot's sensor. The static reference trail is always visible.
/// Audit has the same control inputs as Shared and keeps a second, own-only field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Shared,
    Audit,
    Own,
    Others,
    None,
}

impl Visibility {
    pub fn name(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Audit => "audit",
            Self::Own => "own",
            Self::Others => "others",
            Self::None => "none",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Response {
    pub cycles: u64,
    pub detections: u64,
    pub peer_required: u64,
    pub signal_changed: u64,
    pub motor_changed: u64,
    pub toward: u64,
    pub away: u64,
    pub marked: u64,
    pub amount: f64,
}

impl Response {
    pub fn json(&self) -> Json {
        obj(vec![
            ("cycles", self.cycles.into()),
            ("detections", self.detections.into()),
            ("peer_required", self.peer_required.into()),
            ("signal_changed", self.signal_changed.into()),
            ("motor_changed", self.motor_changed.into()),
            ("toward", self.toward.into()),
            ("away", self.away.into()),
            ("marked", self.marked.into()),
            ("amount", crate::json::round(self.amount, 6)),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct Trail {
    shapes: Vec<(Path, f64)>,
    length: Length,
    pub half_width: f64,
    pub peak: f64,
    pub profile: String,
    pub sigma: f64,
    pub half_life: f64,
    clearance: f64,
    rotate: bool,
    offset: f64,
}

#[derive(Clone, Debug)]
struct Path {
    name: String,
    points: Vec<Point>,
    length: f64,
}

#[derive(Clone, Debug)]
enum Length {
    Drawn,
    Range(f64, f64),
    List(Vec<(f64, f64)>),
}

#[derive(Debug, PartialEq)]
pub struct Placement {
    pub points: Vec<Point>,
    pub name: String,
    pub length: f64,
    pub angle: f64,
    pub offset: f64,
}

impl Placement {
    pub fn describe(&self, t: &Trail, saturation: f64) -> Json {
        obj(vec![
            ("shape", self.name.as_str().into()),
            ("length", self.length.into()),
            ("rotation", self.angle.into()),
            ("offset", self.offset.into()),
            (
                "points",
                Json::Arr(
                    self.points
                        .iter()
                        .map(|&(x, y)| Json::Arr(vec![x.into(), y.into()]))
                        .collect(),
                ),
            ),
            ("half_width", t.half_width.into()),
            ("peak", t.peak.into()),
            ("profile", t.profile.as_str().into()),
            ("sigma", t.sigma.into()),
            ("half_life", t.half_life.into()),
            ("saturation", saturation.into()),
        ])
    }
}

fn weighted<T>(a: &[(T, f64)], seed: u64) -> &T {
    let total: f64 = a.iter().map(|(_, w)| w).sum();
    let mut draw = Rng::new(seed).range(0., total);
    for (item, weight) in a {
        if draw < *weight {
            return item;
        }
        draw -= weight;
    }
    // A round-off at the upper end must never select a disabled entry.
    &a.iter().rev().find(|(_, w)| *w > 0.).unwrap().0
}

fn choices<T>(
    a: &Json,
    what: &str,
    mut parse: impl FnMut(&Json) -> Result<T, String>,
) -> Result<Vec<(T, f64)>, String> {
    let list = a
        .as_arr()
        .filter(|a| (1..=64).contains(&a.len()))
        .ok_or_else(|| format!("provide 1 to 64 trail {what}"))?;
    let mut items = Vec::new();
    let mut total = 0.;
    for item in list {
        let w = param(item, "weight", 1., false)?;
        total += w;
        items.push((parse(item)?, w));
    }
    if total <= 0. || !total.is_finite() {
        return Err(format!(
            "trail {what} must have a positive finite total weight"
        ));
    }
    Ok(items)
}

fn read_shapes(t: &Json) -> Result<Vec<(Path, f64)>, String> {
    fn path(name: &str, src: &Json) -> Result<Path, String> {
        let points = src
            .get("points")
            .and_then(Json::as_arr)
            .ok_or("trail needs points or a set of weighted shapes")?;
        if !(2..=256).contains(&points.len()) {
            return Err("provide 2 to 256 trail points".into());
        }
        let mut path = Vec::new();
        for p in points {
            let Some([Json::Num(x), Json::Num(y)]) = p.as_arr() else {
                return Err("each trail point must be [x,y] in metres".into());
            };
            if !x.is_finite() || !y.is_finite() || path.last() == Some(&(*x, *y)) {
                return Err("invalid or repeated consecutive trail point".into());
            }
            path.push((*x, *y));
        }
        let length: f64 = path
            .windows(2)
            .map(|p| (p[1].0 - p[0].0).hypot(p[1].1 - p[0].1))
            .sum();
        if !length.is_finite() || length <= 0. {
            return Err("invalid path length".into());
        }
        Ok(Path {
            name: name.to_string(),
            points: path,
            length,
        })
    }
    let Some(shapes) = t.get("shapes") else {
        return Ok(vec![(
            path(
                if t.get("points")
                    .and_then(Json::as_arr)
                    .is_some_and(|p| p.len() == 2)
                {
                    "Straight"
                } else {
                    "Custom"
                },
                t,
            )?,
            1.,
        )]);
    };
    if t.get("points").is_some() {
        return Err("choose either trail.points or trail.shapes".into());
    }
    let mut names = std::collections::HashSet::new();
    choices(shapes, "shapes", |s| {
        options(s, &["name", "weight", "points"], "trail shape")?;
        let name = s.get("name").and_then(Json::as_str).unwrap_or("").trim();
        if name.is_empty() || !names.insert(name.to_lowercase()) {
            return Err("give each trail shape a distinct name".into());
        }
        path(name, s)
    })
}

fn read_length(v: Option<&Json>) -> Result<Length, String> {
    match v {
        None => Ok(Length::Drawn),
        Some(Json::Num(n)) if *n > 0. && n.is_finite() => Ok(Length::Range(*n, *n)),
        Some(a @ Json::Arr(_)) => Ok(Length::List(choices(a, "lengths", |s| {
            options(s, &["metres", "weight"], "trail length")?;
            param(s, "metres", 0., true)
        })?)),
        Some(m @ Json::Obj(_)) => {
            options(m, &["min", "max"], "trail length")?;
            let lo = param(m, "min", 0., true)?;
            let hi = param(m, "max", 0., true)?;
            if hi < lo {
                return Err("trail length maximum must be at least its minimum".into());
            }
            Ok(Length::Range(lo, hi))
        }
        _ => {
            Err("trail length must be positive metres, a min/max range or weighted lengths".into())
        }
    }
}

fn options(v: &Json, keys: &[&str], ctx: &str) -> Result<(), String> {
    if !matches!(v, Json::Obj(_)) {
        return Err(format!("{ctx} must be an object"));
    }
    check_keys(v, keys, ctx)
}
fn param(v: &Json, key: &str, d: f64, positive: bool) -> Result<f64, String> {
    let x = num(v, key, Some(d), "pheromone")?;
    if !x.is_finite() || x < 0. || (positive && x == 0.) {
        return Err(format!(
            "pheromone.{key} must be {}",
            if positive { "positive" } else { "nonnegative" }
        ));
    }
    Ok(x)
}
impl Config {
    pub fn parse(v: &Json, arena: &Shape) -> Result<Self, String> {
        options(
            v,
            &[
                "cell",
                "threshold",
                "advantage",
                "aperture",
                "noise",
                "saturation",
                "trail",
                "drops",
                "comment",
            ],
            "pheromone",
        )?;
        let cell = param(v, "cell", 0.005, true)?;
        let saturation = param(v, "saturation", 1., true)?;
        let threshold = param(v, "threshold", 0.01, false)?;
        let advantage = param(v, "advantage", 0.01, false)?;
        let aperture = param(v, "aperture", 45., true)?;
        let noise = param(v, "noise", 0., false)?;
        if aperture > 180. || noise > 1. {
            return Err("pheromone.aperture must be in (0, 180] degrees and pheromone.noise in [0, 1]".into());
        }
        let bearing_step = aperture.to_radians() / 8.;
        if saturation > 1e6 || threshold > saturation {
            return Err("pheromone requires threshold <= saturation <= 1000000".into());
        }
        layout(arena, cell)?;
        let drops = if let Some(d) = v.get("drops") {
            options(d, &["radius", "half_life", "visibility", "profile", "gain"], "pheromone.drops")?;
            let visibility = match d.get("visibility").map_or(Some("shared"), Json::as_str) {
                Some("shared") => Visibility::Shared,
                Some("audit") => Visibility::Audit,
                Some("own") => Visibility::Own,
                Some("others") => Visibility::Others,
                Some("none") => Visibility::None,
                _ => return Err("pheromone.drops.visibility must be shared, audit, own, others or none".into()),
            };
            let radius = param(d, "radius", 0.025, true)?;
            if radius < cell || radius / cell > 128. {
                return Err("pheromone drop radius must span 1 to 128 cells".into());
            }
            // Equal peak and equal integrated dose before clipping and sampling.
            // A parabolic disc integrates to pi R²/2. Cut the Gaussian off at 3 sigma.
            let sigma = match d.get("profile").map_or(Some("parabolic"), Json::as_str) {
                Some("parabolic") => 0.,
                Some("gaussian") => radius / (2. * (1. - (-4.5_f64).exp()).sqrt()),
                _ => return Err("pheromone.drops.profile must be parabolic or gaussian".into()),
            };
            if 3. * sigma / cell > 128. {
                return Err("Gaussian drop support must span at most 128 cells".into());
            }
            Some(Drops {
                visibility,
                radius,
                sigma,
                gain: param(d, "gain", 1., false)?,
                half_life: param(d, "half_life", 30., false)?,
            })
        } else {
            None
        };
        let trail = if let Some(t) = v.get("trail") {
            options(
                t,
                &[
                    "points",
                    "shapes",
                    "length",
                    "half_width",
                    "peak",
                    "profile",
                    "sigma",
                    "half_life",
                    "clearance",
                    "random_rotation",
                    "offset",
                ],
                "pheromone.trail",
            )?;
            let half_width = param(t, "half_width", 0.06, true)?;
            let peak = param(t, "peak", 1., true)?;
            if peak > saturation || half_width < cell {
                return Err(
                    "pheromone trail needs peak <= saturation and half_width >= cell".into(),
                );
            }
            let profile = t
                .get("profile")
                .map_or(Some("cosine"), Json::as_str)
                .unwrap_or("");
            if !matches!(profile, "cosine" | "uniform" | "gaussian") {
                return Err("pheromone trail profile must be cosine, uniform or gaussian".into());
            }
            Some(Trail {
                shapes: read_shapes(t)?,
                length: read_length(t.get("length"))?,
                half_width,
                peak,
                profile: profile.into(),
                sigma: param(t, "sigma", half_width / 3., true)?,
                clearance: param(t, "clearance", 0., false)?,
                offset: param(t, "offset", 0., false)?,
                rotate: t
                    .get("random_rotation")
                    .map_or(Some(false), Json::as_bool)
                    .ok_or("random_rotation must be boolean")?,
                half_life: param(t, "half_life", 0., false)?,
            })
        } else {
            None
        };
        if drops.is_none() && trail.is_none() {
            return Err("pheromone requires a trail or drops".into());
        }
        if let Some(t) = &trail {
            // Reject impossible layouts in the check command as well as during a run.
            t.validate(arena)?;
        }
        Ok(Self {
            cell,
            saturation,
            threshold,
            advantage,
            bearing_step,
            noise,
            trail,
            drops,
        })
    }
}

fn projection(p: Point, a: Point, b: Point) -> (f64, f64) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let u = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
    (
        (p.0 - a.0 - u * dx).powi(2) + (p.1 - a.1 - u * dy).powi(2),
        u,
    )
}
impl Trail {
    fn validate(&self, arena: &Shape) -> Result<(), String> {
        for (path, weight) in &self.shapes {
            if *weight == 0. {
                continue;
            }
            // Check every enabled alternative, even when seed 1 wouldn't select it.
            let check = |length| self.place_path(path, length, arena, 1).map(|_| ());
            match &self.length {
                Length::Drawn => check(path.length)?,
                Length::Range(lo, hi) => {
                    check(*lo)?;
                    check(*hi)?;
                }
                Length::List(items) => {
                    for (length, w) in items {
                        if *w > 0. {
                            check(*length)?
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn place(&self, arena: &Shape, seed: u64) -> Result<Placement, String> {
        // Independent streams preserve paired comparisons and all legacy placements.
        let path = weighted(&self.shapes, seed ^ 0x747261696c5f7368);
        let key = seed ^ 0x747261696c5f6c6e;
        let length = match &self.length {
            Length::Drawn => path.length,
            Length::Range(lo, hi) => Rng::new(key).range(*lo, *hi),
            Length::List(items) => *weighted(items, key),
        };
        self.place_path(path, length, arena, seed)
    }

    fn place_path(
        &self,
        path: &Path,
        length: f64,
        arena: &Shape,
        seed: u64,
    ) -> Result<Placement, String> {
        let mut rng = Rng::new(seed ^ 0x706865726f6d6f6e);
        let (cx, cy) = match *arena {
            Shape::Circle(x, y, _) | Shape::Ring(x, y, _, _) | Shape::Rect(x, y, _, _) => (x, y),
        };
        let margin = self.half_width + self.clearance;
        // Scale the whole centreline about its bounding-box centre, retaining its local offset.
        let mut local = path.points.clone();
        if length != path.length {
            let (mut x0, mut y0) = local[0];
            let (mut x1, mut y1) = local[0];
            for &(x, y) in &local {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
            let (mx, my) = ((x0 + x1) / 2., (y0 + y1) / 2.);
            let scale = length / path.length;
            for (x, y) in &mut local {
                *x = mx + (*x - mx) * scale;
                *y = my + (*y - my) * scale;
            }
        }
        // Only placement may be retried. Redrawing a shape or length would bias the distribution.
        for _ in 0..256 {
            let angle = if self.rotate { rng.range(-PI, PI) } else { 0. };
            let (s, c) = angle.sin_cos();
            let offset = rng.range(-self.offset, self.offset);
            let pts: Vec<Point> = local
                .iter()
                .map(|&(x, y)| (cx + x * c - (y + offset) * s, cy + x * s + (y + offset) * c))
                .collect();
            let inside = pts.iter().all(|&(x, y)| match *arena {
                Shape::Circle(_, _, r) | Shape::Ring(_, _, r, _) => {
                    (x - cx).hypot(y - cy) + margin <= r
                }
                Shape::Rect(_, _, w, h) => {
                    (x - cx).abs() + margin <= w / 2. && (y - cy).abs() + margin <= h / 2.
                }
            });
            if inside
                && match *arena {
                    Shape::Ring(_, _, _, hole) => pts
                        .windows(2)
                        .all(|p| projection((cx, cy), p[0], p[1]).0 >= (hole + margin).powi(2)),
                    _ => true,
                }
            {
                return Ok(Placement {
                    points: pts,
                    name: path.name.clone(),
                    length,
                    angle,
                    offset,
                });
            }
            if !self.rotate && self.offset == 0. {
                break;
            }
        }
        Err(format!(
            "Trail {} at {:.3} m does not fit. Reduce length, width, or wall clearance.",
            path.name, length
        ))
    }
    fn value(&self, d2: f64) -> f64 {
        if d2 > self.half_width.powi(2) {
            return 0.;
        }
        self.peak
            * match self.profile.as_str() {
                "uniform" => 1.,
                "gaussian" => (-0.5 * d2 / self.sigma.powi(2)).exp(),
                _ => 0.5 + 0.5 * (PI * d2.sqrt() / self.half_width).cos(),
            }
    }
}

struct Layout {
    x: f64,
    y: f64,
    cell: f64,
    nx: usize,
    ny: usize,
}
fn layout(arena: &Shape, cell: f64) -> Result<Layout, String> {
    let (cx, cy, w, h) = match *arena {
        Shape::Circle(x, y, r) | Shape::Ring(x, y, r, _) => (x, y, 2. * r, 2. * r),
        Shape::Rect(x, y, w, h) => (x, y, w, h),
    };
    let (nx, ny) = ((w / cell).ceil() + 1., (h / cell).ceil() + 1.);
    if !(nx >= 2. && ny >= 2. && nx * ny <= 4_000_000.) {
        return Err("pheromone grid exceeds 4 million nodes or has invalid dimensions. Check cell and arena sizes.".into());
    }
    Ok(Layout {
        x: cx - w / 2.,
        y: cy - h / 2.,
        cell,
        nx: nx as usize,
        ny: ny as usize,
    })
}

impl Layout {
    fn paint(&self, a: Point, b: Point, r: f64, mut visit: impl FnMut(usize, f64)) {
        let x0 = ((a.0.min(b.0) - r - self.x) / self.cell).floor() as usize;
        let y0 = ((a.1.min(b.1) - r - self.y) / self.cell).floor() as usize;
        let x1 = (((a.0.max(b.0) + r - self.x) / self.cell).ceil() as usize).min(self.nx - 1);
        let y1 = (((a.1.max(b.1) + r - self.y) / self.cell).ceil() as usize).min(self.ny - 1);
        for j in y0..=y1 {
            let y = self.y + j as f64 * self.cell;
            for i in x0..=x1 {
                let x = self.x + i as f64 * self.cell;
                let d2 = if a == b {
                    (x - a.0).powi(2) + (y - a.1).powi(2)
                } else {
                    projection((x, y), a, b).0
                };
                if d2 <= r * r {
                    visit(j * self.nx + i, d2)
                }
            }
        }
    }
}

struct Layer {
    nodes: Vec<f32>,
    factor: f64,
    decay: f64,
}
impl Layer {
    fn new(grid: &Layout, half_life: f64, dt: f64) -> Self {
        Self {
            nodes: vec![0.; grid.nx * grid.ny],
            factor: 1.,
            decay: if half_life > 0. {
                (-dt / half_life).exp2()
            } else {
                1.
            },
        }
    }
    fn advance(&mut self) {
        self.factor *= self.decay;
        if self.factor < 1e-12 {
            for x in &mut self.nodes {
                *x *= self.factor as f32;
            }
            self.factor = 1.;
        }
    }
    #[inline]
    fn read(&self, k: usize, stride: usize, x: f64, y: f64) -> f64 {
        let row = |i: usize| self.nodes[i] as f64 * (1. - x) + self.nodes[i + 1] as f64 * x;
        ((1. - y) * row(k) + y * row(k + stride)) * self.factor
    }
}
pub struct Field<'a> {
    cfg: &'a Config,
    grid: Layout,
    pub placement: Option<Placement>,
    trail: Option<Layer>,
    drops: Option<Layer>,
    private: Vec<Layer>,
    visibility: Visibility,
    rays: [Point; 9],
    noise_seed: u64,
    ranges: [f64; 3],
}
impl<'a> Field<'a> {
    pub fn new(
        cfg: &'a Config,
        arena: &Shape,
        dt: f64,
        seed: u64,
        radius: f64,
        robots: usize,
    ) -> Result<Self, String> {
        let grid = layout(arena, cfg.cell)?;
        let placement = cfg
            .trail
            .as_ref()
            .map(|t| t.place(arena, seed))
            .transpose()?;
        let trail = if let (Some(t), Some(placed)) = (&cfg.trail, &placement) {
            let mut layer = Layer::new(&grid, t.half_life, dt);
            for p in placed.points.windows(2) {
                grid.paint(p[0], p[1], t.half_width, |i, d| {
                    layer.nodes[i] = layer.nodes[i].max(t.value(d) as f32)
                });
            }
            Some(layer)
        } else {
            None
        };
        let visibility = cfg.drops.as_ref().map_or(Visibility::Shared, |d| d.visibility);
        let mut private = Vec::new();
        let mut drops = None;
        if let Some(d) = &cfg.drops {
            if matches!(visibility, Visibility::Audit | Visibility::Own | Visibility::Others) {
                if robots > 64_000_000 / (grid.nx * grid.ny) {
                    return Err("Individual pheromone fields exceed 64 million nodes. Increase cell size or reduce the robot count.".into());
                }
                private = (0..robots).map(|_| Layer::new(&grid, d.half_life, dt)).collect();
            }
            if matches!(visibility, Visibility::Shared | Visibility::Audit) {
                drops = Some(Layer::new(&grid, d.half_life, dt));
            }
        }
        let rays = std::array::from_fn(|i| ((i as f64 - 4.) * cfg.bearing_step).sin_cos());
        Ok(Self {
            cfg,
            grid,
            placement,
            trail,
            drops,
            private,
            visibility,
            rays,
            noise_seed: seed ^ 0xA023_4EE8_E90C_629B,
            ranges: [radius + 0.005, radius + 0.015, radius + 0.025],
        })
    }
    pub fn advance(&mut self) {
        self.noise_seed = self.noise_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        if let Some(t) = &mut self.trail {
            t.advance()
        }
        if let Some(d) = &mut self.drops {
            d.advance()
        }
        for layer in &mut self.private {
            layer.advance();
        }
    }
    pub fn deposit(&mut self, owner: usize, p: Point, amount: f64) {
        if amount <= 0. || !amount.is_finite() {
            return;
        }
        let Some(d) = &self.cfg.drops else { return };
        let paint = |layer: &mut Layer| {
            let support = if d.sigma > 0. { 3. * d.sigma } else { d.radius };
            self.grid.paint(p, p, support, |i, d2| {
                let add = if d.sigma > 0. {
                    amount * (-0.5 * d2 / d.sigma.powi(2)).exp()
                } else {
                    amount * (1. - d2 / d.radius.powi(2))
                };
                let old = layer.nodes[i] as f64 * layer.factor;
                layer.nodes[i] = ((old + add).min(self.cfg.saturation) / layer.factor) as f32;
            });
        };
        if let Some(layer) = &mut self.drops {
            paint(layer);
        }
        // Exclude the owner before saturation. Subtracting from a capped shared
        // grid would undercount the marks of other robots on overlapping tracks.
        match self.visibility {
            Visibility::Audit | Visibility::Own => paint(&mut self.private[owner]),
            Visibility::Others => {
                for (i, layer) in self.private.iter_mut().enumerate() {
                    if i != owner { paint(layer) }
                }
            }
            _ => {}
        }
    }
    #[cfg(test)]
    fn at(&self, x: f64, y: f64) -> f64 {
        self.sample(self.drops.as_ref(), x, y)
    }
    #[inline]
    fn sample(&self, layer: Option<&Layer>, x: f64, y: f64) -> f64 {
        let g = &self.grid;
        let (gx, gy) = ((x - g.x) / g.cell, (y - g.y) / g.cell);
        if gx < 0. || gy < 0. || gx > (g.nx - 1) as f64 || gy > (g.ny - 1) as f64 {
            return 0.;
        }
        let (i, j) = ((gx as usize).min(g.nx - 2), (gy as usize).min(g.ny - 2));
        let sample = |l: &Layer| l.read(j * g.nx + i, g.nx, gx - i as f64, gy - j as f64);
        (self.trail.as_ref().map_or(0., sample) + layer.map_or(0., sample))
            .min(self.cfg.saturation)
    }
    pub fn sense(&self, robot: usize, x: f64, y: f64, heading: f64) -> (f64, f64) {
        let layer = match self.visibility {
            Visibility::Own | Visibility::Others => Some(&self.private[robot]),
            _ => self.drops.as_ref(),
        };
        self.scan(robot, layer, x, y, heading)
    }
    pub fn own_reading(&self, robot: usize, x: f64, y: f64, heading: f64) -> (f64, f64) {
        debug_assert_eq!(self.visibility, Visibility::Audit);
        self.scan(robot, Some(&self.private[robot]), x, y, heading)
    }
    /// Nine bearings and three distances. Avoid choosing an arbitrary side on a plateau.
    fn scan(&self, robot: usize, layer: Option<&Layer>, x: f64, y: f64, heading: f64) -> (f64, f64) {
        let (s, c) = heading.sin_cos();
        let mut best = [0_f64; 9];
        for (i, &(sr, cr)) in self.rays.iter().enumerate() {
            let (dx, dy) = (c * cr - s * sr, s * cr + c * sr);
            for d in self.ranges {
                best[i] = best[i].max(self.sample(layer, x + d * dx, y + d * dy))
            }
        }
        // Same per-bearing errors for the actual and own-only audit readings.
        // Leave blank fields blank and keep the physics and controller RNGs independent.
        let noise = self.cfg.noise;
        if noise > 0. {
            let mut rng = Rng::new(self.noise_seed ^ robot as u64);
            for v in &mut best {
                *v = (*v * rng.range(1. - noise, 1. + noise)).min(self.cfg.saturation);
            }
        }
        let mut k = 4;
        for i in [3, 5, 2, 6, 1, 7, 0, 8] {
            if best[i] > best[k] {
                k = i
            }
        }
        let level = best[k];
        if level <= 0. || level < self.cfg.threshold {
            return (0., 0.);
        }
        let other = if k < 4 { &best[4..] } else { &best[..=4] };
        let dir = if level - other.iter().copied().fold(0., f64::max) > self.cfg.advantage {
            (k as f64 - 4.) * self.cfg.bearing_step
        } else {
            0.
        };
        (level, dir)
    }
    /// Arclength along the original trail. Deposits cannot change scoring.
    pub fn position(&self, x: f64, y: f64) -> Option<f64> {
        let t = self.cfg.trail.as_ref()?;
        let mut best = t.half_width.powi(2);
        let mut along = None;
        let mut start = 0.;
        for p in self.placement.as_ref()?.points.windows(2) {
            let (a, b) = (p[0], p[1]);
            let (d2, u) = projection((x, y), a, b);
            let len = (a.0 - b.0).hypot(a.1 - b.1);
            if d2 <= best {
                best = d2;
                along = Some(start + len * u)
            }
            start += len;
        }
        along
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        controller::Controller,
        scenario::{Noise, Scenario},
        world::World,
    };

    fn cfg(v: &str) -> Config {
        Config::parse(&Json::parse(v).unwrap(), &Shape::Circle(0., 0., 1.5)).unwrap()
    }
    fn field(c: &Config) -> Field<'_> {
        Field::new(c, &Shape::Circle(0., 0., 1.5), 0.1, 3, 0.035, 2).unwrap()
    }

    #[test]
    fn gaussian_drop_matches_peak_volume_and_decay() {
        let c = cfg(r#"{"cell":0.002,"drops":{"radius":0.04,"profile":"gaussian","half_life":1}}"#);
        let mut f = field(&c);
        f.deposit(0, (0.,0.), 0.6);
        let sigma = c.drops.as_ref().unwrap().sigma;
        assert!((f.at(0.,0.)-0.6).abs() < 0.002);
        assert!((f.at(0.,sigma)-0.6*(-0.5_f64).exp()).abs() < 0.002);
        assert_eq!(f.at(0.,0.07),0.);
        let volume: f64 = f.drops.as_ref().unwrap().nodes.iter().map(|&v| v as f64 * 0.002_f64.powi(2)).sum();
        assert!((volume/(0.6*PI*0.04_f64.powi(2)/2.)-1.).abs() < 0.005);
        for _ in 0..10 { f.advance(); }
        assert!((f.at(0.,0.)-0.3).abs() < 0.002);
        for text in [r#"{"drops":{"gain":-2}}"#,r#"{"drops":{"profile":"unknown"}}"#] {
            assert!(Config::parse(&Json::parse(text).unwrap(), &Shape::Circle(0.,0.,1.5)).is_err());
        }
    }

    #[test]
    fn seeded_mixture_is_repeatable_and_keeps_length_independent() {
        let c = cfg(r#"{"trail":{"shapes":[
            {"name":"Line","points":[[-1,0],[1,0]],"weight":1},
            {"name":"Bend","points":[[-1,0],[0,0.2],[1,0]],"weight":3},
            {"name":"Off","points":[[-2,0],[2,0]],"weight":0}],
            "random_rotation":true,"offset":0.35,"clearance":0.25,
            "length":{"min":1.5,"max":2.2}}}"#);
        let t = c.trail.unwrap();
        let circle = Shape::Circle(0., 0., 1.5);
        let mut straight = t.clone();
        straight.shapes.truncate(1);
        let mut lines = 0;
        let mut sum = 0.;
        for seed in 1..=2000 {
            let p = t.place(&circle, seed).unwrap();
            assert_eq!(p, t.place(&circle, seed).unwrap());
            assert_ne!(p.name, "Off");
            if p.name == "Line" {
                lines += 1
            }
            assert_eq!(p.length, straight.place(&circle, seed).unwrap().length);
            assert!((1.5..2.2).contains(&p.length));
            assert!(p
                .points
                .iter()
                .all(|(x, y)| x.hypot(*y) + t.half_width + t.clearance <= 1.5));
            let actual: f64 = p
                .points
                .windows(2)
                .map(|p| (p[1].0 - p[0].0).hypot(p[1].1 - p[0].1))
                .sum();
            assert!((actual - p.length).abs() < 1e-10);
            sum += actual;
        }
        assert!((420..580).contains(&lines), "{lines}");
        assert!((sum / 2000. - 1.85).abs() < 0.02);
    }

    #[test]
    fn weighted_and_fixed_lengths_preserve_original_position() {
        let c = cfg(r#"{"trail":{"points":[[-0.4,0.2],[0.8,0.2]],"length":[
            {"metres":0.5,"weight":1},{"metres":1.5,"weight":3}]}}"#);
        let mut t = c.trail.unwrap();
        let circle = Shape::Circle(0., 0., 1.5);
        let mut short = 0;
        for seed in 1..=500 {
            let p = t.place(&circle, seed).unwrap();
            if p.length == 0.5 {
                short += 1;
            } else {
                assert_eq!(p.length, 1.5);
            }
            assert!(((p.points[0].0 + p.points[1].0) / 2. - 0.2).abs() < 1e-12);
            assert_eq!(p.points[0].1, 0.2);
        }
        assert!((95..155).contains(&short), "{short}");
        t.length = Length::Range(1.7, 1.7);
        assert_eq!(t.place(&circle, 1).unwrap().length, 1.7);
    }

    #[test]
    fn retrying_placement_keeps_the_draw() {
        let c = cfg(r#"{"trail":{"shapes":[
            {"name":"Line","points":[[-1,0],[1,0]]},
            {"name":"Bend","points":[[-1,0],[0,0.2],[1,0]]}],
            "random_rotation":true,"offset":3,"length":{"min":1.5,"max":2.2}}}"#);
        let t = c.trail.unwrap();
        let mut retries = 0;
        for seed in 1..=100 {
            let first = t.place(&Shape::Circle(0., 0., 10.), seed).unwrap();
            let placed = t.place(&Shape::Circle(0., 0., 1.5), seed).unwrap();
            assert_eq!(placed.name, first.name);
            assert_eq!(placed.length, first.length);
            if placed.angle != first.angle {
                retries += 1;
            }
        }
        assert!(retries > 0);
    }

    #[test]
    fn validate_all_alternatives_before_a_batch() {
        for trail in [
            r#"{"points":[[-1,0],[1,0]],"length":{"min":2,"max":1}}"#,
            r#"{"points":[[-1,0],[1,0]],"length":[{"metres":1},{"metres":4,"weight":0.001}]}"#,
            r#"{"points":[[-1,0],[1,0]],"length":[{"metres":1,"weight":0}]}"#,
            r#"{"shapes":[{"name":"A","weight":0,"points":[[-1,0],[1,0]]}]}"#,
            r#"{"shapes":[{"name":"A","weight":-1,"points":[[-1,0],[1,0]]}]}"#,
            r#"{"shapes":[{"name":"A","points":[[-1,0],[1,0]]},{"name":"B","points":[[-1,0],[3,0]],"weight":0.001}]}"#,
            r#"{"shapes":[{"name":"A","points":[[-1,0],[1,0]]},{"name":"a","points":[[-1,0],[1,0]]}]}"#,
        ] {
            let json = Json::parse(&format!(r#"{{"trail":{trail}}}"#)).unwrap();
            assert!(
                Config::parse(&json, &Shape::Circle(0., 0., 1.5)).is_err(),
                "{trail}"
            );
        }
    }

    #[test]
    fn narrow_noisy_head_detects_one_drop_and_pairs_audit_noise() {
        let c = cfg(r#"{"aperture":30,"noise":0.03,"threshold":0.05,"advantage":0.006,
            "drops":{"radius":0.028,"visibility":"audit"}}"#);
        let mut f = field(&c);
        let read = |f: &Field| f.sense(0, 0., 0., 0.);
        assert_eq!(read(&f), (0., 0.));
        f.deposit(0, (0.05, 0.018), 0.1);
        let (level, dir) = read(&f);
        assert!(level > 0.05 && level <= 0.103 && dir > 0. && dir <= PI / 12.);
        assert_eq!(read(&f), f.own_reading(0, 0., 0., 0.));
        assert_eq!(read(&f), (level, dir));
        assert_ne!(read(&f), f.sense(1, 0., 0., 0.));
        let mut same = field(&c);
        same.deposit(0, (0.05, 0.018), 0.1);
        for _ in 0..10 {
            same.advance();
            f.advance();
            assert_eq!(read(&same), read(&f));
            assert_eq!(read(&f), f.own_reading(0, 0., 0., 0.));
        }
        let old = cfg(r#"{"threshold":0.15,"drops":{"radius":0.028}}"#);
        let mut previous = field(&old);
        previous.deposit(0, (0.05, 0.018), 0.1);
        assert_eq!(read(&previous), (0., 0.));
        for bad in ["\"aperture\":0", "\"aperture\":181", "\"noise\":-0.1", "\"noise\":1.1"] {
            let json = Json::parse(&format!(r#"{{"drops":{{}},{bad}}}"#)).unwrap();
            assert!(Config::parse(&json, &Shape::Circle(0., 0., 1.5)).is_err());
        }
    }

    #[test]
    fn head_is_local_signed_and_body_relative() {
        let c = cfg(r#"{"trail":{"points":[[-1,0],[1,0]]}}"#);
        let f = field(&c);
        assert_eq!(f.sense(0, 0., 0.2, 0.), (0., 0.));
        assert_eq!(f.sense(0, 1.05, 0., 0.), (0., 0.));
        assert!(f.sense(0, 1.05, 0., PI).0 > 0.99);
        assert_eq!(f.sense(0, 0., 0., 0.), (1., 0.));
        let (_, left) = f.sense(0, 0., -0.045, 0.);
        let (_, right) = f.sense(0, 0., 0.045, 0.);
        assert!(left > 0. && left <= PI / 8.);
        assert_eq!(left, -right);
        assert_eq!(f.sense(0, 0., -0.045, PI).1, right);
    }

    #[test]
    fn the_two_layers_decay_separately_and_saturate() {
        let c = cfg(r#"{"trail":{"points":[[-1,0],[1,0]],"half_life":2},"drops":{"half_life":1}}"#);
        let mut f = field(&c);
        f.deposit(0, (0., 0.4), 0.6);
        f.deposit(0, (0., 0.4), 0.6);
        assert_eq!(f.at(0., 0.4), 1.);
        assert_eq!(f.position(0., 0.4), None);
        for _ in 0..20 {
            f.advance();
        }
        assert!((f.at(0., 0.) - 0.5).abs() < 1e-6);
        assert!((f.at(0., 0.4) - 0.25).abs() < 1e-6);
        let c = cfg(r#"{"trail":{"points":[[-1,0],[1,0]]}}"#);
        let mut f = field(&c);
        f.deposit(0, (0., 0.4), 1.);
        assert_eq!(f.at(0., 0.4), 0.);
    }

    #[test]
    fn profiles_bends_and_clearance() {
        let c = cfg(r#"{"trail":{"points":[[-1,0],[0,0],[0,1]],"profile":"uniform"}}"#);
        let f = field(&c);
        assert_eq!(f.at(0.03, 0.5), 1.);
        assert_eq!(f.position(0.03, 0.5), Some(1.5));
        let c = cfg(r#"{"trail":{"points":[[-1,0],[1,0]],"profile":"gaussian","sigma":0.02}}"#);
        assert!((field(&c).at(0., 0.02) - (-0.5_f64).exp()).abs() < 1e-6);
        let c = cfg(
            r#"{"trail":{"points":[[-1.1,0],[1.1,0]],"clearance":0.25,"random_rotation":true,"offset":0.35}}"#,
        );
        let t = c.trail.unwrap();
        let circle = Shape::Circle(0., 0., 1.5);
        for seed in 1..=15 {
            let pts = t.place(&circle, seed).unwrap();
            assert_eq!(t.place(&circle, seed).unwrap(), pts);
            assert!(pts
                .points
                .iter()
                .all(|(x, y)| x.hypot(*y) + t.half_width + t.clearance <= 1.5));
        }
        assert!(t.place(&Shape::Circle(0., 0., 1.), 1).is_err());
        assert!(Config::parse(
            &Json::parse(r#"{"cell":1e-10,"drops":{}}"#).unwrap(),
            &circle
        )
        .is_err());
    }

    #[test]
    fn visibility_filters_before_saturation_without_hiding_a_static_trail() {
        for (mode, first, second) in [
            ("shared", 1., 1.), ("own", 0.8, 0.6), ("others", 0.6, 0.8), ("none", 0., 0.), ("audit", 1., 1.),
        ] {
            let c = cfg(&r#"{"drops":{"visibility":"MODE","half_life":1},"trail":{"points":[[-1,0.5],[1,0.5]]}}"#.replace("MODE", mode));
            let mut f = field(&c);
            f.deposit(0, (0.05, 0.), 0.8);
            f.deposit(1, (0.05, 0.), 0.6);
            for (i, expected) in [first, second].into_iter().enumerate() {
                assert!((f.sense(i, 0., 0., 0.).0 - expected).abs() < 1e-5, "{mode}");
                assert!(f.sense(i, 0., 0.5, 0.).0 > 0.99);
            }
            if mode == "audit" {
                assert!((f.own_reading(0, 0., 0., 0.).0 - 0.8).abs() < 1e-5);
            }
            for _ in 0..10 { f.advance(); }
            assert!((f.sense(0, 0., 0., 0.).0 - first / 2.).abs() < 1e-5);
        }
        let d = Json::parse(r#"{"drops":{"visibility":"unknown"}}"#).unwrap();
        assert!(Config::parse(&d, &Shape::Circle(0., 0., 1.)).is_err());
    }

    #[test]
    fn auditing_counts_an_actual_motor_response_without_changing_random_draws() {
        let scenario = r#"{"duration":10,"arena":{"circle":[0,0,1]},"robots":{"n":2},
            "senses":["identity","pheromone"], "pheromone":{"drops":{"visibility":"MODE","radius":0.04}}}"#;
        let program = Json::parse(r#"{"variables":{"draw":0},"machines":[{"states":{"a":{
            "do":"draw = rand(); speed = pheromone * vmax; if id == 0 and t == 0 then deposit = 0.6"
        }}}]}"#).unwrap();
        let simulate = |mode: &str| {
            let sc = Scenario::from_json(&Json::parse(&scenario.replace("MODE", mode)).unwrap()).unwrap();
            let ctrl = Controller::from_json(&program, &sc.groups(), &[]).unwrap();
            let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
            w.x.copy_from_slice(&[0.08, 0.]);
            w.y.fill(0.);
            w.th.fill(0.);
            w.clock0.fill(0.);
            w.start();
            w.step();
            w.step();
            if mode == "audit" {
                let r = &w.responses.as_ref().unwrap()[0];
                assert_eq!((r.cycles, r.marked, r.peer_required, r.motor_changed), (4, 1, 1, 1));
            }
            (w.x, w.y, w.minds[1].vars.clone(), w.minds[1].acts[0])
        };
        let shared = simulate("shared");
        assert_eq!(shared, simulate("audit"));
        assert!(shared.3 > 0.);
        assert_eq!(simulate("own").3, 0.);
        assert_eq!(simulate("others").3, shared.3);
    }

    #[test]
    fn controller_drop_is_a_single_pulse_visible_next_tick() {
        let scenario = Json::parse(
            r#"{
            "duration":10, "arena":{"circle":[0,0,1]}, "robots":{"n":2},
            "senses":["identity","pheromone"], "pheromone":{"drops":{"radius":0.04,"half_life":0}}
        }"#,
        )
        .unwrap();
        let sc = Scenario::from_json(&scenario).unwrap();
        let program = Json::parse(
            r#"{
            "variables":{"seen":0}, "machines":[{"states":{"a":{
                "do":"seen = pheromone; if id == 0 and t == 0 then deposit = 0.6"
            }}}]
        }"#,
        )
        .unwrap();
        let ctrl = Controller::from_json(&program, &sc.groups(), &[]).unwrap();
        let mut w = World::new(&sc, &ctrl, Noise::none(), 1).unwrap();
        w.x.copy_from_slice(&[0.08, 0.]);
        w.y.fill(0.);
        w.th.fill(0.);
        w.clock0.fill(0.);
        w.start();
        w.step();
        assert_eq!(w.minds[1].vars[0], 0.);
        w.step();
        assert!(w.minds[1].vars[0] > 0.4);
        assert_eq!(w.minds[0].acts[6], 0.);
        assert!((w.pheromone.as_ref().unwrap().at(0.08, 0.) - 0.6).abs() < 1e-5);
        // No change in command frequency. Physical dose is scaled before saturation.
        for (gain, peak) in [(0., 0.), (0.25, 0.15), (3., 1.)] {
            let mut scaled = Scenario::from_json(&scenario).unwrap();
            scaled.pheromone.as_mut().unwrap().drops.as_mut().unwrap().gain = gain;
            let mut w = World::new(&scaled, &ctrl, Noise::none(), 1).unwrap();
            w.x.copy_from_slice(&[0.08, 0.]);
            w.y.fill(0.);
            w.th.fill(0.);
            w.clock0.fill(0.);
            w.start();
            w.step();
            w.step();
            assert!((w.pheromone.as_ref().unwrap().at(0.08, 0.) - peak).abs() < 1e-5);
        }
    }
}

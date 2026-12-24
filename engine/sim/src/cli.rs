//! shoal-sim's command line, as a library, so that the engine (shoal-engine) runs its compiled controllers through the same
//! commands and writes the same results and traces. `main_with` takes a loader: given the --controller value and
//! the scenario, it may return a controller of its own (None: a controller file).

use crate::controller::Controller;
use crate::json::{obj, round, Json};
use crate::run::{run_one, run_one_with_progress, Outcome};
use crate::scenario::{Noise, Scenario};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Given the --controller value and the scenario: Some(controller) to use it, None to read a controller file.
pub type Loader<'a> = &'a dyn Fn(&str, &Scenario) -> Result<Option<Controller>, String>;

pub const USAGE: &str = "usage:
  shoal-sim run   --scenario FILE --controller FILE [options]
  shoal-sim trails --scenario FILE --seeds LIST    preview only the realized trail geometry
  shoal-sim check --scenario FILE --controller FILE [--param NAME=VALUE ...]

options of run:
  --seeds LIST          seeds to run, e.g. 1-30 or 1,5,9 or 1-10,20 (default 1-30)
  --noise LEVEL         none, standard (default) or hard
  --n N                 number of robots (overrides the scenario)
  --duration SECONDS    length of a run (overrides the scenario)
  --set PATH=VALUE      override any scenario value, e.g. --set robots.n=50
  --param NAME=VALUE    override a controller parameter (repeatable)
  --jobs J              runs at once, one per core (default: all cores)
  --trace FILE          write a trace of the first seed for the viewer
  --trace-every SECONDS interval between trace frames (default 0.5)
  --trace-progress      report completed and total ticks on stderr (one seed with --trace)
  --json                print the results as JSON
  --quiet               print only the summary";

pub fn parse_seeds(s: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let a: u64 = a.trim().parse().map_err(|_| format!("bad seed range '{}'", part))?;
            let b: u64 = b.trim().parse().map_err(|_| format!("bad seed range '{}'", part))?;
            if b < a {
                return Err(format!("bad seed range '{}'", part));
            }
            out.extend(a..=b);
        } else {
            out.push(part.parse().map_err(|_| format!("bad seed '{}'", part))?);
        }
    }
    Ok(out)
}

fn kv(s: &str, flag: &str) -> Result<(String, String), String> {
    s.split_once('=')
        .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
        .ok_or_else(|| format!("{} expects NAME=VALUE, got '{}'", flag, s))
}

fn read_json(path: &str) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
    Json::parse(&text).map_err(|e| format!("{}: {}", path, e))
}

pub fn main_with(args: &[String], loader: Option<Loader>) -> Result<(), String> {
    if args.is_empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h" {
        println!("{}", USAGE);
        return Ok(());
    }
    let cmd = args[0].as_str();
    if cmd != "run" && cmd != "check" && cmd != "trails" {
        return Err(format!("unknown command '{}'\n{}", cmd, USAGE));
    }
    let mut scenario_path = None;
    let mut controller_path = None;
    let mut seeds = "1-30".to_string();
    let mut noise_name = "standard".to_string();
    let mut sets: Vec<(String, String)> = Vec::new();
    let mut params: Vec<(String, f64)> = Vec::new();
    let mut jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut trace: Option<String> = None;
    let mut trace_every = 0.5;
    let mut trace_progress = false;
    let mut as_json = false;
    let mut quiet = false;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{} needs a value", a))
        };
        match a {
            "--scenario" => scenario_path = Some(val()?),
            "--controller" => controller_path = Some(val()?),
            "--seeds" => seeds = val()?,
            "--noise" => noise_name = val()?,
            "--n" => sets.push(("robots.n".into(), val()?)),
            "--duration" => sets.push(("duration".into(), val()?)),
            "--set" => sets.push(kv(&val()?, "--set")?),
            "--param" => {
                let (k, v) = kv(&val()?, "--param")?;
                let x: f64 = v.parse().map_err(|_| format!("--param {}: '{}' is not a number", k, v))?;
                params.push((k, x));
            }
            "--jobs" => jobs = val()?.parse().map_err(|_| "--jobs expects a number".to_string())?,
            "--trace" => trace = Some(val()?),
            "--trace-progress" => trace_progress = true,
            "--trace-every" => trace_every = val()?.parse().map_err(|_| "--trace-every expects a number".to_string())?,
            "--json" => as_json = true,
            "--quiet" => quiet = true,
            _ => return Err(format!("unknown option '{}'\n{}", a, USAGE)),
        }
        i += 1;
    }
    let scenario_path = scenario_path.ok_or("--scenario is required")?;
    let mut sj = read_json(&scenario_path)?;
    for (k, v) in &sets {
        let jv = Json::parse(v).unwrap_or_else(|_| Json::Str(v.clone()));
        sj.set_path(k, jv)?;
    }
    let sc = Scenario::from_json(&sj).map_err(|e| format!("{}: {}", scenario_path, e))?;
    if cmd == "trails" {
        let cfg = sc.pheromone.as_ref().ok_or("no pheromone field")?;
        let trail = cfg.trail.as_ref().ok_or("no initial trail")?;
        let rows = parse_seeds(&seeds)?.into_iter().map(|seed| {
            let placement = trail.place(&sc.arena, seed)?;
            Ok(obj(vec![("seed", seed.into()), ("trail", placement.describe(trail, cfg.saturation))]))
        }).collect::<Result<Vec<_>, String>>()?;
        println!("{}", Json::Arr(rows).to_string());
        return Ok(());
    }
    let controller_path = controller_path.ok_or("--controller is required")?;
    let own = match loader {
        Some(f) => f(&controller_path, &sc)?,
        None => None,
    };
    let ctrl = match own {
        Some(c) => c,
        None => {
            let cj = read_json(&controller_path)?;
            Controller::from_json(&cj, &sc.groups(), &params).map_err(|e| format!("{}: {}", controller_path, e))?
        }
    };
    for m in &sc.measures {
        crate::measure::Meter::new(m, &sc)?.check_controller(&ctrl)?;
    }
    if cmd == "check" {
        println!(
            "ok: {} machine(s), {} state(s), {} transition(s), {} variable(s), {} message field(s), {} parameter(s)",
            ctrl.machines.len(),
            ctrl.n_states(),
            ctrl.n_transitions(),
            ctrl.var_names.len(),
            ctrl.msg_names.len(),
            ctrl.param_names.len()
        );
        println!("scenario '{}': {} robots, {} s, senses: {}", sc.name, sc.n, sc.duration, sc.senses.join(", "));
        return Ok(());
    }
    let noise = match noise_name.as_str() {
        "none" => Noise::none(),
        "standard" => sc.noise_standard.clone(),
        "hard" => sc.noise_hard.clone(),
        _ => return Err(format!("--noise: '{}' is not none, standard or hard", noise_name)),
    };
    let seeds = parse_seeds(&seeds)?;
    if seeds.is_empty() {
        return Err("no seeds".into());
    }
    let t0 = Instant::now();
    // A single replay can produce the report and the trace in the same pass.
    if let Some(path) = trace.as_deref().filter(|_| seeds.len() == 1) {
        let mut notify = |tick, ticks| eprintln!("trace-progress {tick} {ticks}");
        let progress = if trace_progress { Some(&mut notify as &mut dyn FnMut(u64, u64)) } else { None };
        let (out, data) = run_one_with_progress(&sc, &ctrl, &noise, seeds[0], Some(trace_every), progress)?;
        let wall = t0.elapsed().as_secs_f64();
        write_trace(path, data.unwrap())?;
        report(&sc, &controller_path, &noise_name, &[out], wall, 1, as_json, quiet, Some(path));
        return Ok(());
    }
    if trace_progress {
        return Err("--trace-progress requires --trace and exactly one seed".into());
    }
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Outcome, String>>>> = Mutex::new(vec![None; seeds.len()]);
    let jobs = jobs.max(1).min(seeds.len());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= seeds.len() {
                    break;
                }
                let r = run_one(&sc, &ctrl, &noise, seeds[k], None).map(|(o, _)| o);
                results.lock().unwrap()[k] = Some(r);
            });
        }
    });
    let mut outs = Vec::new();
    for r in results.into_inner().unwrap() {
        outs.push(r.unwrap()?);
    }
    let wall = t0.elapsed().as_secs_f64();
    if let Some(path) = &trace {
        let (_, tj) = run_one(&sc, &ctrl, &noise, seeds[0], Some(trace_every))?;
        write_trace(path, tj.unwrap())?;
    }
    report(&sc, &controller_path, &noise_name, &outs, wall, jobs, as_json, quiet, trace.as_deref());
    Ok(())
}

fn write_trace(path: &str, data: Json) -> Result<(), String> {
    std::fs::write(path, data.to_string()).map_err(|e| format!("cannot write {}: {}", path, e))
}

fn stats(v: &[f64]) -> (f64, f64, f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = if v.len() > 1 { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() } else { 0.0 };
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mean, sd, min, max)
}

#[allow(clippy::too_many_arguments)]
fn report(sc: &Scenario, ctrl_path: &str, noise: &str, outs: &[Outcome], wall: f64, jobs: usize, as_json: bool, quiet: bool, trace: Option<&str>) {
    let names: Vec<&str> = sc.measures.iter().map(|m| m.label.as_deref().unwrap_or(m.name.as_str())).collect();
    let successes = outs.iter().filter(|o| o.success).count();
    if as_json {
        let runs = Json::Arr(
            outs.iter()
                .map(|o| {
                    let mut row = vec![
                        ("seed", o.seed.into()),
                        ("success", o.success.into()),
                        ("values", Json::Obj(names.iter().zip(&o.values).map(|(k, v)| (k.to_string(), round(*v, 4))).collect())),
                        // whether each bounded measure met its bound (the program scores
                        // fitness functions one by one)
                        ("passed", Json::Obj(names.iter().zip(&o.passed).map(|(k, p)| (k.to_string(), Json::from(*p))).collect())),
                    ];
                    if let Some((picked, delivered, value)) = o.food {
                        row.push(("food", obj(vec![("picked", picked.into()), ("delivered", delivered.into()), ("value", round(value, 6))])));
                    }
                    if let Some(stats) = &o.responses {
                        row.push(("responses", obj(vec![("empty", stats[0].json()), ("loaded", stats[1].json())])));
                    }
                    if let Some((shape, length)) = &o.trail {
                        row.push(("trail", obj(vec![("shape", shape.as_str().into()), ("length", (*length).into())])));
                    }
                    if let Some(s) = &o.series {
                        row.push(("series", s.clone()));
                    }
                    obj(row)
                })
                .collect(),
        );
        let summary = Json::Obj(
            names
                .iter()
                .enumerate()
                .map(|(k, nm)| {
                    let v: Vec<f64> = outs.iter().map(|o| o.values[k]).collect();
                    let (mean, sd, min, max) = stats(&v);
                    let passed = outs.iter().filter(|o| o.passed[k]).count();
                    (
                        nm.to_string(),
                        obj(vec![
                            ("mean", round(mean, 4)),
                            ("sd", round(sd, 4)),
                            ("min", round(min, 4)),
                            ("max", round(max, 4)),
                            ("passed", passed.into()),
                        ]),
                    )
                })
                .collect(),
        );
        let j = obj(vec![
            ("scenario", sc.name.as_str().into()),
            ("controller", ctrl_path.into()),
            ("noise", noise.into()),
            ("robots", sc.n.into()),
            ("duration", sc.duration.into()),
            ("runs", runs),
            ("successes", successes.into()),
            ("n_runs", outs.len().into()),
            ("summary", summary),
            ("seconds", round(wall, 2)),
        ]);
        println!("{}", j.to_string());
        return;
    }
    println!(
        "scenario '{}' ({} robots, {} s), controller {}, noise {}, {} run(s)",
        sc.name, sc.n, sc.duration, ctrl_path, noise, outs.len()
    );
    if !quiet {
        let mut head = format!("{:>6}", "seed");
        for nm in &names {
            head.push_str(&format!("  {:>18}", nm));
        }
        println!("{}  result", head);
        for o in outs {
            let mut line = format!("{:>6}", o.seed);
            for v in &o.values {
                line.push_str(&format!("  {:>18.3}", v));
            }
            println!("{}  {}", line, if o.success { "success" } else { "failure" });
        }
    }
    println!("successes: {} / {}", successes, outs.len());
    for (k, nm) in names.iter().enumerate() {
        let v: Vec<f64> = outs.iter().map(|o| o.values[k]).collect();
        let (mean, sd, min, max) = stats(&v);
        let spec = &sc.measures[k];
        let bound = match (spec.min, spec.max) {
            (Some(a), Some(b)) => format!("  [needs {} to {}]", a, b),
            (Some(a), None) => format!("  [needs at least {}]", a),
            (None, Some(b)) => format!("  [needs at most {}]", b),
            _ => String::new(),
        };
        println!("{}: mean {:.3}, sd {:.3}, min {:.3}, max {:.3}{}", nm, mean, sd, min, max, bound);
    }
    let per_run = outs.iter().map(|o| o.secs).sum::<f64>() / outs.len() as f64;
    println!("time: {:.1} s with {} job(s); {:.2} s per run", wall, jobs, per_run);
    if let Some(t) = trace {
        println!("trace of seed {} written to {}", outs[0].seed, t);
    }
}

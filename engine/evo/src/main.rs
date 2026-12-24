//! shoal-engine: the engine.
//!
//!   shoal-engine run   --controller REF|FILE --scenario FILE [shoal-sim's options] [--library DIR]
//!   shoal-engine check --controller REF|FILE --scenario FILE [--library DIR]
//!       as shoal-sim run / check (same results, same traces), the controller being a module or supermodule of the
//!       library (REF: supermodule/NAME@vN) or a supermodule file (format 2, its regulation weights in "weights");
//!       any other controller file is run as shoal-sim runs it
//!   shoal-engine symmetry < MODULE.json\n  shoal-engine weights REF [--library DIR]
//!       numerical parameters of this version, including inherited weights and engine defaults
//!   shoal-engine describe REF|FILE [--library DIR]
//!       the compiled network, operation by operation, and where its weights come from
//!   shoal-engine fingerprint REF|FILE [--library DIR]
//!       a hash of the compiled network (every operation and number, exactly): the same fingerprint, the same robots
//!   shoal-engine evolve RUN.json OUTDIR [--library DIR] [--threads N] [--only K]
//!       evolve the free parts of a target (see evolve.rs; RUN.json is prepared by the program from a job), or learn
//!       them by imitation when the run names a teacher (imitate.rs): one directory per independent run (log.tsv,
//!       result.json with the best genome and its test), and summary.json; with --only K, run K alone (the program
//!       sends each independent run where there is room: this machine or a cluster) and no summary
//!   shoal-engine retest RUN.json RESULT.json [--library DIR] [--threads N]
//!       compile the result's best again and replay its test trials here: the same fingerprint, the same successes
//!       and the same value of every case on every trial (to the 4 decimals the result keeps), printed as JSON
//!   shoal-engine import-genome GENOME UID MODULE_REF OUT
//!       write the weights of module UID of a genome of an earlier engine (a direct body) for MODULE_REF, after
//!       checking shapes

use shoal_engine::graph;
use shoal_engine::spec::{act_of_code, Library, ModuleW, NeuronW, Unit};
use std::path::{Path, PathBuf};
use shoal_sim::json::Json;

fn usage() -> String {
    "usage:\n  shoal-engine run --controller REF|FILE --scenario FILE [shoal-sim run options] [--library DIR]\n  shoal-engine check --controller REF|FILE --scenario FILE [--library DIR]\n  shoal-engine symmetry < MODULE.json\n  shoal-engine weights REF [--library DIR]\n  shoal-engine describe REF|FILE [--library DIR]\n  shoal-engine fingerprint REF|FILE [--library DIR]\n  shoal-engine evolve RUN.json OUTDIR [--library DIR] [--threads N] [--only K] [--stop-after SECONDS]\n  shoal-engine retest RUN.json RESULT.json [--library DIR] [--threads N]\n  shoal-engine import-genome GENOME UID MODULE_REF OUT [--library DIR]".to_string()
}

fn default_library() -> PathBuf {
    match std::env::var("EXP8_LIBRARY") {
        Ok(p) if !p.is_empty() => PathBuf::from(p),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("library"),
    }
}

/// remove "--library DIR" from the arguments
fn take_library(args: &mut Vec<String>) -> Result<Library, String> {
    let mut root = default_library();
    if let Some(i) = args.iter().position(|a| a == "--library") {
        if i + 1 >= args.len() {
            return Err("--library needs a directory".into());
        }
        root = PathBuf::from(args.remove(i + 1));
        args.remove(i);
    }
    Ok(Library::new(&root))
}

fn read_json(path: &str) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
    Json::parse(&text).map_err(|e| format!("{}: {}", path, e))
}

/// A module or supermodule named by a reference, or a supermodule file; None for any other controller file.
fn unit_of(lib: &Library, what: &str) -> Result<Option<Unit>, String> {
    if let Some((kind, _, _)) = shoal_engine::spec::parse_ref(what) {
        if (kind == "module" || kind == "supermodule") && !Path::new(what).exists() {
            return lib.unit(what).map(Some);
        }
    }
    let j = read_json(what)?;
    if j.get("format").and_then(|x| x.as_f64()) == Some(2.0) {
        return lib.unit_from_json(&j, what).map(Some);
    }
    Ok(None)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let r = real_main(&mut args);
    if let Err(e) = r {
        eprintln!("shoal-engine: {}", e);
        std::process::exit(2);
    }
}

fn real_main(args: &mut Vec<String>) -> Result<(), String> {
    let lib = take_library(args)?;
    let _ = shoal_engine::spec::TEACHER_LIBRARY.set(lib.root.clone());
    let cmd = args.first().cloned().unwrap_or_default();
    match cmd.as_str() {
        "run" | "check" => {
            let loader = |what: &str, _sc: &shoal_sim::scenario::Scenario| -> Result<Option<shoal_sim::controller::Controller>, String> {
                match unit_of(&lib, what)? {
                    Some(u) => Ok(Some(graph::controller(graph::compile(&u)?))),
                    None => Ok(None),
                }
            };
            shoal_sim::cli::main_with(args, Some(&loader))
        }
        "symmetry" | "validate-module" => {
            use std::io::Read;
            let mut buf = String::new();
            std::io::stdin().read_to_string(&mut buf).map_err(|e| e.to_string())?;
            let doc = Json::parse(&buf)?;
            let spec = shoal_engine::spec::ModuleSpec::from_json(&doc)?;
            if let Some(w) = doc.get("weights") { ModuleW::from_json(&spec, w)?; }
            if cmd == "validate-module" { return Ok(()); }
            let symmetry = spec.symmetry.ok_or("missing symmetry")?;
            println!("{}", symmetry.layout().to_string());
            Ok(())
        }
        "weights" => {
            let what = args.get(1).ok_or_else(usage)?;
            let unit = lib.unit(what)?;
            let json = match &unit {
                Unit::Module { w, .. } => w.to_json(what),
                Unit::Super { spec, .. } => {
                    let parts: Vec<_> = spec.regulation.iter().map(|r| ("regulation".to_string(), r.id.clone())).collect();
                    let regulation = shoal_engine::evolve::current(&unit, &parts)?.regulation;
                    shoal_engine::spec::SuperW { regulation }.to_json(what)
                }
                Unit::Code { .. } => return Err("code modules have no neural weights".into()),
            };
            println!("{}", json.to_string());
            Ok(())
        }
        "describe" => {
            let what = args.get(1).ok_or_else(usage)?;
            let u = unit_of(&lib, what)?.ok_or_else(|| format!("{} is neither a module nor a supermodule", what))?;
            let g = graph::compile(&u)?;
            print!("{}", graph::describe(&u, &g));
            Ok(())
        }
        "fingerprint" => {
            let what = args.get(1).ok_or_else(usage)?;
            let u = unit_of(&lib, what)?.ok_or_else(|| format!("{} is neither a module nor a supermodule", what))?;
            println!("{}", graph::fingerprint(&graph::compile(&u)?));
            Ok(())
        }
        "evolve" => {
            if args.len() < 3 {
                return Err(usage());
            }
            let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok());
            let only: Option<usize> = match args.iter().position(|a| a == "--only") {
                Some(i) => Some(args.get(i + 1).and_then(|x| x.parse().ok()).filter(|&k: &usize| k >= 1).ok_or("--only needs a run number (1, 2 ...)")?),
                None => None,
            };
            let stop_after: Option<f64> = args.iter().position(|a| a == "--stop-after").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()).filter(|&s: &f64| s > 0.0);
            match evolve_cmd(&lib, &args[1], &args[2], threads, only, stop_after) {
                Err(e) if e.starts_with(shoal_engine::evolve::CONTINUE) => {
                    // a cluster's time limit is near: saved, to be sent again and continued
                    println!("{}", e);
                    std::process::exit(75);
                }
                other => other,
            }
        }
        "retest" => {
            if args.len() < 3 {
                return Err(usage());
            }
            let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok());
            retest(&lib, &args[1], &args[2], threads)
        }
        "import-genome" => {
            if args.len() < 5 {
                return Err(usage());
            }
            import_genome(&lib, &args[1], &args[2], &args[3], &args[4])
        }
        _ => Err(usage()),
    }
}

fn import_genome(lib: &Library, genome: &str, uid: &str, module_ref: &str, out: &str) -> Result<(), String> {
    let g = read_json(genome)?;
    let uid: f64 = uid.parse().map_err(|_| "UID must be a number")?;
    let m = g
        .get("modules")
        .and_then(|x| x.as_arr())
        .and_then(|ms| ms.iter().find(|m| m.get("uid").and_then(|u| u.as_f64()) == Some(uid)))
        .ok_or_else(|| format!("{}: no module of uid {}", genome, uid))?;
    let b = m.get("body").ok_or("the module has no body")?;
    if b.get("kind").and_then(|k| k.as_str()) != Some("direct") {
        return Err("only direct bodies can be imported".into());
    }
    let n = |k: &str| b.get(k).and_then(|x| x.as_f64()).map(|x| x as usize).ok_or_else(|| format!("body has no {}", k));
    let v = |k: &str| -> Result<Vec<f64>, String> { b.get(k).and_then(|x| x.as_arr()).ok_or_else(|| format!("body has no {}", k))?.iter().map(|x| x.as_f64().ok_or_else(|| format!("{}: not a number", k))).collect() };
    let (n_in, n_hid, n_out) = (n("n_in")?, n("n_hid")?, n("n_out")?);
    let (w_ih, w_hh, b_h, act_h, w_ho, w_io, b_o, act_o) = (v("w_ih")?, v("w_hh")?, v("b_h")?, v("act_h")?, v("w_ho")?, v("w_io")?, v("b_o")?, v("act_o")?);
    if g.get("memory").and_then(|x| x.as_bool()) == Some(true) && w_hh.iter().any(|&x| x != 0.0) {
        return Err("the genome has memory and recurrent weights; a module has no memory".into());
    }
    let out_w: Vec<f64> = m.get("out_w").and_then(|x| x.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_else(|| vec![1.0; n_out]);
    let hidden: Vec<NeuronW> = (0..n_hid)
        .map(|k| NeuronW { bias: b_h[k], act: act_of_code(act_h[k] as u8), w: w_ih[k * n_in..(k + 1) * n_in].to_vec(), w_in: vec![], scale: 1.0 })
        .collect();
    let outputs: Vec<NeuronW> = (0..n_out)
        .map(|o| NeuronW {
            bias: b_o[o],
            act: act_of_code(act_o[o] as u8),
            w: w_ho[o * n_hid..(o + 1) * n_hid].to_vec(),
            w_in: w_io[o * n_in..(o + 1) * n_in].to_vec(),
            scale: out_w.get(o).copied().unwrap_or(1.0),
        })
        .collect();
    let w = ModuleW { symmetry: None, layers: if n_hid > 0 { vec![hidden] } else { vec![] }, outputs, rec: vec![] };
    // check against the module's specification
    let (_, _, _, content) = lib.content(module_ref)?;
    let spec = shoal_engine::spec::ModuleSpec::from_json(&content)?;
    let text = w.to_json(&format!("imported from {}, module uid {} (direct body {}-{}-{}; its output weights as scale)", genome, uid, n_in, n_hid, n_out)).to_string();
    ModuleW::from_json(&spec, &Json::parse(&text)?).map_err(|e| format!("the weights do not fit {}: {}", module_ref, e))?;
    std::fs::write(out, text).map_err(|e| format!("{}: {}", out, e))?;
    println!("wrote {} ({} parameters) for {}", out, w.n_params(), module_ref);
    Ok(())
}

fn target_of(lib: &Library, rj: &Json, spec: &shoal_engine::evolve::RunSpec) -> Result<Unit, String> {
    match rj.get("target_inline") {
        Some(c) => lib.unit_from_json(c, &spec.target),
        None => lib.unit(&spec.target),
    }
}

/// What learns from each teacher of an imitation run: the target, or (a module trained directly) the rig its binding
/// for that teacher makes.
fn lesson_units(lib: &Library, spec: &shoal_engine::evolve::RunSpec, target: &Unit) -> Result<Vec<Unit>, String> {
    spec.lessons
        .iter()
        .map(|l| match &l.target {
            Some(j) => lib.unit_from_json(j, &format!("{} (the rig for {})", spec.target, l.name)),
            None => Ok(target.clone()),
        })
        .collect()
}

/// The result's best compiled again and its test trials replayed here (a run brought back from a cluster).
fn retest(lib: &Library, run_path: &str, result_path: &str, threads: Option<usize>) -> Result<(), String> {
    use shoal_engine::evolve::{apply, evaluate, Genome, RunSpec};
    let rj = read_json(run_path)?;
    let mut spec = RunSpec::from_json(&rj)?;
    if let Some(t) = threads {
        spec.threads = t;
    }
    let target = target_of(lib, &rj, &spec)?;
    let r = read_json(result_path)?;
    let g = Genome::from_json(r.get("genome").ok_or("the result has no genome")?, &target)?;
    let th = if spec.threads > 0 { spec.threads } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) };
    // the test trials as the run made them: per teacher for imitation (in the teachers' order), else the run's task
    let sets: Vec<(Unit, &shoal_sim::scenario::Scenario, &[shoal_engine::evolve::Case])> = if spec.lessons.is_empty() {
        vec![(target.clone(), &spec.scenario, &spec.cases[..])]
    } else {
        let units = lesson_units(lib, &spec, &target)?;
        units.into_iter().zip(&spec.lessons).map(|(u, l)| (u, &l.scenario, &l.cases[..])).collect()
    };
    let fp = graph::fingerprint(&graph::compile(&apply(&sets[0].0, &g))?);
    let mut outs: Vec<(shoal_sim::run::Outcome, &[shoal_engine::evolve::Case])> = Vec::new();
    for (u, sc, cases) in &sets {
        let t = evaluate(std::slice::from_ref(&apply(u, &g)), sc, &spec.test_seeds, &sc.noise_standard, th)?;
        outs.extend(t.into_iter().next().unwrap().into_iter().map(|o| (o, *cases)));
    }
    let here: Vec<bool> = outs.iter().map(|o| o.0.success).collect();
    let there: Vec<bool> = r.get("test_runs").and_then(|x| x.as_arr()).map(|a| a.iter().map(|x| x.get("success").and_then(|b| b.as_bool()).unwrap_or(false)).collect()).unwrap_or_default();
    let fp_there = r.get("fingerprint").and_then(|x| x.as_str()).unwrap_or("");
    // every case's value on every test trial (as the result keeps them: rounded to 4 decimals)
    let mut worst: f64 = 0.0;
    let mut compared = 0usize;
    let mut same_values = true;
    let runs_there = r.get("test_runs").and_then(|x| x.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    if runs_there.len() != outs.len() {
        same_values = false;
    }
    for ((o, cases), x) in outs.iter().zip(&runs_there) {
        for c in cases.iter() {
            let here_v = shoal_sim::json::round(o.values[c.measure], 4).as_f64().unwrap_or(f64::NAN);
            match x.get("values").and_then(|v| v.get(&c.label)).and_then(|v| v.as_f64()) {
                Some(there_v) => {
                    compared += 1;
                    if here_v != there_v {
                        same_values = false;
                        worst = worst.max((here_v - there_v).abs());
                    }
                }
                None => same_values = false,
            }
        }
    }
    let out = shoal_sim::json::obj(vec![
        ("fingerprint_same", (fp == fp_there).into()),
        ("fingerprint", fp.as_str().into()),
        ("successes", here.iter().filter(|&&x| x).count().into()),
        ("successes_there", there.iter().filter(|&&x| x).count().into()),
        ("same_trials", (here == there).into()),
        ("same_values", same_values.into()),
        ("values_compared", compared.into()),
        ("largest_difference", worst.into()),
    ]);
    println!("{}", out.to_string());
    Ok(())
}

fn evolve_cmd(lib: &Library, run_path: &str, out: &str, threads: Option<usize>, only: Option<usize>, stop_after: Option<f64>) -> Result<(), String> {
    use std::io::Write;
    let rj = read_json(run_path)?;
    let mut spec = shoal_engine::evolve::RunSpec::from_json(&rj)?;
    if let Some(t) = threads {
        spec.threads = t;
    }
    let target = target_of(lib, &rj, &spec)?;
    if let Some(k) = only {
        if k > spec.runs {
            return Err(format!("--only {}: the run has {} independent runs", k, spec.runs));
        }
    }
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {}", out.display(), e))?;
    if only.is_none() {
        std::fs::write(out.join("run.json"), rj.to_string()).map_err(|e| e.to_string())?;
    }
    let mut results = Vec::new();
    let imitation = spec.teacher.is_some();
    for k in 0..spec.runs {
        if only.is_some_and(|o| o != k + 1) {
            continue;
        }
        let dir = out.join(format!("run-{}", k + 1));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        // evolution saves its state each generation (run-K/checkpoint.json) and, if that file is there, continues from it
        let ck = dir.join("checkpoint.json");
        let resuming = !imitation && ck.exists();
        if !imitation {
            spec.checkpoint = Some(ck.clone());
            spec.stop_after = stop_after;
        }
        let mut logf = if resuming {
            std::fs::OpenOptions::new().append(true).open(dir.join("log.tsv")).or_else(|_| std::fs::File::create(dir.join("log.tsv"))).map_err(|e| e.to_string())?
        } else {
            std::fs::File::create(dir.join("log.tsv")).map_err(|e| e.to_string())?
        };
        let head = if imitation {
            "run\tstage\titeration\tvalidation successes\ttraining loss\tvalidation loss (the student driving)\tvalidation\ttrials spent\tseconds\tsamples, share of the teacher, validation cases (means)"
        } else {
            "run\tstage\tgeneration\tbest successes\tmean successes\tbest score\tvalidation\ttrials spent\tseconds\tbest's cases (means over its trials)"
        };
        if !resuming {
            writeln!(logf, "{}", head).map_err(|e| e.to_string())?;
        }
        println!("{}", head);
        let mut log = |line: &str| {
            println!("{}", line);
            let _ = writeln!(logf, "{}", line);
            let _ = logf.flush();
        };
        let r = if imitation {
            shoal_engine::imitate::run(&spec, &lesson_units(lib, &spec, &target)?, k, &mut log)?
        } else if !spec.lessons.is_empty() {
            // several subtests (each its task, fitness functions and rig): evolution on all at once
            let units = lesson_units(lib, &spec, &target)?;
            let sets: Vec<shoal_engine::evolve::Set> = units
                .into_iter()
                .zip(&spec.lessons)
                .map(|(u, l)| shoal_engine::evolve::Set { unit: u, scenario: &l.scenario, cases: &l.cases, name: l.name.clone(), task: l.task.clone() })
                .collect();
            shoal_engine::evolve::run_sets(&spec, &sets, k, &mut log)?
        } else {
            shoal_engine::evolve::run(&spec, &target, k, &mut log)?
        };
        std::fs::write(dir.join("result.json"), r.json.to_string()).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&ck); // the run is complete: nothing to continue
        let t = r.json.get("test").and_then(|x| x.get("successes")).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let t0 = r.json.get("start_test").and_then(|x| x.get("successes")).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let tt = r.json.get("test").and_then(|x| x.get("trials")).and_then(|x| x.as_f64()).unwrap_or(spec.test_seeds.len() as f64);
        println!("run {}: test {} / {} (the target as it was: {}), {} trials spent", k + 1, t, tt, t0, r.json.get("trials_spent").and_then(|x| x.as_f64()).unwrap_or(0.0));
        results.push(r.json);
    }
    if only.is_some() {
        return Ok(());
    }
    let summary = shoal_sim::json::obj(vec![("target", spec.target.as_str().into()), ("runs", Json::Arr(results.iter().map(|r| {
        shoal_sim::json::obj(vec![
            ("run", r.get("run").cloned().unwrap_or(Json::Null)),
            ("test", r.get("test").and_then(|x| x.get("successes")).cloned().unwrap_or(Json::Null)),
            ("start_test", r.get("start_test").and_then(|x| x.get("successes")).cloned().unwrap_or(Json::Null)),
            ("validation", r.get("validation").and_then(|x| x.get("successes")).cloned().unwrap_or(Json::Null)),
            ("trials_spent", r.get("trials_spent").cloned().unwrap_or(Json::Null)),
            ("trials_to_first_success", r.get("trials_to_first_success").cloned().unwrap_or(Json::Null)),
            ("stopped_by", r.get("stopped_by").cloned().unwrap_or(Json::Null)),
            ("fingerprint", r.get("fingerprint").cloned().unwrap_or(Json::Null)),
        ])
    }).collect()))]);
    std::fs::write(out.join("summary.json"), summary.to_string()).map_err(|e| e.to_string())?;
    Ok(())
}

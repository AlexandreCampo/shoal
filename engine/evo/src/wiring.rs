//! Evolving a supermodule's wiring.
//!
//! The wiring is the list of connections (from a source: one of the supermodule's inputs `in.NAME` or a member's
//! output `ID.NAME`, to a sink: a member's input `ID.NAME` or one of the supermodule's outputs `out.NAME`). As in the
//! editor, a connection joins a source and a sink of the same type, and never a member's output to the same member's
//! input; several connections may reach one sink (they meet there: the softmax of the regulation, see graph.rs). A
//! change is one of: rewire (a connection keeps its sink and takes another source of the type), add (a new
//! connection between a source and a sink of the same type), remove (a connection). A wiring the engine refuses (a
//! loop: no memory) is not kept: another change is drawn.

use crate::spec::{End, Unit};
use shoal_sim::rng::Rng;

/// (name, type, member index or None for the supermodule's own)
pub struct Ends {
    pub sources: Vec<(String, String, Option<usize>)>,
    pub sinks: Vec<(String, String, Option<usize>)>,
}

pub fn ends(target: &Unit) -> Option<Ends> {
    let Unit::Super { spec, members, .. } = target else { return None };
    let mut sources: Vec<(String, String, Option<usize>)> = spec.inputs.iter().map(|(p, _)| (format!("in.{}", p.name), p.typ.clone(), None)).collect();
    let mut sinks: Vec<(String, String, Option<usize>)> = Vec::new();
    for (j, (m, u)) in spec.members.iter().zip(members).enumerate() {
        for (n, t) in u.output_names().into_iter().zip(u.output_types()) {
            sources.push((format!("{}.{}", m.id, n), t, Some(j)));
        }
        for (n, t) in u.input_names().into_iter().zip(u.input_types()) {
            sinks.push((format!("{}.{}", m.id, n), t, Some(j)));
        }
    }
    sinks.extend(spec.outputs.iter().map(|p| (format!("out.{}", p.name), p.typ.clone(), None)));
    Some(Ends { sources, sinks })
}

impl Ends {
    fn src(&self, name: &str) -> Option<&(String, String, Option<usize>)> {
        let name = name.strip_suffix(DELAYED).unwrap_or(name);
        self.sources.iter().find(|s| s.0 == name)
    }
    fn sink(&self, name: &str) -> Option<&(String, String, Option<usize>)> {
        self.sinks.iter().find(|s| s.0 == name)
    }
    /// the editor's rule: same type, not from a member to itself
    pub fn compatible(&self, from: &str, to: &str) -> bool {
        match (self.src(from), self.sink(to)) {
            (Some(a), Some(b)) => a.1 == b.1 && !(a.2.is_some() && a.2 == b.2),
            _ => false,
        }
    }
}

pub fn current(target: &Unit) -> Vec<(String, String)> {
    match target {
        Unit::Super { spec, .. } => spec.wiring.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
        _ => vec![],
    }
}

pub fn parse(w: &[(String, String)]) -> Result<Vec<(End, End)>, String> {
    w.iter().map(|(a, b)| Ok((End::parse(a)?, End::parse(b)?))).collect()
}

/// A connection evolution made delayed: its source ends with this mark. When a connection that evolution adds or
/// rewires would close a loop, it carries the value of the tick before instead (a delayed wire, as the
/// supermodule's "delayed_wiring"), and the engine accepts it.
pub const DELAYED: &str = "@prev";

/// The genome's wiring split into ordinary connections and delayed ones (their mark taken off).
pub fn split(w: &[(String, String)]) -> Result<(Vec<(End, End)>, Vec<(End, End)>), String> {
    let mut plain = Vec::new();
    let mut delayed = Vec::new();
    for (a, b) in w {
        match a.strip_suffix(DELAYED) {
            Some(src) => delayed.push((End::parse(src)?, End::parse(b)?)),
            None => plain.push((End::parse(a)?, End::parse(b)?)),
        }
    }
    Ok((plain, delayed))
}

/// Vectors: two ends of the same owner and of type direction named NAMEx and NAMEy are one end, a vector; so are
/// the eight ends of type obstacle sensor named NAME0 to NAME7 (the proximity ring). A vector sink takes a vector
/// source of the same size, all components at once. Each element: the names of its components (one, x then y, or 0
/// to 7).
fn units(ends: &[(String, String, Option<usize>)]) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    let mut taken = std::collections::BTreeSet::new();
    for (n, t, o) in ends {
        if taken.contains(n) {
            continue;
        }
        if t == "obstacle sensor" && n.ends_with('0') {
            let stem = &n[..n.len() - 1];
            let ring: Vec<String> = (0..8).map(|k| format!("{}{}", stem, k)).collect();
            if ring.iter().all(|r| ends.iter().any(|(m, u, q)| m == r && u == t && q == o)) {
                taken.extend(ring.iter().cloned());
                out.push(ring);
                continue;
            }
        }
        if t == "direction" && n.ends_with('x') {
            let partner = format!("{}y", &n[..n.len() - 1]);
            if ends.iter().any(|(m, u, q)| *m == partner && u == t && q == o) {
                taken.insert(n.clone());
                taken.insert(partner.clone());
                out.push(vec![n.clone(), partner]);
                continue;
            }
        }
        if t == "direction" && n.ends_with('y') && ends.iter().any(|(m, u, q)| *m == format!("{}x", &n[..n.len() - 1]) && u == t && q == o) {
            continue; // the y of a vector: listed with its x
        }
        taken.insert(n.clone());
        out.push(vec![n.clone()]);
    }
    out
}

impl Ends {
    /// whether source unit `a` may feed sink unit `b` (same number of components, each compatible)
    fn unit_ok(&self, a: &[String], b: &[String]) -> bool {
        // (a vector of 8 or 2 feeds only a vector of its size)
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| self.compatible(x, y))
    }
}

/// The wiring as connections between units: (source unit, sink unit); a vector connection where both components are
/// fed by the two components of one vector source, single connections otherwise.
fn unit_links(w: &[(String, String)], src_units: &[Vec<String>], sink_units: &[Vec<String>]) -> Vec<(Vec<String>, Vec<String>)> {
    let mut out = Vec::new();
    let mut used = vec![false; w.len()];
    for t in sink_units.iter().filter(|t| t.len() >= 2) {
        for su in src_units.iter().filter(|s| s.len() == t.len()) {
            let ix: Vec<Option<usize>> = su.iter().zip(t).map(|(a, b)| w.iter().position(|c| &c.0 == a && &c.1 == b)).collect();
            if ix.iter().all(|i| i.is_some_and(|i| !used[i])) {
                for i in ix.into_iter().flatten() {
                    used[i] = true;
                }
                out.push((su.clone(), t.clone()));
            }
        }
    }
    for (k, c) in w.iter().enumerate() {
        if !used[k] {
            out.push((vec![c.0.clone()], vec![c.1.clone()]));
        }
    }
    out
}

/// Whether evolution may rewire into this sink: not a constant (a constant is chosen by its value, which evolves
/// within its range).
fn rewirable(e: &Ends, sink: &str) -> bool {
    e.sinks.iter().find(|t| t.0 == sink).is_none_or(|t| t.1 != "constant")
}

/// One change of the wiring (rewire, add or remove, drawn in equal shares among those possible), vectors moved whole,
/// constants left as they are; false if none is.
pub fn change(w: &mut Vec<(String, String)>, e: &Ends, rng: &mut Rng) -> bool {
    let (su, tu) = (units(&e.sources), units(&e.sinks));
    let tu: Vec<Vec<String>> = tu.into_iter().filter(|t| rewirable(e, &t[0])).collect();
    let links: Vec<(Vec<String>, Vec<String>)> = unit_links(w, &su, &tu).into_iter().filter(|(_, t)| rewirable(e, &t[0])).collect();
    let present = |a: &[String], b: &[String]| links.iter().any(|(x, y)| x == a && y == b);
    // a single connection into a vector's component is rewired to a single source; a vector, to a vector
    let singles: Vec<Vec<String>> = e.sources.iter().map(|s| vec![s.0.clone()]).collect();
    let cands = |t: &[String]| -> Vec<Vec<String>> {
        let pool: &Vec<Vec<String>> = if t.len() >= 2 { &su } else { &singles };
        pool.iter().filter(|s| e.unit_ok(s, t)).cloned().collect()
    };
    let rewires: Vec<(usize, Vec<String>)> = links
        .iter()
        .enumerate()
        .flat_map(|(k, (from, to))| cands(to).into_iter().filter(move |s| s != from).map(move |s| (k, s)))
        .filter(|(k, s)| !present(s, &links[*k].1))
        .collect();
    let adds: Vec<(Vec<String>, Vec<String>)> = tu
        .iter()
        .flat_map(|t| cands(t).into_iter().map(move |s| (s, t.clone())))
        .filter(|(a, b)| !present(a, b))
        .collect();
    let mut kinds = Vec::new();
    if !rewires.is_empty() {
        kinds.push(0);
    }
    if !adds.is_empty() {
        kinds.push(1);
    }
    if !links.is_empty() {
        kinds.push(2);
    }
    if kinds.is_empty() {
        return false;
    }
    let drop = |w: &mut Vec<(String, String)>, from: &[String], to: &[String]| {
        for (a, b) in from.iter().zip(to) {
            if let Some(i) = w.iter().position(|c| &c.0 == a && &c.1 == b) {
                w.remove(i);
            }
        }
    };
    let put = |w: &mut Vec<(String, String)>, from: &[String], to: &[String]| {
        for (a, b) in from.iter().zip(to) {
            w.push((a.clone(), b.clone()));
        }
    };
    match kinds[rng.below(kinds.len() as u32) as usize] {
        0 => {
            // in place: each component's connection takes the new source (the order of the wiring kept)
            let (k, s) = &rewires[rng.below(rewires.len() as u32) as usize];
            let (from, to) = &links[*k];
            for ((a, b), n) in from.iter().zip(to).zip(s) {
                if let Some(c) = w.iter_mut().find(|c| &c.0 == a && &c.1 == b) {
                    c.0 = n.clone();
                }
            }
        }
        1 => {
            let (a, b) = &adds[rng.below(adds.len() as u32) as usize];
            put(w, a, b);
        }
        _ => {
            let (from, to) = &links[rng.below(links.len() as u32) as usize];
            drop(w, from, to);
        }
    }
    true
}

/// A random wiring ("scratch"): each sink fed by one source of its type drawn at random (none if no source has it); a
/// vector sink by a vector source; the constants as in `keep` (the supermodule's own wiring).
pub fn random(e: &Ends, keep: &[(String, String)], rng: &mut Rng) -> Vec<(String, String)> {
    let mut w: Vec<(String, String)> = keep.iter().filter(|c| !rewirable(e, &c.1)).cloned().collect();
    let su = units(&e.sources);
    for t in units(&e.sinks) {
        if !rewirable(e, &t[0]) {
            continue;
        }
        let c: Vec<Vec<String>> = if t.len() >= 2 {
            su.iter().filter(|s| e.unit_ok(s, &t)).cloned().collect()
        } else {
            e.sources.iter().map(|s| vec![s.0.clone()]).filter(|s| e.unit_ok(s, &t)).collect()
        };
        if !c.is_empty() {
            let s = &c[rng.below(c.len() as u32) as usize];
            for (a, b) in s.iter().zip(&t) {
                w.push((a.clone(), b.clone()));
            }
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sources: in.ax/in.ay, in.bx/in.by (vectors), in.c (direction, alone), in.l (level); sinks: m.dx/m.dy (a vector),
    /// m.e (direction, alone), m.q (level)
    fn vec_ends() -> Ends {
        let s = |n: &str, t: &str| (n.to_string(), t.to_string(), None);
        let k = |n: &str, t: &str| (n.to_string(), t.to_string(), Some(0));
        Ends {
            sources: vec![s("in.ax", "direction"), s("in.ay", "direction"), s("in.bx", "direction"), s("in.by", "direction"), s("in.c", "direction"), s("in.l", "level")],
            sinks: vec![k("m.dx", "direction"), k("m.dy", "direction"), k("m.e", "direction"), k("m.q", "level")],
        }
    }

    fn pairs_whole(w: &[(String, String)]) -> bool {
        // every source of m.dx has its partner feeding m.dy, and the other way round
        let into = |t: &str| w.iter().filter(|c| c.1 == t).map(|c| c.0.clone()).collect::<Vec<_>>();
        let xs: Vec<String> = into("m.dx").iter().map(|a| a[..a.len() - 1].to_string()).collect();
        let ys: Vec<String> = into("m.dy").iter().map(|a| a[..a.len() - 1].to_string()).collect();
        let mut a = xs.clone();
        let mut b = ys.clone();
        a.sort();
        b.sort();
        a == b && into("m.dx").iter().all(|x| x.ends_with('x')) && into("m.dy").iter().all(|y| y.ends_with('y'))
    }

    #[test]
    fn vectors_are_wired_and_changed_whole() {
        let e = vec_ends();
        let mut rng = Rng::new(7);
        for _ in 0..200 {
            let mut w = random(&e, &[], &mut rng);
            assert!(pairs_whole(&w), "random: {:?}", w);
            assert!(!w.iter().any(|c| c.1 == "m.dx" && c.0 == "in.c"), "a lone direction never feeds a vector");
            for _ in 0..30 {
                change(&mut w, &e, &mut rng);
                assert!(pairs_whole(&w), "after a change: {:?}", w);
            }
        }
        // a lone sink still takes the components of a vector, one at a time
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..300 {
            for c in random(&e, &[], &mut rng) {
                if c.1 == "m.e" {
                    seen.insert(c.0);
                }
            }
        }
        assert!(seen.contains("in.c") && seen.contains("in.ax"), "{:?}", seen);
    }
    use crate::spec::{Default as D, Member, ModuleSpec, ModuleW, Port, Reads, Rule, SuperSpec, SuperW};
    use shoal_sim::net::Act;

    fn port(n: &str, t: &str) -> Port {
        Port { name: n.into(), typ: t.into() }
    }

    /// in.a (level), in.b (direction); member m: input x (level), output y (level); member k: input z (direction),
    /// output y (motor); out.speed (motor)
    pub fn unit() -> Unit {
        let ms = |i: Vec<Port>, o: Vec<Port>| {
            let spec = ModuleSpec { symmetry: None, inputs: i, layers: vec![], outputs: o.into_iter().map(|p| (p, Act::Linear)).collect(), recurrent: vec![], neuron_acts: vec![] };
            let w = ModuleW::zeros(&spec);
            Unit::Module { reference: "module/t@v1".into(), spec, w, weights_from: None }
        };
        let spec = SuperSpec {
            private_inputs: vec![], private_outputs: vec![],
            ranges: Default::default(),
            inputs: vec![(port("a", "level"), Reads::Value(1.0)), (port("b", "direction"), Reads::Value(0.5))],
            outputs: vec![port("speed", "motor")],
            members: vec![Member { id: "m".into(), reference: "module/t@v1".into(), default: D::On, raw: false }, Member { id: "k".into(), reference: "module/t@v1".into(), default: D::On, raw: false }],
            wiring: vec![(End::In("a".into()), End::Member("m".into(), "x".into())), (End::Member("k".into(), "y".into()), End::Out("speed".into()))],
            delayed: vec![],
            regulation: vec![],
            rule: Rule::Softmax(0.1),
            shares: false,
        };
        Unit::Super {
            reference: "supermodule/t@v1".into(),
            spec,
            w: SuperW::default(),
            weights_from: None,
            members: vec![ms(vec![port("x", "level")], vec![port("y", "level")]), ms(vec![port("z", "direction")], vec![port("y", "motor")])],
        }
    }

    #[test]
    fn changes_keep_types_and_no_self_loop() {
        let u = unit();
        let e = ends(&u).unwrap();
        assert!(e.compatible("in.a", "m.x"));
        assert!(!e.compatible("m.y", "m.x"), "a member's output never feeds its own input");
        assert!(!e.compatible("in.b", "m.x"), "types differ");
        assert!(e.compatible("in.b", "k.z"));
        let mut rng = Rng::new(5);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..500 {
            let mut w = current(&u);
            assert!(change(&mut w, &e, &mut rng));
            for (a, b) in &w {
                assert!(e.compatible(a, b), "{} -> {}", a, b);
                seen.insert(format!("{}>{}", a, b));
            }
            let mut d = w.clone();
            d.sort();
            d.dedup();
            assert_eq!(d.len(), w.len(), "no connection twice");
        }
        // every compatible connection appears at some point: in.a>m.x, in.b>k.z, k.y>out.speed
        for c in ["in.a>m.x", "in.b>k.z", "k.y>out.speed"] {
            assert!(seen.contains(c), "{} never drawn: {:?}", c, seen);
        }
        assert_eq!(seen.len(), 3, "{:?}", seen);
        let r = random(&e, &[], &mut rng);
        assert_eq!(r.len(), 3, "each sink fed once: {:?}", r);
    }
}

//! Write the subset of a library whose targets (modified sequence, charge)
//! are listed in a file (one `sequence<TAB>charge` per line), with decoys,
//! plus every `every`-th precursor if a fourth argument is given.
use std::collections::HashSet;
use std::io::BufRead;
fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let c = massrust_dia::speclib::Cached::load(std::path::Path::new(&a[1]))?;
    let keys: HashSet<(String, u8)> = std::io::BufReader::new(std::fs::File::open(&a[2])?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            let mut f = l.split('\t');
            Some((f.next()?.to_string(), f.next()?.parse().ok()?))
        })
        .collect();
    let every: u32 = a.get(4).map_or(0, |v| v.parse().unwrap());
    let lib = &c.library;
    let s = c.subset(|t| {
        if every > 0 && t % every == 0 {
            return true;
        }
        let p = &lib.precursors[t as usize];
        keys.contains(&(lib.peptides[p.peptide as usize].modified_sequence(&lib.modifications), p.charge))
    });
    println!("{} precursors", s.library.precursors.len());
    s.save(std::path::Path::new(&a[3]))
}

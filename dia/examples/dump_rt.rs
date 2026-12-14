//! Print `precursor<TAB>predicted normalised rt` for the precursors listed
//! in the first column of a search TSV (header skipped).
use std::io::{BufRead, Write};

fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let c = massrust_dia::speclib::Cached::load(std::path::Path::new(&a[1]))?;
    let f = std::io::BufReader::new(std::fs::File::open(&a[2])?);
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in f.lines().skip(1) {
        let line = line?;
        let p: usize = line.split('\t').next().unwrap().parse().unwrap();
        writeln!(out, "{p}\t{}", c.speclib.rt[p])?;
    }
    Ok(())
}

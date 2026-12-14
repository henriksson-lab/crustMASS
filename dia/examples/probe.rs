//! For given precursors (modified sequence in massdia notation, charge,
//! retention time in s), print the window and the library fragments'
//! observed intensity and mass error near that time.
//! usage: probe <run> <lib> <modseq> <charge> <rt> [<modseq> <charge> <rt> ...]
fn main() -> std::io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let run = massrust_dia::run::DiaRun::open(std::path::Path::new(&a[1]))?;
    let c = massrust_dia::speclib::Cached::load(std::path::Path::new(&a[2]))?;
    let lib = &c.library;
    for q in a[3..].chunks(3) {
        let (seq, z, rt): (&str, u8, f32) = (&q[0], q[1].parse().unwrap(), q[2].parse().unwrap());
        let Some(i) = lib.precursors.iter().position(|p| !p.is_decoy() && p.charge == z && lib.peptides[p.peptide as usize].modified_sequence(&lib.modifications) == seq) else {
            println!("{seq} {z}: not in library");
            continue;
        };
        let pr = &lib.precursors[i];
        let ws: Vec<usize> = run.windows_for(pr.mz).collect();
        println!("{seq} {z} m/z {:.4}: windows {:?}", pr.mz, ws.iter().map(|&w| (run.windows[w].lower, run.windows[w].upper)).collect::<Vec<_>>());
        for &w in &ws {
            let s = &run.ms2[w];
            let apex = s.rt.partition_point(|t| *t < rt).min(s.len() - 1);
            println!("  window {w}: scan {apex} at {:.1} s ({} scans, cycle {:.2} s)", s.rt[apex], s.len(), s.rt[apex.min(s.len() - 2) + 1] - s.rt[apex]);
            for k in c.speclib.fragments(i).take(8) {
                let m = c.speclib.frag_mz[k];
                let mut best = (0f32, f32::NAN);
                for sc in apex.saturating_sub(3)..(apex + 4).min(s.len()) {
                    let (mz, int) = s.scan(sc);
                    for (x, y) in mz.iter().zip(int) {
                        let e = (x - m) / m * 1e6;
                        if e.abs() < 30.0 && *y > best.0 {
                            best = (*y, e);
                        }
                    }
                }
                println!("    {:?} m/z {:.4} predicted {:.2}: max {:.0} at {:+.1} ppm", c.speclib.frag_kind[k], m, c.speclib.frag_intensity[k], best.0, best.1);
            }
        }
    }
    Ok(())
}

//! Print the first spectra of a Bruker .d (TDF) directory.
use mzdata::io::tdf::TDFSpectrumReader;
use mzdata::prelude::*;
fn main() -> std::io::Result<()> {
    let path = std::env::args().nth(1).unwrap();
    let t = std::time::Instant::now();
    let mut r = TDFSpectrumReader::open_path(&path).map_err(std::io::Error::other)?;
    println!("open {:.1} s, {} spectra", t.elapsed().as_secs_f64(), r.len());
    for i in [0usize, 1, 2, 3, 4, 5, 6, 20, 21, 1000] {
        let Some(s) = r.get_spectrum_by_index(i) else { continue };
        let w = s.precursor().map(|p| (p.isolation_window.lower_bound, p.isolation_window.upper_bound, p.ion().map(|i| i.ion_mobility())));
        let n = s.arrays.as_ref().and_then(|a| a.mzs().ok().map(|m| m.len())).unwrap_or(0);
        if let Some(a) = s.arrays.as_ref() {
            println!("   arrays: {:?}", a.iter().map(|(k, v)| (k.clone(), v.data_len().unwrap_or(0))).collect::<Vec<_>>());
        }
        println!("{i}: ms{} rt {:.3} min, window {:?}, {:?}, {} points, peaks {:?}", s.ms_level(), s.start_time(), w, s.signal_continuity(), n, s.peaks.as_ref().map(|p| p.len()));
    }
    Ok(())
}

//! Time opening a Thermo raw file and decoding all spectra in parallel.
use mzdata::io::thermo_native::ThermoNativeReader;
use mzdata::prelude::*;
use rayon::prelude::*;
fn main() -> std::io::Result<()> {
    let path = std::env::args().nth(1).unwrap();
    let t = std::time::Instant::now();
    let mut r = ThermoNativeReader::new_without_checksum(&path)?;
    r.set_centroiding(true);
    println!("open: {:.2} s, {} spectra", t.elapsed().as_secs_f64(), r.len());
    let t = std::time::Instant::now();
    let c = r.clone();
    println!("clone: {:.3} s", t.elapsed().as_secs_f64());
    drop(c);
    let n = r.len();
    let t = std::time::Instant::now();
    let peaks: usize = (0..n).into_par_iter().step_by(1).chunks(2048).map_init(|| r.clone(), |r, ch| ch.iter().map(|&i| r.get_spectrum(i).unwrap().peaks().len()).sum::<usize>()).sum();
    println!("decode all in parallel: {:.1} s ({peaks} peaks)", t.elapsed().as_secs_f64());
    Ok(())
}

//! Print level, polarity, rt and peak count of the first spectra of a run.
use mzdata::io::thermo_native::ThermoNativeReader;
use mzdata::prelude::*;

fn main() {
    let path = std::env::args().nth(1).expect("path");
    let n: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    let mut r = ThermoNativeReader::new_without_checksum(&path).unwrap();
    r.set_centroiding(true);
    for i in 0..n.min(r.len()) {
        let s = r.get_spectrum(i).unwrap();
        let pre = s.precursor().and_then(|p| p.ion()).map(|i| i.mz);
        println!(
            "{i}\tms{}\t{:?}\t{:.3}\t{:?}\t{:?}",
            s.ms_level(),
            s.polarity(),
            s.start_time(),
            s.signal_continuity(),
            pre
        );
    }
}

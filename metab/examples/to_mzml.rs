//! Convert a Thermo .raw to centroided mzML (instrument centroids), for
//! reference tools that read mzML only (asari, OpenMS).
//!
//! cargo run --release -p massrust-metab --example to_mzml -- <in.raw> <out.mzML>
use std::fs::File;
use std::io::{self, BufWriter};

use mzdata::io::thermo_native::ThermoNativeReader;
use mzdata::meta::{DataProcessing, ProcessingMethod, Software};
use mzdata::params::ControlledVocabulary;
use mzdata::prelude::*;
use mzdata::spectrum::SignalContinuity;
use mzdata::MzMLWriter;

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let (input, output) = match (args.next(), args.next()) {
        (Some(i), Some(o)) => (i, o),
        _ => {
            eprintln!("usage: to_mzml <in.raw> <out.mzML>");
            std::process::exit(2);
        }
    };
    let mut r = ThermoNativeReader::new_without_checksum(&input)?;
    r.set_centroiding(true);
    let n = r.len();
    let mut w = MzMLWriter::new(BufWriter::new(File::create(&output)?));
    w.copy_metadata_from(&r);
    // OpenMS requires a dataProcessing (spectrumList defaultDataProcessingRef)
    // and rejects the RFC 2822 start time, so add the one and drop the other.
    let mut sw = Software {
        id: "massrust_to_mzml".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        ..Default::default()
    };
    sw.params.push(ControlledVocabulary::MS.param_val(1000799, "custom unreleased software tool", "massrust to_mzml"));
    w.softwares_mut().push(sw);
    let mut method = ProcessingMethod::new(0, "massrust_to_mzml".into(), Vec::new());
    method.params.push(ControlledVocabulary::MS.param(1000544, "Conversion to mzML"));
    w.data_processings_mut().insert(
        0,
        DataProcessing {
            id: "massrust_conversion".into(),
            methods: vec![method],
        },
    );
    if let Some(run) = w.run_description_mut() {
        run.start_time = None;
    }
    w.set_spectrum_count(n as u64);
    let mut profile = 0usize;
    for i in 0..n {
        let s = r
            .get_spectrum(i)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("spectrum {i} unreadable")))?;
        if s.signal_continuity() == SignalContinuity::Profile {
            profile += 1;
        }
        w.write(&s)?;
    }
    w.close().map_err(io::Error::other)?;
    if profile > 0 {
        eprintln!("warning: {profile} of {n} spectra are profile (no instrument centroids)");
    }
    eprintln!("{input}: {n} spectra written to {output}");
    Ok(())
}

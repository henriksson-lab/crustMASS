//! An LC-MS(/MS) run in memory: centroided MS1 scans as compressed rows, and
//! the MS2 scans with their precursor.

use std::io;
use std::path::Path;

use mzdata::io::thermo_native::ThermoNativeReader;
use mzdata::io::MzMLReader;
use mzdata::prelude::*;
use mzdata::spectrum::{MultiLayerSpectrum, ScanPolarity, SignalContinuity};
use rayon::prelude::*;

/// MS1 scans as compressed rows: scan `i` holds peaks
/// `offsets[i]..offsets[i + 1]`, sorted by m/z.
#[derive(Debug, Clone, Default)]
pub struct Ms1 {
    /// Retention time in seconds, ascending.
    pub rt: Vec<f32>,
    pub offsets: Vec<u32>,
    pub mz: Vec<f64>,
    pub intensity: Vec<f32>,
}

impl Ms1 {
    pub fn push(&mut self, rt: f32, peaks: &mut [(f64, f32)]) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.rt.push(rt);
        for &(m, i) in peaks.iter() {
            self.mz.push(m);
            self.intensity.push(i);
        }
        self.offsets.push(self.mz.len() as u32);
    }

    pub fn len(&self) -> usize {
        self.rt.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rt.is_empty()
    }

    pub fn n_peaks(&self) -> usize {
        self.mz.len()
    }

    /// Absolute peak index range of scan `i`.
    #[inline]
    pub fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.offsets[i] as usize..self.offsets[i + 1] as usize
    }

    /// Scan index of absolute peak index `k`.
    pub fn scan_of(&self, k: usize) -> usize {
        self.offsets.partition_point(|&o| o as usize <= k) - 1
    }

    /// Absolute index of the peak of scan `i` nearest to `mz` within `tol`
    /// (Th), or `None`.
    #[inline]
    pub fn nearest(&self, i: usize, mz: f64, tol: f64) -> Option<usize> {
        let r = self.range(i);
        let s = &self.mz[r.clone()];
        let p = s.partition_point(|&m| m < mz);
        let mut best: Option<(usize, f64)> = None;
        for j in [p.wrapping_sub(1), p] {
            if j < s.len() {
                let d = (s[j] - mz).abs();
                if d <= tol && best.is_none_or(|b| d < b.1) {
                    best = Some((r.start + j, d));
                }
            }
        }
        best.map(|b| b.0)
    }
}

/// An MS2 scan: precursor and centroids.
#[derive(Debug, Clone)]
pub struct Ms2Scan {
    /// Seconds.
    pub rt: f32,
    pub precursor_mz: f64,
    /// Precursor charge if the instrument reported one.
    pub charge: Option<i32>,
    pub mz: Vec<f64>,
    pub intensity: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct LcmsRun {
    pub ms1: Ms1,
    pub ms2: Vec<Ms2Scan>,
    /// Polarity of the scans: +1, -1, or 0 when (some are) unknown.
    pub polarity: i8,
}

struct Scan {
    level: u8,
    rt: f32,
    polarity: ScanPolarity,
    precursor: Option<(f64, Option<i32>)>,
    peaks: Vec<(f64, f32)>,
}

fn centroids(s: &MultiLayerSpectrum) -> io::Result<Vec<(f64, f32)>> {
    if s.signal_continuity() == SignalContinuity::Profile {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: profile spectrum; centroided input is needed", s.id()),
        ));
    }
    if let Some(p) = &s.peaks {
        return Ok(p.iter().filter(|p| p.intensity > 0.0).map(|p| (p.mz, p.intensity)).collect());
    }
    let Some(a) = &s.arrays else { return Ok(Vec::new()) };
    let (Ok(m), Ok(i)) = (a.mzs(), a.intensities()) else { return Ok(Vec::new()) };
    Ok(m.iter().zip(i.iter()).filter(|(_, i)| **i > 0.0).map(|(m, i)| (*m, *i)).collect())
}

impl Scan {
    fn from_spectrum(s: &MultiLayerSpectrum) -> io::Result<Self> {
        let precursor = s.precursor().and_then(|p| p.ion()).map(|ion| (ion.mz, ion.charge));
        Ok(Self {
            level: s.ms_level(),
            rt: (s.start_time() * 60.0) as f32,
            polarity: s.polarity(),
            precursor,
            peaks: centroids(s)?,
        })
    }
}

impl LcmsRun {
    /// Read a Thermo `.raw` (instrument centroids) or a centroided mzML:
    /// one run per polarity, positive first (polarity-switching methods
    /// give two).
    pub fn open(path: &Path) -> io::Result<Vec<Self>> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "raw" => {
                let mut base = ThermoNativeReader::new_without_checksum(path)?;
                base.set_centroiding(true);
                let n = base.len();
                let chunk = 1024;
                let starts: Vec<usize> = (0..n).step_by(chunk).collect();
                let parts: Vec<Vec<Scan>> = starts
                    .par_iter()
                    .map_init(
                        || base.clone(),
                        |r, &start| -> io::Result<Vec<Scan>> {
                            (start..(start + chunk).min(n))
                                .map(|i| {
                                    let s = r
                                        .get_spectrum(i)
                                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("spectrum {i} unreadable")))?;
                                    Scan::from_spectrum(&s)
                                })
                                .collect()
                        },
                    )
                    .collect::<io::Result<_>>()?;
                Ok(Self::from_scans(parts.into_iter().flatten()))
            }
            "mzml" => {
                let scans = MzMLReader::open_path(path)?.map(|s| Scan::from_spectrum(&s)).collect::<io::Result<Vec<_>>>()?;
                Ok(Self::from_scans(scans.into_iter()))
            }
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: unknown input type", path.display()))),
        }
    }

    /// Build from spectra in acquisition order, one run per polarity.
    pub fn from_spectra(spectra: impl Iterator<Item = MultiLayerSpectrum>) -> io::Result<Vec<Self>> {
        let scans = spectra.map(|s| Scan::from_spectrum(&s)).collect::<io::Result<Vec<_>>>()?;
        Ok(Self::from_scans(scans.into_iter()))
    }

    fn from_scans(scans: impl Iterator<Item = Scan>) -> Vec<Self> {
        // index 0: positive (and unknown), 1: negative
        let mut runs = [
            LcmsRun {
                polarity: 1,
                ..Default::default()
            },
            LcmsRun {
                polarity: -1,
                ..Default::default()
            },
        ];
        let mut unknown = false;
        for mut s in scans {
            let r = match s.polarity {
                ScanPolarity::Negative => &mut runs[1],
                ScanPolarity::Positive => &mut runs[0],
                ScanPolarity::Unknown => {
                    unknown = true;
                    &mut runs[0]
                }
            };
            match s.level {
                1 => r.ms1.push(s.rt, &mut s.peaks),
                2 => {
                    let Some((pmz, charge)) = s.precursor else { continue };
                    s.peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
                    r.ms2.push(Ms2Scan {
                        rt: s.rt,
                        precursor_mz: pmz,
                        charge,
                        mz: s.peaks.iter().map(|p| p.0).collect(),
                        intensity: s.peaks.iter().map(|p| p.1).collect(),
                    });
                }
                _ => {}
            }
        }
        if unknown {
            runs[0].polarity = 0;
        }
        runs.into_iter().filter(|r| !r.ms1.is_empty()).collect()
    }

    /// Build from MS1 scans given as (rt seconds, peaks); for tests.
    pub fn from_ms1(scans: Vec<(f32, Vec<(f64, f32)>)>) -> Self {
        let mut run = LcmsRun::default();
        for (rt, mut p) in scans {
            run.ms1.push(rt, &mut p);
        }
        run
    }

    pub fn summary(&self) -> String {
        format!(
            "{} MS1 scans ({} peaks), {} MS2 scans, polarity {}, rt {:.1}..{:.1} s",
            self.ms1.len(),
            self.ms1.n_peaks(),
            self.ms2.len(),
            self.polarity,
            self.ms1.rt.first().copied().unwrap_or(0.0),
            self.ms1.rt.last().copied().unwrap_or(0.0),
        )
    }
}

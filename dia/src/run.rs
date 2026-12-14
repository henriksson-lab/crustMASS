//! A DIA run in memory: MS1 scans, and MS2 scans grouped by isolation
//! window, as centroids.

use std::io;
use std::path::Path;

use mzdata::io::thermo_native::ThermoNativeReader;
use mzdata::io::MzMLReader;
use mzdata::prelude::*;
use mzdata::spectrum::{MultiLayerSpectrum, SignalContinuity};
use rayon::prelude::*;

/// Scans of one kind (MS1, or the MS2 scans of one window), as compressed
/// rows: scan `i` holds peaks `offsets[i]..offsets[i + 1]`, sorted by m/z.
#[derive(Debug, Clone, Default)]
pub struct ScanSet {
    /// Retention time in seconds.
    pub rt: Vec<f32>,
    pub offsets: Vec<u32>,
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
    /// Per scan, `BINS + 1` absolute indices into `mz`: the first peak at or
    /// above `b * BIN_WIDTH` for bin `b` (a coarse index that replaces most
    /// of the binary search; profiled at 60% of the search time before).
    pub bins: Vec<u32>,
    /// Ion mobility (1/K0) per peak, parallel to `mz`; empty for data
    /// without mobility.
    pub mobility: Vec<f32>,
}

/// An ion mobility range (1/K0) a lookup is restricted to.
pub type ImRange = Option<(f32, f32)>;

const BIN_WIDTH: f32 = 8.0;
const BINS: usize = 256;

impl ScanSet {
    /// Absolute index of the first peak of scan `i` with m/z >= `x`.
    #[inline]
    pub fn lower(&self, i: usize, x: f32) -> usize {
        let end = self.offsets[i + 1] as usize;
        let b = ((x / BIN_WIDTH).max(0.0) as usize).min(BINS);
        let row = &self.bins[i * (BINS + 1)..(i + 1) * (BINS + 1)];
        let mut k = row[b] as usize;
        let stop = if b < BINS { row[b + 1] as usize } else { end };
        while k < stop && self.mz[k] < x {
            k += 1;
        }
        k
    }

    pub(crate) fn push(&mut self, rt: f32, peaks: &mut [(f32, f32)], mobility: &[f32]) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.rt.push(rt);
        if mobility.is_empty() {
            peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
            // equal m/z values (one TOF bin summed over mobility scans) are
            // merged
            for &(m, i) in peaks.iter() {
                if self.mz.len() > *self.offsets.last().unwrap() as usize && *self.mz.last().unwrap() == m {
                    *self.intensity.last_mut().unwrap() += i;
                } else {
                    self.mz.push(m);
                    self.intensity.push(i);
                }
            }
        } else {
            // points keep their mobility; sorted by m/z
            let mut order: Vec<usize> = (0..peaks.len()).collect();
            order.sort_by(|a, b| peaks[*a].0.total_cmp(&peaks[*b].0));
            for k in order {
                self.mz.push(peaks[k].0);
                self.intensity.push(peaks[k].1);
                self.mobility.push(mobility[k]);
            }
        }
        let start = *self.offsets.last().unwrap() as usize;
        let mut k = start;
        for b in 0..=BINS {
            let edge = b as f32 * BIN_WIDTH;
            while k < self.mz.len() && self.mz[k] < edge {
                k += 1;
            }
            self.bins.push(k as u32);
        }
        self.offsets.push(self.mz.len() as u32);
    }

    pub fn len(&self) -> usize {
        self.rt.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rt.is_empty()
    }

    /// The peaks of scan `i`.
    pub fn scan(&self, i: usize) -> (&[f32], &[f32]) {
        let r = self.offsets[i] as usize..self.offsets[i + 1] as usize;
        (&self.mz[r.clone()], &self.intensity[r])
    }

    /// Scans with retention time in `[lo, hi]`.
    pub fn rt_range(&self, lo: f32, hi: f32) -> std::ops::Range<usize> {
        self.rt.partition_point(|t| *t < lo)..self.rt.partition_point(|t| *t <= hi)
    }

    /// Summed intensity within `mz +- tol` in scan `i`.
    pub fn intensity_at(&self, i: usize, mz: f32, tol: f32) -> f32 {
        self.intensity_at_im(i, mz, tol, None)
    }

    /// Summed intensity within `mz +- tol` in scan `i`, of the points in
    /// the mobility range when the data have mobility.
    pub fn intensity_at_im(&self, i: usize, mz: f32, tol: f32, im: ImRange) -> f32 {
        let end = self.offsets[i + 1] as usize;
        let mut acc = 0.0;
        let mut k = self.lower(i, mz - tol);
        match im {
            Some((lo, hi)) if !self.mobility.is_empty() => {
                while k < end && self.mz[k] <= mz + tol {
                    let m = self.mobility[k];
                    if m >= lo && m <= hi {
                        acc += self.intensity[k];
                    }
                    k += 1;
                }
            }
            _ => {
                while k < end && self.mz[k] <= mz + tol {
                    acc += self.intensity[k];
                    k += 1;
                }
            }
        }
        acc
    }

    pub fn has_mobility(&self) -> bool {
        !self.mobility.is_empty()
    }
}

/// A quadrupole isolation window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub lower: f64,
    pub upper: f64,
}

impl Window {
    pub fn contains(&self, mz: f64) -> bool {
        mz >= self.lower && mz < self.upper
    }
}

#[derive(Debug, Clone, Default)]
pub struct DiaRun {
    pub ms1: ScanSet,
    pub windows: Vec<Window>,
    /// `ms2[w]`: the scans of window `w`.
    pub ms2: Vec<ScanSet>,
    /// MS2 scans that were skipped because they had no isolation window.
    pub skipped: usize,
}

fn centroids(s: &MultiLayerSpectrum) -> io::Result<Vec<(f32, f32)>> {
    if s.signal_continuity() == SignalContinuity::Profile {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: profile spectrum; centroided input is needed", s.id()),
        ));
    }
    if let Some(p) = &s.peaks {
        return Ok(p.iter().map(|p| (p.mz as f32, p.intensity)).collect());
    }
    let Some(a) = &s.arrays else { return Ok(Vec::new()) };
    let (Ok(m), Ok(i)) = (a.mzs(), a.intensities()) else { return Ok(Vec::new()) };
    Ok(m.iter().zip(i.iter()).filter(|(_, i)| **i > 0.0).map(|(m, i)| (*m as f32, *i)).collect())
}

/// Per-point ion mobility of a spectrum (same filter as [`centroids`]), or
/// empty.
fn mobilities(s: &MultiLayerSpectrum) -> Vec<f32> {
    use mzdata::spectrum::ArrayType;
    if s.peaks.is_some() {
        return Vec::new();
    }
    let Some(a) = &s.arrays else { return Vec::new() };
    let (Ok(i), Some(Ok(im))) = (a.intensities(), a.get(&ArrayType::MeanInverseReducedIonMobilityArray).map(|x| x.to_f32())) else { return Vec::new() };
    i.iter().zip(im.iter()).filter(|(i, _)| **i > 0.0).map(|(_, m)| *m).collect()
}

/// Centroid TOF data: runs of points with neighbouring m/z (gap below
/// `ppm`) become one peak at their intensity-weighted m/z with their summed
/// intensity. timsTOF spectra summed over mobility scans hold one point per
/// TOF bin, several per real peak.
pub fn centroid_tof(mut peaks: Vec<(f32, f32)>, ppm: f32) -> Vec<(f32, f32)> {
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f32, f32)> = Vec::new();
    let (mut wm, mut wi, mut last) = (0f64, 0f64, f32::NEG_INFINITY);
    for (m, i) in peaks {
        if m - last > last * ppm * 1e-6 && wi > 0.0 {
            out.push(((wm / wi) as f32, wi as f32));
            wm = 0.0;
            wi = 0.0;
        }
        wm += m as f64 * i as f64;
        wi += i as f64;
        last = m;
    }
    if wi > 0.0 {
        out.push(((wm / wi) as f32, wi as f32));
    }
    out
}

/// The parts of a spectrum the run keeps.
pub struct Scan {
    pub level: u8,
    /// Seconds.
    pub rt: f32,
    pub window: Option<(f64, f64)>,
    pub peaks: Vec<(f32, f32)>,
    /// Ion mobility per peak (timsTOF), or empty.
    pub mobility: Vec<f32>,
}

impl Scan {
    pub fn from_spectrum(s: &MultiLayerSpectrum) -> io::Result<Self> {
        Ok(Self {
            level: s.ms_level(),
            rt: (s.start_time() * 60.0) as f32,
            window: s.precursor().map(|p| (p.isolation_window.lower_bound as f64, p.isolation_window.upper_bound as f64)),
            peaks: centroids(s)?,
            mobility: mobilities(s),
        })
    }
}

impl DiaRun {
    /// Read a Thermo `.raw` (instrument centroids, decoded in parallel), a
    /// Bruker timsTOF `.d` (mobility summed per diaPASEF window) or a
    /// centroided mzML.
    pub fn open(path: &Path) -> io::Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "raw" => {
                // one open (no checksum: it reads the whole file), cloned
                // per worker; reads are positional, so clones share the file
                let t = std::time::Instant::now();
                let mut base = ThermoNativeReader::new_without_checksum(path)?;
                log::debug!("raw opened in {:.1} s", t.elapsed().as_secs_f64());
                base.set_centroiding(true);
                let n = base.len();
                let chunk = 2048;
                let starts: Vec<usize> = (0..n).step_by(chunk).collect();
                let parts: Vec<Vec<Scan>> = starts
                    .par_iter()
                    .map_init(
                        || base.clone(),
                        |r, &start| -> io::Result<Vec<Scan>> {
                            (start..(start + chunk).min(n))
                                .map(|i| {
                                    let s = r.get_spectrum(i).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("spectrum {i} unreadable")))?;
                                    Scan::from_spectrum(&s)
                                })
                                .collect()
                        },
                    )
                    .collect::<io::Result<_>>()?;
                log::debug!("raw decoded in {:.1} s", t.elapsed().as_secs_f64());
                let run = Self::from_scans(parts.into_iter().flatten());
                log::debug!("run assembled in {:.1} s", t.elapsed().as_secs_f64());
                Ok(run)
            }
            "d" => {
                // Bruker timsTOF (TDF): one spectrum per frame and diaPASEF
                // window
                // window. Points keep their ion mobility; lookups restricted
                // to a precursor's mobility integrate the TOF bins of a
                // peak. Decoded in parallel: the reader is not `Clone`, so
                // each of at most 16 contiguous parts opens its own.
                let t = std::time::Instant::now();
                let n = mzdata::io::tdf::TDFSpectrumReader::new_without_checksum(path).map_err(io::Error::other)?.len();
                let parts_n = 16.min(rayon::current_num_threads()).max(1);
                let chunk = n.div_ceil(parts_n).max(1);
                let parts: Vec<Vec<Scan>> = (0..n)
                    .step_by(chunk)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|start| -> io::Result<Vec<Scan>> {
                        let mut r = mzdata::io::tdf::TDFSpectrumReader::new_without_checksum(path).map_err(io::Error::other)?;
                        (start..(start + chunk).min(n))
                            .map(|i| {
                                let s = r.get_spectrum_by_index(i).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("spectrum {i} unreadable")))?;
                                Scan::from_spectrum(&s)
                            })
                            .collect()
                    })
                    .collect::<io::Result<_>>()?;
                log::debug!("tdf decoded in {:.1} s", t.elapsed().as_secs_f64());
                Ok(Self::from_scans(parts.into_iter().flatten()))
            }
            "mzml" => {
                let scans = MzMLReader::open_path(path)?.map(|s| Scan::from_spectrum(&s)).collect::<io::Result<Vec<_>>>()?;
                Ok(Self::from_scans(scans.into_iter()))
            }
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: unknown input type", path.display()))),
        }
    }

    /// Build from spectra in acquisition order.
    pub fn from_spectra(spectra: impl Iterator<Item = MultiLayerSpectrum>) -> io::Result<Self> {
        let scans = spectra.map(|s| Scan::from_spectrum(&s)).collect::<io::Result<Vec<_>>>()?;
        Ok(Self::from_scans(scans.into_iter()))
    }

    /// Build from scans in acquisition order.
    pub fn from_scans(scans: impl Iterator<Item = Scan>) -> Self {
        let mut run = DiaRun::default();
        for mut s in scans {
            match s.level {
                1 => run.ms1.push(s.rt, &mut s.peaks, &s.mobility),
                2 => {
                    let Some((lo, hi)) = s.window.filter(|(lo, hi)| hi > lo) else {
                        run.skipped += 1;
                        continue;
                    };
                    // windows are matched to 0.01 Th
                    let k = match run.windows.iter().position(|x| (x.lower - lo).abs() < 0.01 && (x.upper - hi).abs() < 0.01) {
                        Some(k) => k,
                        None => {
                            run.windows.push(Window { lower: lo, upper: hi });
                            run.ms2.push(ScanSet::default());
                            run.windows.len() - 1
                        }
                    };
                    run.ms2[k].push(s.rt, &mut s.peaks, &s.mobility);
                }
                _ => {}
            }
        }
        // order windows by lower bound
        let mut order: Vec<usize> = (0..run.windows.len()).collect();
        order.sort_by(|a, b| run.windows[*a].lower.total_cmp(&run.windows[*b].lower));
        run.windows = order.iter().map(|&k| run.windows[k]).collect();
        let mut ms2 = std::mem::take(&mut run.ms2);
        run.ms2 = order.iter().map(|&k| std::mem::take(&mut ms2[k])).collect();
        run
    }

    /// Windows containing a precursor m/z.
    pub fn windows_for(&self, mz: f64) -> impl Iterator<Item = usize> + '_ {
        self.windows.iter().enumerate().filter(move |(_, w)| w.contains(mz)).map(|(k, _)| k)
    }

    pub fn summary(&self) -> String {
        let peaks: usize = self.ms2.iter().map(|s| s.mz.len()).sum();
        let scans: usize = self.ms2.iter().map(|s| s.len()).sum();
        let widths: Vec<f64> = self.windows.iter().map(|w| w.upper - w.lower).collect();
        let (wmin, wmax) = widths.iter().fold((f64::MAX, 0f64), |a, w| (a.0.min(*w), a.1.max(*w)));
        format!(
            "{} MS1 scans ({} peaks), {} windows ({:.2}..{:.2} Th wide, {:.1}..{:.1} m/z), {} MS2 scans ({} peaks), {} skipped, rt {:.1}..{:.1} s",
            self.ms1.len(),
            self.ms1.mz.len(),
            self.windows.len(),
            wmin,
            wmax,
            self.windows.first().map(|w| w.lower).unwrap_or(0.0),
            self.windows.last().map(|w| w.upper).unwrap_or(0.0),
            scans,
            peaks,
            self.skipped,
            self.ms1.rt.first().copied().unwrap_or(0.0),
            self.ms1.rt.last().copied().unwrap_or(0.0),
        )
    }
}

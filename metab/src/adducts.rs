//! Adduct grouping: co-eluting features whose m/z values are explained by
//! one neutral mass under different adducts (as CAMERA and mzmine ion
//! identity networking do).
//!
//! Pairs of features with close apexes and correlated profiles are linked
//! when some pair of adducts gives the same neutral mass. Each connected
//! group then takes the neutral mass that explains most of its features.

use crate::features::{profile_corr, Feature};

/// Proton mass.
pub const PROTON: f64 = 1.007_276_467;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adduct {
    pub name: &'static str,
    /// Molecules per ion (the 2 of [2M+H]+).
    pub n_mol: u8,
    /// Charge, signed.
    pub charge: i8,
    /// Mass added to n_mol * M, Da (electrons included).
    pub delta: f64,
}

impl Adduct {
    pub fn mz(&self, mass: f64) -> f64 {
        (self.n_mol as f64 * mass + self.delta) / self.charge.unsigned_abs() as f64
    }
    pub fn mass(&self, mz: f64) -> f64 {
        (mz * self.charge.unsigned_abs() as f64 - self.delta) / self.n_mol as f64
    }
}

const H2O: f64 = 18.010_564_684;

/// Common ESI adducts of one polarity (+1 or -1).
pub fn common(polarity: i8) -> Vec<Adduct> {
    let a = |name, n_mol, charge, delta| Adduct { name, n_mol, charge, delta };
    if polarity >= 0 {
        vec![
            a("[M+H]+", 1, 1, PROTON),
            a("[M+Na]+", 1, 1, 22.989_218_1),
            a("[M+NH4]+", 1, 1, 18.033_825_6),
            a("[M+K]+", 1, 1, 38.963_158_4),
            a("[M+H-H2O]+", 1, 1, PROTON - H2O),
            a("[2M+H]+", 2, 1, PROTON),
            a("[2M+Na]+", 2, 1, 22.989_218_1),
            a("[M+2H]2+", 1, 2, 2.0 * PROTON),
        ]
    } else {
        vec![
            a("[M-H]-", 1, -1, -PROTON),
            a("[M+Cl]-", 1, -1, 34.969_401_7),
            a("[M+FA-H]-", 1, -1, 44.998_202_2),
            a("[M-H-H2O]-", 1, -1, -PROTON - H2O),
            a("[M+Na-2H]-", 1, -1, 20.974_665_1),
            a("[2M-H]-", 2, -1, -PROTON),
            a("[M-2H]2-", 1, -2, -2.0 * PROTON),
        ]
    }
}

#[derive(Debug, Clone)]
pub struct AdductParams {
    pub ppm: f64,
    /// Maximum apex distance, seconds.
    pub rt_tol: f32,
    pub min_corr: f32,
}

impl Default for AdductParams {
    fn default() -> Self {
        Self {
            ppm: 10.0,
            rt_tol: 3.0,
            min_corr: 0.8,
        }
    }
}

/// Adduct annotation of one feature.
#[derive(Debug, Clone)]
pub struct Annotation {
    /// Compound group, numbered from 0 per call.
    pub group: usize,
    pub adduct: Adduct,
    pub neutral_mass: f64,
}

fn charge_ok(f: &Feature, a: &Adduct) -> bool {
    f.charge == 0 || f.charge == a.charge.unsigned_abs() as i32
}

/// Group features of one polarity by adducts. Returns, per feature, its
/// annotation when it belongs to a group of two or more.
pub fn group(features: &[Feature], polarity: i8, p: &AdductParams) -> Vec<Option<Annotation>> {
    let adducts = common(polarity);
    let n = features.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| features[a].rt().total_cmp(&features[b].rt()));

    // union-find over linked pairs
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (oi, &i) in order.iter().enumerate() {
        for &j in &order[oi + 1..] {
            if features[j].rt() - features[i].rt() > p.rt_tol {
                break;
            }
            let (fi, fj) = (&features[i], &features[j]);
            if (fi.mz() - fj.mz()).abs() < 0.5 {
                continue;
            }
            let linked = adducts.iter().filter(|a| charge_ok(fi, a)).any(|a| {
                let m = a.mass(fi.mz());
                adducts
                    .iter()
                    .filter(|b| *b != a && charge_ok(fj, b))
                    .any(|b| (b.mass(fj.mz()) - m).abs() <= m * p.ppm * 1e-6)
            });
            if linked && profile_corr(&fi.mono, &fj.mono) >= p.min_corr {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
    }
    let mut comps: std::collections::HashMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        let r = find(&mut parent, i);
        comps.entry(r).or_default().push(i);
    }
    let mut roots: Vec<usize> = comps.keys().copied().collect();
    roots.sort_unstable();

    let mut out: Vec<Option<Annotation>> = vec![None; n];
    let mut next_group = 0;
    for r in roots {
        let members = &comps[&r];
        if members.len() < 2 {
            continue;
        }
        // hypotheses: every member under every adduct; keep the neutral
        // mass explaining most members, ties to the most intense [M+H]+ /
        // [M-H]- reading (adduct order)
        let mut best: Option<(usize, f32, f64)> = None;
        for &i in members {
            for a in adducts.iter().filter(|a| charge_ok(&features[i], a)) {
                let m = a.mass(features[i].mz());
                if m <= 0.0 {
                    continue;
                }
                let tol = m * p.ppm * 1e-6;
                let mut count = 0;
                let mut inten = 0f32;
                for &j in members {
                    if adducts
                        .iter()
                        .any(|b| charge_ok(&features[j], b) && (b.mass(features[j].mz()) - m).abs() <= tol)
                    {
                        count += 1;
                        inten += features[j].mono.height;
                    }
                }
                if best.is_none_or(|b| count > b.0 || count == b.0 && inten > b.1) {
                    best = Some((count, inten, m));
                }
            }
        }
        let Some((count, _, m)) = best else { continue };
        if count < 2 {
            continue;
        }
        let tol = m * p.ppm * 1e-6;
        for &j in members {
            let fit = adducts
                .iter()
                .filter(|b| charge_ok(&features[j], b))
                .map(|b| (b, (b.mass(features[j].mz()) - m).abs()))
                .filter(|x| x.1 <= tol)
                .min_by(|x, y| x.1.total_cmp(&y.1));
            if let Some((b, _)) = fit {
                out[j] = Some(Annotation {
                    group: next_group,
                    adduct: *b,
                    neutral_mass: m,
                });
            }
        }
        next_group += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peaks::Peak;

    fn feat(mz: f64, rt_shift: usize) -> Feature {
        let profile: Vec<f32> = (0..21).map(|i| 1e6 * (-((i as f32 - 10.0) / 3.0).powi(2) / 2.0).exp()).collect();
        let s = rt_shift as f32;
        let mono = Peak {
            trace: 0,
            mz,
            mz_sd_ppm: 0.0,
            rt: 10.0 + s,
            rt_start: s,
            rt_end: 20.0 + s,
            fwhm: 7.0,
            height: 1e6,
            area: 0.0,
            snr: 100.0,
            n_points: 21,
            first_scan: rt_shift,
            profile,
        };
        Feature {
            mono,
            charge: 0,
            isotopes: vec![],
            ms2: vec![],
            adduct: None,
        }
    }

    #[test]
    fn hexose_adducts() {
        // glucose C6H12O6, 180.06339
        let m = 180.063_388;
        let ad = common(1);
        let h = ad[0].mz(m);
        let na = ad[1].mz(m);
        let nh4 = ad[2].mz(m);
        let f = vec![feat(h, 0), feat(na, 0), feat(nh4, 1), feat(na, 30), feat(250.0, 0)];
        let g = group(&f, 1, &AdductParams::default());
        let names: Vec<_> = g.iter().map(|a| a.as_ref().map(|a| a.adduct.name)).collect();
        assert_eq!(names, vec![Some("[M+H]+"), Some("[M+Na]+"), Some("[M+NH4]+"), None, None]);
        assert!((g[0].as_ref().unwrap().neutral_mass - m).abs() < 1e-6);
    }

    #[test]
    fn negative_mode() {
        let m = 180.063_388;
        let ad = common(-1);
        let f = vec![feat(ad[0].mz(m), 0), feat(ad[2].mz(m), 0)];
        let g = group(&f, -1, &AdductParams::default());
        assert_eq!(g[0].as_ref().unwrap().adduct.name, "[M-H]-");
        assert_eq!(g[1].as_ref().unwrap().adduct.name, "[M+FA-H]-");
    }
}

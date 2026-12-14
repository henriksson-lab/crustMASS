//! A small fully connected network (ReLU hidden layers, one logit) trained
//! with binary cross-entropy and Adam, for target-decoy classification as
//! in alphaDIA (whose classifier is a torch MLP; alphadia-search-rs has a
//! Rust port, Apache-2.0). Written for clarity, not speed: the data are
//! some 10^5 rows of a few dozen features.

use rayon::prelude::*;

/// Deterministic pseudo random numbers (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    pub fn symmetric(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// Gradients per layer: (weights, biases).
type Grads = Vec<(Vec<f32>, Vec<f32>)>;

#[derive(Debug, Clone)]
pub struct Layer {
    /// `w[o * n_in + i]`
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
}

#[derive(Debug, Clone)]
pub struct Mlp {
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone)]
pub struct TrainParams {
    pub hidden: Vec<usize>,
    pub epochs: usize,
    pub batch: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub seed: u64,
}

impl Default for TrainParams {
    fn default() -> Self {
        Self { hidden: vec![64, 32], epochs: 10, batch: 1000, learning_rate: 1e-3, weight_decay: 1e-5, seed: 1 }
    }
}

impl Mlp {
    pub fn new(n_in: usize, hidden: &[usize], rng: &mut Rng) -> Self {
        let mut dims = vec![n_in];
        dims.extend_from_slice(hidden);
        dims.push(1);
        let layers = dims
            .windows(2)
            .map(|d| {
                // torch nn.Linear default initialisation
                let bound = 1.0 / (d[0] as f32).sqrt();
                Layer {
                    w: (0..d[0] * d[1]).map(|_| bound * rng.symmetric()).collect(),
                    b: (0..d[1]).map(|_| bound * rng.symmetric()).collect(),
                    n_in: d[0],
                    n_out: d[1],
                }
            })
            .collect();
        Self { layers }
    }

    /// Activations of every layer for one row (last: the logit).
    fn forward(&self, x: &[f32]) -> Vec<Vec<f32>> {
        let mut acts = vec![x.to_vec()];
        for (li, l) in self.layers.iter().enumerate() {
            let input = acts.last().unwrap();
            let mut out = l.b.clone();
            for o in 0..l.n_out {
                let row = &l.w[o * l.n_in..(o + 1) * l.n_in];
                out[o] += row.iter().zip(input).map(|(a, b)| a * b).sum::<f32>();
            }
            if li + 1 < self.layers.len() {
                out.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            acts.push(out);
        }
        acts
    }

    /// Add the gradient of the weighted BCE loss of one row to `g`.
    fn accumulate(&self, x: &[f32], y: f32, w: f32, g: &mut Grads) {
        let acts = self.forward(x);
        // d loss / d logit for BCE with logits
        let z = acts.last().unwrap()[0];
        let mut delta = vec![w * (1.0 / (1.0 + (-z).exp()) - y)];
        for li in (0..self.layers.len()).rev() {
            let l = &self.layers[li];
            let input = &acts[li];
            for o in 0..l.n_out {
                g[li].1[o] += delta[o];
                let gw = &mut g[li].0[o * l.n_in..(o + 1) * l.n_in];
                for (gi, a) in gw.iter_mut().zip(input) {
                    *gi += delta[o] * a;
                }
            }
            if li > 0 {
                let mut prev = vec![0f32; l.n_in];
                for o in 0..l.n_out {
                    let row = &l.w[o * l.n_in..(o + 1) * l.n_in];
                    for (pv, w) in prev.iter_mut().zip(row) {
                        *pv += delta[o] * w;
                    }
                }
                // ReLU derivative of the previous layer's output
                for (pv, a) in prev.iter_mut().zip(input) {
                    if *a <= 0.0 {
                        *pv = 0.0;
                    }
                }
                delta = prev;
            }
        }
    }

    pub fn logit(&self, x: &[f32]) -> f32 {
        self.forward(x).last().unwrap()[0]
    }

    /// Train on rows `x` with labels `y` (1 or 0) and row weights `w`.
    pub fn train(x: &[Vec<f32>], y: &[f32], w: &[f32], p: &TrainParams) -> Self {
        let mut rng = Rng::new(p.seed);
        let mut net = Self::new(x[0].len(), &p.hidden, &mut rng);
        let n_params: Vec<(usize, usize)> = net.layers.iter().map(|l| (l.w.len(), l.b.len())).collect();
        let zeros = || -> Grads { n_params.iter().map(|(a, b)| (vec![0f32; *a], vec![0f32; *b])).collect() };
        let (mut m, mut v) = (zeros(), zeros());
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let mut step = 0i32;
        let mut order: Vec<usize> = (0..x.len()).collect();
        for _ in 0..p.epochs {
            rng.shuffle(&mut order);
            for batch in order.chunks(p.batch) {
                // gradients of fixed chunks in parallel, summed in order
                // (deterministic)
                let parts: Vec<Grads> = batch
                    .par_chunks(64)
                    .map(|c| {
                        let mut g = zeros();
                        for &i in c {
                            net.accumulate(&x[i], y[i], w[i], &mut g);
                        }
                        g
                    })
                    .collect();
                let mut g = zeros();
                for part in parts {
                    for (a, b) in g.iter_mut().zip(part) {
                        a.0.iter_mut().zip(b.0).for_each(|(x, y)| *x += y);
                        a.1.iter_mut().zip(b.1).for_each(|(x, y)| *x += y);
                    }
                }
                step += 1;
                let scale = 1.0 / batch.len() as f32;
                let (c1, c2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
                for (li, l) in net.layers.iter_mut().enumerate() {
                    let (mw, mb) = { let t = &mut m[li]; (&mut t.0, &mut t.1) };
                    let (vw, vb) = { let t = &mut v[li]; (&mut t.0, &mut t.1) };
                    for (params, grads, ms, vs) in [(&mut l.w, &g[li].0, mw, vw), (&mut l.b, &g[li].1, mb, vb)] {
                        for k in 0..params.len() {
                            // torch Adam: L2 weight decay added to the gradient
                            let gr = grads[k] * scale + p.weight_decay * params[k];
                            ms[k] = b1 * ms[k] + (1.0 - b1) * gr;
                            vs[k] = b2 * vs[k] + (1.0 - b2) * gr * gr;
                            params[k] -= p.learning_rate * (ms[k] / c1) / ((vs[k] / c2).sqrt() + eps);
                        }
                    }
                }
            }
        }
        net
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_xor_like() {
        // label 1 inside the unit circle, not linearly separable
        let mut rng = Rng::new(7);
        let x: Vec<Vec<f32>> = (0..4000).map(|_| vec![2.0 * rng.symmetric(), 2.0 * rng.symmetric()]).collect();
        let y: Vec<f32> = x.iter().map(|r| (r[0] * r[0] + r[1] * r[1] < 1.0) as u8 as f32).collect();
        let w = vec![1.0; y.len()];
        let net = Mlp::train(&x, &y, &w, &TrainParams { epochs: 60, batch: 100, learning_rate: 1e-2, ..Default::default() });
        let acc = x.iter().zip(&y).filter(|(r, l)| ((net.logit(r) > 0.0) as u8 as f32) == **l).count() as f32 / x.len() as f32;
        assert!(acc > 0.95, "accuracy {acc}");
    }
}

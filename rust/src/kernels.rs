//! Compute kernels: packed skinny GEMM and fused GRU gate math.
//!
//! # GEMM
//!
//! `Y[M×N] (+)= X[M×K] · W[K×N]` where `W` is a fixed weight matrix packed once at load time into
//! zero-padded column panels (`[N/NR][K][NR]`). General GEMM libraries repack the weights on every
//! call, which for a single GRU timestep (`M` = number of streams) costs more than the product.
//!
//! Panels are 64 columns wide, or 16 for narrow matrices (`N <= 32`) so grouped linears with 16
//! outputs per group do not waste 3/4 of the work on padding. Every row keeps several independent
//! accumulator registers per panel, so single-row products are not serialised on FMA latency.
//!
//! # Dispatch
//!
//! Kernels are compiled for AVX-512 and AVX2+FMA via `#[target_feature]` and selected at runtime,
//! with a portable fallback. `FAST_DPDFNET_ISA=generic|avx2` forces a lower tier.

#[derive(Clone, Copy, PartialEq, Debug)]
enum Isa {
    Generic,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

fn isa() -> Isa {
    use std::sync::OnceLock;
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let force = std::env::var("FAST_DPDFNET_ISA").unwrap_or_default();
            let avx512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma");
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            match force.as_str() {
                "generic" => return Isa::Generic,
                "avx2" if avx2 => return Isa::Avx2,
                _ if avx512 => return Isa::Avx512,
                _ if avx2 => return Isa::Avx2,
                _ => {}
            }
        }
        Isa::Generic
    })
}

// ---------------------------------------------------------------------------------------------
// Packed GEMM
// ---------------------------------------------------------------------------------------------

/// Weight matrix `W[K×N]` packed into zero-padded column panels.
#[derive(Debug, Clone)]
pub struct PackedB {
    k: usize,
    n: usize,
    nr: usize,
    panels: Vec<f32>,
}

impl PackedB {
    /// Pack a matrix given by an element accessor `w(k, n)`.
    pub fn from_fn(k: usize, n: usize, w: impl Fn(usize, usize) -> f32) -> Self {
        let nr = if n <= 32 { 16 } else { 64 };
        let np = n.div_ceil(nr);
        let mut panels = vec![0.0f32; np * k * nr];
        for p in 0..np {
            for kk in 0..k {
                for j in 0..nr {
                    let col = p * nr + j;
                    if col < n {
                        panels[(p * k + kk) * nr + j] = w(kk, col);
                    }
                }
            }
        }
        Self { k, n, nr, panels }
    }

    /// Pack a row-major `[K][N]` matrix.
    pub fn from_row_major(w: &[f32], k: usize, n: usize) -> Self {
        assert_eq!(w.len(), k * n);
        Self::from_fn(k, n, |r, c| w[r * n + c])
    }

    /// Pack the transpose of a row-major `[N][K]` matrix (e.g. a PyTorch `Linear` / 1x1 conv weight).
    pub fn from_transposed(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(w.len(), k * n);
        Self::from_fn(k, n, |r, c| w[c * k + r])
    }
}

/// `Y = X · W` (or `Y += X · W` when `accumulate`).
///
/// `x`: `m` rows of `K` values, row stride `x_rs`; `y`: `m` rows of `N` values, row stride `y_rs`.
pub fn matmul(
    m: usize,
    x: &[f32],
    x_rs: usize,
    w: &PackedB,
    y: &mut [f32],
    y_rs: usize,
    accumulate: bool,
) {
    if m == 0 {
        return;
    }
    assert!(x.len() >= (m - 1) * x_rs + w.k, "matmul: X out of bounds");
    assert!(y.len() >= (m - 1) * y_rs + w.n, "matmul: Y out of bounds");
    match isa() {
        // SAFETY: CPU features detected at runtime; all pointer offsets stay inside the bounds
        // asserted above (rows < m, k < K, written columns < N).
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { x86::matmul_avx512(m, x, x_rs, w, y, y_rs, accumulate) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { x86::matmul_avx2(m, x, x_rs, w, y, y_rs, accumulate) },
        Isa::Generic => matmul_generic(m, x, x_rs, w, y, y_rs, accumulate),
    }
}

fn matmul_generic(
    m: usize,
    x: &[f32],
    x_rs: usize,
    w: &PackedB,
    y: &mut [f32],
    y_rs: usize,
    accumulate: bool,
) {
    let (k, nr) = (w.k, w.nr);
    let mut acc = vec![0.0f32; nr];
    for (p, panel) in w.panels.chunks_exact(k * nr).enumerate() {
        let c0 = p * nr;
        let cols = nr.min(w.n - c0);
        for r in 0..m {
            acc.fill(0.0);
            for (kk, &xv) in x[r * x_rs..][..k].iter().enumerate() {
                for (a, &wv) in acc.iter_mut().zip(&panel[kk * nr..][..nr]) {
                    *a += xv * wv;
                }
            }
            let out = &mut y[r * y_rs + c0..][..cols];
            for (o, &a) in out.iter_mut().zip(&acc) {
                *o = if accumulate { *o + a } else { a };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::PackedB;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn store_partial(dst: *mut f32, acc: &[f32], cols: usize, accumulate: bool) {
        for (j, &a) in acc.iter().enumerate().take(cols) {
            let d = dst.add(j);
            *d = if accumulate { *d + a } else { a };
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn matmul_avx512(
        m: usize,
        x: &[f32],
        x_rs: usize,
        w: &PackedB,
        y: &mut [f32],
        y_rs: usize,
        acc: bool,
    ) {
        if w.nr == 64 {
            run_avx512::<4, 4>(m, x, x_rs, w, y, y_rs, acc)
        } else {
            run_avx512::<8, 1>(m, x, x_rs, w, y, y_rs, acc)
        }
    }

    /// `MR` rows × `V` zmm registers (16 floats each) per row.
    #[inline(always)]
    unsafe fn run_avx512<const MR: usize, const V: usize>(
        m: usize,
        x: &[f32],
        x_rs: usize,
        w: &PackedB,
        y: &mut [f32],
        y_rs: usize,
        accumulate: bool,
    ) {
        let (k, nr) = (w.k, V * 16);
        let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
        for p in 0..w.panels.len() / (k * nr) {
            let panel = w.panels.as_ptr().add(p * k * nr);
            let c0 = p * nr;
            let cols = nr.min(w.n - c0);
            let mut r = 0;
            while r + MR <= m {
                block_avx512::<MR, V>(
                    xp.add(r * x_rs),
                    x_rs,
                    panel,
                    k,
                    yp.add(r * y_rs + c0),
                    y_rs,
                    cols,
                    accumulate,
                );
                r += MR;
            }
            while r < m {
                block_avx512::<1, V>(
                    xp.add(r * x_rs),
                    x_rs,
                    panel,
                    k,
                    yp.add(r * y_rs + c0),
                    y_rs,
                    cols,
                    accumulate,
                );
                r += 1;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn block_avx512<const MR: usize, const V: usize>(
        x: *const f32,
        x_rs: usize,
        panel: *const f32,
        k: usize,
        y: *mut f32,
        y_rs: usize,
        cols: usize,
        accumulate: bool,
    ) {
        let nr = V * 16;
        let mut acc = [[_mm512_setzero_ps(); V]; MR];
        for kk in 0..k {
            let wp = panel.add(kk * nr);
            let mut wv = [_mm512_setzero_ps(); V];
            for (i, v) in wv.iter_mut().enumerate() {
                *v = _mm512_loadu_ps(wp.add(16 * i));
            }
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let xv = _mm512_set1_ps(*x.add(r * x_rs + kk));
                for i in 0..V {
                    acc_r[i] = _mm512_fmadd_ps(xv, wv[i], acc_r[i]);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            let dst = y.add(r * y_rs);
            if cols == nr {
                for (i, &a) in acc_r.iter().enumerate() {
                    let d = dst.add(16 * i);
                    let v = if accumulate {
                        _mm512_add_ps(_mm512_loadu_ps(d), a)
                    } else {
                        a
                    };
                    _mm512_storeu_ps(d, v);
                }
            } else {
                let mut tmp = [0.0f32; 64];
                for (i, &a) in acc_r.iter().enumerate() {
                    _mm512_storeu_ps(tmp.as_mut_ptr().add(16 * i), a);
                }
                store_partial(dst, &tmp, cols, accumulate);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matmul_avx2(
        m: usize,
        x: &[f32],
        x_rs: usize,
        w: &PackedB,
        y: &mut [f32],
        y_rs: usize,
        acc: bool,
    ) {
        if w.nr == 64 {
            run_avx2::<1, 8>(m, x, x_rs, w, y, y_rs, acc)
        } else {
            run_avx2::<4, 2>(m, x, x_rs, w, y, y_rs, acc)
        }
    }

    /// `MR` rows × `V` ymm registers (8 floats each) per row.
    #[inline(always)]
    unsafe fn run_avx2<const MR: usize, const V: usize>(
        m: usize,
        x: &[f32],
        x_rs: usize,
        w: &PackedB,
        y: &mut [f32],
        y_rs: usize,
        accumulate: bool,
    ) {
        let (k, nr) = (w.k, V * 8);
        let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
        for p in 0..w.panels.len() / (k * nr) {
            let panel = w.panels.as_ptr().add(p * k * nr);
            let c0 = p * nr;
            let cols = nr.min(w.n - c0);
            let mut r = 0;
            while r + MR <= m {
                block_avx2::<MR, V>(
                    xp.add(r * x_rs),
                    x_rs,
                    panel,
                    k,
                    yp.add(r * y_rs + c0),
                    y_rs,
                    cols,
                    accumulate,
                );
                r += MR;
            }
            while r < m {
                block_avx2::<1, V>(
                    xp.add(r * x_rs),
                    x_rs,
                    panel,
                    k,
                    yp.add(r * y_rs + c0),
                    y_rs,
                    cols,
                    accumulate,
                );
                r += 1;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn block_avx2<const MR: usize, const V: usize>(
        x: *const f32,
        x_rs: usize,
        panel: *const f32,
        k: usize,
        y: *mut f32,
        y_rs: usize,
        cols: usize,
        accumulate: bool,
    ) {
        let nr = V * 8;
        let mut acc = [[_mm256_setzero_ps(); V]; MR];
        for kk in 0..k {
            let wp = panel.add(kk * nr);
            for (r, acc_r) in acc.iter_mut().enumerate() {
                let xv = _mm256_set1_ps(*x.add(r * x_rs + kk));
                for (i, a) in acc_r.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8 * i)), *a);
                }
            }
        }
        for (r, acc_r) in acc.iter().enumerate() {
            let dst = y.add(r * y_rs);
            if cols == nr {
                for (i, &a) in acc_r.iter().enumerate() {
                    let d = dst.add(8 * i);
                    let v = if accumulate {
                        _mm256_add_ps(_mm256_loadu_ps(d), a)
                    } else {
                        a
                    };
                    _mm256_storeu_ps(d, v);
                }
            } else {
                let mut tmp = [0.0f32; 64];
                for (i, &a) in acc_r.iter().enumerate() {
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8 * i), a);
                }
                store_partial(dst, &tmp, cols, accumulate);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Vectorisable transcendental functions and fused elementwise kernels
// ---------------------------------------------------------------------------------------------

/// `exp(x)` with ~1e-7 relative error, written branch-free so loops over it auto-vectorise.
#[inline(always)]
pub fn exp_approx(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23: adding and subtracting rounds to nearest
    let x = x.clamp(-87.0, 88.0);
    let n = (x * LOG2E + ROUND) - ROUND;
    let r = x - n * LN2_HI - n * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    f32::from_bits(((n as i32 + 127) << 23) as u32) * p
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_approx(-x))
}

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (exp_approx(2.0 * x) + 1.0)
}

/// One GRU step for one row (PyTorch gate order r, z, n; `linear_before_reset`):
/// `gx`/`gh` are the 3·H input/hidden projections (biases included); `h` is updated in place and
/// copied to `out`.
pub fn gru_gates(gx: &[f32], gh: &[f32], h: &mut [f32], out: &mut [f32]) {
    match isa() {
        // SAFETY: CPU features detected at runtime; the body is safe code.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => unsafe { gru_gates_avx512(gx, gh, h, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { gru_gates_avx2(gx, gh, h, out) },
        Isa::Generic => gru_gates_body(gx, gh, h, out),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn gru_gates_avx512(gx: &[f32], gh: &[f32], h: &mut [f32], out: &mut [f32]) {
    gru_gates_body(gx, gh, h, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gru_gates_avx2(gx: &[f32], gh: &[f32], h: &mut [f32], out: &mut [f32]) {
    gru_gates_body(gx, gh, h, out)
}

#[inline(always)]
fn gru_gates_body(gx: &[f32], gh: &[f32], h: &mut [f32], out: &mut [f32]) {
    let hd = h.len();
    let (gxr, gx_rest) = gx[..3 * hd].split_at(hd);
    let (gxz, gxn) = gx_rest.split_at(hd);
    let (ghr, gh_rest) = gh[..3 * hd].split_at(hd);
    let (ghz, ghn) = gh_rest.split_at(hd);
    let out = &mut out[..hd];
    for j in 0..hd {
        let r = sigmoid(gxr[j] + ghr[j]);
        let z = sigmoid(gxz[j] + ghz[j]);
        let n = tanh(gxn[j] + r * ghn[j]);
        let hn = (h[j] - n) * z + n;
        h[j] = hn;
        out[j] = hn;
    }
}

/// Apply `f` elementwise in place, compiled for the best available ISA.
macro_rules! elementwise {
    ($name:ident, $f:expr) => {
        pub fn $name(v: &mut [f32]) {
            #[inline(always)]
            fn body(v: &mut [f32]) {
                for x in v.iter_mut() {
                    *x = $f(*x);
                }
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f,fma")]
            unsafe fn avx512(v: &mut [f32]) {
                body(v)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2(v: &mut [f32]) {
                body(v)
            }
            match isa() {
                // SAFETY: CPU features detected at runtime; the body is safe code.
                #[cfg(target_arch = "x86_64")]
                Isa::Avx512 => unsafe { avx512(v) },
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => unsafe { avx2(v) },
                Isa::Generic => body(v),
            }
        }
    };
}

elementwise!(relu_inplace, |x: f32| x.max(0.0));
elementwise!(sigmoid_inplace, sigmoid);
elementwise!(tanh_inplace, tanh);

#[cfg(test)]
mod tests {
    use super::*;

    fn check(m: usize, k: usize, n: usize) {
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 31 % 17) as f32 - 8.0) / 7.0)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) / 9.0)
            .collect();
        let pw = PackedB::from_row_major(&w, k, n);
        let ys = n + 3;
        let mut y = vec![1.0f32; m * ys];
        matmul(m, &x, k, &pw, &mut y, ys, true);
        let mut yg = vec![1.0f32; m * ys];
        matmul_generic(m, &x, k, &pw, &mut yg, ys, true);
        for r in 0..m {
            for c in 0..n {
                let want: f32 = 1.0 + (0..k).map(|i| x[r * k + i] * w[i * n + c]).sum::<f32>();
                assert!(
                    (y[r * ys + c] - want).abs() < 1e-3,
                    "simd ({r},{c}) m={m} k={k} n={n}"
                );
                assert!((yg[r * ys + c] - want).abs() < 1e-3, "generic ({r},{c})");
            }
            for c in n..ys {
                assert_eq!(y[r * ys + c], 1.0, "padding column written");
            }
        }
    }

    #[test]
    fn matmul_matches_naive() {
        for (m, k, n) in [
            (11, 37, 145),
            (1, 256, 768),
            (9, 96, 16),
            (5, 64, 10),
            (3, 32, 161),
            (17, 64, 3),
        ] {
            check(m, k, n);
        }
    }

    #[test]
    fn transcendental_accuracy() {
        let mut x = -20.0f32;
        while x < 20.0 {
            assert!(
                (sigmoid(x) - 1.0 / (1.0 + (-x).exp())).abs() < 2e-7,
                "sigmoid({x})"
            );
            assert!((tanh(x) - x.tanh()).abs() < 3e-7, "tanh({x})");
            let rel = (exp_approx(x) - x.exp()).abs() / x.exp();
            assert!(rel < 3e-7, "exp({x}) rel err {rel}");
            x += 0.0137;
        }
        assert!(sigmoid(-200.0) >= 0.0 && sigmoid(-200.0) < 1e-37);
        assert_eq!(sigmoid(200.0), 1.0);
        assert_eq!(tanh(100.0), 1.0);
        assert_eq!(tanh(-100.0), -1.0);
    }
}

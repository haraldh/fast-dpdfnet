//! Native implementation of the DPDFNet-baseline network for `[B, T]` streaming.
//!
//! This is a port of `BatchedDPDFNetCore.forward` in `fast_dpdfnet/batched_export.py`. Weights are
//! read directly from the upstream `baseline.onnx` initializers; Conv weights are resolved through
//! their graph node names so the code does not depend on `onnx::Conv_NNNN` numbering.
//!
//! Feature maps are stored channels-last (`[B][T][F][C]`, "NHWC"). In that layout every 1x1 and
//! time-axis conv is a plain matrix product over positions, and the `permute(0, 2, 3, 1)` +
//! flatten that feeds the grouped linears is a no-op.
//!
//! Network inputs and recurrent state ([`NetIo`]):
//!
//! | tensor          | layout             |
//! |-----------------|--------------------|
//! | `erb_feat`      | `[B][T][32]`       |
//! | `spec_feat`     | `[B][T][96][2]`    |
//! | `spec_scaled`   | `[B][T][161][2]`   |
//! | `erb_c0_buf`    | `[B][2][32]`       |
//! | `df_c0_buf`     | `[B][2][96][2]`    |
//! | `h_enc`         | `[1][B][256]`      |
//! | `h_erb`/`h_df`  | `[2][B][256]`      |
//! | `df_convp_buf`  | `[B][4][96][64]`   |
//! | `mask_spec_buf` | `[B][2][161][2]`   |
//! | `coefs_buf`     | `[B][2][96][5][2]` |
//! | `df_spec_buf`   | `[B][4][161][2]`   |
//! | `spec_e` (out)  | `[B][T][161][2]`   |

use crate::kernels::{gru_gates, matmul, relu_inplace, sigmoid_inplace, tanh_inplace, PackedB};
use crate::onnx::OnnxModel;
use crate::Error;

pub const NB_ERB: usize = 32;
pub const NB_DF: usize = 96;
pub const FREQ_BINS: usize = 161;
pub const HIDDEN: usize = 256;
const CH: usize = 64;
const DF_ORDER: usize = 5;
const COEF_CH: usize = DF_ORDER * 2; // 10

/// Batched network inputs and recurrent state, laid out as described in the module docs.
#[derive(Debug, Clone)]
pub struct NetIo {
    pub erb_feat: Vec<f32>,
    pub spec_feat: Vec<f32>,
    pub spec_scaled: Vec<f32>,
    pub erb_c0_buf: Vec<f32>,
    pub df_c0_buf: Vec<f32>,
    pub h_enc: Vec<f32>,
    pub h_erb: Vec<f32>,
    pub h_df: Vec<f32>,
    pub df_convp_buf: Vec<f32>,
    pub mask_spec_buf: Vec<f32>,
    pub coefs_buf: Vec<f32>,
    pub df_spec_buf: Vec<f32>,
}

/// Per-stream sizes of the buffered (non-GRU) state.
pub mod state_len {
    use super::*;
    pub const ERB_C0: usize = 2 * NB_ERB;
    pub const DF_C0: usize = 2 * NB_DF * 2;
    pub const DF_CONVP: usize = 4 * NB_DF * CH;
    pub const MASK_SPEC: usize = 2 * FREQ_BINS * 2;
    pub const COEFS: usize = 2 * NB_DF * COEF_CH;
    pub const DF_SPEC: usize = 4 * FREQ_BINS * 2;
}

fn missing_bias(node: &str) -> Error {
    Error::Model(format!("{node}: missing bias"))
}

/// `rows` copies of `bias` (initial value for an accumulating matmul).
fn bias_rows(bias: &[f32], rows: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(rows * bias.len());
    for _ in 0..rows {
        y.extend_from_slice(bias);
    }
    y
}

/// Concatenate `buf` (`[B][L][frame]`) and `cur` (`[B][T][frame]`) along time, returning the
/// concatenation and writing its last `L` frames back into `buf`.
fn cat_time(buf: &mut [f32], cur: &[f32], nb: usize, l: usize, t: usize, frame: usize) -> Vec<f32> {
    let lt = l + t;
    let mut out = vec![0.0f32; nb * lt * frame];
    for b in 0..nb {
        let o = &mut out[b * lt * frame..][..lt * frame];
        o[..l * frame].copy_from_slice(&buf[b * l * frame..][..l * frame]);
        o[l * frame..].copy_from_slice(&cur[b * t * frame..][..t * frame]);
        buf[b * l * frame..][..l * frame].copy_from_slice(&o[t * frame..]);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Layers (channels-last)
// ---------------------------------------------------------------------------------------------

/// Depthwise `(1, 3)` conv along frequency, padding 1. Weights stored `[3][64]`.
struct Depthwise {
    w: Vec<f32>,
}

impl Depthwise {
    fn load(m: &OnnxModel, node: &str) -> Result<Self, Error> {
        let (w, _) = m.conv_params(node, &[CH, 1, 1, 3])?;
        Ok(Self {
            w: (0..3)
                .flat_map(|k| (0..CH).map(move |c| (k, c)))
                .map(|(k, c)| w.data[c * 3 + k])
                .collect(),
        })
    }

    /// `x`: `rows × fin × 64` → `rows × fout × 64`, written into `y` with output position stride
    /// `step` (2 interleaves two outputs for sub-pixel upsampling) starting at position `offset`.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        x: &[f32],
        rows: usize,
        fin: usize,
        stride: usize,
        y: &mut [f32],
        step: usize,
        offset: usize,
    ) {
        let fout = (fin - 1) / stride + 1;
        let (w0, w1, w2) = (&self.w[..CH], &self.w[CH..2 * CH], &self.w[2 * CH..]);
        let yf = fout * step;
        for r in 0..rows {
            let xr = &x[r * fin * CH..][..fin * CH];
            let yr = &mut y[r * yf * CH..][..yf * CH];
            for f in 0..fout {
                let p = f * stride;
                let o = &mut yr[(f * step + offset) * CH..][..CH];
                let mid = &xr[p * CH..][..CH];
                for c in 0..CH {
                    o[c] = w1[c] * mid[c];
                }
                if p >= 1 {
                    let l = &xr[(p - 1) * CH..][..CH];
                    for c in 0..CH {
                        o[c] += w0[c] * l[c];
                    }
                }
                if p + 1 < fin {
                    let rr = &xr[(p + 1) * CH..][..CH];
                    for c in 0..CH {
                        o[c] += w2[c] * rr[c];
                    }
                }
            }
        }
    }
}

/// Dense 1x1 conv `64 → 64` + bias + ReLU.
struct Pointwise {
    w: PackedB,
    b: Vec<f32>,
}

impl Pointwise {
    fn load(m: &OnnxModel, node: &str) -> Result<Self, Error> {
        let (w, b) = m.conv_params(node, &[CH, CH, 1, 1])?;
        Ok(Self {
            w: PackedB::from_transposed(&w.data, CH, CH),
            b: b.ok_or_else(|| missing_bias(node))?.data.clone(),
        })
    }

    fn forward_relu(&self, x: &[f32], positions: usize) -> Vec<f32> {
        let mut y = bias_rows(&self.b, positions);
        matmul(positions, x, CH, &self.w, &mut y, CH, true);
        relu_inplace(&mut y);
        y
    }
}

/// Depthwise conv (optionally strided) followed by a 1x1 conv + ReLU.
struct DwPw {
    dw: Depthwise,
    pw: Pointwise,
    stride: usize,
}

impl DwPw {
    fn load(m: &OnnxModel, name: &str, stride: usize) -> Result<Self, Error> {
        Ok(Self {
            dw: Depthwise::load(m, &format!("{name}.0/Conv"))?,
            pw: Pointwise::load(m, &format!("{name}.1/Conv"))?,
            stride,
        })
    }

    /// `x`: `[rows][fin][64]` → (`[rows][fout][64]`, `fout`).
    fn forward(&self, x: &[f32], rows: usize, fin: usize) -> (Vec<f32>, usize) {
        let fout = (fin - 1) / self.stride + 1;
        let mut d = vec![0.0f32; rows * fout * CH];
        self.dw.apply(x, rows, fin, self.stride, &mut d, 1, 0);
        (self.pw.forward_relu(&d, rows * fout), fout)
    }
}

/// Sub-pixel transposed conv: two depthwise `(1,3)` convs interleaved along frequency
/// (`out[2f] = conv0[f]`, `out[2f+1] = conv1[f]`), then 1x1 + ReLU.
struct Subpixel {
    even: Depthwise,
    odd: Depthwise,
    pw: Pointwise,
}

impl Subpixel {
    fn load(m: &OnnxModel, prefix: &str) -> Result<Self, Error> {
        Ok(Self {
            even: Depthwise::load(m, &format!("{prefix}.0/convs.0/Conv"))?,
            odd: Depthwise::load(m, &format!("{prefix}.0/convs.1/Conv"))?,
            pw: Pointwise::load(m, &format!("{prefix}.1/Conv"))?,
        })
    }

    /// `x`: `[rows][f][64]` → `[rows][2f][64]`.
    fn forward(&self, x: &[f32], rows: usize, f: usize) -> Vec<f32> {
        let mut up = vec![0.0f32; rows * 2 * f * CH];
        self.even.apply(x, rows, f, 1, &mut up, 2, 0);
        self.odd.apply(x, rows, f, 1, &mut up, 2, 1);
        self.pw.forward_relu(&up, rows * 2 * f)
    }
}

/// Depthwise 1x1 conv (per-channel affine) + ReLU, used by the decoder skip paths.
struct ChannelAffine {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl ChannelAffine {
    fn load(m: &OnnxModel, node: &str) -> Result<Self, Error> {
        let (w, b) = m.conv_params(node, &[CH, 1, 1, 1])?;
        Ok(Self {
            scale: w.data.clone(),
            bias: b.ok_or_else(|| missing_bias(node))?.data.clone(),
        })
    }

    /// `relu(scale * x + bias) + add`, channels-last.
    fn forward_add(&self, x: &[f32], add: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; x.len()];
        for ((yc, xc), ac) in y
            .as_chunks_mut::<CH>()
            .0
            .iter_mut()
            .zip(x.as_chunks::<CH>().0)
            .zip(add.as_chunks::<CH>().0)
        {
            for c in 0..CH {
                yc[c] = (self.scale[c] * xc[c] + self.bias[c]).max(0.0) + ac[c];
            }
        }
        y
    }
}

/// Dense `(3, 3)` conv `cin → 64` with padding `(0, 1)` + ReLU, via a small im2col.
struct Conv3x3 {
    cin: usize,
    w: PackedB, // K = (dt, df, ci), N = 64
    b: Vec<f32>,
}

impl Conv3x3 {
    /// `w`: `[64][cin][3][3]`.
    fn new(w: &[f32], b: Vec<f32>, cin: usize) -> Self {
        let packed = PackedB::from_fn(9 * cin, CH, |k, o| {
            let (tap, ci) = (k / cin, k % cin);
            w[(o * cin + ci) * 9 + tap]
        });
        Self { cin, w: packed, b }
    }

    /// `x`: `[B][T+2][F][cin]` → `[B][T][F][64]`.
    fn forward(&self, x: &[f32], nb: usize, t: usize, f: usize) -> Vec<f32> {
        let (cin, k) = (self.cin, 9 * self.cin);
        let positions = nb * t * f;
        let mut col = vec![0.0f32; positions * k];
        for b in 0..nb {
            for tt in 0..t {
                for ff in 0..f {
                    let row = &mut col[((b * t + tt) * f + ff) * k..][..k];
                    for dt in 0..3 {
                        let src = &x[(b * (t + 2) + tt + dt) * f * cin..][..f * cin];
                        for df in 0..3 {
                            let fi = ff as isize + df as isize - 1;
                            if fi >= 0 && (fi as usize) < f {
                                row[(dt * 3 + df) * cin..][..cin]
                                    .copy_from_slice(&src[fi as usize * cin..][..cin]);
                            }
                        }
                    }
                }
            }
        }
        let mut y = bias_rows(&self.b, positions);
        matmul(positions, &col, k, &self.w, &mut y, CH, true);
        relu_inplace(&mut y);
        y
    }
}

/// DeepFilterNet `GroupedLinear`: `y[:, g] = x[:, g] · W[g] + b[g]` with `W`: `[G, cin, cout]`.
struct GroupedLinear {
    cin: usize,
    cout: usize,
    w: Vec<PackedB>,
    b: Vec<f32>,
}

impl GroupedLinear {
    fn load(
        m: &OnnxModel,
        prefix: &str,
        groups: usize,
        cin: usize,
        cout: usize,
    ) -> Result<Self, Error> {
        let w = m.tensor(&format!("{prefix}.weight"), &[groups, cin, cout])?;
        let b = m.tensor(&format!("{prefix}.bias"), &[groups * cout])?;
        let w = (0..groups)
            .map(|g| PackedB::from_row_major(&w.data[g * cin * cout..][..cin * cout], cin, cout))
            .collect();
        Ok(Self {
            cin,
            cout,
            w,
            b: b.data.clone(),
        })
    }

    fn in_dim(&self) -> usize {
        self.w.len() * self.cin
    }

    fn out_dim(&self) -> usize {
        self.w.len() * self.cout
    }

    /// `x`: `rows × in_dim` (row stride `x_rs`), writes `rows × out_dim` into `y` (row stride `y_rs`).
    fn forward_into(&self, x: &[f32], x_rs: usize, rows: usize, y: &mut [f32], y_rs: usize) {
        for r in 0..rows {
            y[r * y_rs..][..self.out_dim()].copy_from_slice(&self.b);
        }
        for (g, w) in self.w.iter().enumerate() {
            matmul(
                rows,
                &x[g * self.cin..],
                x_rs,
                w,
                &mut y[g * self.cout..],
                y_rs,
                true,
            );
        }
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows * self.out_dim()];
        self.forward_into(x, self.in_dim(), rows, &mut y, self.out_dim());
        y
    }
}

/// One PyTorch-style GRU layer (gate order r, z, n; `linear_before_reset`).
struct GruLayer {
    w_ih: PackedB, // [256 × 768]
    w_hh: PackedB, // [256 × 768]
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
}

impl GruLayer {
    fn load(m: &OnnxModel, prefix: &str) -> Result<Self, Error> {
        let g = 3 * HIDDEN;
        Ok(Self {
            w_ih: PackedB::from_transposed(
                &m.tensor(&format!("{prefix}.weight_ih"), &[g, HIDDEN])?.data,
                g,
                HIDDEN,
            ),
            w_hh: PackedB::from_transposed(
                &m.tensor(&format!("{prefix}.weight_hh"), &[g, HIDDEN])?.data,
                g,
                HIDDEN,
            ),
            b_ih: m.tensor(&format!("{prefix}.bias_ih"), &[g])?.data.clone(),
            b_hh: m.tensor(&format!("{prefix}.bias_hh"), &[g])?.data.clone(),
        })
    }

    /// `x`: `[B*T][256]` (row = b*T + t), `h`: `[B][256]` updated in place; returns `[B*T][256]`.
    fn forward(&self, x: &[f32], h: &mut [f32], nb: usize, t_len: usize) -> Vec<f32> {
        let g3 = 3 * HIDDEN;
        let rows = nb * t_len;
        let mut gx = bias_rows(&self.b_ih, rows);
        matmul(rows, x, HIDDEN, &self.w_ih, &mut gx, g3, true);

        let mut out = vec![0.0f32; rows * HIDDEN];
        let mut gh = vec![0.0f32; nb * g3];
        for t in 0..t_len {
            for b in 0..nb {
                gh[b * g3..][..g3].copy_from_slice(&self.b_hh);
            }
            matmul(nb, h, HIDDEN, &self.w_hh, &mut gh, g3, true);
            for b in 0..nb {
                let row = b * t_len + t;
                gru_gates(
                    &gx[row * g3..][..g3],
                    &gh[b * g3..][..g3],
                    &mut h[b * HIDDEN..][..HIDDEN],
                    &mut out[row * HIDDEN..][..HIDDEN],
                );
            }
        }
        out
    }
}

/// Multi-layer GRU; `h`: `[L][B][256]`.
struct Gru(Vec<GruLayer>);

impl Gru {
    fn load(m: &OnnxModel, prefix: &str, layers: usize) -> Result<Self, Error> {
        (0..layers)
            .map(|l| GruLayer::load(m, &format!("{prefix}.gru.{l}.grucell")))
            .collect::<Result<_, _>>()
            .map(Gru)
    }

    fn forward(&self, x: &[f32], h: &mut [f32], nb: usize, t_len: usize) -> Vec<f32> {
        let mut cur: Option<Vec<f32>> = None;
        for (l, layer) in self.0.iter().enumerate() {
            let inp = cur.as_deref().unwrap_or(x);
            cur = Some(layer.forward(inp, &mut h[l * nb * HIDDEN..][..nb * HIDDEN], nb, t_len));
        }
        cur.expect("at least one GRU layer")
    }
}

// ---------------------------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------------------------

pub struct Network {
    pub erb_fb: Vec<f32>, // [161][32]
    erb_inv_fb: PackedB,  // [32 × 161]
    erb_conv0: Conv3x3,
    erb_conv1: DwPw,
    erb_conv2: DwPw,
    erb_conv3: DwPw,
    df_conv0: Conv3x3, // depthwise split conv composed with its 1x1
    df_conv1: DwPw,
    df_fc_emb: GroupedLinear,
    enc_lin_in: GroupedLinear,
    enc_gru: Gru,
    enc_lin_out: GroupedLinear,
    erb_lin_in: GroupedLinear,
    erb_gru: Gru,
    erb_lin_out: GroupedLinear,
    conv3p: ChannelAffine,
    convt3: DwPw,
    conv2p: ChannelAffine,
    convt2: Subpixel,
    conv1p: ChannelAffine,
    convt1: Subpixel,
    conv0p: ChannelAffine,
    conv0_out: PackedB, // [64 × 3]: per-tap channel reduction of the (1, 3) output conv
    conv0_out_b: f32,
    df_lin_in: GroupedLinear,
    df_gru: Gru,
    df_skip: GroupedLinear,
    df_out: GroupedLinear,
    df_convp: Vec<PackedB>, // per time tap: [64 × 10], block-diagonal over the two groups
    df_convp2: PackedB,     // [10 × 10]
    df_convp2_b: Vec<f32>,
}

impl Network {
    pub fn load(m: &OnnxModel) -> Result<Self, Error> {
        let erb_fb = m.tensor("model.erb_fb", &[FREQ_BINS, NB_ERB])?.data.clone();
        let erb_inv_fb = PackedB::from_row_major(
            &m.tensor("model.erb_inv_fb", &[NB_ERB, FREQ_BINS])?.data,
            NB_ERB,
            FREQ_BINS,
        );

        let node = "/model/enc/erb_conv0/erb_conv0.1/Conv";
        let (w, b) = m.conv_params(node, &[CH, 1, 3, 3])?;
        let erb_conv0 = Conv3x3::new(
            &w.data,
            b.ok_or_else(|| missing_bias(node))?.data.clone(),
            1,
        );

        // df_conv0: two 32-channel 3x3 convs on input channels 0 / 1, concatenated, then 1x1.
        // No activation in between, so compose them into one [64, 2, 3, 3] conv.
        let (w0, _) = m.conv_params(
            "/model/enc/df_conv0/df_conv0.1/convs.0/Conv",
            &[32, 1, 3, 3],
        )?;
        let (w1, _) = m.conv_params(
            "/model/enc/df_conv0/df_conv0.1/convs.1/Conv",
            &[32, 1, 3, 3],
        )?;
        let node = "/model/enc/df_conv0/df_conv0.2/Conv";
        let (pw, pb) = m.conv_params(node, &[CH, CH, 1, 1])?;
        let mut wf = vec![0.0f32; CH * 18];
        for o in 0..CH {
            for c in 0..CH {
                let p = pw.data[o * CH + c];
                let (src, ci) = if c < 32 {
                    (&w0.data[c * 9..][..9], 0)
                } else {
                    (&w1.data[(c - 32) * 9..][..9], 1)
                };
                for k in 0..9 {
                    wf[(o * 2 + ci) * 9 + k] += p * src[k];
                }
            }
        }
        let df_conv0 = Conv3x3::new(&wf, pb.ok_or_else(|| missing_bias(node))?.data.clone(), 2);

        let node = "/model/erb_dec/conv0_out/conv0_out.0/Conv";
        let (w, b) = m.conv_params(node, &[1, CH, 1, 3])?;
        let conv0_out = PackedB::from_fn(CH, 3, |c, k| w.data[c * 3 + k]);
        let conv0_out_b = b.ok_or_else(|| missing_bias(node))?.data[0];

        let (p0, _) = m.conv_params(
            "/model/df_dec/df_convp/df_convp.1/convs.0/Conv",
            &[DF_ORDER, 32, 5, 1],
        )?;
        let (p1, _) = m.conv_params(
            "/model/df_dec/df_convp/df_convp.1/convs.1/Conv",
            &[DF_ORDER, 32, 5, 1],
        )?;
        let df_convp = (0..5)
            .map(|k| {
                PackedB::from_fn(CH, COEF_CH, |c, o| match (o < DF_ORDER, c < 32) {
                    (true, true) => p0.data[(o * 32 + c) * 5 + k],
                    (false, false) => p1.data[((o - DF_ORDER) * 32 + (c - 32)) * 5 + k],
                    _ => 0.0,
                })
            })
            .collect();
        let node = "/model/df_dec/df_convp/df_convp.2/Conv";
        let (p2, p2b) = m.conv_params(node, &[COEF_CH, COEF_CH, 1, 1])?;

        Ok(Self {
            erb_fb,
            erb_inv_fb,
            erb_conv0,
            erb_conv1: DwPw::load(m, "/model/enc/erb_conv1/erb_conv1", 2)?,
            erb_conv2: DwPw::load(m, "/model/enc/erb_conv2/erb_conv2", 2)?,
            erb_conv3: DwPw::load(m, "/model/enc/erb_conv3/erb_conv3", 1)?,
            df_conv0,
            df_conv1: DwPw::load(m, "/model/enc/df_conv1/df_conv1", 2)?,
            df_fc_emb: GroupedLinear::load(m, "model.enc.df_fc_emb.0", 32, 96, 16)?,
            enc_lin_in: GroupedLinear::load(m, "model.enc.emb_gru.linear_in.0", 16, 64, 16)?,
            enc_gru: Gru::load(m, "model.enc.emb_gru", 1)?,
            enc_lin_out: GroupedLinear::load(m, "model.enc.emb_gru.linear_out.0", 16, 16, 32)?,
            erb_lin_in: GroupedLinear::load(m, "model.erb_dec.emb_gru.linear_in.0", 16, 32, 16)?,
            erb_gru: Gru::load(m, "model.erb_dec.emb_gru", 2)?,
            erb_lin_out: GroupedLinear::load(m, "model.erb_dec.emb_gru.linear_out.0", 16, 16, 32)?,
            conv3p: ChannelAffine::load(m, "/model/erb_dec/conv3p/conv3p.0/Conv")?,
            convt3: DwPw::load(m, "/model/erb_dec/convt3/convt3", 1)?,
            conv2p: ChannelAffine::load(m, "/model/erb_dec/conv2p/conv2p.0/Conv")?,
            convt2: Subpixel::load(m, "/model/erb_dec/convt2/convt2")?,
            conv1p: ChannelAffine::load(m, "/model/erb_dec/conv1p/conv1p.0/Conv")?,
            convt1: Subpixel::load(m, "/model/erb_dec/convt1/convt1")?,
            conv0p: ChannelAffine::load(m, "/model/erb_dec/conv0p/conv0p.0/Conv")?,
            conv0_out,
            conv0_out_b,
            df_lin_in: GroupedLinear::load(m, "model.df_dec.df_gru.linear_in.0", 8, 64, 32)?,
            df_gru: Gru::load(m, "model.df_dec.df_gru", 2)?,
            df_skip: GroupedLinear::load(m, "model.df_dec.df_skip", 16, 32, 16)?,
            df_out: GroupedLinear::load(m, "model.df_dec.df_out.0", 16, 16, 60)?,
            df_convp,
            df_convp2: PackedB::from_transposed(&p2.data, COEF_CH, COEF_CH),
            df_convp2_b: p2b.ok_or_else(|| missing_bias(node))?.data.clone(),
        })
    }

    /// Run `T` frames for `B` streams. Updates the state buffers in `io`; returns `spec_e` `[B][T][161][2]`.
    pub fn forward(&self, io: &mut NetIo, nb: usize, t: usize) -> Vec<f32> {
        let rows = nb * t;

        // ---- Encoder ------------------------------------------------------------------------
        let erb_in = cat_time(&mut io.erb_c0_buf, &io.erb_feat, nb, 2, t, NB_ERB);
        let e0 = self.erb_conv0.forward(&erb_in, nb, t, NB_ERB); // [B][T][32][64]
        let (e1, f1) = self.erb_conv1.forward(&e0, rows, NB_ERB); // 16
        let (e2, f2) = self.erb_conv2.forward(&e1, rows, f1); // 8
        let (e3, f3) = self.erb_conv3.forward(&e2, rows, f2); // 8

        let df_in = cat_time(&mut io.df_c0_buf, &io.spec_feat, nb, 2, t, NB_DF * 2);
        let c0 = self.df_conv0.forward(&df_in, nb, t, NB_DF); // [B][T][96][64]
        let (c1, fc1) = self.df_conv1.forward(&c0, rows, NB_DF); // 48

        // Channels-last feature maps are already the flattened `[B*T][F*64]` rows.
        let emb_dim = f3 * CH; // 512
        let cemb_dim = self.df_fc_emb.out_dim(); // 512
        let comb_dim = emb_dim + cemb_dim;
        let mut comb = vec![0.0f32; rows * comb_dim];
        for r in 0..rows {
            comb[r * comb_dim..][..emb_dim].copy_from_slice(&e3[r * emb_dim..][..emb_dim]);
        }
        self.df_fc_emb
            .forward_into(&c1, fc1 * CH, rows, &mut comb[emb_dim..], comb_dim);
        for r in 0..rows {
            relu_inplace(&mut comb[r * comb_dim + emb_dim..][..cemb_dim]);
        }

        let mut enc_in = self.enc_lin_in.forward(&comb, rows);
        relu_inplace(&mut enc_in);
        let enc_out = self.enc_gru.forward(&enc_in, &mut io.h_enc, nb, t);
        let mut lsnr_emb = self.enc_lin_out.forward(&enc_out, rows);
        relu_inplace(&mut lsnr_emb);

        // ---- ERB decoder -> gain mask -------------------------------------------------------
        let mut erb_gin = self.erb_lin_in.forward(&lsnr_emb, rows);
        relu_inplace(&mut erb_gin);
        let erb_gout = self.erb_gru.forward(&erb_gin, &mut io.h_erb, nb, t);
        let mut d3_in = self.erb_lin_out.forward(&erb_gout, rows); // rows = [B][T][8][64]
        relu_inplace(&mut d3_in);

        let (d3, _) = self
            .convt3
            .forward(&self.conv3p.forward_add(&e3, &d3_in), rows, f3);
        let d2 = self
            .convt2
            .forward(&self.conv2p.forward_add(&e2, &d3), rows, f2); // 16
        let d1 = self
            .convt1
            .forward(&self.conv1p.forward_add(&e1, &d2), rows, f1); // 32
        let d0 = self.conv0p.forward_add(&e0, &d1);

        // conv0_out (64 -> 1, kernel (1, 3)): per-tap channel sums, then shift-add along frequency.
        let mut taps = vec![0.0f32; rows * NB_ERB * 3];
        matmul(rows * NB_ERB, &d0, CH, &self.conv0_out, &mut taps, 3, false);
        let mut m_erb = vec![self.conv0_out_b; rows * NB_ERB];
        for r in 0..rows {
            let tp = &taps[r * NB_ERB * 3..][..NB_ERB * 3];
            let y = &mut m_erb[r * NB_ERB..][..NB_ERB];
            for f in 0..NB_ERB {
                if f > 0 {
                    y[f] += tp[(f - 1) * 3];
                }
                y[f] += tp[f * 3 + 1];
                if f + 1 < NB_ERB {
                    y[f] += tp[(f + 1) * 3 + 2];
                }
            }
        }
        sigmoid_inplace(&mut m_erb);
        let mut mask = vec![0.0f32; rows * FREQ_BINS];
        matmul(
            rows,
            &m_erb,
            NB_ERB,
            &self.erb_inv_fb,
            &mut mask,
            FREQ_BINS,
            false,
        );

        // Apply the gain mask to the 2-frame-delayed spectrum.
        let fs = FREQ_BINS * 2;
        let spec_cat = cat_time(&mut io.mask_spec_buf, &io.spec_scaled, nb, 2, t, fs);
        let mut spec_masked = vec![0.0f32; rows * fs];
        for b in 0..nb {
            for tt in 0..t {
                let s = &spec_cat[(b * (t + 2) + tt) * fs..][..fs];
                let mk = &mask[(b * t + tt) * FREQ_BINS..][..FREQ_BINS];
                let o = &mut spec_masked[(b * t + tt) * fs..][..fs];
                for f in 0..FREQ_BINS {
                    o[2 * f] = s[2 * f] * mk[f];
                    o[2 * f + 1] = s[2 * f + 1] * mk[f];
                }
            }
        }

        // ---- DF decoder -> deep-filter coefficients -----------------------------------------
        let mut df_gin = self.df_lin_in.forward(&lsnr_emb, rows);
        relu_inplace(&mut df_gin);
        let df_gout = self.df_gru.forward(&df_gin, &mut io.h_df, nb, t);
        let mut df_hidden = self.df_skip.forward(&lsnr_emb, rows);
        for (h, g) in df_hidden.iter_mut().zip(&df_gout) {
            *h += g;
        }
        let mut coefs_cur = self.df_out.forward(&df_hidden, rows); // [B][T][96][10]
        tanh_inplace(&mut coefs_cur);

        // df_convp: grouped (5, 1) causal conv over time on c0, then 1x1 + ReLU.
        let frame = NB_DF * CH;
        let convp_in = cat_time(&mut io.df_convp_buf, &c0, nb, 4, t, frame);
        let positions = t * NB_DF;
        let mut cp1 = vec![0.0f32; rows * NB_DF * COEF_CH];
        for b in 0..nb {
            let y = &mut cp1[b * positions * COEF_CH..][..positions * COEF_CH];
            for (k, w) in self.df_convp.iter().enumerate() {
                let x = &convp_in[(b * (t + 4) + k) * frame..];
                matmul(positions, x, CH, w, y, COEF_CH, k > 0);
            }
        }
        let mut cp = bias_rows(&self.df_convp2_b, rows * NB_DF);
        matmul(
            rows * NB_DF,
            &cp1,
            COEF_CH,
            &self.df_convp2,
            &mut cp,
            COEF_CH,
            true,
        );
        relu_inplace(&mut cp);
        for (c, p) in coefs_cur.iter_mut().zip(&cp) {
            *c += p;
        }
        let coefs_cat = cat_time(&mut io.coefs_buf, &coefs_cur, nb, 2, t, NB_DF * COEF_CH);

        // ---- Deep filtering -----------------------------------------------------------------
        let df_spec_cat = cat_time(&mut io.df_spec_buf, &spec_masked, nb, 4, t, fs);
        let mut spec_e = vec![0.0f32; rows * fs];
        for b in 0..nb {
            for tt in 0..t {
                let coefs = &coefs_cat[(b * (t + 2) + tt) * NB_DF * COEF_CH..][..NB_DF * COEF_CH];
                let out = &mut spec_e[(b * t + tt) * fs..][..fs];
                for f in 0..NB_DF {
                    let (mut re, mut im) = (0.0f32, 0.0f32);
                    for i in 0..DF_ORDER {
                        let s = &df_spec_cat[(b * (t + 4) + tt + i) * fs + 2 * f..][..2];
                        let (cr, ci) = (coefs[f * COEF_CH + 2 * i], coefs[f * COEF_CH + 2 * i + 1]);
                        re += s[0] * cr - s[1] * ci;
                        im += s[0] * ci + s[1] * cr;
                    }
                    out[2 * f] = re * 320.0;
                    out[2 * f + 1] = im * 320.0;
                }
                let hi = &df_spec_cat[(b * (t + 4) + tt + 2) * fs..][..fs];
                out[2 * NB_DF..].copy_from_slice(&hi[2 * NB_DF..]);
                for v in &mut out[2 * NB_DF..] {
                    *v *= 320.0;
                }
            }
        }
        spec_e
    }
}

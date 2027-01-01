//! Rayon 并行 2× 超采样 RGBA 渲染器、白底/暗棋盘格预览、4× 五官对比图与逐层构建 8 秒解压 GIF 导出。

use crate::palette::{
    delta_e2000, paster_id_to_rgb, shape_verts, Sticker, CANVAS_H, CANVAS_W, SHAPE_ELLIPSE,
};
use anyhow::Result;
use gif::{Encoder, Frame, Repeat};
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
struct Span {
    y: i32,
    l: i32,
    r: i32,
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    start: i32,
    end: i32,
    x: f32,
    d: f32,
}

/// 精确扫描线光栅化（与游戏 Canvas 2D / C++ 引擎完全一致）。
fn scan_sticker_spans(s: &Sticker, w_img: i32, h_img: i32, scale: f64, out: &mut Vec<Span>) {
    out.clear();
    let cx = (s.position_x + s.size_x * 0.5) * scale;
    let cy = (s.position_y + s.size_y * 0.5) * scale;
    let sw = s.size_x * scale;
    let sh = s.size_y * scale;
    let rad = (s.rotation as f64).to_radians();
    let c = rad.cos() as f32;
    let sn = rad.sin() as f32;
    let cxf = cx as f32;
    let cyf = cy as f32;

    if s.shape_id == SHAPE_ELLIPSE {
        let a = (sw * 0.5) as f32;
        let b = (sh * 0.5) as f32;
        let ext = (sn * a).hypot(c * b);
        if ext < 1e-4 {
            return;
        }
        let slope = c * sn * (a * a - b * b) / (ext * ext);
        let ab_ext = a * b / ext;
        let y0 = ((cyf - ext - 0.5).ceil() as i32).max(0);
        let y1 = ((cyf + ext - 0.5).ceil() as i32).min(h_img);
        for y in y0..y1 {
            let dy = (y as f32 + 0.5) - cyf;
            let inside = 1.0 - (dy / ext) * (dy / ext);
            if inside <= 0.0 {
                continue;
            }
            let r = ab_ext * inside.sqrt();
            let mid = cxf + slope * dy;
            let l = ((mid - r - 0.5).ceil() as i32).max(0);
            let u = ((mid + r - 0.5).ceil() as i32).min(w_img);
            if l < u {
                out.push(Span { y, l, r: u });
            }
        }
        return;
    }

    let verts = shape_verts(s.shape_id, 64);
    let nv = verts.len();
    if nv < 3 {
        return;
    }
    let mut edges: Vec<Edge> = Vec::with_capacity(nv);
    let mut lo = h_img;
    let mut hi = 0i32;

    let mut u0 = (verts[nv - 1][0] * sw) as f32;
    let mut v0 = (verts[nv - 1][1] * sh) as f32;
    let mut x0 = cxf + u0 * c - v0 * sn;
    let mut y0 = cyf + u0 * sn + v0 * c;

    for v in &verts {
        u0 = (v[0] * sw) as f32;
        v0 = (v[1] * sh) as f32;
        let xi = cxf + u0 * c - v0 * sn;
        let yi = cyf + u0 * sn + v0 * c;
        let st = (y0.min(yi) - 0.5).ceil() as i32;
        let en = (y0.max(yi) - 0.5).ceil() as i32;
        if en > st {
            let stc = st.max(0);
            let enc = en.min(h_img);
            if enc > stc {
                if stc < lo {
                    lo = stc;
                }
                if enc > hi {
                    hi = enc;
                }
                let d = (xi - x0) / (yi - y0);
                edges.push(Edge {
                    start: stc,
                    end: enc,
                    x: x0 + (stc as f32 + 0.5 - y0) * d,
                    d,
                });
            }
        }
        x0 = xi;
        y0 = yi;
    }

    let mut cross: Vec<i32> = Vec::with_capacity(64);
    for y in lo..hi {
        cross.clear();
        for e in &edges {
            if y < e.start || y >= e.end {
                continue;
            }
            let x = (e.x + (y - e.start) as f32 * e.d - 0.5).ceil() as i32;
            cross.push(x);
        }
        cross.sort_unstable();
        let mut j = 0;
        while j + 1 < cross.len() {
            let l = cross[j].max(0);
            let u = cross[j + 1].min(w_img);
            if l < u {
                out.push(Span { y, l, r: u });
            }
            j += 2;
        }
    }
}

/// 将单张贴纸以 Porter-Duff `source-over` 预乘合成到 `(premul_rgb, alpha)` 缓冲。
fn composite_sticker_premul(
    s: &Sticker,
    spans: &[Span],
    w_img: usize,
    premul: &mut [[f32; 3]],
    alpha: &mut [f32],
) {
    let rgb = paster_id_to_rgb(s.paster_id).unwrap_or([238, 247, 242]);
    let sa = (s.transparency.clamp(1, 100) as f32) * 0.01;
    let isa = 1.0 - sa;
    let sr = rgb[0] as f32 * sa;
    let sg = rgb[1] as f32 * sa;
    let sb = rgb[2] as f32 * sa;

    if s.transparency >= 100 {
        let solid = [rgb[0] as f32, rgb[1] as f32, rgb[2] as f32];
        for sp in spans {
            let row_off = (sp.y as usize) * w_img;
            let p_row = &mut premul[row_off + sp.l as usize..row_off + sp.r as usize];
            let a_row = &mut alpha[row_off + sp.l as usize..row_off + sp.r as usize];
            p_row.fill(solid);
            a_row.fill(1.0);
        }
    } else {
        for sp in spans {
            let row_off = (sp.y as usize) * w_img;
            let l = sp.l as usize;
            let r = sp.r as usize;
            for x in l..r {
                let idx = row_off + x;
                premul[idx][0] = sr + premul[idx][0] * isa;
                premul[idx][1] = sg + premul[idx][1] * isa;
                premul[idx][2] = sb + premul[idx][2] * isa;
                alpha[idx] = sa + alpha[idx] * isa;
            }
        }
    }
}

/// 2× 超采样抗锯齿 RGBA 渲染器（Rayon 并行预扫描与并排降采样，支持可选图层可见性掩码）。
pub fn render_rgba(
    stickers: &[Sticker],
    visible_mask: Option<&[bool]>,
    supersample: u32,
) -> RgbaImage {
    let ss = supersample.clamp(1, 4);
    let w = (CANVAS_W * ss) as usize;
    let h = (CANVAS_H * ss) as usize;
    let scale = ss as f64;

    let active: Vec<&Sticker> = stickers
        .iter()
        .enumerate()
        .filter(|(i, _)| visible_mask.and_then(|m| m.get(*i)).copied().unwrap_or(true))
        .map(|(_, s)| s)
        .collect();

    // Rayon 并行光栅化全部贴纸的扫描线，再按 Z 序极速合成
    let all_spans: Vec<Vec<Span>> = active
        .par_iter()
        .map(|s| {
            let mut sp = Vec::with_capacity(256);
            scan_sticker_spans(s, w as i32, h as i32, scale, &mut sp);
            sp
        })
        .collect();

    let mut premul = vec![[0.0f32; 3]; w * h];
    let mut alpha = vec![0.0f32; w * h];
    for (s, spans) in active.iter().zip(all_spans.iter()) {
        composite_sticker_premul(s, spans, w, &mut premul, &mut alpha);
    }

    let ss_usize = ss as usize;
    let inv_area = 1.0f32 / ((ss * ss) as f32);
    let mut out_buf = vec![0u8; (CANVAS_W * CANVAS_H * 4) as usize];

    out_buf
        .par_chunks_mut((CANVAS_W * 4) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..CANVAS_W as usize {
                let mut pr = 0.0f32;
                let mut pg = 0.0f32;
                let mut pb = 0.0f32;
                let mut pa = 0.0f32;
                for dy in 0..ss_usize {
                    let sy = y * ss_usize + dy;
                    let base = sy * w + x * ss_usize;
                    for dx in 0..ss_usize {
                        let idx = base + dx;
                        pr += premul[idx][0];
                        pg += premul[idx][1];
                        pb += premul[idx][2];
                        pa += alpha[idx];
                    }
                }
                pr *= inv_area;
                pg *= inv_area;
                pb *= inv_area;
                pa *= inv_area;

                let o = x * 4;
                if pa > 1e-5 {
                    row[o] = (pr / pa).round().clamp(0.0, 255.0) as u8;
                    row[o + 1] = (pg / pa).round().clamp(0.0, 255.0) as u8;
                    row[o + 2] = (pb / pa).round().clamp(0.0, 255.0) as u8;
                    row[o + 3] = (pa * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        });

    RgbaImage::from_raw(CANVAS_W, CANVAS_H, out_buf).expect("valid rgba buffer")
}

/// 将 RGBA 合成到指定纯色底。
pub fn composite_on_color(rgba: &RgbaImage, bg: [u8; 3]) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let mut out = vec![0u8; (w * h * 3) as usize];
    let src = rgba.as_raw();
    out.par_chunks_mut((w * 3) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let sbase = y * (w as usize) * 4;
            for x in 0..w as usize {
                let si = sbase + x * 4;
                let a = src[si + 3] as f32 / 255.0;
                let ia = 1.0 - a;
                let di = x * 3;
                row[di] = (src[si] as f32 * a + bg[0] as f32 * ia).round().clamp(0.0, 255.0) as u8;
                row[di + 1] =
                    (src[si + 1] as f32 * a + bg[1] as f32 * ia).round().clamp(0.0, 255.0) as u8;
                row[di + 2] =
                    (src[si + 2] as f32 * a + bg[2] as f32 * ia).round().clamp(0.0, 255.0) as u8;
            }
        });
    RgbImage::from_raw(w, h, out).expect("valid rgb buffer")
}

/// 将 RGBA 合成到深灰棋盘格底（一眼暴露任何半透渗漏与边缘毛刺）。
pub fn composite_checkerboard(rgba: &RgbaImage, tile_size: u32) -> RgbImage {
    let tile = tile_size.max(4) as usize;
    let (w, h) = rgba.dimensions();
    let mut out = vec![0u8; (w * h * 3) as usize];
    let src = rgba.as_raw();
    out.par_chunks_mut((w * 3) as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let sbase = y * (w as usize) * 4;
            for x in 0..w as usize {
                let dark = ((y / tile) + (x / tile)) % 2 == 0;
                let bg = if dark { [30.0f32, 36.0, 48.0] } else { [44.0f32, 52.0, 68.0] };
                let si = sbase + x * 4;
                let a = src[si + 3] as f32 / 255.0;
                let ia = 1.0 - a;
                let di = x * 3;
                row[di] = (src[si] as f32 * a + bg[0] * ia).round().clamp(0.0, 255.0) as u8;
                row[di + 1] = (src[si + 1] as f32 * a + bg[1] * ia).round().clamp(0.0, 255.0) as u8;
                row[di + 2] = (src[si + 2] as f32 * a + bg[2] * ia).round().clamp(0.0, 255.0) as u8;
            }
        });
    RgbImage::from_raw(w, h, out).expect("valid rgb buffer")
}

/// 计算两张同尺寸 RGB 图的全局 RMSE 与 PSNR。
pub fn compute_rmse_psnr(a: &RgbImage, b: &RgbImage) -> (f64, f64) {
    let sa = a.as_raw();
    let sb = b.as_raw();
    let n = sa.len().min(sb.len());
    if n == 0 {
        return (0.0, 99.0);
    }
    let sse: f64 = sa[..n]
        .par_iter()
        .zip(sb[..n].par_iter())
        .map(|(&va, &vb)| {
            let d = va as f64 - vb as f64;
            d * d
        })
        .sum();
    let mse = sse / (n as f64);
    let rmse = mse.sqrt();
    let psnr = 20.0 * (255.0 / rmse.max(1e-6)).log10();
    (rmse, psnr)
}

/// 计算两张同尺寸 RGBA 图像的 RGB 三通道平均绝对误差 L1 (MAE)（`0.0..=255.0`）。
pub fn compute_l1_mae(target: &RgbaImage, rendered: &RgbaImage) -> f64 {
    let w = target.width().min(rendered.width()) as usize;
    let h = target.height().min(rendered.height()) as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let wt = target.width() as usize;
    let wr = rendered.width() as usize;
    let rt = target.as_raw();
    let rr = rendered.as_raw();

    let total_abs: f64 = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row_sum = 0.0f64;
            let row_t = y * wt;
            let row_r = y * wr;
            for x in 0..w {
                let it = (row_t + x) * 4;
                let ir = (row_r + x) * 4;
                row_sum += (rt[it] as f64 - rr[ir] as f64).abs()
                    + (rt[it + 1] as f64 - rr[ir + 1] as f64).abs()
                    + (rt[it + 2] as f64 - rr[ir + 2] as f64).abs();
            }
            row_sum
        })
        .sum();

    total_abs / ((w * h * 3) as f64)
}

/// 计算指定掩膜区域（`mask[i] > 0`）内的 RGB 三通道平均绝对误差 L1 (MAE)（`0.0..=255.0`）；掩膜为空则返回 `0.0`。
pub fn compute_l1_mae_masked(target: &RgbaImage, rendered: &RgbaImage, mask: &[u8]) -> f64 {
    let w = target.width().min(rendered.width()) as usize;
    let h = target.height().min(rendered.height()) as usize;
    if w == 0 || h == 0 || mask.is_empty() {
        return 0.0;
    }
    let wt = target.width() as usize;
    let wr = rendered.width() as usize;
    let rt = target.as_raw();
    let rr = rendered.as_raw();

    let (total_abs, cnt): (f64, u64) = (0..h)
        .into_par_iter()
        .map(|y| {
            let start = y * w;
            if start >= mask.len() {
                return (0.0, 0);
            }
            let avail_w = (mask.len() - start).min(w);
            let m_row = &mask[start..start + avail_w];
            let mut row_sum = 0.0f64;
            let mut row_cnt = 0u64;
            let row_t = y * wt;
            let row_r = y * wr;
            for x in 0..avail_w {
                if m_row[x] == 0 {
                    continue;
                }
                let it = (row_t + x) * 4;
                let ir = (row_r + x) * 4;
                row_sum += (rt[it] as f64 - rr[ir] as f64).abs()
                    + (rt[it + 1] as f64 - rr[ir + 1] as f64).abs()
                    + (rt[it + 2] as f64 - rr[ir + 2] as f64).abs();
                row_cnt += 1;
            }
            (row_sum, row_cnt)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

    if cnt == 0 {
        0.0
    } else {
        total_abs / ((cnt * 3) as f64)
    }
}

/// 计算指定 ROI `[x0, y0, x1, y1]` 的局部 RMSE 与 PSNR。
pub fn compute_roi_rmse_psnr(a: &RgbImage, b: &RgbImage, roi: [u32; 4]) -> (f64, f64) {
    let (w, h) = a.dimensions();
    let x0 = roi[0].min(w);
    let y0 = roi[1].min(h);
    let x1 = roi[2].min(w);
    let y1 = roi[3].min(h);
    if x1 <= x0 || y1 <= y0 {
        return (0.0, 99.0);
    }
    let mut sse = 0.0f64;
    let mut cnt = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let pa = a.get_pixel(x, y).0;
            let pb = b.get_pixel(x, y).0;
            for c in 0..3 {
                let d = pa[c] as f64 - pb[c] as f64;
                sse += d * d;
                cnt += 1;
            }
        }
    }
    let rmse = (sse / (cnt.max(1) as f64)).sqrt();
    let psnr = 20.0 * (255.0 / rmse.max(1e-6)).log10();
    (rmse, psnr)
}

fn resolve_roi_bounds(a: &RgbImage, b: &RgbImage, roi: Option<[u32; 4]>) -> Option<(usize, usize, usize, usize)> {
    let w = a.width().min(b.width());
    let h = a.height().min(b.height());
    let [x0, y0, x1, y1] = match roi {
        Some(r) => [r[0].min(w), r[1].min(h), r[2].min(w), r[3].min(h)],
        None => [0, 0, w, h],
    };
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize))
    }
}

/// 计算指定 ROI（`None` 为全图）的 RGB 三通道平均 SSIM（11×11 高斯窗，`sigma = 1.5`）。
pub fn compute_ssim(a: &RgbImage, b: &RgbImage, roi: Option<[u32; 4]>) -> f64 {
    let Some((ox, oy, rw, rh)) = resolve_roi_bounds(a, b, roi) else {
        return 0.0;
    };
    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2

    // 小尺寸 ROI（<11px）退化为全局统计量 SSIM
    if rw < 11 || rh < 11 {
        let mut ssim_sum = 0.0f64;
        let n = (rw * rh) as f64;
        for ch in 0..3 {
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            for dy in 0..rh {
                for dx in 0..rw {
                    sum_a += a.get_pixel((ox + dx) as u32, (oy + dy) as u32).0[ch] as f64;
                    sum_b += b.get_pixel((ox + dx) as u32, (oy + dy) as u32).0[ch] as f64;
                }
            }
            let mu_a = sum_a / n;
            let mu_b = sum_b / n;
            let mut var_a = 0.0f64;
            let mut var_b = 0.0f64;
            let mut cov = 0.0f64;
            for dy in 0..rh {
                for dx in 0..rw {
                    let da = a.get_pixel((ox + dx) as u32, (oy + dy) as u32).0[ch] as f64 - mu_a;
                    let db = b.get_pixel((ox + dx) as u32, (oy + dy) as u32).0[ch] as f64 - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            let denom = (n - 1.0).max(1.0);
            var_a /= denom;
            var_b /= denom;
            cov /= denom;
            let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2);
            let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
            ssim_sum += num / den;
        }
        return ssim_sum / 3.0;
    }

    // 11×11 一维高斯核 (sigma = 1.5)
    let mut kern = [0.0f64; 11];
    let mut ksum = 0.0f64;
    for i in 0..11 {
        let d = (i as f64) - 5.0;
        let w = (-d * d / (2.0 * 1.5 * 1.5)).exp();
        kern[i] = w;
        ksum += w;
    }
    for v in &mut kern {
        *v /= ksum;
    }

    let n_pix = rw * rh;
    let out_w = rw - 10;
    let out_h = rh - 10;
    let out_n = (out_w * out_h) as f64;
    let wa = a.width() as usize;
    let wb = b.width() as usize;
    let ra = a.as_raw();
    let rb = b.as_raw();

    let mut ssim_channels = 0.0f64;
    for ch in 0..3 {
        let mut h_a = vec![0.0f64; out_w * rh];
        let mut h_b = vec![0.0f64; out_w * rh];
        let mut h_aa = vec![0.0f64; out_w * rh];
        let mut h_bb = vec![0.0f64; out_w * rh];
        let mut h_ab = vec![0.0f64; out_w * rh];

        h_a.par_chunks_mut(out_w)
            .zip(h_b.par_chunks_mut(out_w))
            .zip(h_aa.par_chunks_mut(out_w))
            .zip(h_bb.par_chunks_mut(out_w))
            .zip(h_ab.par_chunks_mut(out_w))
            .enumerate()
            .for_each(|(dy, ((((ra_row, rb_row), raa_row), rbb_row), rab_row))| {
                let y = oy + dy;
                let row_a = y * wa;
                let row_b = y * wb;
                for dx in 0..out_w {
                    let mut sa = 0.0f64;
                    let mut sb = 0.0f64;
                    let mut saa = 0.0f64;
                    let mut sbb = 0.0f64;
                    let mut sab = 0.0f64;
                    for k in 0..11 {
                        let kw = kern[k];
                        let x = ox + dx + k;
                        let va = ra[(row_a + x) * 3 + ch] as f64;
                        let vb = rb[(row_b + x) * 3 + ch] as f64;
                        sa += kw * va;
                        sb += kw * vb;
                        saa += kw * va * va;
                        sbb += kw * vb * vb;
                        sab += kw * va * vb;
                    }
                    ra_row[dx] = sa;
                    rb_row[dx] = sb;
                    raa_row[dx] = saa;
                    rbb_row[dx] = sbb;
                    rab_row[dx] = sab;
                }
            });

        let ch_sum: f64 = (0..out_h)
            .into_par_iter()
            .map(|dy| {
                let mut row_ssim = 0.0f64;
                for dx in 0..out_w {
                    let mut mu_a = 0.0f64;
                    let mut mu_b = 0.0f64;
                    let mut exx = 0.0f64;
                    let mut eyy = 0.0f64;
                    let mut exy = 0.0f64;
                    for k in 0..11 {
                        let kw = kern[k];
                        let idx = (dy + k) * out_w + dx;
                        mu_a += kw * h_a[idx];
                        mu_b += kw * h_b[idx];
                        exx += kw * h_aa[idx];
                        eyy += kw * h_bb[idx];
                        exy += kw * h_ab[idx];
                    }
                    let var_a = (exx - mu_a * mu_a).max(0.0);
                    let var_b = (eyy - mu_b * mu_b).max(0.0);
                    let cov = exy - mu_a * mu_b;
                    let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2);
                    let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
                    row_ssim += num / den;
                }
                row_ssim
            })
            .sum();

        let _ = n_pix;
        ssim_channels += ch_sum / out_n;
    }

    ssim_channels / 3.0
}

fn edt_1d_squared(f: &[f32], n: usize, d_out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s = ((f[q] + (q * q) as f32) - (f[v[k]] + (v[k] * v[k]) as f32))
            / (2.0 * (q as f32 - v[k] as f32));
        while s <= z[k] {
            k -= 1;
            s = ((f[q] + (q * q) as f32) - (f[v[k]] + (v[k] * v[k]) as f32))
                / (2.0 * (q as f32 - v[k] as f32));
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q as f32 - v[k] as f32;
        d_out[q] = dq * dq + f[v[k]];
    }
}

/// 精确 2D 欧氏距离平方变换（Felzenszwalb & Huttenlocher）。
fn exact_squared_edt(edge_mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut grid = vec![INF; w * h];
    for (i, &is_edge) in edge_mask.iter().enumerate() {
        if is_edge {
            grid[i] = 0.0;
        }
    }
    let max_dim = w.max(h);
    let mut f = vec![0.0f32; max_dim];
    let mut d = vec![0.0f32; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];

    // 垂直 1D 变换
    for x in 0..w {
        for y in 0..h {
            f[y] = grid[y * w + x];
        }
        edt_1d_squared(&f[..h], h, &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            grid[y * w + x] = d[y];
        }
    }
    // 水平 1D 变换
    for y in 0..h {
        let row = &mut grid[y * w..(y + 1) * w];
        f[..w].copy_from_slice(row);
        edt_1d_squared(&f[..w], w, row, &mut v, &mut z);
    }
    grid
}

fn extract_sobel_edges(img: &RgbImage, ox: usize, oy: usize, rw: usize, rh: usize) -> Vec<bool> {
    let iw = img.width() as usize;
    let raw = img.as_raw();
    let mut edges = vec![false; rw * rh];
    if rw < 3 || rh < 3 {
        return edges;
    }
    const EDGE_THRESH: f32 = 24.0;
    for dy in 1..(rh - 1) {
        let y = oy + dy;
        for dx in 1..(rw - 1) {
            let x = ox + dx;
            let mut max_mag = 0.0f32;
            for ch in 0..3 {
                let p = |px: usize, py: usize| -> f32 { raw[(py * iw + px) * 3 + ch] as f32 };
                let gx = -p(x - 1, y - 1) + p(x + 1, y - 1)
                    - 2.0 * p(x - 1, y) + 2.0 * p(x + 1, y)
                    - p(x - 1, y + 1) + p(x + 1, y + 1);
                let gy = -p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1)
                    + p(x - 1, y + 1) + 2.0 * p(x, y + 1) + p(x + 1, y + 1);
                let mag = gx.hypot(gy) * 0.25;
                if mag > max_mag {
                    max_mag = mag;
                }
            }
            if max_mag >= EDGE_THRESH {
                edges[dy * rw + dx] = true;
            }
        }
    }
    edges
}

/// 计算指定 ROI（`None` 为全图）的边缘对齐 F1 分数（支持欧氏像素容差 `tol_px`）。
pub fn compute_edge_f1(a: &RgbImage, b: &RgbImage, tol_px: i32, roi: Option<[u32; 4]>) -> f64 {
    let Some((ox, oy, rw, rh)) = resolve_roi_bounds(a, b, roi) else {
        return 0.0;
    };
    let edges_a = extract_sobel_edges(a, ox, oy, rw, rh);
    let edges_b = extract_sobel_edges(b, ox, oy, rw, rh);

    let count_a = edges_a.iter().filter(|&&v| v).count();
    let count_b = edges_b.iter().filter(|&&v| v).count();
    if count_a == 0 && count_b == 0 {
        return 1.0;
    }
    if count_a == 0 || count_b == 0 {
        return 0.0;
    }

    let tol = tol_px.max(0) as f32;
    let tol_sq = tol * tol + 1e-4;
    let dt_b = exact_squared_edt(&edges_b, rw, rh);
    let dt_a = exact_squared_edt(&edges_a, rw, rh);

    let matched_a = edges_a
        .iter()
        .zip(dt_b.iter())
        .filter(|(&ea, &d2)| ea && d2 <= tol_sq)
        .count();
    let matched_b = edges_b
        .iter()
        .zip(dt_a.iter())
        .filter(|(&eb, &d2)| eb && d2 <= tol_sq)
        .count();

    let prec = matched_a as f64 / count_a as f64;
    let rec = matched_b as f64 / count_b as f64;
    if prec + rec <= 1e-12 {
        0.0
    } else {
        2.0 * prec * rec / (prec + rec)
    }
}

/// 计算两张同尺寸 RGB 图的平均 CIEDE2000 色差；若 `mask` 为 `Some`，仅统计非零前景像素。
pub fn compute_mean_delta_e2000(a: &RgbImage, b: &RgbImage, mask: Option<&[u8]>) -> f64 {
    let w = a.width().min(b.width()) as usize;
    let h = a.height().min(b.height()) as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let wa = a.width() as usize;
    let wb = b.width() as usize;
    let ra = a.as_raw();
    let rb = b.as_raw();

    let (sum_de, cnt): (f64, u64) = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut local_sum = 0.0f64;
            let mut local_cnt = 0u64;
            let m_row = mask.and_then(|m| {
                let start = y * w;
                let end = start + w;
                if end <= m.len() {
                    Some(&m[start..end])
                } else {
                    None
                }
            });
            if mask.is_some() && m_row.is_none() {
                return (0.0, 0);
            }
            for x in 0..w {
                if let Some(mr) = m_row {
                    if mr[x] == 0 {
                        continue;
                    }
                }
                let ia = (y * wa + x) * 3;
                let ib = (y * wb + x) * 3;
                let pa = [ra[ia], ra[ia + 1], ra[ia + 2]];
                let pb = [rb[ib], rb[ib + 1], rb[ib + 2]];
                local_sum += delta_e2000(pa, pb);
                local_cnt += 1;
            }
            (local_sum, local_cnt)
        })
        .reduce(|| (0.0, 0), |acc, x| (acc.0 + x.0, acc.1 + x.1));

    if cnt == 0 {
        0.0
    } else {
        sum_de / (cnt as f64)
    }
}

/// 生成 4× 超清局部并排对比图（原图 | 成品），便于逐像素核查嘴巴、双眼与五官。
pub fn render_focus_compare_4x(
    orig: &RgbImage,
    rendered: &RgbImage,
    boxes: &[(&str, [u32; 4])],
) -> RgbImage {
    let (w, h) = orig.dimensions();
    let zoom = 4u32;
    let gap = 8u32;
    let default_boxes = [("center", [w / 4, h / 4, w * 3 / 4, h * 3 / 4])];
    let items: Vec<[u32; 4]> = if boxes.is_empty() {
        default_boxes.iter().map(|(_, b)| *b).collect()
    } else {
        boxes.iter().map(|(_, b)| *b).collect()
    };

    let mut rows: Vec<RgbImage> = Vec::with_capacity(items.len());
    for roi in items {
        let x0 = roi[0].min(w.saturating_sub(1));
        let y0 = roi[1].min(h.saturating_sub(1));
        let x1 = roi[2].clamp(x0 + 1, w);
        let y1 = roi[3].clamp(y0 + 1, h);
        let cw = (x1 - x0).min(120);
        let ch = (y1 - y0).min(100);
        let zw = cw * zoom;
        let zh = ch * zoom;
        let mut row = RgbImage::from_pixel(zw * 2 + gap, zh, Rgb([28, 32, 42]));
        for dy in 0..ch {
            for dx in 0..cw {
                let po = *orig.get_pixel(x0 + dx, y0 + dy);
                let pr = *rendered.get_pixel(x0 + dx, y0 + dy);
                for zy in 0..zoom {
                    for zx in 0..zoom {
                        row.put_pixel(dx * zoom + zx, dy * zoom + zy, po);
                        row.put_pixel(zw + gap + dx * zoom + zx, dy * zoom + zy, pr);
                    }
                }
            }
        }
        rows.push(row);
    }

    let total_w = rows.iter().map(|r| r.width()).max().unwrap_or(64);
    let total_h: u32 = rows.iter().map(|r| r.height()).sum::<u32>()
        + gap * (rows.len().saturating_sub(1) as u32);
    let mut canvas = RgbImage::from_pixel(total_w, total_h, Rgb([18, 22, 30]));
    let mut y_off = 0u32;
    for r in rows {
        image::imageops::overlay(&mut canvas, &r, 0, y_off as i64);
        y_off += r.height() + gap;
    }
    canvas
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelapseBg {
    White,
    DarkChecker,
    Solid([u8; 3]),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TimelapseStats {
    pub frames: usize,
    pub width: u16,
    pub height: u16,
    pub duration_secs: f32,
    pub file_bytes: usize,
}

/// 纯 Rust 导出「白言言同款逐层构建 8 秒解压 GIF」（640×480 清晰流式合成 + 末帧停顿）。
pub fn export_timelapse_gif(
    stickers: &[Sticker],
    out_path: &Path,
    bg_mode: TimelapseBg,
    target_duration_secs: f32,
) -> Result<TimelapseStats> {
    let gw: usize = 640;
    let gh: usize = 480;
    let scale = 0.5f64;
    let n = stickers.len();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // 控制总帧数在 ~64 帧（前 6.2 秒平滑构建 + 末帧停顿 1.8 秒 ≈ 8 秒）
    let target_build_frames = 62usize.min(n.max(1));
    let build_secs = (target_duration_secs - 1.8).max(2.0);
    let delay_cs = ((build_secs * 100.0 / (target_build_frames as f32)).round() as u16).clamp(5, 25);

    let mut checkpoints: Vec<usize> = Vec::with_capacity(target_build_frames + 1);
    for f in 1..=target_build_frames {
        let idx = ((f as f64 / target_build_frames as f64) * (n as f64)).ceil() as usize;
        let clamped = idx.min(n);
        if checkpoints.last().copied() != Some(clamped) {
            checkpoints.push(clamped);
        }
    }
    if checkpoints.last().copied() != Some(n) {
        checkpoints.push(n);
    }

    // 预计算全部贴纸在 640×480 下的扫描线
    let all_spans: Vec<Vec<Span>> = stickers
        .par_iter()
        .map(|s| {
            let mut sp = Vec::with_capacity(128);
            scan_sticker_spans(s, gw as i32, gh as i32, scale, &mut sp);
            sp
        })
        .collect();

    let mut file = File::create(out_path)?;
    let mut encoder = Encoder::new(&mut file, gw as u16, gh as u16, &[])?;
    encoder.set_repeat(Repeat::Infinite)?;

    let mut premul = vec![[0.0f32; 3]; gw * gh];
    let mut alpha = vec![0.0f32; gw * gh];
    let mut applied = 0usize;
    let mut frame_rgba = vec![0u8; gw * gh * 4];
    let mut total_cs = 0u32;

    for (fi, &target_count) in checkpoints.iter().enumerate() {
        while applied < target_count {
            composite_sticker_premul(
                &stickers[applied],
                &all_spans[applied],
                gw,
                &mut premul,
                &mut alpha,
            );
            applied += 1;
        }

        // 将当前状态合成为不透明 RGBA 帧
        for y in 0..gh {
            for x in 0..gw {
                let idx = y * gw + x;
                let a = alpha[idx].clamp(0.0, 1.0);
                let ia = 1.0 - a;
                let bg = match bg_mode {
                    TimelapseBg::White => [255.0f32, 255.0, 255.0],
                    TimelapseBg::Solid(c) => [c[0] as f32, c[1] as f32, c[2] as f32],
                    TimelapseBg::DarkChecker => {
                        if ((y / 16) + (x / 16)) % 2 == 0 {
                            [30.0f32, 36.0, 48.0]
                        } else {
                            [44.0f32, 52.0, 68.0]
                        }
                    }
                };
                let o = idx * 4;
                frame_rgba[o] = (premul[idx][0] + bg[0] * ia).round().clamp(0.0, 255.0) as u8;
                frame_rgba[o + 1] = (premul[idx][1] + bg[1] * ia).round().clamp(0.0, 255.0) as u8;
                frame_rgba[o + 2] = (premul[idx][2] + bg[2] * ia).round().clamp(0.0, 255.0) as u8;
                frame_rgba[o + 3] = 255;
            }
        }

        let mut frame = Frame::from_rgba_speed(gw as u16, gh as u16, &mut frame_rgba, 18);
        let is_last = fi + 1 == checkpoints.len();
        frame.delay = if is_last { 180 } else { delay_cs };
        total_cs += frame.delay as u32;
        encoder.write_frame(&frame)?;
    }

    drop(encoder);
    let file_bytes = std::fs::metadata(out_path)?.len() as usize;
    Ok(TimelapseStats {
        frames: checkpoints.len(),
        width: gw as u16,
        height: gh as u16,
        duration_secs: (total_cs as f32) / 100.0,
        file_bytes,
    })
}

/// 便捷工具：将单色填充图像转为 RgbaImage。
pub fn solid_rgba(w: u32, h: u32, col: [u8; 4]) -> RgbaImage {
    RgbaImage::from_pixel(w, h, Rgba(col))
}

/// 计算两张同尺寸 RGBA 图像前景剪影（`alpha > alpha_thresh`）的 IoU 交并比（0.0..=1.0）。
pub fn compute_silhouette_iou(a: &RgbaImage, b: &RgbaImage, alpha_thresh: u8) -> f64 {
    if a.dimensions() != b.dimensions() {
        return 0.0;
    }
    let ra = a.as_raw();
    let rb = b.as_raw();
    let mut inter = 0u64;
    let mut uni = 0u64;
    for (pa, pb) in ra.chunks_exact(4).zip(rb.chunks_exact(4)) {
        let fa = pa[3] > alpha_thresh;
        let fb = pb[3] > alpha_thresh;
        if fa && fb {
            inter += 1;
        }
        if fa || fb {
            uni += 1;
        }
    }
    if uni == 0 {
        1.0
    } else {
        inter as f64 / uni as f64
    }
}

/// 计算 RGBA 图像中前景像素（`alpha > alpha_thresh`）占画布总像素的百分比（0.0..=100.0）。
pub fn compute_fg_coverage_pct(rgba: &RgbaImage, alpha_thresh: u8) -> f64 {
    let raw = rgba.as_raw();
    let total = raw.len() / 4;
    if total == 0 {
        return 0.0;
    }
    let fg = raw.chunks_exact(4).filter(|p| p[3] > alpha_thresh).count();
    fg as f64 * 100.0 / total as f64
}

fn downsample_2x_rgb(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let iw = w as usize;
    let src = img.as_raw();
    let mut out = vec![0u8; (nw * nh * 3) as usize];
    for y in 0..nh as usize {
        let sy = (y * 2).min((h as usize).saturating_sub(1));
        let sy1 = (sy + 1).min((h as usize).saturating_sub(1));
        for x in 0..nw as usize {
            let sx = (x * 2).min(iw.saturating_sub(1));
            let sx1 = (sx + 1).min(iw.saturating_sub(1));
            let i00 = (sy * iw + sx) * 3;
            let i10 = (sy * iw + sx1) * 3;
            let i01 = (sy1 * iw + sx) * 3;
            let i11 = (sy1 * iw + sx1) * 3;
            let o = (y * nw as usize + x) * 3;
            for c in 0..3 {
                let sum = src[i00 + c] as u16
                    + src[i10 + c] as u16
                    + src[i01 + c] as u16
                    + src[i11 + c] as u16;
                out[o + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    RgbImage::from_raw(nw, nh, out).expect("valid downsampled rgb")
}

/// 计算单尺度 RGB 图像对的 (luminance, contrast_structure) 均值（用于 3 尺度 MS-SSIM）。
fn compute_luminance_cs_rgb(a: &RgbImage, b: &RgbImage) -> (f64, f64) {
    let w = a.width().min(b.width()) as usize;
    let h = a.height().min(b.height()) as usize;
    if w == 0 || h == 0 {
        return (0.0, 0.0);
    }
    const C1: f64 = 6.5025;
    const C2: f64 = 58.5225;

    if w < 11 || h < 11 {
        let n = (w * h) as f64;
        let mut l_sum = 0.0f64;
        let mut cs_sum = 0.0f64;
        for ch in 0..3 {
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            for y in 0..h {
                for x in 0..w {
                    sum_a += a.get_pixel(x as u32, y as u32).0[ch] as f64;
                    sum_b += b.get_pixel(x as u32, y as u32).0[ch] as f64;
                }
            }
            let mu_a = sum_a / n;
            let mu_b = sum_b / n;
            let mut var_a = 0.0f64;
            let mut var_b = 0.0f64;
            let mut cov = 0.0f64;
            for y in 0..h {
                for x in 0..w {
                    let da = a.get_pixel(x as u32, y as u32).0[ch] as f64 - mu_a;
                    let db = b.get_pixel(x as u32, y as u32).0[ch] as f64 - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            let denom = (n - 1.0).max(1.0);
            var_a /= denom;
            var_b /= denom;
            cov /= denom;
            let l = ((2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1)).clamp(0.0, 1.0);
            let cs = ((2.0 * cov + C2) / (var_a + var_b + C2)).clamp(0.0, 1.0);
            l_sum += l;
            cs_sum += cs;
        }
        return (l_sum / 3.0, cs_sum / 3.0);
    }

    let mut kern = [0.0f64; 11];
    let mut ksum = 0.0f64;
    for i in 0..11 {
        let d = (i as f64) - 5.0;
        let kw = (-d * d / (2.0 * 1.5 * 1.5)).exp();
        kern[i] = kw;
        ksum += kw;
    }
    for v in &mut kern {
        *v /= ksum;
    }

    let out_w = w - 10;
    let out_h = h - 10;
    let out_n = (out_w * out_h) as f64;
    let ra = a.as_raw();
    let rb = b.as_raw();
    let wa = a.width() as usize;
    let wb = b.width() as usize;

    let mut l_total = 0.0f64;
    let mut cs_total = 0.0f64;

    for ch in 0..3 {
        let mut h_a = vec![0.0f64; out_w * h];
        let mut h_b = vec![0.0f64; out_w * h];
        let mut h_aa = vec![0.0f64; out_w * h];
        let mut h_bb = vec![0.0f64; out_w * h];
        let mut h_ab = vec![0.0f64; out_w * h];

        h_a.par_chunks_mut(out_w)
            .zip(h_b.par_chunks_mut(out_w))
            .zip(h_aa.par_chunks_mut(out_w))
            .zip(h_bb.par_chunks_mut(out_w))
            .zip(h_ab.par_chunks_mut(out_w))
            .enumerate()
            .for_each(|(y, ((((ra_row, rb_row), raa_row), rbb_row), rab_row))| {
                let row_a = y * wa;
                let row_b = y * wb;
                for dx in 0..out_w {
                    let mut sa = 0.0f64;
                    let mut sb = 0.0f64;
                    let mut saa = 0.0f64;
                    let mut sbb = 0.0f64;
                    let mut sab = 0.0f64;
                    for k in 0..11 {
                        let kw = kern[k];
                        let x = dx + k;
                        let va = ra[(row_a + x) * 3 + ch] as f64;
                        let vb = rb[(row_b + x) * 3 + ch] as f64;
                        sa += kw * va;
                        sb += kw * vb;
                        saa += kw * va * va;
                        sbb += kw * vb * vb;
                        sab += kw * va * vb;
                    }
                    ra_row[dx] = sa;
                    rb_row[dx] = sb;
                    raa_row[dx] = saa;
                    rbb_row[dx] = sbb;
                    rab_row[dx] = sab;
                }
            });

        let (l_sum, cs_sum): (f64, f64) = (0..out_h)
            .into_par_iter()
            .map(|dy| {
                let mut rl = 0.0f64;
                let mut rcs = 0.0f64;
                for dx in 0..out_w {
                    let mut mu_a = 0.0f64;
                    let mut mu_b = 0.0f64;
                    let mut exx = 0.0f64;
                    let mut eyy = 0.0f64;
                    let mut exy = 0.0f64;
                    for k in 0..11 {
                        let kw = kern[k];
                        let idx = (dy + k) * out_w + dx;
                        mu_a += kw * h_a[idx];
                        mu_b += kw * h_b[idx];
                        exx += kw * h_aa[idx];
                        eyy += kw * h_bb[idx];
                        exy += kw * h_ab[idx];
                    }
                    let var_a = (exx - mu_a * mu_a).max(0.0);
                    let var_b = (eyy - mu_b * mu_b).max(0.0);
                    let cov = exy - mu_a * mu_b;
                    let l = ((2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1))
                        .clamp(0.0, 1.0);
                    let cs = ((2.0 * cov + C2) / (var_a + var_b + C2)).clamp(0.0, 1.0);
                    rl += l;
                    rcs += cs;
                }
                (rl, rcs)
            })
            .reduce(|| (0.0, 0.0), |acc, x| (acc.0 + x.0, acc.1 + x.1));

        l_total += l_sum / out_n;
        cs_total += cs_sum / out_n;
    }

    (l_total / 3.0, cs_total / 3.0)
}

fn compute_ms_ssim_rgb(a: &RgbImage, b: &RgbImage) -> f64 {
    const WEIGHTS: [f64; 3] = [0.45, 0.35, 0.20];
    let mut cur_a = a.clone();
    let mut cur_b = b.clone();
    let mut prod = 1.0f64;
    let mut last_l = 1.0f64;
    let mut used_w = 0.0f64;

    for (s, &w) in WEIGHTS.iter().enumerate() {
        let (l, cs) = compute_luminance_cs_rgb(&cur_a, &cur_b);
        prod *= cs.max(1e-9).powf(w);
        last_l = l;
        used_w += w;
        if s + 1 < WEIGHTS.len() {
            if cur_a.width() < 4 || cur_a.height() < 4 {
                break;
            }
            cur_a = downsample_2x_rgb(&cur_a);
            cur_b = downsample_2x_rgb(&cur_b);
        }
    }

    let last_w = WEIGHTS[WEIGHTS.len() - 1];
    let total = prod * last_l.max(1e-9).powf(last_w);
    if used_w > 0.0 && (used_w - 1.0).abs() > 1e-6 {
        total.powf(1.0 / (used_w + last_w)).clamp(0.0, 1.0)
    } else {
        total.clamp(0.0, 1.0)
    }
}

/// 计算两张 RGBA 图像的 3 尺度多尺度结构相似性（MS-SSIM，`0.0..=1.0`），
/// 兼顾不透明纯色模式与透明通道前景边缘感知，更贴近人眼对大块面与局部结构的感知。
pub fn compute_ms_ssim(a: &RgbaImage, b: &RgbaImage) -> f64 {
    if a.dimensions() != b.dimensions() || a.width() == 0 || a.height() == 0 {
        return 0.0;
    }
    let all_opaque = a.as_raw().chunks_exact(4).all(|p| p[3] == 255)
        && b.as_raw().chunks_exact(4).all(|p| p[3] == 255);
    let wa = composite_on_color(a, [255, 255, 255]);
    let wb = composite_on_color(b, [255, 255, 255]);
    let ms_white = compute_ms_ssim_rgb(&wa, &wb);
    if all_opaque {
        return ms_white;
    }
    let da = composite_on_color(a, [30, 36, 48]);
    let db = composite_on_color(b, [30, 36, 48]);
    let ms_dark = compute_ms_ssim_rgb(&da, &db);
    0.5 * (ms_white + ms_dark)
}

/// 基于 Sobel 梯度方向邻域连续性与结构张量相干度（低高频毛刺比）评估 RGBA 图像轮廓平滑度（`0.0..=1.0`）。
///
/// 平滑圆弧与连续直线轮廓趋近 `1.0`，锯齿台阶、多边形外刺角与孤立高频碎斑会显著拉低得分。
pub fn compute_contour_smoothness(img: &RgbaImage) -> f64 {
    let (w_u32, h_u32) = img.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    if w < 3 || h < 3 {
        return 1.0;
    }
    let raw = img.as_raw();
    const EDGE_THRESH: f32 = 16.0;

    // 1. 计算 RGBA 全通道最大 Sobel 梯度向量与幅值
    let grads: Vec<(f32, f32, f32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            (0..w).map(move |x| {
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    return (0.0f32, 0.0f32, 0.0f32);
                }
                let mut best_mag = 0.0f32;
                let mut best_gx = 0.0f32;
                let mut best_gy = 0.0f32;
                for ch in 0..4 {
                    let p = |px: usize, py: usize| -> f32 {
                        raw[(py * w + px) * 4 + ch] as f32
                    };
                    let gx = -p(x - 1, y - 1) + p(x + 1, y - 1)
                        - 2.0 * p(x - 1, y)
                        + 2.0 * p(x + 1, y)
                        - p(x - 1, y + 1)
                        + p(x + 1, y + 1);
                    let gy = -p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1)
                        + p(x - 1, y + 1)
                        + 2.0 * p(x, y + 1)
                        + p(x + 1, y + 1);
                    let mag = gx.hypot(gy) * 0.25;
                    if mag > best_mag {
                        best_mag = mag;
                        best_gx = gx * 0.25;
                        best_gy = gy * 0.25;
                    }
                }
                (best_gx, best_gy, best_mag)
            })
        })
        .collect();

    // 2. 沿所有有效轮廓像素统计 8 邻域梯度方向连续性 + 5×5 结构张量相干度（抑制高频锯齿毛刺）
    let (sum_score, smooth_cnt, edge_cnt): (f64, u64, u64) = (1..(h - 1))
        .into_par_iter()
        .map(|y| {
            let mut local_sum = 0.0f64;
            let mut local_smooth = 0u64;
            let mut local_cnt = 0u64;
            for x in 1..(w - 1) {
                let (gx, gy, mag) = grads[y * w + x];
                if mag < EDGE_THRESH {
                    continue;
                }
                local_cnt += 1;

                // 8 邻域 Sobel 方向轴向连续性 |cos(Δθ)|（兼容平滑细线双侧反向梯度）
                let mut nb_sum = 0.0f64;
                let mut nb_cnt = 0u32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (x as isize + dx) as usize;
                        let ny = (y as isize + dy) as usize;
                        let (ngx, ngy, nmag) = grads[ny * w + nx];
                        if nmag >= EDGE_THRESH {
                            let cos_abs = ((gx * ngx + gy * ngy) / (mag * nmag)).abs().min(1.0);
                            nb_sum += cos_abs as f64;
                            nb_cnt += 1;
                        }
                    }
                }
                let dir_cont = if nb_cnt == 0 {
                    0.0
                } else {
                    nb_sum / nb_cnt as f64
                };

                // 5×5 局部结构张量相干度 (λ1 - λ2) / (λ1 + λ2)：低高频毛刺比
                let mut jxx = 0.0f64;
                let mut jyy = 0.0f64;
                let mut jxy = 0.0f64;
                let y0 = y.saturating_sub(2);
                let y1 = (y + 2).min(h - 1);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(w - 1);
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let (sgx, sgy, smag) = grads[yy * w + xx];
                        if smag >= EDGE_THRESH * 0.5 {
                            let fgx = sgx as f64;
                            let fgy = sgy as f64;
                            jxx += fgx * fgx;
                            jyy += fgy * fgy;
                            jxy += fgx * fgy;
                        }
                    }
                }
                let trace = jxx + jyy;
                let coherence = if trace > 1e-6 {
                    (((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy).sqrt() / trace).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                let pixel_smooth = if nb_cnt == 0 {
                    0.0
                } else {
                    0.5 * dir_cont + 0.5 * coherence
                };
                local_sum += pixel_smooth;
                if pixel_smooth >= 0.80 {
                    local_smooth += 1;
                }
            }
            (local_sum, local_smooth, local_cnt)
        })
        .reduce(|| (0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    if edge_cnt == 0 {
        return 1.0;
    }
    let mean_cont = sum_score / edge_cnt as f64;
    let low_high_ratio = smooth_cnt as f64 / edge_cnt as f64;
    (0.65 * mean_cont + 0.35 * low_high_ratio).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{SHAPE_ELLIPSE, SHAPE_RECT};

    #[test]
    fn test_render_and_gif() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 500.0, 450.0, 300.0, 300.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 500.0, 450.0, 220.0, 220.0, 0, 50),
        ];
        let rgba = render_rgba(&stickers, None, 2);
        assert_eq!(rgba.dimensions(), (CANVAS_W, CANVAS_H));
        // 中心应为藏蓝与 50% 樱粉混色
        let px = rgba.get_pixel(500, 450).0;
        assert_eq!(px[3], 255);
        assert!(px[0] > 100 && px[2] > 120);

        let tmp_gif = std::env::temp_dir().join("zx_core_test_timelapse.gif");
        let stats = export_timelapse_gif(&stickers, &tmp_gif, TimelapseBg::DarkChecker, 4.0).unwrap();
        assert!(stats.frames >= 2);
        assert!(stats.file_bytes > 500);
        let _ = std::fs::remove_file(&tmp_gif);
    }

    #[test]
    fn test_eval_metrics_ssim_edge_f1_delta_e2000() {
        let mut a = RgbImage::from_pixel(64, 64, Rgb([238, 247, 242]));
        for y in 16..48 {
            for x in 16..48 {
                a.put_pixel(x, y, Rgb([20, 74, 116]));
            }
        }
        // 完全一致图像：SSIM = 1.0, EdgeF1 = 1.0, ΔE2000 = 0.0
        assert!((compute_ssim(&a, &a, None) - 1.0).abs() < 1e-6);
        assert!((compute_edge_f1(&a, &a, 2, None) - 1.0).abs() < 1e-6);
        assert_eq!(compute_mean_delta_e2000(&a, &a, None), 0.0);

        // 2px 水平平移图像：EdgeF1(tol=2) == 1.0，而 3px 垂直+水平平移在 tol=0 下 F1 极低
        let mut b_shift = RgbImage::from_pixel(64, 64, Rgb([238, 247, 242]));
        for y in 16..48 {
            for x in 18..50 {
                b_shift.put_pixel(x, y, Rgb([20, 74, 116]));
            }
        }
        let f1_tol2 = compute_edge_f1(&a, &b_shift, 2, None);
        assert!(f1_tol2 > 0.98, "f1_tol2={f1_tol2}");

        let mut b_far = RgbImage::from_pixel(64, 64, Rgb([238, 247, 242]));
        for y in 20..52 {
            for x in 20..52 {
                b_far.put_pixel(x, y, Rgb([20, 74, 116]));
            }
        }
        let f1_tol0 = compute_edge_f1(&a, &b_far, 0, None);
        assert!(f1_tol0 < 0.25, "f1_tol0={f1_tol0}");
        let ssim_shift = compute_ssim(&a, &b_shift, None);
        assert!(ssim_shift > 0.5 && ssim_shift < 0.99, "ssim_shift={ssim_shift}");

        // ROI 精确命中相同内部区域：SSIM == 1.0
        assert!((compute_ssim(&a, &b_shift, Some([20, 20, 44, 44])) - 1.0).abs() < 1e-6);

        // Mask 仅统计前景：背景改色但 mask 为 0，mean ΔE2000 应保持 0
        let mut c_bg = a.clone();
        for y in 0..64 {
            for x in 0..64 {
                if !(16..48).contains(&x) || !(16..48).contains(&y) {
                    c_bg.put_pixel(x, y, Rgb([31, 38, 35]));
                }
            }
        }
        let mut fg_mask = vec![0u8; 64 * 64];
        for y in 16..48 {
            for x in 16..48 {
                fg_mask[y * 64 + x] = 255;
            }
        }
        assert_eq!(compute_mean_delta_e2000(&a, &c_bg, Some(&fg_mask)), 0.0);
        assert!(compute_mean_delta_e2000(&a, &c_bg, None) > 10.0);
    }

    #[test]
    fn test_silhouette_iou_and_fg_coverage() {
        let mut a = solid_rgba(10, 10, [0, 0, 0, 0]);
        let mut b = solid_rgba(10, 10, [0, 0, 0, 0]);
        assert!((compute_silhouette_iou(&a, &b, 20) - 1.0).abs() < 1e-9);
        assert_eq!(compute_fg_coverage_pct(&a, 20), 0.0);

        for y in 0..5 {
            for x in 0..10 {
                a.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        for y in 2..7 {
            for x in 0..10 {
                b.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        // 交集 30 px，并集 70 px -> IoU = 3/7
        let iou = compute_silhouette_iou(&a, &b, 20);
        assert!((iou - (3.0 / 7.0)).abs() < 1e-6, "iou={iou}");
        assert!((compute_fg_coverage_pct(&a, 20) - 50.0).abs() < 1e-6);
    }

    #[test]
    fn test_ms_ssim_and_contour_smoothness() {
        // 1. 构造 128×128 平滑抗锯齿实心圆 vs 缺漏大块 vs 锯齿/高频碎斑轮廓
        let mut smooth_circle = solid_rgba(128, 128, [238, 247, 242, 255]);
        let mut missing_block = solid_rgba(128, 128, [238, 247, 242, 255]);
        let mut jagged_shape = solid_rgba(128, 128, [238, 247, 242, 255]);

        for y in 0..128i32 {
            for x in 0..128i32 {
                let dx = (x - 64) as f64;
                let dy = (y - 64) as f64;
                let dist = dx.hypot(dy);
                // 温和 1.5px 抗锯齿平滑圆
                let cov = ((44.0 - dist) / 1.5 + 0.5).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let mix = |c0: u8, c1: u8| -> u8 {
                        (c0 as f64 * (1.0 - cov) + c1 as f64 * cov).round() as u8
                    };
                    let px = Rgba([
                        mix(238, 20),
                        mix(247, 74),
                        mix(242, 116),
                        255,
                    ]);
                    smooth_circle.put_pixel(x as u32, y as u32, px);
                    // 漏掉右半大块色块
                    if x < 64 {
                        missing_block.put_pixel(x as u32, y as u32, px);
                    }
                }
                // 高频锯齿星状齿牙 + 孤立噪点
                let ang = dy.atan2(dx);
                let tooth = (ang * 24.0).sin() * 6.0;
                if dist <= 40.0 + tooth {
                    jagged_shape.put_pixel(x as u32, y as u32, Rgba([20, 74, 116, 255]));
                } else if (x % 9 == 0) && (y % 9 == 0) && dist > 48.0 {
                    jagged_shape.put_pixel(x as u32, y as u32, Rgba([31, 38, 35, 255]));
                }
            }
        }

        // MS-SSIM: 自比 == 1.0；漏掉大块色块显著低于完整图像；跨尺寸不匹配返回 0.0
        let ms_self = compute_ms_ssim(&smooth_circle, &smooth_circle);
        assert!((ms_self - 1.0).abs() < 1e-6, "ms_self={ms_self}");

        let ms_missing = compute_ms_ssim(&smooth_circle, &missing_block);
        assert!(ms_missing > 0.1 && ms_missing < 0.85, "ms_missing={ms_missing}");

        let small_img = solid_rgba(16, 16, [255, 255, 255, 255]);
        assert_eq!(compute_ms_ssim(&smooth_circle, &small_img), 0.0);

        // 透明通道区分测试：白前景 vs 全透明不应返回 1.0
        let mut trans_a = solid_rgba(64, 64, [0, 0, 0, 0]);
        for y in 16..48 {
            for x in 16..48 {
                trans_a.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        let trans_b = solid_rgba(64, 64, [0, 0, 0, 0]);
        let ms_trans = compute_ms_ssim(&trans_a, &trans_b);
        assert!(ms_trans < 0.80, "ms_trans={ms_trans}");

        // 轮廓平滑度：平滑圆显著高于锯齿+碎斑轮廓；空纯色画布返回 1.0
        let blank = solid_rgba(32, 32, [238, 247, 242, 255]);
        assert!((compute_contour_smoothness(&blank) - 1.0).abs() < 1e-6);

        let smooth_score = compute_contour_smoothness(&smooth_circle);
        let jagged_score = compute_contour_smoothness(&jagged_shape);
        assert!(
            smooth_score >= 0.88 && jagged_score <= 0.72 && smooth_score > jagged_score + 0.16,
            "smooth_score={smooth_score}, jagged_score={jagged_score}"
        );
    }

    #[test]
    fn test_compute_l1_mae_and_masked() {
        let a = solid_rgba(4, 4, [100, 150, 200, 255]);
        let mut b = solid_rgba(4, 4, [100, 150, 200, 255]);
        assert_eq!(compute_l1_mae(&a, &b), 0.0);
        assert_eq!(compute_l1_mae_masked(&a, &b, &[]), 0.0);
        assert_eq!(compute_l1_mae_masked(&a, &b, &[0; 16]), 0.0);

        // 仅修改右下角 4 个像素，每像素 RGB 各差 [3, 6, 9] -> 单像素 MAE = (3+6+9)/3 = 6.0
        for y in 2..4 {
            for x in 2..4 {
                b.put_pixel(x, y, Rgba([103, 144, 209, 255]));
            }
        }
        // 全图 16 像素中 4 像素 MAE=6.0 -> 全图 MAE = 6.0 * 4 / 16 = 1.5
        let full_mae = compute_l1_mae(&a, &b);
        assert!((full_mae - 1.5).abs() < 1e-9, "full_mae={full_mae}");

        // 掩膜仅覆盖左上角未改动区 -> 0.0
        let mut mask_clean = vec![0u8; 16];
        mask_clean[0] = 255;
        mask_clean[1] = 255;
        assert_eq!(compute_l1_mae_masked(&a, &b, &mask_clean), 0.0);

        // 掩膜覆盖右下角改动区 -> 6.0
        let mut mask_dirty = vec![0u8; 16];
        mask_dirty[2 * 4 + 2] = 1;
        mask_dirty[3 * 4 + 3] = 255;
        let masked_mae = compute_l1_mae_masked(&a, &b, &mask_dirty);
        assert!((masked_mae - 6.0).abs() < 1e-9, "masked_mae={masked_mae}");
    }
}

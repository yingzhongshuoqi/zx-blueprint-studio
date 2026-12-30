//! Rayon 并行 2× 超采样 RGBA 渲染器、白底/暗棋盘格预览、4× 五官对比图与逐层构建 8 秒解压 GIF 导出。

use crate::palette::{
    paster_id_to_rgb, shape_verts, Sticker, CANVAS_H, CANVAS_W, SHAPE_ELLIPSE,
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
}

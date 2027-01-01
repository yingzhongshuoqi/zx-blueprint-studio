//! 去刚性五官模板引导引擎（`face_artisan`）：
//!
//! 彻底移除“同心圆眼球 + 固定三角眼尾 + 72% 腮红/10×10 鼻点”刚性五官图章，
//! 改为基于像素残差与局部语义的 `FeatureRoi` 显著性引导与带非对称自动豁免的 `SymmetryPairHint`，
//! 由纯实色几何求解器在 ROI 内自底向顶真实拟合双眼、嘴唇、鼻尖与眉毛。

use crate::cel_compiler::CelDraft;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use zx_core::palette::{ColorSlot, SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W};

/// 纯 Rust 多尺度五官检测输出（不依赖任何 `.onnx` 模型）。
#[derive(Debug, Clone, Default)]
pub struct RustFaceParts {
    pub left_eye: Option<[u32; 4]>,
    pub right_eye: Option<[u32; 4]>,
    pub mouth_box: Option<[u32; 4]>,
    pub nose_pt: Option<[f32; 2]>,
    pub eye_tilt_deg: f32,
}

/// 判断给定眼间鼻梁横桥是否被连续暗色眼罩/蒙眼带覆盖（防止五条悟眼罩等触发假眼）。
pub(crate) fn is_dark_blindfold_bridge(
    canvas: &RgbaImage,
    fg_mask: &[u8],
    lcx: f32,
    lcy: f32,
    lw: f32,
    rcx: f32,
    rcy: f32,
    rw: f32,
) -> bool {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = canvas.as_raw();
    let bx0 = (lcx + lw * 0.35).clamp(0.0, cw as f32) as usize;
    let bx1 = (rcx - rw * 0.35).clamp(0.0, cw as f32) as usize;
    if bx1 <= bx0 + 6 {
        return false;
    }
    let mid_y = 0.5 * (lcy + rcy);
    let by0 = (mid_y - 7.0).clamp(0.0, ch as f32) as usize;
    let by1 = (mid_y + 7.0).clamp(0.0, ch as f32) as usize;
    if by1 <= by0 + 2 {
        return false;
    }
    let mut tot = 0usize;
    let mut dark = 0usize;
    for py in by0..by1 {
        for px in bx0..bx1 {
            let idx = py * cw + px;
            if fg_mask[idx] < 128 {
                continue;
            }
            tot += 1;
            let o = idx * 4;
            let r = raw[o] as f32;
            let g = raw[o + 1] as f32;
            let b = raw[o + 2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let chr = r.max(g).max(b) - r.min(g).min(b);
            if lum < 105.0 && chr < 34.0 {
                dark += 1;
            }
        }
    }
    tot >= 24 && dark * 100 >= tot * 42
}

/// 检测上半脸（含切分皮肤连通域上方紧邻区）是否被宽幅横向蒙眼暗带贯通（无明显眼白）。
pub(crate) fn has_full_face_blindfold_band(
    canvas: &RgbaImage,
    fg_mask: &[u8],
    face_box: [u32; 4],
) -> bool {
    let [x0, y0, x1, y1] = face_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    if bw < 24 || bh < 24 {
        return false;
    }
    let cw = CANVAS_W as usize;
    let raw = canvas.as_raw();
    let sx0 = x0 + bw / 5;
    let sx1 = x1 - bw / 5;
    // 若黑眼罩把人脸劈成上下两段，face_box 可能仅覆下半脸，因此向上扩展检查紧邻眼罩带
    let sy0 = y0.saturating_sub((bh * 22) / 100);
    let sy1 = y0 + (bh * 56) / 100;
    if sx1 <= sx0 + 10 || sy1 <= sy0 + 6 {
        return false;
    }
    let mut row_dark_wide = 0usize;
    let mut sclera_cnt = 0usize;
    for y in sy0..sy1 {
        let mut tot = 0usize;
        let mut dark = 0usize;
        for x in sx0..sx1 {
            let idx = (y as usize) * cw + (x as usize);
            if fg_mask[idx] < 128 {
                continue;
            }
            tot += 1;
            let o = idx * 4;
            let r = raw[o] as f32;
            let g = raw[o + 1] as f32;
            let b = raw[o + 2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let chr = r.max(g).max(b) - r.min(g).min(b);
            if lum < 92.0 && chr < 32.0 {
                dark += 1;
            } else if lum >= 215.0 && chr <= 24.0 && (r - b).abs() <= 18.0 {
                sclera_cnt += 1;
            }
        }
        if tot >= 12 && dark * 100 >= tot * 72 {
            row_dark_wide += 1;
        }
    }
    let min_band_rows = (bh / 6).max(6) as usize;
    row_dark_wide >= min_band_rows && sclera_cnt < 36
}

/// 在 `face_box` 内执行纯 Rust 多尺度五官检测：
/// - 强化倾斜人脸、浅色虹膜、高对比度眼窝与小脸比例（对称/单侧眼部检测）；
/// - 增设水平对称 + 局部垂直梯度嘴线扫描，稳健检出纯黑/深棕细弧微笑唇线；
/// - 严格拦截蒙眼带、无特征纯色剪影等幻觉场景。
pub fn detect_multiscale_face_parts_rust(
    canvas: &RgbaImage,
    fg_mask: &[u8],
    face_box: [u32; 4],
) -> RustFaceParts {
    let [x0, y0, x1, y1] = face_box;
    let bw = x1.saturating_sub(x0) as usize;
    let bh = y1.saturating_sub(y0) as usize;
    if bw < 32 || bh < 32 {
        return RustFaceParts::default();
    }

    if has_full_face_blindfold_band(canvas, fg_mask, face_box) {
        let mouth_box = detect_mouth_box_rust(canvas, fg_mask, face_box, None, None, 220.0);
        return RustFaceParts {
            left_eye: None,
            right_eye: None,
            mouth_box,
            nose_pt: None,
            eye_tilt_deg: 0.0,
        };
    }

    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = canvas.as_raw();

    // 1. 估计脸部肤色基准亮度（70% 分位）
    let mut fg_lums: Vec<f32> = Vec::with_capacity(bw * bh / 4);
    for y in (0..bh).step_by(2) {
        let gy = y0 as usize + y;
        for x in (0..bw).step_by(2) {
            let gx = x0 as usize + x;
            let idx = gy * cw + gx;
            if fg_mask[idx] >= 128 {
                let o = idx * 4;
                fg_lums.push(
                    0.299 * raw[o] as f32 + 0.587 * raw[o + 1] as f32 + 0.114 * raw[o + 2] as f32,
                );
            }
        }
    }
    fg_lums.sort_by(|a, b| a.total_cmp(b));
    let skin_lum = if fg_lums.len() > 20 {
        fg_lums[(fg_lums.len() * 7) / 10]
    } else {
        220.0
    };

    // 2. 构建多特征眼部响应图：暗瞳/睫毛 + 宽容浅色虹膜 + 眼窝局部垂直梯度
    let mut lum_buf = vec![skin_lum; bw * bh];
    let mut feat = vec![0.0f32; bw * bh];
    for y in 0..bh {
        let gy = y0 as usize + y;
        for x in 0..bw {
            let gx = x0 as usize + x;
            let idx = gy * cw + gx;
            if fg_mask[idx] >= 128 {
                let o = idx * 4;
                lum_buf[y * bw + x] =
                    0.299 * raw[o] as f32 + 0.587 * raw[o + 1] as f32 + 0.114 * raw[o + 2] as f32;
            }
        }
    }

    let v_step = ((bh as f32 * 0.035).round() as usize).clamp(2, 6);
    for y in 0..bh {
        let gy = y0 as usize + y;
        let ry = (y as f32 - bh as f32 * 0.44) / (bh as f32 * 0.44).max(1.0);
        let y_up = y.saturating_sub(v_step);
        let y_dn = (y + v_step).min(bh - 1);
        for x in 0..bw {
            let gx = x0 as usize + x;
            let gi = gy * cw + gx;
            if fg_mask[gi] < 128 {
                continue;
            }
            let rx = (x as f32 - bw as f32 * 0.50) / (bw as f32 * 0.46).max(1.0);
            let ell = (rx * rx + ry * ry).sqrt();
            let prior = ((1.14 - ell) / 0.34).clamp(0.0, 1.0);
            if prior <= 0.0 {
                continue;
            }

            let o = gi * 4;
            let r = raw[o] as f32;
            let g = raw[o + 1] as f32;
            let b = raw[o + 2] as f32;
            let lum = lum_buf[y * bw + x];
            let sat_px = r.max(g).max(b) - r.min(g).min(b);
            let sat = sat_px / 255.0;

            let dark = ((skin_lum - lum) / (skin_lum * 0.55).max(36.0)).clamp(0.0, 1.0);
            let is_warm_skin_like =
                lum >= 198.0 && r >= b + 6.0 && (r - g) <= 26.0 && sat_px <= 58.0;
            let is_blush_like =
                lum >= 176.0 && r > g + 8.0 && r > b + 14.0 && sat_px <= 68.0;
            let vivid_iris = if !is_warm_skin_like && !is_blush_like && lum < 222.0 {
                if (b - r >= 18.0)
                    || (g - r >= 16.0)
                    || (r - g >= 34.0 && r - b >= 32.0 && lum < 195.0)
                {
                    0.85
                } else if sat_px >= 28.0 && lum < 205.0 {
                    0.45
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let v_grad = ((lum_buf[y_up * bw + x] - lum)
                .abs()
                .max((lum_buf[y_dn * bw + x] - lum).abs())
                / 95.0)
                .clamp(0.0, 1.0);

            feat[y * bw + x] = (dark * 1.15 + sat * 0.55 + vivid_iris + v_grad * 0.45) * prior;
        }
    }

    // 3. 双尺度盒式平滑（兼顾小脸细眼与大眼虹膜）
    let box_smooth = |rad: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; bw * bh];
        let step = if rad >= 6 { 2 } else { 1 };
        for y in 0..bh {
            let yy0 = y.saturating_sub(rad);
            let yy1 = (y + rad).min(bh - 1);
            for x in 0..bw {
                let xx0 = x.saturating_sub(rad);
                let xx1 = (x + rad).min(bw - 1);
                let mut acc = 0.0f32;
                let mut cnt = 0usize;
                for yy in (yy0..=yy1).step_by(step) {
                    let row = yy * bw;
                    for xx in (xx0..=xx1).step_by(step) {
                        acc += feat[row + xx];
                        cnt += 1;
                    }
                }
                out[y * bw + x] = acc / cnt.max(1) as f32;
            }
        }
        out
    };

    let min_dim = bw.min(bh) as f32;
    let r_fine = ((min_dim * 0.032).round() as usize).clamp(2, 6);
    let r_med = ((min_dim * 0.062).round() as usize).clamp(4, 11);
    let sm_fine = box_smooth(r_fine);
    let sm_med = box_smooth(r_med);

    let mut eye_map = vec![0.0f32; bw * bh];
    let y_eye_min = (bh as f32 * 0.13) as usize;
    let y_eye_max = (bh as f32 * 0.66) as usize;
    let x_eye_min = (bw as f32 * 0.08) as usize;
    let x_eye_max = (bw as f32 * 0.92) as usize;
    for y in y_eye_min..y_eye_max.min(bh) {
        for x in x_eye_min..x_eye_max.min(bw) {
            let idx = y * bw + x;
            eye_map[idx] = 0.55 * sm_fine[idx] + 0.45 * sm_med[idx];
        }
    }

    // 4. 提取至多 8 个局部极大值候选，配对评估倾斜对称双眼或单侧眼
    let mut work_map = eye_map.clone();
    let peak_nms_r = ((bw as f32 * 0.17) as i32).max(16);
    let mut peaks: Vec<(usize, usize, f32)> = Vec::with_capacity(8);
    for _ in 0..8 {
        let mut best_v = 0.0f32;
        let mut bx = 0usize;
        let mut by = 0usize;
        for y in y_eye_min..y_eye_max.min(bh) {
            for x in x_eye_min..x_eye_max.min(bw) {
                let v = work_map[y * bw + x];
                if v > best_v {
                    best_v = v;
                    bx = x;
                    by = y;
                }
            }
        }
        if best_v < 0.13 {
            break;
        }
        peaks.push((bx, by, best_v));
        for y in 0..bh {
            let dy = y as i32 - by as i32;
            for x in 0..bw {
                let dx = x as i32 - bx as i32;
                if dx * dx + dy * dy <= peak_nms_r * peak_nms_r {
                    work_map[y * bw + x] = 0.0;
                }
            }
        }
    }

    let min_sep = (bw as f32 * 0.21).max(20.0);
    let max_sep = (bw as f32 * 0.78).max(min_sep + 10.0);
    let mut best_pair: Option<(usize, usize, f32)> = None;

    for i in 0..peaks.len() {
        for j in (i + 1)..peaks.len() {
            let (pi, pj) = if peaks[i].0 <= peaks[j].0 {
                (peaks[i], peaks[j])
            } else {
                (peaks[j], peaks[i])
            };
            let dx = pj.0 as f32 - pi.0 as f32;
            let dy = (pj.1 as f32 - pi.1 as f32).abs();
            let dist = dx.hypot(dy);
            if dist < min_sep || dist > max_sep {
                continue;
            }
            // 支持最大约 40° 的歪头倾角，且双眼中心需大致位于脸框水平中轴附近
            if dx < dy * 1.15 {
                continue;
            }
            let mid_x_rel = 0.5 * (pi.0 + pj.0) as f32 / bw as f32;
            if (mid_x_rel - 0.5).abs() > 0.18 {
                continue;
            }
            let l_gx = x0 as f32 + pi.0 as f32;
            let l_gy = y0 as f32 + pi.1 as f32;
            let r_gx = x0 as f32 + pj.0 as f32;
            let r_gy = y0 as f32 + pj.1 as f32;
            if is_dark_blindfold_bridge(
                canvas,
                fg_mask,
                l_gx,
                l_gy,
                (bw as f32 * 0.18).max(16.0),
                r_gx,
                r_gy,
                (bw as f32 * 0.18).max(16.0),
            ) {
                continue;
            }

            // 鼻梁中线皮肤支持加分，压制额头刘海伪峰
            let mid_lx = ((pi.0 + pj.0) / 2).clamp(0, bw - 1);
            let mid_ly = (((pi.1 + pj.1) / 2) + (bh / 14)).clamp(0, bh - 1);
            let mut skin_hits = 0usize;
            let mut skin_tot = 0usize;
            for yy in mid_ly.saturating_sub(6)..=(mid_ly + 6).min(bh - 1) {
                for xx in mid_lx.saturating_sub(6)..=(mid_lx + 6).min(bw - 1) {
                    let gi = (y0 as usize + yy) * cw + (x0 as usize + xx);
                    if fg_mask[gi] < 128 {
                        continue;
                    }
                    skin_tot += 1;
                    if lum_buf[yy * bw + xx] >= skin_lum - 36.0 {
                        skin_hits += 1;
                    }
                }
            }
            let bridge_skin_bonus = if skin_tot > 0 {
                0.75 + 0.45 * (skin_hits as f32 / skin_tot as f32)
            } else {
                0.85
            };
            let level_factor = 1.0 - 0.30 * (dy / dist.max(1.0));
            let sym_center = 1.0 - (0.5 * (pi.0 + pj.0) as f32 / bw as f32 - 0.5).abs() * 0.45;
            let ratio_s = pi.2.min(pj.2) / pi.2.max(pj.2).max(1e-4);
            let pair_score =
                (pi.2 + pj.2) * level_factor * sym_center * bridge_skin_bonus * (0.65 + 0.35 * ratio_s);
            if best_pair.map_or(true, |bp| pair_score > bp.2) {
                let (li, ri) = if peaks[i].0 <= peaks[j].0 {
                    (i, j)
                } else {
                    (j, i)
                };
                best_pair = Some((li, ri, pair_score));
            }
        }
    }

    // 紧致拟合单眼包围盒，避免框过大卷入额头刘海
    let make_tight_eye_box = |bx: usize, by: usize| -> [u32; 4] {
        let max_rx = ((bw as f32 * 0.145).round() as usize).clamp(14, 42);
        let max_ry = ((bh as f32 * 0.125).round() as usize).clamp(12, 36);
        let sx0 = bx.saturating_sub(max_rx);
        let sx1 = (bx + max_rx).min(bw - 1);
        let sy0 = by.saturating_sub(max_ry);
        let sy1 = (by + max_ry).min(bh - 1);
        let peak_f = feat[by * bw + bx].max(eye_map[by * bw + bx]);
        let thresh = (peak_f * 0.42).max(0.28);
        let (mut tx0, mut ty0, mut tx1, mut ty1) = (bx, by, bx, by);
        let mut active = 0usize;
        for yy in sy0..=sy1 {
            for xx in sx0..=sx1 {
                if feat[yy * bw + xx] >= thresh {
                    tx0 = tx0.min(xx);
                    ty0 = ty0.min(yy);
                    tx1 = tx1.max(xx);
                    ty1 = ty1.max(yy);
                    active += 1;
                }
            }
        }
        let min_rx = ((bw as f32 * 0.11).round() as u32).clamp(14, 30);
        let min_ry = ((bh as f32 * 0.10).round() as u32).clamp(12, 26);
        if active >= 12 {
            let pad_x = ((bw as f32 * 0.04).round() as u32).clamp(5, 14);
            let pad_y = ((bh as f32 * 0.04).round() as u32).clamp(5, 12);
            let gx0 = (x0 + tx0 as u32).saturating_sub(pad_x).max(x0);
            let gy0 = (y0 + ty0 as u32).saturating_sub(pad_y).max(y0);
            let gx1 = (x0 + tx1 as u32 + pad_x).min(x1);
            let gy1 = (y0 + ty1 as u32 + pad_y).min(y1);
            let cx = (gx0 + gx1) / 2;
            let cy = (gy0 + gy1) / 2;
            let rx = ((gx1 - gx0) / 2).clamp(min_rx, max_rx as u32);
            let ry = ((gy1 - gy0) / 2).clamp(min_ry, max_ry as u32);
            [
                cx.saturating_sub(rx).max(x0),
                cy.saturating_sub(ry).max(y0),
                (cx + rx).min(x1).min(cw as u32),
                (cy + ry).min(y1).min(ch as u32),
            ]
        } else {
            let gx = x0 + bx as u32;
            let gy = y0 + by as u32;
            let rx = ((bw as f32 * 0.15).round() as u32).clamp(16, 42);
            let ry = ((bh as f32 * 0.13).round() as u32).clamp(14, 36);
            [
                gx.saturating_sub(rx).max(x0),
                gy.saturating_sub(ry).max(y0),
                (gx + rx).min(x1).min(cw as u32),
                (gy + ry).min(y1).min(ch as u32),
            ]
        }
    };

    let (mut left_eye, mut right_eye) = if let Some((li, ri, _)) = best_pair {
        let mut lb = make_tight_eye_box(peaks[li].0, peaks[li].1);
        let mut rb = make_tight_eye_box(peaks[ri].0, peaks[ri].1);
        if lb[2] > rb[0] {
            let mid_x = (lb[0] + lb[2] + rb[0] + rb[2]) / 4;
            lb[2] = lb[2].min(mid_x);
            rb[0] = rb[0].max(mid_x);
        }
        (Some(lb), Some(rb))
    } else if let Some(&(bx, by, _bv)) = peaks.first().filter(|p| p.2 >= 0.18) {
        let eb = make_tight_eye_box(bx, by);
        if bx * 2 <= bw {
            (Some(eb), None)
        } else {
            (None, Some(eb))
        }
    } else {
        (None, None)
    };

    // 单侧检测若被对称阈值漏过但存在孤立侧眼也保留，否则确保不重叠
    if let (Some(lb), Some(rb)) = (left_eye, right_eye) {
        if lb[2] <= lb[0] + 4 || rb[2] <= rb[0] + 4 {
            left_eye = None;
            right_eye = None;
        }
    }

    let mut eye_tilt_deg = 0.0f32;
    let mut nose_pt = None;
    if let (Some(le), Some(re)) = (left_eye, right_eye) {
        let e1 = [0.5 * (le[0] + le[2]) as f32, 0.5 * (le[1] + le[3]) as f32];
        let e2 = [0.5 * (re[0] + re[2]) as f32, 0.5 * (re[1] + re[3]) as f32];
        let mid_x = 0.5 * (e1[0] + e2[0]);
        let mid_y = 0.5 * (e1[1] + e2[1]);
        let dx = e2[0] - e1[0];
        let dy = e2[1] - e1[1];
        let elen = dx.hypot(dy).max(16.0);
        eye_tilt_deg = dy.atan2(dx.abs().max(1.0)).to_degrees();
        let nx = -dy / elen;
        let ny = dx / elen;
        nose_pt = Some([mid_x + nx * elen * 0.28, mid_y + ny * elen * 0.28]);
    }

    let mouth_box = detect_mouth_box_rust(canvas, fg_mask, face_box, left_eye, right_eye, skin_lum);

    RustFaceParts {
        left_eye,
        right_eye,
        mouth_box,
        nose_pt,
        eye_tilt_deg,
    }
}

/// 水平对称 + 局部垂直梯度嘴线扫描：精准锁定纯黑/深棕细弧微笑唇线与彩唇，绝不误吸下巴外框。
fn detect_mouth_box_rust(
    canvas: &RgbaImage,
    fg_mask: &[u8],
    face_box: [u32; 4],
    left_eye: Option<[u32; 4]>,
    right_eye: Option<[u32; 4]>,
    skin_lum: f32,
) -> Option<[u32; 4]> {
    let [x0, y0, x1, y1] = face_box;
    let bw = x1.saturating_sub(x0) as f32;
    let bh = y1.saturating_sub(y0) as f32;
    if bw < 32.0 || bh < 32.0 {
        return None;
    }

    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = canvas.as_raw();

    let (ux, uy, nx, ny, base_mx, base_my, elen, has_eyes) =
        if let (Some(le), Some(re)) = (left_eye, right_eye) {
            let e1 = [0.5 * (le[0] + le[2]) as f32, 0.5 * (le[1] + le[3]) as f32];
            let e2 = [0.5 * (re[0] + re[2]) as f32, 0.5 * (re[1] + re[3]) as f32];
            let dx = e2[0] - e1[0];
            let dy = e2[1] - e1[1];
            let elen = dx.hypot(dy).max(16.0);
            let ux = dx / elen;
            let uy = dy / elen;
            let nx = -uy;
            let ny = ux;
            (ux, uy, nx, ny, 0.5 * (e1[0] + e2[0]), 0.5 * (e1[1] + e2[1]), elen, true)
        } else {
            (
                1.0,
                0.0,
                0.0,
                1.0,
                0.5 * (x0 + x1) as f32,
                y0 as f32 + bh * 0.42,
                bw * 0.42,
                false,
            )
        };

    let sample_px = |px: f32, py: f32| -> Option<(f32, f32, f32, f32)> {
        let ix = px.round() as i32;
        let iy = py.round() as i32;
        if ix < 0 || ix >= cw as i32 || iy < 0 || iy >= ch as i32 {
            return None;
        }
        let idx = (iy as usize) * cw + (ix as usize);
        if fg_mask[idx] < 128 {
            return None;
        }
        let o = idx * 4;
        let r = raw[o] as f32;
        let g = raw[o + 1] as f32;
        let b = raw[o + 2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        Some((lum, r, g, b))
    };

    let half_mw = ((bw * 0.12).round() as i32).clamp(8, 28);
    let t_min = if has_eyes { elen * 0.36 } else { bh * 0.14 };
    let t_max = if has_eyes { elen * 1.02 } else { bh * 0.44 };
    let t_pref = if has_eyes { elen * 0.60 } else { bh * 0.30 };
    let u_max = (bw * 0.16).clamp(8.0, 28.0);
    let step_t = (elen * 0.04).clamp(1.5, 3.5);
    let step_u = (bw * 0.025).clamp(1.5, 3.0);

    let mut best_score = 0.0f32;
    let mut best_pos: Option<(f32, f32)> = None;

    let mut t = t_min;
    while t <= t_max {
        let mut u = -u_max;
        while u <= u_max {
            let cx = base_mx + ux * u + nx * t;
            let cy = base_my + uy * u + ny * t;
            if cx < x0 as f32 + bw * 0.18
                || cx > x1 as f32 - bw * 0.18
                || cy < y0 as f32 + bh * 0.48
                || cy > y1 as f32 - (bh * 0.09).max(8.0)
            {
                u += step_u;
                continue;
            }

            // 下巴/脸颊皮肤上下护栏：嘴线上下方必须存在连续皮肤，绝不吸附到下巴轮廓外线
            let mut above_tot = 0usize;
            let mut above_skin = 0usize;
            let mut below_tot = 0usize;
            let mut below_skin = 0usize;
            for s in (-half_mw..=half_mw).step_by(3) {
                let sf = s as f32;
                for &dn in &[4.0f32, 7.0] {
                    if let Some((lum, _, _, _)) = sample_px(cx + ux * sf - nx * dn, cy + uy * sf - ny * dn) {
                        above_tot += 1;
                        if lum >= skin_lum - 38.0 {
                            above_skin += 1;
                        }
                    }
                    if let Some((lum, _, _, _)) = sample_px(cx + ux * sf + nx * dn, cy + uy * sf + ny * dn) {
                        below_tot += 1;
                        if lum >= skin_lum - 38.0 {
                            below_skin += 1;
                        }
                    }
                }
            }
            if above_tot < 4
                || below_tot < 4
                || above_skin * 100 < above_tot * 55
                || below_skin * 100 < below_tot * 55
            {
                u += step_u;
                continue;
            }

            // 沿嘴线方向测量局部垂直梯度（支持 ±2px 微笑弧度）及水平对称性
            let mut col_resp = Vec::with_capacity((half_mw * 2 + 1) as usize);
            for s in -half_mw..=half_mw {
                let sf = s as f32;
                let bx = cx + ux * sf;
                let by = cy + uy * sf;
                let mut c_lum_min = skin_lum;
                let mut lip_red_max = 0.0f32;
                for dv in -2i32..=2 {
                    let dvf = dv as f32;
                    if let Some((lum, r, g, b)) = sample_px(bx + nx * dvf, by + ny * dvf) {
                        if lum < c_lum_min {
                            c_lum_min = lum;
                        }
                        let lr = ((r - g).max(0.0) * 0.6 + (r - b).max(0.0) * 0.4).min(80.0);
                        if lr > lip_red_max {
                            lip_red_max = lr;
                        }
                    }
                }
                let up_lum = sample_px(bx - nx * 3.5, by - ny * 3.5)
                    .map(|v| v.0)
                    .unwrap_or(skin_lum);
                let dn_lum = sample_px(bx + nx * 3.5, by + ny * 3.5)
                    .map(|v| v.0)
                    .unwrap_or(skin_lum);
                let v_grad = (0.5 * (up_lum + dn_lum) - c_lum_min).max(0.0);
                let dark_c = (skin_lum - c_lum_min).max(0.0);
                let resp = (v_grad * 0.85 + dark_c * 0.45 + lip_red_max * 0.55).clamp(0.0, 220.0);
                col_resp.push(resp);
            }

            let mid_idx = half_mw as usize;
            let mut sym_sum = 0.0f32;
            let mut center_hits = 0usize;
            for k in 1..=mid_idx {
                let l_r = col_resp[mid_idx - k];
                let r_r = col_resp[mid_idx + k];
                sym_sum += l_r.min(r_r);
                if k <= (mid_idx / 2).max(3) && l_r.min(r_r) >= 14.0 {
                    center_hits += 1;
                }
            }
            let sym_mean = sym_sum / (mid_idx.max(1) as f32);
            let c_center = col_resp[mid_idx];
            let prior = (-((t - t_pref) / (elen * 0.36).max(14.0)).powi(2)).exp()
                * (1.0 - 0.35 * (u.abs() / u_max.max(1.0)));
            let score = (sym_mean * 1.15 + c_center * 0.35) * prior;
            if center_hits >= 2 && score > best_score {
                best_score = score;
                best_pos = Some((cx, cy));
            }

            u += step_u;
        }
        t += step_t;
    }

    let mrx = ((bw * 0.17) as u32).clamp(20, 52);
    let mry = ((bh * 0.13) as u32).clamp(16, 36);

    if let Some((mx_f, my_f)) = best_pos.filter(|_| best_score >= 12.0) {
        let mx = mx_f.clamp(x0 as f32, x1 as f32) as u32;
        let my = my_f.clamp(y0 as f32, y1 as f32) as u32;
        return Some([
            mx.saturating_sub(mrx).max(x0),
            my.saturating_sub(mry).max(y0),
            (mx + mrx).min(x1),
            (my + mry).min(y1),
        ]);
    }

    // 仅当检测到双眼时提供几何先验兜底；若无眼且无明显嘴线，严禁凭空捏造假嘴框
    if has_eyes {
        let exp_mx = (base_mx + nx * elen * 0.52).clamp(x0 as f32, x1 as f32) as u32;
        let exp_my = (base_my + ny * elen * 0.52).clamp(y0 as f32, y1 as f32) as u32;
        Some([
            exp_mx.saturating_sub(mrx).max(x0),
            exp_my.saturating_sub(mry).max(y0),
            (exp_mx + mrx).min(x1),
            (exp_my + mry).min(y1),
        ])
    } else {
        None
    }
}

/// 单张带完整语义元数据的画师矢量贴纸（保留接口兼容）。
#[derive(Debug, Clone)]
pub struct ArtisanSticker {
    pub sticker: Sticker,
    pub meta: SemanticLayerMeta,
}

/// 数据驱动五官/局部细节显著性引导区域（`1280×960` 画布坐标）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureRoi {
    pub name: String,        // "left_eye" | "right_eye" | "mouth" | "nose" | "face"
    pub bbox: [u32; 4],      // 1280x960 画布坐标 [x0, y0, x1, y1]
    pub weight_mul: f32,     // 显著性权重倍率 (4.0..=110.0)
    pub min_prim_px: f64,    // >= 10.0
    pub max_prim_px: f64,    // 24.0..=80.0
    pub budget_hint: usize,
    pub angularity: f32,
}

/// 对称部件配对提示（置信度 `< 0.65` 时下游自动豁免对称约束）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymmetryPairHint {
    pub left_bbox: [u32; 4],
    pub right_bbox: [u32; 4],
    pub axis_x: f32,
    pub tilt_deg: f32,
    pub confidence: f32,
}

/// 五官引导产物：
/// - `under_glaze` / `eyes_and_brows` / `brows_over_hair` 保留字段兼容，默认返回空 `Vec`；
/// - `feature_rois` 与 `symmetry_hints` 驱动纯实色像素级五官拟合。
#[derive(Debug, Clone, Default)]
pub struct FaceVectorBundle {
    pub under_glaze: Vec<ArtisanSticker>,
    pub eyes_and_brows: Vec<ArtisanSticker>,
    pub brows_over_hair: Vec<ArtisanSticker>,
    pub feature_rois: Vec<FeatureRoi>,
    pub symmetry_hints: Vec<SymmetryPairHint>,
}

/// 计算给定包围盒内各赛璐璐区域的面积加权平均 `angularity ∈ [0.0, 1.0]`。
fn estimate_roi_angularity(draft: &CelDraft, bbox: [u32; 4], fallback: f32) -> f32 {
    let [bx0, by0, bx1, by1] = bbox;
    let mut w_sum = 0.0f64;
    let mut a_sum = 0.0f64;
    for reg in &draft.regions {
        if reg.is_bg_band {
            continue;
        }
        let ix0 = bx0.max(reg.bbox[0]);
        let iy0 = by0.max(reg.bbox[1]);
        let ix1 = bx1.min(reg.bbox[2]);
        let iy1 = by1.min(reg.bbox[3]);
        if ix1 > ix0 && iy1 > iy0 {
            let inter_area = ((ix1 - ix0) as f64) * ((iy1 - iy0) as f64);
            let w = inter_area.min(reg.area as f64);
            w_sum += w;
            a_sum += w * (reg.angularity as f64);
        }
    }
    if w_sum > 1.0 {
        (a_sum / w_sum).clamp(0.0, 1.0) as f32
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

/// 估计脸部基础肤色亮度分位数，用于单眼暗部/虹膜活性像素对比。
fn estimate_skin_luminance(draft: &CelDraft, face_box: [u32; 4]) -> f32 {
    let [fx0, fy0, fx1, fy1] = face_box;
    let mut lums = Vec::new();
    for y in (fy0..fy1).step_by(3) {
        for x in (fx0..fx1).step_by(3) {
            if draft.fg_mask[(y * CANVAS_W + x) as usize] >= 128 {
                let p = draft.canvas_rgba.get_pixel(x, y).0;
                lums.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
            }
        }
    }
    if lums.len() < 12 {
        return 225.0;
    }
    lums.sort_by(|a, b| a.total_cmp(b));
    lums[(lums.len() * 7) / 10]
}

/// 统计眼部 ROI 内有效五官特征像素数（深色睫毛/瞳孔、线条或高饱和虹膜）。
fn count_eye_feature_pixels(draft: &CelDraft, eye_box: [u32; 4], skin_lum: f32) -> usize {
    let [x0, y0, x1, y1] = eye_box;
    let mut cnt = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            if draft.lineart_mask[idx] >= 90 {
                cnt += 1;
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let sat = p[0].max(p[1]).max(p[2]) as f32 - p[0].min(p[1]).min(p[2]) as f32;
            if lum < (skin_lum - 32.0).max(95.0) || (sat >= 62.0 && lum < 200.0) {
                cnt += 1;
            }
        }
    }
    cnt
}

/// 统计脸部上半区左右两侧被头发/头饰遮挡的比例 `(occ_left, occ_right)`。
fn compute_hair_occlusion_asymmetry(
    draft: &CelDraft,
    face_box: [u32; 4],
    axis_x: f32,
) -> (f32, f32) {
    let [fx0, fy0, fx1, fy1] = face_box;
    let uy1 = fy0 + ((fy1.saturating_sub(fy0)) * 65) / 100;
    let mut l_tot = 0usize;
    let mut l_occ = 0usize;
    let mut r_tot = 0usize;
    let mut r_occ = 0usize;

    for y in (fy0..uy1).step_by(2) {
        let row = (y as usize) * (CANVAS_W as usize);
        for x in (fx0..fx1).step_by(2) {
            let idx = row + (x as usize);
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            let lbl = draft.label_map[idx];
            let is_hair_or_hat = if lbl >= 0 {
                matches!(
                    draft.regions[lbl as usize].slot,
                    ColorSlot::HairBase | ColorSlot::HairShadow | ColorSlot::OutfitMain
                )
            } else {
                false
            };
            if (x as f32) < axis_x {
                l_tot += 1;
                if is_hair_or_hat {
                    l_occ += 1;
                }
            } else {
                r_tot += 1;
                if is_hair_or_hat {
                    r_occ += 1;
                }
            }
        }
    }

    let ol = l_occ as f32 / l_tot.max(1) as f32;
    let or = r_occ as f32 / r_tot.max(1) as f32;
    (ol, or)
}

/// 计算左右脸颊在对称轴与倾角下的图像镜像相关度 ∈ `[0.0, 1.0]`。
fn compute_face_mirror_similarity(
    draft: &CelDraft,
    face_box: [u32; 4],
    axis_x: f32,
    axis_y: f32,
    tilt_deg: f32,
) -> f32 {
    let [fx0, fy0, fx1, fy1] = face_box;
    let rad = tilt_deg.to_radians();
    // 对称法线方向（沿双眼连线方向）
    let nx = rad.cos();
    let ny = rad.sin();
    let mut diff_sum = 0.0f64;
    let mut cnt = 0usize;

    for y in (fy0..fy1).step_by(3) {
        for x in (fx0..fx1).step_by(3) {
            let dx = x as f32 - axis_x;
            let dy = y as f32 - axis_y;
            let signed_d = dx * nx + dy * ny;
            if signed_d >= -2.0 {
                continue;
            }
            let mx = (x as f32 - 2.0 * signed_d * nx).round() as i32;
            let my = (y as f32 - 2.0 * signed_d * ny).round() as i32;
            if mx < fx0 as i32 || mx >= fx1 as i32 || my < fy0 as i32 || my >= fy1 as i32 {
                continue;
            }
            let i0 = (y as usize) * (CANVAS_W as usize) + (x as usize);
            let i1 = (my as usize) * (CANVAS_W as usize) + (mx as usize);
            if draft.fg_mask[i0] < 128 || draft.fg_mask[i1] < 128 {
                continue;
            }
            let p0 = draft.canvas_rgba.get_pixel(x, y).0;
            let p1 = draft.canvas_rgba.get_pixel(mx as u32, my as u32).0;
            let d = ((p0[0] as f64 - p1[0] as f64).abs()
                + (p0[1] as f64 - p1[1] as f64).abs()
                + (p0[2] as f64 - p1[2] as f64).abs())
                / (3.0 * 255.0);
            diff_sum += d;
            cnt += 1;
        }
    }

    if cnt < 16 {
        return 0.0;
    }
    let mean_diff = (diff_sum / cnt as f64) as f32;
    (1.0 - mean_diff * 2.5).clamp(0.0, 1.0)
}

/// 检测眼部 ROI 内是否存在明确瞳孔深核或高对比白色眼高光点。
fn inspect_eye_pupil_or_highlight(draft: &CelDraft, eye_box: [u32; 4], skin_lum: f32) -> (bool, bool) {
    let [x0, y0, x1, y1] = eye_box;
    let mut dark_pupil_px = 0usize;
    let mut glint_px = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let sat = p[0].max(p[1]).max(p[2]) as f32 - p[0].min(p[1]).min(p[2]) as f32;
            if lum <= (skin_lum - 85.0).clamp(55.0, 125.0) {
                dark_pupil_px += 1;
            } else if lum >= 225.0 && sat <= 24.0 && x >= x0 + 3 && x + 3 < x1 && y >= y0 + 3 && y + 3 < y1 {
                // 检查紧邻像素是否存在暗色虹膜包围，确认属于眼中高光而非背景/额头白肌
                let mut dark_nbr = 0usize;
                for &(dx, dy) in &[(-3i32, 0), (3, 0), (0, -3), (0, 3)] {
                    let nx = (x as i32 + dx) as u32;
                    let ny = (y as i32 + dy) as u32;
                    let np = draft.canvas_rgba.get_pixel(nx, ny).0;
                    let nlum = 0.299 * np[0] as f32 + 0.587 * np[1] as f32 + 0.114 * np[2] as f32;
                    if nlum + 45.0 < lum {
                        dark_nbr += 1;
                    }
                }
                if dark_nbr >= 2 {
                    glint_px += 1;
                }
            }
        }
    }
    (dark_pupil_px >= 12, glint_px >= 3)
}

/// 检测嘴部 ROI 内唇峰/细微笑唇线的有效特征像素。
fn has_sharp_lip_or_smile(draft: &CelDraft, mouth_box: [u32; 4], skin_lum: f32) -> bool {
    let [x0, y0, x1, y1] = mouth_box;
    let mut hits = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            if draft.lineart_mask[idx] >= 90 {
                hits += 1;
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            let rosy = p[0] as f32 - p[1] as f32 >= 18.0 && p[0] as f32 - p[2] as f32 >= 20.0;
            if lum <= skin_lum - 24.0 || rosy {
                hits += 1;
            }
        }
    }
    hits >= 14
}

/// 检测面颊两侧是否存在明显粉嫩腮红区域。
fn has_cheek_blush(draft: &CelDraft, face_box: [u32; 4]) -> bool {
    let [fx0, fy0, fx1, fy1] = face_box;
    let bw = fx1.saturating_sub(fx0);
    let bh = fy1.saturating_sub(fy0);
    let cy0 = fy0 + (bh * 46) / 100;
    let cy1 = fy0 + (bh * 78) / 100;
    let cx0 = fx0 + (bw * 12) / 100;
    let cx1 = fx1 - (bw * 12) / 100;
    let mut blush_px = 0usize;
    for y in (cy0..cy1).step_by(2) {
        for x in (cx0..cx1).step_by(2) {
            let idx = (y * CANVAS_W + x) as usize;
            if draft.fg_mask[idx] < 128 {
                continue;
            }
            let p = draft.canvas_rgba.get_pixel(x, y).0;
            let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            if lum >= 170.0 && p[0] >= 195 && p[0] as i32 - p[1] as i32 >= 16 && p[0] as i32 - p[2] as i32 >= 18 {
                blush_px += 1;
            }
        }
    }
    blush_px >= 18
}

/// 生成数据驱动五官显著性 ROI 与带置信度豁免的对称引导（彻底替代刚性模板）。
pub fn build_face_guidance(draft: &CelDraft) -> FaceVectorBundle {
    let mut bundle = FaceVectorBundle::default();
    let Some(face) = draft.face.as_ref() else {
        return bundle;
    };

    let [fx0, fy0, fx1, fy1] = face.face_box;
    let fw = (fx1.saturating_sub(fx0)).max(1) as f32;
    let fh = (fy1.saturating_sub(fy0)).max(1) as f32;
    let face_frac = (fw * fh) / ((CANVAS_W as f32) * (CANVAS_H as f32));
    // 小比例五官（如折纸风约占画布 1/8 或更小）自动获得更高的显著性权重倾斜与更紧凑的图元尺寸上限
    let scale_boost = (0.06 / face_frac.max(0.004)).sqrt().clamp(0.85, 1.45);
    let skin_lum = estimate_skin_luminance(draft, face.face_box);
    let blush_present = has_cheek_blush(draft, face.face_box);

    // 1. 脸部总 ROI（含脸颊腮红区域保护，权重 16..=28×）
    let face_ang = estimate_roi_angularity(draft, face.face_box, 0.30);
    let face_base_wt = if blush_present { 23.0 } else { 20.0 };
    bundle.feature_rois.push(FeatureRoi {
        name: "face".to_string(),
        bbox: face.face_box,
        weight_mul: (face_base_wt * scale_boost).clamp(16.0, 28.0),
        min_prim_px: 12.0,
        max_prim_px: (fw as f64 * 0.45).clamp(24.0, 80.0),
        budget_hint: if face_frac < 0.04 { 18 } else { 14 },
        angularity: face_ang,
    });

    // 2. 双眼 ROI（含瞳孔与眼高光加权，保持 <= 110.0，允许 10px 最小图元进入纯实色像素级拟合）
    for (name, opt_box) in [("left_eye", face.left_eye), ("right_eye", face.right_eye)] {
        if let Some(eb) = opt_box {
            let ew = eb[2].saturating_sub(eb[0]).max(1) as f64;
            let eh = eb[3].saturating_sub(eb[1]).max(1) as f64;
            let ang = estimate_roi_angularity(draft, eb, face_ang * 0.7);
            let (has_pupil, has_glint) = inspect_eye_pupil_or_highlight(draft, eb, skin_lum);
            let eye_bonus = if has_pupil && has_glint {
                12.0
            } else if has_pupil || has_glint {
                6.0
            } else {
                0.0
            };
            bundle.feature_rois.push(FeatureRoi {
                name: name.to_string(),
                bbox: eb,
                weight_mul: (76.0 * scale_boost + eye_bonus).clamp(60.0, 110.0),
                min_prim_px: 10.0,
                max_prim_px: (ew.max(eh) * 0.85).clamp(24.0, 80.0),
                budget_hint: if face_frac < 0.04 { 12 } else { 10 },
                angularity: ang,
            });
        }
    }

    // 3. 嘴部 ROI（含唇峰/细微笑唇线加权，倍率 45..=78×）
    if let Some(mb) = face.mouth_box {
        let mw = mb[2].saturating_sub(mb[0]).max(1) as f64;
        let mh = mb[3].saturating_sub(mb[1]).max(1) as f64;
        let ang = estimate_roi_angularity(draft, mb, face_ang * 0.65);
        let lip_bonus = if has_sharp_lip_or_smile(draft, mb, skin_lum) { 8.0 } else { 0.0 };
        bundle.feature_rois.push(FeatureRoi {
            name: "mouth".to_string(),
            bbox: mb,
            weight_mul: (52.0 * scale_boost + lip_bonus).clamp(45.0, 78.0),
            min_prim_px: 10.0,
            max_prim_px: (mw.max(mh) * 0.75).clamp(24.0, 64.0),
            budget_hint: 6,
            angularity: ang,
        });
    }

    // 4. 鼻部 ROI（轮廓线保护权重 16..=28×）
    if let Some([nx, ny]) = face.nose_pt {
        let nr = (fw * 0.08).clamp(10.0, 26.0);
        let nb = [
            (nx - nr).max(fx0 as f32).clamp(0.0, (CANVAS_W - 2) as f32) as u32,
            (ny - nr).max(fy0 as f32).clamp(0.0, (CANVAS_H - 2) as f32) as u32,
            (nx + nr).min(fx1 as f32).clamp(2.0, CANVAS_W as f32) as u32,
            (ny + nr).min(fy1 as f32).clamp(2.0, CANVAS_H as f32) as u32,
        ];
        if nb[2] > nb[0] + 4 && nb[3] > nb[1] + 4 {
            let ang = estimate_roi_angularity(draft, nb, face_ang);
            bundle.feature_rois.push(FeatureRoi {
                name: "nose".to_string(),
                bbox: nb,
                weight_mul: (22.0 * scale_boost).clamp(16.0, 28.0),
                min_prim_px: 10.0,
                max_prim_px: 28.0,
                budget_hint: 2,
                angularity: ang,
            });
        }
    }

    // 5. 对称性检测与非对称自动豁免规则：
    //    满足以下任一条件时置信度强制压低至 < 0.65，豁免对称约束：
    //    ① 侧脸/三七分脸（|mid_eye_x - nose_x| > 0.14 * face_w）
    //    ② 眨眼/闭眼单侧差异（左右眼有效特征面积偏离 > 0.45 或缺失一侧）
    //    ③ 前发强烈单侧遮挡（遮挡率差 > 0.35）
    //    ④ 图像镜像相关性 confidence < 0.65
    let face_cx = 0.5 * (fx0 + fx1) as f32;
    match (face.left_eye, face.right_eye) {
        (Some(le), Some(re)) => {
            let lcx = 0.5 * (le[0] + le[2]) as f32;
            let lcy = 0.5 * (le[1] + le[3]) as f32;
            let rcx = 0.5 * (re[0] + re[2]) as f32;
            let rcy = 0.5 * (re[1] + re[3]) as f32;
            let axis_x = 0.5 * (lcx + rcx);
            let axis_y = 0.5 * (lcy + rcy);

            let mut conf = compute_face_mirror_similarity(
                draft,
                face.face_box,
                axis_x,
                axis_y,
                face.eye_tilt_deg,
            );

            // ① 侧脸/三七分脸豁免
            if let Some([nx, _]) = face.nose_pt {
                if (axis_x - nx).abs() > 0.14 * fw {
                    conf = conf.min(0.35);
                }
            }
            let margin_l = (lcx - fx0 as f32).max(0.0);
            let margin_r = (fx1 as f32 - rcx).max(0.0);
            if (margin_l - margin_r).abs() > 0.24 * fw {
                conf = conf.min(0.45);
            }

            // ② 眨眼/单眼闭合/大小眼差异豁免
            let area_l = count_eye_feature_pixels(draft, le, skin_lum);
            let area_r = count_eye_feature_pixels(draft, re, skin_lum);
            let feat_diff = if area_l.max(area_r) == 0 {
                0.0
            } else {
                (area_l as f32 - area_r as f32).abs() / area_l.max(area_r) as f32
            };
            let bbox_l = (le[2].saturating_sub(le[0]) * le[3].saturating_sub(le[1])) as f32;
            let bbox_r = (re[2].saturating_sub(re[0]) * re[3].saturating_sub(re[1])) as f32;
            let bbox_diff = if bbox_l.max(bbox_r) <= 1.0 {
                0.0
            } else {
                (bbox_l - bbox_r).abs() / bbox_l.max(bbox_r)
            };
            if feat_diff > 0.45 || bbox_diff > 0.45 {
                conf = conf.min(0.38);
            }

            // ③ 前发强烈单侧遮挡豁免
            let (occ_l, occ_r) = compute_hair_occlusion_asymmetry(draft, face.face_box, axis_x);
            if (occ_l - occ_r).abs() > 0.35 {
                conf = conf.min(0.40);
            }

            bundle.symmetry_hints.push(SymmetryPairHint {
                left_bbox: le,
                right_bbox: re,
                axis_x,
                tilt_deg: face.eye_tilt_deg,
                confidence: conf.clamp(0.0, 1.0),
            });
        }
        (Some(le), None) => {
            // 仅检出单侧眼：自动豁免对称约束 (confidence = 0.0)
            let mw = le[2].saturating_sub(le[0]);
            let rx0 = (2.0 * face_cx - le[2] as f32).clamp(0.0, (CANVAS_W - mw.max(2)) as f32) as u32;
            let re_mir = [rx0, le[1], (rx0 + mw).min(CANVAS_W), le[3]];
            bundle.symmetry_hints.push(SymmetryPairHint {
                left_bbox: le,
                right_bbox: re_mir,
                axis_x: face_cx,
                tilt_deg: face.eye_tilt_deg,
                confidence: 0.0,
            });
        }
        (None, Some(re)) => {
            let mw = re[2].saturating_sub(re[0]);
            let lx0 = (2.0 * face_cx - re[2] as f32).clamp(0.0, (CANVAS_W - mw.max(2)) as f32) as u32;
            let le_mir = [lx0, re[1], (lx0 + mw).min(CANVAS_W), re[3]];
            bundle.symmetry_hints.push(SymmetryPairHint {
                left_bbox: le_mir,
                right_bbox: re,
                axis_x: face_cx,
                tilt_deg: face.eye_tilt_deg,
                confidence: 0.0,
            });
        }
        (None, None) => {}
    }

    bundle
}

/// 保留原函数签名并内部委托给 `build_face_guidance`，默认不再发射刚性五官图章。
pub fn generate_face_vectors(draft: &CelDraft) -> FaceVectorBundle {
    build_face_guidance(draft)
}

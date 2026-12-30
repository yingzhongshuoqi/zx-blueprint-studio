//! Stage 2 语义 Z 轴分层、五官锚点探测与「你盖我、我盖你」`M_free` 遮挡免抠规划。
//!
//! 优先调用 DirectML `HRNet` 动漫五官模型（已下载时），未下载则使用纯 Rust 动漫肤色聚类
//! + 脸部对比能量峰值探测（兼容歪头、折纸风、赛璐璐特写与写实肖像）。
//! 随后通过 T-junction 轮廓包含关系 + 语义 Z 阶 DAG 拓扑排序，生成严格前后顺序 `Z1..Z9`
//! 及每层三态掩码 `(M_in, M_free, M_out)`。

use crate::cel_compiler::CelDraft;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use zx_core::palette::{ColorSlot, SemanticGroup, CANVAS_H, CANVAS_W};

/// 人脸与五官空间锚点（1280×960 画布坐标）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceFeatures {
    pub face_box: [u32; 4],
    pub left_eye: Option<[u32; 4]>,
    pub right_eye: Option<[u32; 4]>,
    pub mouth_box: Option<[u32; 4]>,
    pub nose_pt: Option<[f32; 2]>,
    pub eye_tilt_deg: f32,
    pub source: String,
}

/// 区域在 Z 轴规划中的条目。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPlan {
    pub region_id: usize,
    pub group: SemanticGroup,
    pub z_tier: u8,
    pub z_order: usize,
    pub has_dark_border: bool,
}

/// 完整语义 Z 轴分层计划。
#[derive(Debug, Clone)]
pub struct DepthPlan {
    pub ordered: Vec<LayerPlan>,
    pub region_z_rank: Vec<usize>,
}

/// 局部三态掩码（位于区域外扩包围盒内）：
/// - `0` = `M_out`（禁止溢出区：透明背景或可见的下层）
/// - `1` = `M_in`（必须覆盖的目标色面）
/// - `2` = `M_free`（上方已被更高不透明层盖住，溢色零惩罚！）
#[derive(Debug, Clone)]
pub struct TriMask {
    pub x0: u32,
    pub y0: u32,
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
    pub m_in_count: usize,
}

impl DepthPlan {
    /// 为指定 `region_id` 构建局部三态掩码 `(M_in, M_free, M_out)`。
    pub fn build_tri_mask(&self, draft: &CelDraft, region_id: usize, pad: u32) -> TriMask {
        let reg = &draft.regions[region_id];
        let z_rank = self.region_z_rank[region_id];
        let x0 = reg.bbox[0].saturating_sub(pad);
        let y0 = reg.bbox[1].saturating_sub(pad);
        let x1 = (reg.bbox[2] + pad).min(CANVAS_W);
        let y1 = (reg.bbox[3] + pad).min(CANVAS_H);
        let w = (x1 - x0) as usize;
        let h = (y1 - y0) as usize;
        let mut data = vec![0u8; w * h];
        let mut m_in_count = 0usize;

        for sy in 0..h {
            let gy = (y0 as usize + sy) * (CANVAS_W as usize);
            for sx in 0..w {
                let gx = x0 as usize + sx;
                let lbl = draft.label_map[gy + gx];
                if lbl < 0 {
                    data[sy * w + sx] = 0; // M_out (bg)
                } else if lbl as usize == region_id {
                    data[sy * w + sx] = 1; // M_in
                    m_in_count += 1;
                } else {
                    let other_rank = self.region_z_rank[lbl as usize];
                    if other_rank > z_rank {
                        data[sy * w + sx] = 2; // M_free (covered by higher opaque layer!)
                    } else {
                        data[sy * w + sx] = 0; // M_out (visible lower layer)
                    }
                }
            }
        }

        TriMask {
            x0,
            y0,
            w,
            h,
            data,
            m_in_count,
        }
    }

    /// 光滑矢量模式专用三态掩码：将紧贴目标色块的细暗线稿像素视为 `M_free = 2`（免抠），
    /// 配合底层的同形放大粗描边自然合体出 100% 均匀顺滑、零 1px 缝隙的动漫粗描边！
    pub fn build_tri_mask_smooth(&self, draft: &CelDraft, region_id: usize, pad: u32) -> TriMask {
        let mut tm = self.build_tri_mask(draft, region_id, pad);
        for sy in 0..tm.h {
            let gy = (tm.y0 as usize + sy) * (CANVAS_W as usize);
            let row = sy * tm.w;
            for sx in 0..tm.w {
                if tm.data[row + sx] != 0 {
                    continue;
                }
                let gx = tm.x0 as usize + sx;
                let lbl = draft.label_map[gy + gx];
                if lbl >= 0 {
                    let other = &draft.regions[lbl as usize];
                    if other.is_lineart && other.area < 85_000 {
                        // 仅当距目标色块 2px 内时作为 M_free，避免填色无限吞掉大片深色块
                        let mut near_in = false;
                        'chk: for dy in -2i32..=2 {
                            let ny = sy as i32 + dy;
                            if ny < 0 || ny >= tm.h as i32 { continue; }
                            let nrow = (ny as usize) * tm.w;
                            for dx in -2i32..=2 {
                                let nx = sx as i32 + dx;
                                if nx >= 0 && nx < tm.w as i32 && tm.data[nrow + nx as usize] == 1 {
                                    near_in = true;
                                    break 'chk;
                                }
                            }
                        }
                        if near_in {
                            tm.data[row + sx] = 2;
                        }
                    }
                }
            }
        }
        tm
    }
}

/// 探测动漫/写实人物人脸、双眼与嘴鼻位置（优先 DirectML HRNet，安全回退纯 Rust 检测器）。
pub fn detect_face_features(
    canvas: &RgbaImage,
    fg_mask: &[u8],
    fg_bbox: [u32; 4],
    onnx_landmarks_model: Option<&Path>,
) -> Option<FaceFeatures> {
    // 1. 若用户下载了 HRNet 五官关键点 ONNX 模型（显式传入或自动探测 models/），优先调用 DirectML 推理
    let auto_lm = if onnx_landmarks_model.is_none()
        && (fg_bbox[2].saturating_sub(fg_bbox[0])).min(fg_bbox[3].saturating_sub(fg_bbox[1])) >= 160
    {
        crate::matting::find_default_landmarks_model()
    } else {
        None
    };
    let eff_lm_model = onnx_landmarks_model.or(auto_lm.as_deref());
    if let Some(model_path) = eff_lm_model {
        if let Ok(lm) = zx_ai::directml::run_face_landmarks_onnx(canvas, model_path) {
            let fg_w = (fg_bbox[2].saturating_sub(fg_bbox[0])).max(1) as f32;
            let fg_h = (fg_bbox[3].saturating_sub(fg_bbox[1])).max(1) as f32;
            let eye_dx = lm.right_eye.x - lm.left_eye.x;
            let eye_dy = (lm.right_eye.y - lm.left_eye.y).abs();
            let eyes_sane = lm.confidence >= 0.35
                && eye_dx >= 22.0
                && eye_dx <= fg_w * 0.75
                && eye_dy <= eye_dx * 0.65
                && lm.left_eye.x >= fg_bbox[0] as f32
                && lm.right_eye.x <= fg_bbox[2] as f32
                && lm.left_eye.y >= fg_bbox[1] as f32
                && lm.mouth_center.y > lm.left_eye.y.min(lm.right_eye.y) + 10.0
                && lm.mouth_center.y <= fg_bbox[3] as f32;
            if eyes_sane {
                let [x0, y0, x1, y1] = lm.face_box;
                let bw = (x1 - x0).max(eye_dx * 1.8).max(48.0);
                let bh = (y1 - y0).max(eye_dx * 1.6).max(48.0);
                let mid_ex = 0.5 * (lm.left_eye.x + lm.right_eye.x);
                let pad_box = |b: [f32; 4], px: f32, py: f32, lo_x: f32, hi_x: f32| -> Option<[u32; 4]> {
                    if b[2] > b[0] + 6.0 && b[3] > b[1] + 6.0 {
                        Some([
                            (b[0] - px).max(lo_x).clamp(0.0, CANVAS_W as f32 - 2.0) as u32,
                            (b[1] - py).clamp(0.0, CANVAS_H as f32 - 2.0) as u32,
                            (b[2] + px).min(hi_x).clamp(2.0, CANVAS_W as f32) as u32,
                            (b[3] + py).clamp(2.0, CANVAS_H as f32) as u32,
                        ])
                    } else {
                        None
                    }
                };
                let ex_r = (eye_dx * 0.38).clamp(22.0, bw * 0.28);
                let ey_r = (eye_dx * 0.34).clamp(18.0, bh * 0.26);
                let mk_box = |cx: f32, cy: f32, rx: f32, ry: f32, clamp_lo_x: f32, clamp_hi_x: f32| -> [u32; 4] {
                    [
                        (cx - rx).max(clamp_lo_x).clamp(0.0, CANVAS_W as f32 - 2.0) as u32,
                        (cy - ry).clamp(0.0, CANVAS_H as f32 - 2.0) as u32,
                        (cx + rx).min(clamp_hi_x).clamp(2.0, CANVAS_W as f32) as u32,
                        (cy + ry).clamp(2.0, CANVAS_H as f32) as u32,
                    ]
                };
                let le_box = pad_box(lm.left_eye_box, (eye_dx * 0.14).max(10.0), (eye_dx * 0.14).max(10.0), 0.0, mid_ex)
                    .unwrap_or_else(|| mk_box(lm.left_eye.x, lm.left_eye.y, ex_r, ey_r, 0.0, mid_ex));
                let re_box = pad_box(lm.right_eye_box, (eye_dx * 0.14).max(10.0), (eye_dx * 0.14).max(10.0), mid_ex, CANVAS_W as f32)
                    .unwrap_or_else(|| mk_box(lm.right_eye.x, lm.right_eye.y, ex_r, ey_r, mid_ex, CANVAS_W as f32));
                let m_box = pad_box(lm.mouth_box, (eye_dx * 0.08).max(8.0), (eye_dx * 0.08).max(8.0), 0.0, CANVAS_W as f32)
                    .unwrap_or_else(|| {
                        mk_box(
                            lm.mouth_center.x,
                            lm.mouth_center.y,
                            (eye_dx * 0.28).max(24.0),
                            (eye_dx * 0.22).max(20.0),
                            0.0,
                            CANVAS_W as f32,
                        )
                    });
                let dx = lm.right_eye.x - lm.left_eye.x;
                let dy = lm.right_eye.y - lm.left_eye.y;
                let tilt = dy.atan2(dx.abs().max(1.0)).to_degrees();
                let fx0 = (x0.min(le_box[0] as f32 - 12.0)).clamp(0.0, CANVAS_W as f32 - 2.0) as u32;
                let fy0 = (y0.min(le_box[1].min(re_box[1]) as f32 - 20.0)).clamp(0.0, CANVAS_H as f32 - 2.0) as u32;
                let fx1 = (x1.max(re_box[2] as f32 + 12.0)).clamp(2.0, CANVAS_W as f32) as u32;
                let fy1 = (y1.max(m_box[3] as f32 + 18.0)).clamp(2.0, CANVAS_H as f32) as u32;
                let _ = fg_h;
                return Some(FaceFeatures {
                    face_box: [fx0, fy0, fx1, fy1],
                    left_eye: Some(le_box),
                    right_eye: Some(re_box),
                    mouth_box: Some(m_box),
                    nose_pt: Some([lm.nose.x, lm.nose.y]),
                    eye_tilt_deg: tilt,
                    source: "hrnet_onnx".to_string(),
                });
            }
        }
    }

    // 2. 纯 Rust 通用动漫/写实肤色聚类 + 五官对比验证（1/2 降采样加速，零硬编码坐标）
    let sw = (CANVAS_W / 2) as usize;
    let sh = (CANVAS_H / 2) as usize;
    let [fx0, fy0, fx1, fy1] = fg_bbox;
    let fw = (fx1.saturating_sub(fx0)).max(1) as f32;
    let fh = (fy1.saturating_sub(fy0)).max(1) as f32;
    let y_upper = (fy0 as f32 + fh * 0.74) * 0.5;

    let mut skin = vec![false; sw * sh];
    let mut gray_s = vec![0.0f32; sw * sh];
    let mut fg_area_s = 0usize;

    for sy in 0..sh {
        let gy = sy * 2;
        for sx in 0..sw {
            let gx = sx * 2;
            let gi = gy * (CANVAS_W as usize) + gx;
            if fg_mask[gi] < 128 {
                continue;
            }
            fg_area_s += 1;
            let p = canvas.get_pixel(gx as u32, gy as u32).0;
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            gray_s[sy * sw + sx] = lum;
            if (sy as f32) > y_upper {
                continue;
            }
            let sat = r.max(g).max(b) - r.min(g).min(b);
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            // 宽容覆盖白皙动漫粉肌（含极浅白粉肌）与自然写实肤色
            let anime_skin = lum >= 150.0
                && lum <= 252.0
                && r >= b + 4.0
                && r >= g - 5.0
                && sat >= 5.0
                && sat <= 88.0
                && cr >= 128.5
                && cr <= 166.0
                && cb >= 98.0
                && cb <= 131.0;
            let human_skin = lum >= 75.0
                && lum <= 235.0
                && r > g
                && g > b
                && r - b >= 14.0
                && cr >= 133.0
                && cr <= 173.0
                && cb >= 77.0
                && cb <= 127.0;
            if anime_skin || human_skin {
                skin[sy * sw + sx] = true;
            }
        }
    }

    // 形态学闭运算（半径 6 像素 @ 640×480）桥接眼睛/眉毛/鼻影
    let mut dil = vec![false; sw * sh];
    let rad = 6i32;
    for y in 0..sh {
        for x in 0..sw {
            let mut hit = false;
            let x0 = (x as i32 - rad).max(0) as usize;
            let x1 = (x as i32 + rad).min(sw as i32 - 1) as usize;
            for xx in x0..=x1 {
                if skin[y * sw + xx] {
                    hit = true;
                    break;
                }
            }
            dil[y * sw + x] = hit;
        }
    }
    let mut closed = vec![false; sw * sh];
    for y in 0..sh {
        let y0 = (y as i32 - rad).max(0) as usize;
        let y1 = (y as i32 + rad).min(sh as i32 - 1) as usize;
        for x in 0..sw {
            let mut hit = false;
            for yy in y0..=y1 {
                if dil[yy * sw + x] {
                    hit = true;
                    break;
                }
            }
            closed[y * sw + x] = hit;
        }
    }

    // 连通域寻找最佳人脸候选
    let mut vis = vec![false; sw * sh];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(2048);
    let mut best_score = -1.0f32;
    let mut best_face: Option<[u32; 4]> = None;

    for i in 0..(sw * sh) {
        if !closed[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut area = 0usize;
        let mut sx0 = sw;
        let mut sy0 = sh;
        let mut sx1 = 0usize;
        let mut sy1 = 0usize;
        let mut sum_y = 0.0f64;
        let mut comp_pts: Vec<(usize, usize)> = Vec::with_capacity(1024);

        while let Some(c) = q.pop_front() {
            area += 1;
            let x = c % sw;
            let y = c / sw;
            comp_pts.push((x, y));
            if x < sx0 { sx0 = x; }
            if y < sy0 { sy0 = y; }
            if x + 1 > sx1 { sx1 = x + 1; }
            if y + 1 > sy1 { sy1 = y + 1; }
            sum_y += y as f64;
            for nb in [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < sw { Some(c + 1) } else { None },
                if y > 0 { Some(c - sw) } else { None },
                if y + 1 < sh { Some(c + sw) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if closed[nb] && !vis[nb] {
                    vis[nb] = true;
                    q.push_back(nb);
                }
            }
        }

        // 若脸部连通域向下延伸至脖颈/胸口（如猫耳白发图），按行宽收缩精准在下巴处截断，绝不把脖子混入 face_box！
        if sy1 > sy0 + 40 {
            let h_c = sy1 - sy0;
            let mut row_w = vec![0usize; h_c];
            for &(_, y) in &comp_pts {
                row_w[y - sy0] += 1;
            }
            let peak_end = (h_c * 62) / 100;
            let mut max_w = 0usize;
            let mut peak_y = 0usize;
            for ry in 0..peak_end.max(1) {
                if row_w[ry] > max_w {
                    max_w = row_w[ry];
                    peak_y = ry;
                }
            }
            if max_w >= 28 {
                let neck_thresh = (max_w * 42) / 100;
                for ry in (peak_y + 12)..h_c {
                    if row_w[ry] <= neck_thresh {
                        sy1 = (sy0 + ry + 4).min(sy1);
                        break;
                    }
                }
            }
        }

        let area_frac = area as f32 / fg_area_s.max(1) as f32;
        if !(0.0025..=0.40).contains(&area_frac) {
            continue;
        }
        let bw = sx1 - sx0;
        let bh = sy1 - sy0;
        if bw < 22 || bh < 22 {
            continue;
        }
        let aspect = bw as f32 / bh.max(1) as f32;
        if !(0.45..=2.3).contains(&aspect) {
            continue;
        }
        let cy_full = (sum_y / area as f64) as f32 * 2.0;
        let rel_cy = (cy_full - fy0 as f32) / fh;
        let pos_score = (-((rel_cy - 0.40) / 0.26).powi(2)).exp();

        // 检查扩展框内是否存在暗瞳孔/睫毛高对比特征（过滤纯色手掌/手臂）
        let ex0 = sx0.saturating_sub((bw as f32 * 0.12) as usize);
        let ey0 = sy0.saturating_sub((bh as f32 * 0.24) as usize);
        let ex1 = (sx1 + (bw as f32 * 0.12) as usize).min(sw);
        let ey1 = (sy1 + (bh as f32 * 0.08) as usize).min(sh);
        let mut dark_cnt = 0usize;
        let mut edge_sum = 0.0f32;
        let mut total_p = 0usize;
        for y in ey0..ey1 {
            for x in ex0..ex1 {
                let idx = y * sw + x;
                total_p += 1;
                if gray_s[idx] > 1.0 && gray_s[idx] < 118.0 {
                    dark_cnt += 1;
                }
                if x + 1 < ex1 && y + 1 < ey1 {
                    let g = (gray_s[idx] - gray_s[idx + 1]).abs()
                        + (gray_s[idx] - gray_s[idx + sw]).abs();
                    edge_sum += g;
                }
            }
        }
        let dark_frac = dark_cnt as f32 / total_p.max(1) as f32;
        let mean_edge = (edge_sum / total_p.max(1) as f32) / 120.0;
        let contrast = mean_edge * 2.0 + (dark_frac * 2.5).min(0.40);
        if contrast < 0.12 {
            continue;
        }
        let fill_ratio = area as f32 / (bw * bh).max(1) as f32;
        let score = (area as f32).sqrt() * pos_score * (0.4 + contrast) * (0.5 + fill_ratio);
        if score > best_score {
            best_score = score;
            best_face = Some([
                (ex0 * 2) as u32,
                (ey0 * 2) as u32,
                ((ex1 * 2) as u32).min(CANVAS_W),
                ((ey1 * 2) as u32).min(CANVAS_H),
            ]);
        }
    }

    let face_box = best_face?;
    let [x0, y0, x1, y1] = face_box;
    let bw = (x1 - x0) as usize;
    let bh = (y1 - y0) as usize;
    if bw < 32 || bh < 32 {
        return None;
    }

    // 3. 在脸框内部精准定位双眼与嘴/鼻焦点（沿双眼法线支持歪头！）
    let mut fg_lums: Vec<f32> = Vec::with_capacity(bw * bh / 4);
    let mut feat = vec![0.0f32; bw * bh];
    for y in (0..bh).step_by(2) {
        for x in (0..bw).step_by(2) {
            let gx = x0 as usize + x;
            let gy = y0 as usize + y;
            if fg_mask[gy * CANVAS_W as usize + gx] >= 128 {
                let p = canvas.get_pixel(gx as u32, gy as u32).0;
                fg_lums.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
            }
        }
    }
    fg_lums.sort_by(|a, b| a.total_cmp(b));
    let skin_lum = if fg_lums.len() > 20 {
        fg_lums[(fg_lums.len() * 7) / 10]
    } else {
        220.0
    };

    for y in 0..bh {
        let gy = y0 as usize + y;
        let ry = (y as f32 - bh as f32 * 0.5) / (bh as f32 * 0.44).max(1.0);
        for x in 0..bw {
            let gx = x0 as usize + x;
            if fg_mask[gy * CANVAS_W as usize + gx] < 128 {
                continue;
            }
            let rx = (x as f32 - bw as f32 * 0.5) / (bw as f32 * 0.44).max(1.0);
            let ell = (rx * rx + ry * ry).sqrt();
            let prior = ((1.10 - ell) / 0.35).clamp(0.0, 1.0);
            if prior <= 0.0 {
                continue;
            }
            let p = canvas.get_pixel(gx as u32, gy as u32).0;
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let dark = ((skin_lum - lum) / (skin_lum * 0.58).max(40.0)).clamp(0.0, 1.0);
            let sat = (r.max(g).max(b) - r.min(g).min(b)) / 255.0;
            // 同时高亮鲜艳红瞳/蓝瞳与深色睫毛，排除眼下柔和浅粉腮红（lum > 175 && sat < 0.28）
            let vivid_iris = if (r - g >= 44.0 && r - b >= 40.0 && lum < 195.0)
                || (b - r >= 28.0 && lum < 185.0)
            {
                0.75
            } else {
                0.0
            };
            feat[y * bw + x] = (dark * 1.25 + sat * 0.65 + vivid_iris) * prior;
        }
    }

    // 盒式平滑特征能量图
    let krad = ((bw.min(bh) as f32 * 0.06).round() as usize).clamp(4, 14);
    let mut sm = vec![0.0f32; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let mut acc = 0.0f32;
            let mut cnt = 0usize;
            let yy0 = y.saturating_sub(krad);
            let yy1 = (y + krad).min(bh - 1);
            let xx0 = x.saturating_sub(krad);
            let xx1 = (x + krad).min(bw - 1);
            for yy in (yy0..=yy1).step_by(2) {
                for xx in (xx0..=xx1).step_by(2) {
                    acc += feat[yy * bw + xx];
                    cnt += 1;
                }
            }
            sm[y * bw + x] = acc / cnt.max(1) as f32;
        }
    }

    // NMS 找最多 2 个眼部主峰（位于脸部中上部 16%..64%，且第二只眼相对第一只眼倾斜角不超过 42°，严防误检衣领/下巴！）
    let mut eye_map = sm.clone();
    for y in 0..bh {
        if y < (bh as f32 * 0.16) as usize || y > (bh as f32 * 0.64) as usize {
            for x in 0..bw {
                eye_map[y * bw + x] = 0.0;
            }
        }
    }
    let min_sep = ((bw as f32 * 0.24) as i32).max(24);
    let eye_rx = ((bw as f32 * 0.21) as u32).max(24);
    let eye_ry = ((bh as f32 * 0.18) as u32).max(20);
    let mut eye_boxes: Vec<[u32; 4]> = Vec::new();
    let mut first_eye_local: Option<(usize, usize)> = None;

    for _ in 0..2 {
        let mut best_v = 0.0f32;
        let mut bx = 0usize;
        let mut by = 0usize;
        for y in 0..bh {
            for x in 0..bw {
                let v = eye_map[y * bw + x];
                if v <= best_v {
                    continue;
                }
                if let Some((fx, fy)) = first_eye_local {
                    let dx = (x as f32 - fx as f32).abs();
                    let dy = (y as f32 - fy as f32).abs();
                    if dx < dy * 1.18 {
                        continue;
                    }
                }
                best_v = v;
                bx = x;
                by = y;
            }
        }
        if best_v < 0.14 {
            break;
        }
        if first_eye_local.is_none() {
            first_eye_local = Some((bx, by));
        }
        let gx = x0 + bx as u32;
        let gy = y0 + by as u32;
        eye_boxes.push([
            gx.saturating_sub(eye_rx).max(x0),
            gy.saturating_sub(eye_ry).max(y0),
            (gx + eye_rx).min(x1),
            (gy + eye_ry).min(y1),
        ]);
        for y in 0..bh {
            let dy = y as i32 - by as i32;
            for x in 0..bw {
                let dx = x as i32 - bx as i32;
                if dx * dx + dy * dy <= min_sep * min_sep {
                    eye_map[y * bw + x] = 0.0;
                }
            }
        }
    }

    eye_boxes.sort_by_key(|b| b[0] + b[2]);
    // 防止双眼包围盒在中线互相重叠串色
    if eye_boxes.len() == 2 && eye_boxes[0][2] > eye_boxes[1][0] {
        let mid_x = (eye_boxes[0][0] + eye_boxes[0][2] + eye_boxes[1][0] + eye_boxes[1][2]) / 4;
        eye_boxes[0][2] = eye_boxes[0][2].min(mid_x);
        eye_boxes[1][0] = eye_boxes[1][0].max(mid_x);
    }
    let left_eye = eye_boxes.first().copied();
    let right_eye = eye_boxes.get(1).copied();

    // 嘴/鼻区域定位（沿双眼连线法线向下，完美适配歪头）
    let mut eye_tilt_deg = 0.0f32;
    let mut nose_pt = None;
    let mouth_box;

    if let (Some(le), Some(re)) = (left_eye, right_eye) {
        let e1 = [0.5 * (le[0] + le[2]) as f32, 0.5 * (le[1] + le[3]) as f32];
        let e2 = [0.5 * (re[0] + re[2]) as f32, 0.5 * (re[1] + re[3]) as f32];
        let mid_x = 0.5 * (e1[0] + e2[0]);
        let mid_y = 0.5 * (e1[1] + e2[1]);
        let dx = e2[0] - e1[0];
        let dy = e2[1] - e1[1];
        let elen = dx.hypot(dy).max(16.0);
        eye_tilt_deg = dy.atan2(dx.abs().max(1.0)).to_degrees();
        // 向下法向量 (-dy/L, dx/L)
        let nx = -dy / elen;
        let ny = dx / elen;
        nose_pt = Some([mid_x + nx * elen * 0.28, mid_y + ny * elen * 0.28]);

        let exp_mx = mid_x + nx * elen * 0.48;
        let exp_my = mid_y + ny * elen * 0.48;
        let mrx = ((bw as f32 * 0.19) as u32).max(26);
        let mry = ((bh as f32 * 0.22) as u32).max(26);
        let mx = exp_mx.clamp(x0 as f32, x1 as f32) as u32;
        let my = exp_my.clamp(y0 as f32, y1 as f32) as u32;
        mouth_box = Some([
            mx.saturating_sub(mrx).max(x0),
            my.saturating_sub(mry).max(y0),
            (mx + mrx).min(x1),
            (my + mry).min(y1),
        ]);
    } else {
        let mx = (x0 + x1) / 2;
        let my = y0 + ((bh as f32) * 0.72) as u32;
        let mrx = ((bw as f32 * 0.17) as u32).max(22);
        let mry = ((bh as f32 * 0.14) as u32).max(16);
        mouth_box = Some([
            mx.saturating_sub(mrx).max(x0),
            my.saturating_sub(mry).max(y0),
            (mx + mrx).min(x1),
            (my + mry).min(y1),
        ]);
    }

    let _ = fw;
    Some(FaceFeatures {
        face_box,
        left_eye,
        right_eye,
        mouth_box,
        nose_pt,
        eye_tilt_deg,
        source: "rust_anime_detector".to_string(),
    })
}

/// 规划全部赛璐璐色块的严格语义 Z 轴前后顺序（DAG 拓扑排序 + T-junction 包含关系）。
pub fn plan_depth_order(draft: &CelDraft) -> DepthPlan {
    let n_reg = draft.regions.len();
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;

    // 1. 统计区域边界邻接长度、背景接触边长 & 是否被暗线稿包围
    let mut adj: Vec<HashMap<usize, usize>> = vec![HashMap::new(); n_reg];
    let mut perim = vec![0usize; n_reg];
    let mut bg_touch_px = vec![0usize; n_reg];
    let mut dark_border_px = vec![0usize; n_reg];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let r = draft.label_map[idx];
            if r < 0 {
                continue;
            }
            let ru = r as usize;
            let mut is_edge = false;
            for nb_idx in [
                if x + 1 < w { Some(idx + 1) } else { None },
                if y + 1 < h { Some(idx + w) } else { None },
                if x > 0 { Some(idx - 1) } else { None },
                if y > 0 { Some(idx - w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                let nr = draft.label_map[nb_idx];
                if nr != r {
                    is_edge = true;
                    if nr < 0 {
                        bg_touch_px[ru] += 1;
                    } else {
                        let nru = nr as usize;
                        *adj[ru].entry(nru).or_insert(0) += 1;
                        if draft.regions[nru].is_lineart || draft.lineart_mask[nb_idx] >= 110 {
                            dark_border_px[ru] += 1;
                            // 跨越 4~7px 粗描边探测真实包围邻居（使带粗黑边的卡比/小樱/Q版芙宁娜也能 100% 精准识别包含层级！）
                            let dx = (nb_idx % w) as i32 - x as i32;
                            let dy = (nb_idx / w) as i32 - y as i32;
                            for step in [4i32, 7] {
                                let bx = x as i32 + dx * step;
                                let by = y as i32 + dy * step;
                                if bx >= 0 && bx < w as i32 && by >= 0 && by < h as i32 {
                                    let br = draft.label_map[(by as usize) * w + (bx as usize)];
                                    if br >= 0 && br != r && !draft.regions[br as usize].is_lineart {
                                        *adj[ru].entry(br as usize).or_insert(0) += 1;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if is_edge {
                perim[ru] += 1;
            }
        }
    }

    // 预识别海报超大纯色底 ID（供判定背景接触型自带白色模切环！）
    let poster_bg_id: Option<usize> = if draft.bg_mode == crate::matting::BgMode::Keep {
        draft
            .regions
            .iter()
            .enumerate()
            .filter(|(_, reg)| {
                let touches = (reg.bbox[0] <= draft.fg_bbox[0] + 3) as u8
                    + (reg.bbox[1] <= draft.fg_bbox[1] + 3) as u8
                    + (reg.bbox[2] + 3 >= draft.fg_bbox[2]) as u8
                    + (reg.bbox[3] + 3 >= draft.fg_bbox[3]) as u8;
                !reg.is_lineart && reg.area >= 140_000 && touches >= 2
            })
            .max_by_key(|(_, reg)| reg.area)
            .map(|(i, _)| i)
    } else {
        None
    };

    // 2. 分配语义 Z 阶 (Z0 背景底 -> Z1..Z8 前景层次)
    let mut z_tiers = vec![2u8; n_reg];
    let mut groups = vec![SemanticGroup::Outfit; n_reg];
    let fbox = draft.face.as_ref().map(|f| f.face_box);

    for (r, reg) in draft.regions.iter().enumerate() {
        let rcx = 0.5 * (reg.bbox[0] + reg.bbox[2]) as f32;
        let rcy = 0.5 * (reg.bbox[1] + reg.bbox[3]) as f32;
        let encloses_face = fbox
            .map(|[fx0, fy0, fx1, fy1]| {
                reg.bbox[0] <= fx0
                    && reg.bbox[1] <= fy0
                    && reg.bbox[2] >= fx1
                    && reg.bbox[3] >= fy1
            })
            .unwrap_or(false);

        let rec = &draft.recipes[reg.recipe_idx];
        let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
        let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
        let bbox_fill = reg.area as f64 / (bw * bh);
        let outer_bg_contact = bg_touch_px[r]
            + poster_bg_id.and_then(|bid| adj[r].get(&bid).copied()).unwrap_or(0);
        let touches_outer_bg_strongly = outer_bg_contact * 100 >= perim[r].max(1) * 26;
        let is_pink_rgb = rec.rgb[0] >= 200
            && (rec.rgb[0] as i32 - rec.rgb[1] as i32) >= 18
            && (rec.rgb[0] as i32 - rec.rgb[2] as i32) >= 14;
        // 真正的自带模切外环特征：包裹脸部 + 外沿直接接触外部背景/海报天空 + 空心薄环形态（fill <= 0.38）！
        // 严禁把位于暗线稿与粉边内部的实心白发（外沿不碰背景！）误判为 Frame！
        let is_white_or_pink_outer_frame = !reg.is_lineart
            && Some(r) != poster_bg_id
            && encloses_face
            && reg.area >= 3_800
            && touches_outer_bg_strongly
            && bbox_fill <= 0.38
            && (rec.base_idx == 17 || is_pink_rgb);
        let (tier, grp) = if Some(r) == poster_bg_id {
            // 仅在保留背景海报模式下，将超大铺满画布的底色（如 Q 版芙宁娜浅蓝底）垫在最底 Z0！
            (0, SemanticGroup::Background)
        } else if is_white_or_pink_outer_frame {
            // 包裹整个人物与脸部的自带白色/粉色粗模切贴纸外边（Q版白边 / 猫耳图粉边）：稳放 Z1！
            (1, SemanticGroup::Frame)
        } else {
            match reg.slot {
                ColorSlot::Skin => (3, SemanticGroup::FaceBase),
                ColorSlot::SkinShadow => (4, SemanticGroup::FaceShadow),
                ColorSlot::Eyes => (6, SemanticGroup::Eyes),
                ColorSlot::HairBase | ColorSlot::HairShadow => {
                    if let Some([fx0, fy0, fx1, fy1]) = fbox {
                        let overlaps_face = reg.bbox[2] > fx0
                            && reg.bbox[0] < fx1
                            && reg.bbox[3] > fy0
                            && reg.bbox[1] < fy1;
                        if reg.bbox[1] > fy1 || (rcy > fy1 as f32 + 25.0 && !overlaps_face) {
                            (2, SemanticGroup::BackHair)
                        } else if overlaps_face || rcy <= (fy0 + fy1) as f32 * 0.55 {
                            (7, SemanticGroup::FrontHair)
                        } else {
                            (2, SemanticGroup::BackHair)
                        }
                    } else {
                        (2, SemanticGroup::Outfit)
                    }
                }
                ColorSlot::OutfitMain => {
                    // 脸部上方的大型帽子/头饰/猫耳内粉归入 Z7/Z8 压住前发，严禁压到 Z2 后发下！
                    if let Some([_, fy0, _, fy1]) = fbox {
                        let fh = fy1.saturating_sub(fy0) as f32;
                        if rcy < fy0 as f32 && reg.bbox[3] < fy0 + 90 {
                            (8, SemanticGroup::Accessories)
                        } else if reg.bbox[1] + 50 < fy0 && rcy < fy0 as f32 + 0.35 * fh {
                            (7, SemanticGroup::Accessories)
                        } else {
                            (2, SemanticGroup::Outfit)
                        }
                    } else {
                        (2, SemanticGroup::Outfit)
                    }
                }
                ColorSlot::OutfitAccent | ColorSlot::Highlight => {
                    if let Some([_, fy0, _, _]) = fbox {
                        if rcy < fy0 as f32 + 40.0 {
                            (8, SemanticGroup::Accessories)
                        } else {
                            (5, SemanticGroup::Outfit)
                        }
                    } else {
                        (5, SemanticGroup::Outfit)
                    }
                }
                ColorSlot::Lineart => {
                    if let Some([fx0, fy0, fx1, fy1]) = fbox {
                        if rcx >= fx0 as f32 && rcx <= fx1 as f32 && rcy >= fy0 as f32 && rcy <= fy1 as f32 {
                            (4, SemanticGroup::FaceLineart)
                        } else {
                            (8, SemanticGroup::Accessories)
                        }
                    } else {
                        (8, SemanticGroup::Accessories)
                    }
                }
                _ => (2, SemanticGroup::Other),
            }
        };

        z_tiers[r] = tier;
        groups[r] = grp;
    }

    // 3. 包含关系 DAG：若非线稿区域 B 有 >55% 边界紧贴面积更大的非线稿区域 A，则 A -> B（B 必在 A 上方，如背景星星、蝴蝶结白点、模切边内主体！）
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n_reg];
    let mut indeg = vec![0usize; n_reg];
    for b in 0..n_reg {
        if draft.regions[b].is_lineart {
            continue;
        }
        let non_la_total: usize = adj[b]
            .iter()
            .filter(|&(&a, _)| !draft.regions[a].is_lineart)
            .map(|(_, &s)| s)
            .sum();
        let p = non_la_total.max(perim[b]).max(1);
        if let Some((&a, &shared)) = adj[b]
            .iter()
            .filter(|&(&a, _)| !draft.regions[a].is_lineart && draft.regions[a].area > draft.regions[b].area)
            .max_by_key(|&(_, s)| s)
        {
            // 严格守恒语义前后层级：仅当 A 的 Z 阶 <= B 时才加包含边 A -> B，
            // 绝对禁止把包裹脸部的前发(Z7)强行压到脸底(Z3)/唯一肤罩(Z5)之下！
            if shared * 100 >= p * 54 && z_tiers[a] <= z_tiers[b] {
                edges[a].push(b);
                indeg[b] += 1;
            }
        }
    }

    // 4. Kahn 拓扑排序（同层按 z_tier 升序、面积降序，大底形永远垫在细节下方！）
    let mut ready: Vec<usize> = (0..n_reg).filter(|&i| indeg[i] == 0).collect();
    let cmp_key = |i: usize| (z_tiers[i], std::cmp::Reverse(draft.regions[i].area), i);
    ready.sort_by_key(|&i| cmp_key(i));

    let mut order: Vec<usize> = Vec::with_capacity(n_reg);
    let mut visited = vec![false; n_reg];

    while !ready.is_empty() {
        let u = ready.remove(0);
        if visited[u] {
            continue;
        }
        visited[u] = true;
        order.push(u);
        for &v in &edges[u] {
            indeg[v] = indeg[v].saturating_sub(1);
            if indeg[v] == 0 && !visited[v] {
                ready.push(v);
            }
        }
        ready.sort_by_key(|&i| cmp_key(i));
    }

    // 若存在极罕见环，按语义层级与面积补齐
    if order.len() < n_reg {
        let mut rest: Vec<usize> = (0..n_reg).filter(|&i| !visited[i]).collect();
        rest.sort_by_key(|&i| cmp_key(i));
        order.extend(rest);
    }

    let mut region_z_rank = vec![0usize; n_reg];
    let mut ordered = Vec::with_capacity(n_reg);
    for (rank, &rid) in order.iter().enumerate() {
        region_z_rank[rid] = rank;
        let has_dark_border =
            !draft.regions[rid].is_lineart && dark_border_px[rid] * 100 >= perim[rid].max(1) * 18;
        ordered.push(LayerPlan {
            region_id: rid,
            group: groups[rid],
            z_tier: z_tiers[rid],
            z_order: rank,
            has_dark_border,
        });
    }

    DepthPlan {
        ordered,
        region_z_rank,
    }
}

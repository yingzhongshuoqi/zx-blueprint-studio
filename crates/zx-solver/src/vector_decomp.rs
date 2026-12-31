//! 纯实色几何遮挡矢量分解引擎（`vector_decomp`）：
//! - Moore 边界追踪 + Douglas-Peucker 多边形简化 + O(N) 欧氏距离变换（EDT）中轴骨架
//! - **100% 纯实色层次遮挡（`Transparency = 100`）**：全面淘汰半透明叠色与刚性五官图章
//! - **形状自适应路由 (`angularity`)**：
//!   - 牢记 `SHAPE_TRIANGLE (361361)` 旋转缩放恒为等腰三角形；在高 `angularity >= 0.55` 折纸/锐角区
//!     优先采用 `TRI` / `RECT` / `TRAPEZOID` / `PARALLELOGRAM` 并结合上层遮挡裁剪形成刀锋般直边/不等边切面，禁用椭圆偏置；
//!   - 在低 `angularity < 0.55` 弧面区优先 `ELLIPSE` / `TRI` / `RECT` 配合正反色椭圆削出饱满月牙弧尖
//! - **三态掩码 `(M_in, M_free, M_out)` 防露角约束** + **`BgMode::Keep` 多层次 `L0` 背景** + **成对细线裁切联合边界护栏**

use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use zx_core::palette::{
    build_concentric_offset_stickers, clamp_sticker, eval_shape_sdf, find_nearest_palette_idx,
    paster_id_to_index, ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W,
    MIN_SIZE, PALETTE_IDS, PALETTE_RGB, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_HEXAGON,
    SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_vision::{
    build_face_guidance, ArtisanSticker, BgMode, CelDraft, DepthPlan, LineartStyle, SolverMode,
    TriMask,
};

const CLEAN_SHAPES: [i32; 6] = [
    SHAPE_ELLIPSE,
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    SHAPE_HEXAGON,
    SHAPE_TRAPEZOID,
    SHAPE_PARALLELOGRAM,
];

const SMOOTH_CURVE_SHAPES: [i32; 1] = [SHAPE_ELLIPSE];

const ANGULAR_SHAPES: [i32; 5] = [
    SHAPE_TRIANGLE,
    SHAPE_RECT,
    SHAPE_TRAPEZOID,
    SHAPE_PARALLELOGRAM,
    SHAPE_HEXAGON,
];

/// O(N) Felzenszwalb-Huttenlocher 精确 2D 欧氏距离变换（返回每像素到边界/外部的平方距离）。
pub fn euclidean_distance_transform_sq(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let inf = 1e12f32;
    let mut f = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        f[i] = if inside[i] { inf } else { 0.0 };
    }
    for x in 0..w {
        if inside[x] {
            f[x] = 1.0;
        }
        if inside[(h - 1) * w + x] {
            f[(h - 1) * w + x] = 1.0;
        }
    }
    for y in 0..h {
        if inside[y * w] {
            f[y * w] = 1.0;
        }
        if inside[y * w + (w - 1)] {
            f[y * w + (w - 1)] = 1.0;
        }
    }

    let dt1d = |src: &[f32], dst: &mut [f32], v: &mut [usize], z: &mut [f32]| {
        let n = src.len();
        if n == 0 {
            return;
        }
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -1e18;
        z[1] = 1e18;
        for q in 1..n {
            loop {
                let r = v[k];
                let s = ((src[q] + (q * q) as f32) - (src[r] + (r * r) as f32))
                    / (2.0 * (q as f32 - r as f32));
                if s <= z[k] {
                    if k == 0 {
                        z[0] = -1e18;
                        v[0] = q;
                        z[1] = 1e18;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = 1e18;
                    break;
                }
            }
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let r = v[k];
            let d = q as f32 - r as f32;
            dst[q] = d * d + src[r];
        }
    };

    let mut tmp = vec![0.0f32; w * h];
    let mut col_src = vec![0.0f32; h];
    let mut col_dst = vec![0.0f32; h];
    let mut v_buf = vec![0usize; w.max(h) + 2];
    let mut z_buf = vec![0.0f32; w.max(h) + 2];

    for x in 0..w {
        for y in 0..h {
            col_src[y] = f[y * w + x];
        }
        dt1d(&col_src, &mut col_dst, &mut v_buf, &mut z_buf);
        for y in 0..h {
            tmp[y * w + x] = col_dst[y];
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row_s = &tmp[y * w..(y + 1) * w];
        let row_d = &mut out[y * w..(y + 1) * w];
        dt1d(row_s, row_d, &mut v_buf, &mut z_buf);
    }
    out
}

/// Moore 邻居轮廓追踪（提取二值掩码主连通域的有序外边界点集）。
pub fn moore_boundary_trace(mask: &[bool], w: usize, h: usize) -> Vec<[f64; 2]> {
    let mut start: Option<(usize, usize)> = None;
    'find: for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                start = Some((x, y));
                break 'find;
            }
        }
    }
    let Some((sx, sy)) = start else {
        return Vec::new();
    };
    const DIRS: [(i32, i32); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    let mut contour = Vec::with_capacity(256);
    let mut cx = sx as i32;
    let mut cy = sy as i32;
    let mut back_dir = 0usize;
    let max_steps = (w + h) * 6;

    for step in 0..max_steps {
        contour.push([cx as f64 + 0.5, cy as f64 + 0.5]);
        let mut found = false;
        for k in 0..8 {
            let d = (back_dir + k) % 8;
            let nx = cx + DIRS[d].0;
            let ny = cy + DIRS[d].1;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                if mask[(ny as usize) * w + (nx as usize)] {
                    cx = nx;
                    cy = ny;
                    back_dir = (d + 5) % 8;
                    found = true;
                    break;
                }
            }
        }
        if !found || (step > 2 && cx == sx as i32 && cy == sy as i32) {
            break;
        }
    }
    contour
}

/// Douglas-Peucker 多边形轮廓简化。
pub fn douglas_peucker(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    let mut max_d = 0.0f64;
    let mut split = 0usize;
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy).max(1e-9);

    for (i, p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len;
        if d > max_d {
            max_d = d;
            split = i;
        }
    }

    if max_d > eps {
        let mut left = douglas_peucker(&pts[..=split], eps);
        let right = douglas_peucker(&pts[split..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

/// 成对细线裁切 (`paired_carve`) 联合安全边界约束：
/// 在 `1280×960` 画布四边与 `MIN_SIZE = 10.0` 下，确保 `s_stroke` 与 `s_mask` 各自合法且两者间法向偏移 `>= min_offset_px`
/// 绝不因独立 `clamp_sticker` 而被边距吞没坍缩！
pub fn enforce_paired_carve_joint_bounds(
    s_stroke: &mut Sticker,
    s_mask: &mut Sticker,
    min_offset_px: f64,
) -> bool {
    let (orig_c1x, orig_c1y) = s_stroke.center();
    let (orig_c2x, orig_c2y) = s_mask.center();
    let rad = (s_stroke.rotation as f64).to_radians();
    let nx = -rad.sin();
    let ny = rad.cos();
    let orig_dn = (orig_c2x - orig_c1x) * nx + (orig_c2y - orig_c1y) * ny;

    clamp_sticker(s_stroke);
    clamp_sticker(s_mask);

    let (c1x, c1y) = s_stroke.center();
    let (c2x, c2y) = s_mask.center();
    let offset_n = (c2x - c1x) * nx + (c2y - c1y) * ny;
    if offset_n.abs() >= min_offset_px {
        return !s_stroke.is_outside() && !s_mask.is_outside();
    }

    // 尝试将 s_stroke 沿法向朝画布内侧回拉（若原期望偏移方向顶到墙，则反向回拉），避免被 clamp_sticker 吞没
    let pref_sign = if orig_dn.abs() > 1e-6 {
        if orig_dn >= 0.0 { 1.0 } else { -1.0 }
    } else if offset_n >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let step_need = (min_offset_px - offset_n.abs()) + 0.5;
    let mut best_pair: Option<(Sticker, Sticker, f64)> = None;

    for &sign in &[pref_sign, -pref_sign] {
        for &shrink in &[0.0f64, 1.5] {
            let mut st = s_stroke.clone();
            let mut mk = s_mask.clone();
            if shrink > 0.0 {
                st.size_y = (st.size_y - shrink).max(MIN_SIZE);
                mk.size_y = (mk.size_y - shrink).max(MIN_SIZE);
            }
            let (scx, scy) = st.center();
            let shift = step_need + shrink * 0.5;
            st.position_x = (scx - nx * sign * shift) - st.size_x * 0.5;
            st.position_y = (scy - ny * sign * shift) - st.size_y * 0.5;
            clamp_sticker(&mut st);
            clamp_sticker(&mut mk);

            let (nc1x, nc1y) = st.center();
            let (nc2x, nc2y) = mk.center();
            let eff_off = ((nc2x - nc1x) * nx + (nc2y - nc1y) * ny).abs();
            if eff_off >= min_offset_px && !st.is_outside() && !mk.is_outside() {
                let move_cost = (nc1x - orig_c1x).hypot(nc1y - orig_c1y) + shrink;
                if best_pair
                    .as_ref()
                    .map(|b| move_cost < b.2)
                    .unwrap_or(true)
                {
                    best_pair = Some((st, mk, move_cost));
                }
            }
        }
    }

    if let Some((st, mk, _)) = best_pair {
        *s_stroke = st;
        *s_mask = mk;
        true
    } else {
        false
    }
}

/// 400 层分层配额制调度结构（含 `--max-layers < 80` 等比缩放与 L4 ROI 硬保底）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerQuota {
    pub l0_cap: usize,
    pub l1_l3_cap: usize,
    pub paired_carve_cap: usize,
    pub roi_reserve: usize,
    pub residual_cap: usize,
}

/// 按 `SPEC.md` §2.2 支柱二配额表计算各阶段图层上限，保证 `sum <= max_layers` 且绝不挤死 L4 五官高光：
/// - `L0`：`BgMode::Keep` 下 `<= 12%` (`<= 48`)，`Transparent` 下为 `0`；
/// - `L1..L3` 结构化主体：`45%..55%`（`max_layers < 80` 时 `round(200 * M / 400).max(1)`）；
/// - `paired_carve_ellipse` 曲线描边：`12%..18%`（`M < 40` 时 `0..2` 对）；
/// - `FeatureRoi` 硬保底：`10%..15%`（`M >= 16` 且有人脸时至少 `3..6` 层）；
/// - 残差分裂：吸收全部剩余预算至 `100%`。
pub fn compute_layer_quota(max_layers: usize, bg_keep: bool, has_face: bool) -> LayerQuota {
    let m = max_layers.max(1);
    let l0_cap = if !bg_keep || m < 6 {
        0
    } else if m >= 80 {
        (m * 12 / 100).min(48)
    } else {
        ((48.0 * m as f64 / 400.0).round() as usize).clamp(1, (m / 6).max(1))
    };

    let roi_reserve = if !has_face {
        0
    } else if m >= 80 {
        (m * 12 / 100).clamp(10, 60)
    } else if m >= 16 {
        ((48.0 * m as f64 / 400.0).round() as usize).clamp(3, 6)
    } else {
        1.min(m.saturating_sub(l0_cap) / 3)
    };

    let avail_after_l0_roi = m.saturating_sub(l0_cap + roi_reserve);
    let paired_carve_cap = if m >= 80 {
        (m * 15 / 100).min(avail_after_l0_roi / 3)
    } else if m >= 40 {
        ((m * 12 / 100) / 2 * 2).min(avail_after_l0_roi / 3)
    } else if avail_after_l0_roi >= 8 {
        ((m / 16).min(2) * 2).min(avail_after_l0_roi / 3)
    } else {
        0
    };

    let avail_for_main = avail_after_l0_roi.saturating_sub(paired_carve_cap);
    let l1_l3_cap = if m >= 80 {
        (m * 50 / 100).min(avail_for_main)
    } else {
        ((200.0 * m as f64 / 400.0).round() as usize)
            .max(1)
            .min(avail_for_main)
    };

    let used = l0_cap + l1_l3_cap + paired_carve_cap + roi_reserve;
    let residual_cap = m.saturating_sub(used);

    LayerQuota {
        l0_cap,
        l1_l3_cap,
        paired_carve_cap,
        roi_reserve,
        residual_cap,
    }
}

/// 根据区域锐度 `angularity` 与 `SolverMode` 计算形状自适应偏好系数：
/// - `angularity >= 0.52`（折纸/直边切面）：优先 `TRI`/`RECT`/`TRAPEZOID`/`PARALLELOGRAM`，禁用椭圆偏置；
/// - `angularity < 0.52`（圆滑弧面）：优先 `ELLIPSE` 构建 G¹ 连续椭圆链。
#[inline]
pub fn shape_angularity_weight(shape_id: i32, angularity: f32, solver_mode: SolverMode) -> f64 {
    if solver_mode == SolverMode::SmoothVector {
        if angularity < 0.52 {
            match shape_id {
                SHAPE_ELLIPSE => 1.28,
                SHAPE_RECT => 0.85,
                SHAPE_TRIANGLE => 0.70,
                SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM | SHAPE_HEXAGON => 0.55,
                _ => 1.0,
            }
        } else if angularity < 0.68 {
            match shape_id {
                SHAPE_TRIANGLE => 1.12,
                SHAPE_ELLIPSE => 1.06,
                SHAPE_RECT => 0.94,
                SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM => 0.88,
                SHAPE_HEXAGON => 0.82,
                _ => 1.0,
            }
        } else {
            match shape_id {
                SHAPE_TRIANGLE => 1.10,
                SHAPE_RECT => 1.06,
                SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM => 1.02,
                SHAPE_HEXAGON => 0.94,
                SHAPE_ELLIPSE => 0.86,
                _ => 1.0,
            }
        }
    } else if angularity >= 0.52 {
        match shape_id {
            SHAPE_TRIANGLE => 1.065,
            SHAPE_RECT => 1.045,
            SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM => 1.035,
            SHAPE_HEXAGON => 0.985,
            SHAPE_ELLIPSE => 0.80,
            _ => 1.0,
        }
    } else {
        match shape_id {
            SHAPE_ELLIPSE => 1.04,
            SHAPE_RECT => 1.00,
            SHAPE_TRIANGLE => 0.98,
            SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM | SHAPE_HEXAGON => 0.90,
            _ => 1.0,
        }
    }
}

/// 检查直边/多角几何体四角是否刺入 `M_out (0)`（防止鲸鱼娘式大矩形四角刺出漏白缝！）。
fn count_corner_protrusions_in_mout(s: &Sticker, tm: &TriMask) -> usize {
    if s.shape_id == SHAPE_ELLIPSE {
        return 0;
    }
    let corners: &[[f64; 2]] = match s.shape_id {
        SHAPE_RECT => &[[-0.48, -0.48], [0.48, -0.48], [0.48, 0.48], [-0.48, 0.48]],
        SHAPE_TRIANGLE => &[[0.0, -0.48], [0.48, 0.48], [-0.48, 0.48]],
        SHAPE_TRAPEZOID => &[[-0.29, -0.29], [0.29, -0.29], [0.48, 0.29], [-0.48, 0.29]],
        SHAPE_PARALLELOGRAM => &[
            [-0.48, -0.30],
            [0.15, -0.30],
            [0.48, 0.30],
            [-0.15, 0.30],
        ],
        _ => return 0,
    };
    let (cx, cy) = s.center();
    let rad = (s.rotation as f64).to_radians();
    let c = rad.cos();
    let sn = rad.sin();
    let mut bad = 0usize;
    for &[ux, uy] in corners {
        let lx = ux * s.size_x;
        let ly = uy * s.size_y;
        let wx = cx + lx * c - ly * sn;
        let wy = cy + lx * sn + ly * c;
        let ix = wx.round() as i32;
        let iy = wy.round() as i32;
        if ix < tm.x0 as i32
            || iy < tm.y0 as i32
            || ix >= tm.x0 as i32 + tm.w as i32
            || iy >= tm.y0 as i32 + tm.h as i32
        {
            bad += 1;
            continue;
        }
        let sx = (ix - tm.x0 as i32) as usize;
        let sy = (iy - tm.y0 as i32) as usize;
        if tm.data[sy * tm.w + sx] == 0 {
            bad += 1;
        }
    }
    bad
}

fn score_primitive_on_trimask(
    s: &Sticker,
    tm: &TriMask,
    uncovered: &[bool],
    step: usize,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
) -> (f64, usize, usize) {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 2.0;
    let gx0 = (cx - rad).floor().max(tm.x0 as f64) as u32;
    let gy0 = (cy - rad).floor().max(tm.y0 as f64) as u32;
    let gx1 = (cx + rad).ceil().min((tm.x0 as usize + tm.w) as f64) as u32;
    let gy1 = (cy + rad).ceil().min((tm.y0 as usize + tm.h) as f64) as u32;
    if gx1 <= gx0 || gy1 <= gy0 {
        return (-1e9, 0, 0);
    }

    let mut hit_new = 0usize;
    let mut hit_out = 0usize;
    let mut pen_sum = 0.0f64;
    let mut y = gy0;
    while y < gy1 {
        let sy = (y - tm.y0) as usize;
        let row = sy * tm.w;
        let py = y as f32 + 0.5;
        let mut x = gx0;
        while x < gx1 {
            let sx = (x - tm.x0) as usize;
            let idx = row + sx;
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                py,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.0 {
                let st = tm.data[idx];
                if st == 1 && uncovered[idx] {
                    hit_new += 1;
                } else if st == 0 {
                    hit_out += 1;
                    let mut p_mult = out_penalty;
                    for &[bx0, by0, bx1, by1] in protect_boxes {
                        if x >= bx0 && x < bx1 && y >= by0 && y < by1 {
                            p_mult = out_penalty * 5.0;
                            break;
                        }
                    }
                    pen_sum += p_mult;
                }
            }
            x += step as u32;
        }
        y += step as u32;
    }

    let weight = (step * step) as f64;
    // 防露角守门：大几何块角点刺入 M_out 时追加显著扣分，遏制矩形刺出轮廓！
    let bad_corners = if s.area() >= 480.0 {
        count_corner_protrusions_in_mout(s, tm)
    } else {
        0
    };
    let corner_pen = (bad_corners as f64) * weight * out_penalty * 14.0;
    let score = (hit_new as f64 - pen_sum) * weight - corner_pen;
    (score, hit_new * step * step, hit_out * step * step)
}

fn mark_covered(s: &Sticker, tm: &TriMask, uncovered: &mut [bool]) -> usize {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 2.0;
    let gx0 = (cx - rad).floor().max(tm.x0 as f64) as u32;
    let gy0 = (cy - rad).floor().max(tm.y0 as f64) as u32;
    let gx1 = (cx + rad).ceil().min((tm.x0 as usize + tm.w) as f64) as u32;
    let gy1 = (cy + rad).ceil().min((tm.y0 as usize + tm.h) as f64) as u32;
    if gx1 <= gx0 || gy1 <= gy0 {
        return 0;
    }
    let mut newly = 0usize;
    for y in gy0..gy1 {
        let sy = (y - tm.y0) as usize;
        let row = sy * tm.w;
        let py = y as f32 + 0.5;
        for x in gx0..gx1 {
            let sx = (x - tm.x0) as usize;
            let idx = row + sx;
            if !uncovered[idx] {
                continue;
            }
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                py,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.25 {
                uncovered[idx] = false;
                newly += 1;
            }
        }
    }
    newly
}

/// 基于 Douglas-Peucker 简化多边形边角生成对齐折纸直边的附加种子。
fn build_angular_contour_seeds(
    simplified: &[[f64; 2]],
    tm: &TriMask,
    paster_id: i32,
    obb_cx: f64,
    obb_cy: f64,
    obb_w: f64,
    obb_h: f64,
) -> Vec<Sticker> {
    let mut out = Vec::new();
    if simplified.len() < 3 {
        return out;
    }
    // 找出最长 2 条直边方向角，用于精准旋转 RECT / TRIANGLE / TRAPEZOID / PARALLELOGRAM
    let mut edge_angles: Vec<(f64, f64)> = Vec::new();
    for i in 0..simplified.len() {
        let a = simplified[i];
        let b = simplified[(i + 1) % simplified.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len >= 6.0 {
            let deg = dy.atan2(dx).to_degrees();
            edge_angles.push((len, deg));
        }
    }
    edge_angles.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, deg) in edge_angles.iter().take(2) {
        let base_r = (deg.round() as i32).rem_euclid(360);
        for &sh in &ANGULAR_SHAPES {
            for &off in &[0, 90, 180, 270] {
                let (sw, sh_dim) = if off == 90 || off == 270 {
                    (obb_h, obb_w)
                } else {
                    (obb_w, obb_h)
                };
                out.push(Sticker::new_centered(
                    sh,
                    paster_id,
                    obb_cx,
                    obb_cy,
                    sw.max(MIN_SIZE),
                    sh_dim.max(MIN_SIZE),
                    (base_r + off).rem_euclid(360),
                    100,
                ));
            }
        }
    }
    // 若简化后呈三顶点/四顶点，增加三顶点外接等腰三角种子
    if simplified.len() <= 5 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for p in simplified {
            sx += p[0];
            sy += p[1];
        }
        let n = simplified.len() as f64;
        let cx = tm.x0 as f64 + sx / n;
        let cy = tm.y0 as f64 + sy / n;
        for &(_, deg) in edge_angles.iter().take(2) {
            let r = (deg.round() as i32).rem_euclid(360);
            for &off in &[0, 90, 180, 270] {
                out.push(Sticker::new_centered(
                    SHAPE_TRIANGLE,
                    paster_id,
                    cx,
                    cy,
                    obb_w.max(MIN_SIZE),
                    obb_h.max(MIN_SIZE),
                    (r + off).rem_euclid(360),
                    100,
                ));
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn fit_best_clean_primitive(
    tm: &TriMask,
    uncovered: &[bool],
    paster_id: i32,
    allow_rare_icon_shapes: bool,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
    angularity: f32,
    solver_mode: SolverMode,
) -> Option<(Sticker, f64, usize)> {
    let w = tm.w;
    let h = tm.h;
    let n = w * h;

    let mut vis = vec![false; n];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(1024);
    let mut best_comp: Vec<usize> = Vec::new();

    for i in 0..n {
        if !uncovered[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            if x > 0 && uncovered[c - 1] && !vis[c - 1] {
                vis[c - 1] = true;
                q.push_back(c - 1);
            }
            if x + 1 < w && uncovered[c + 1] && !vis[c + 1] {
                vis[c + 1] = true;
                q.push_back(c + 1);
            }
            if y > 0 && uncovered[c - w] && !vis[c - w] {
                vis[c - w] = true;
                q.push_back(c - w);
            }
            if y + 1 < h && uncovered[c + w] && !vis[c + w] {
                vis[c + w] = true;
                q.push_back(c + w);
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    if best_comp.len() < 24 {
        return None;
    }

    let mut comp_mask = vec![false; n];
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for &idx in &best_comp {
        comp_mask[idx] = true;
        sum_x += (idx % w) as f64;
        sum_y += (idx / w) as f64;
    }
    let cnt = best_comp.len() as f64;
    let mx = sum_x / cnt;
    let my = sum_y / cnt;

    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        if u < umin {
            umin = u;
        }
        if u > umax {
            umax = u;
        }
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }

    let obb_w = (umax - umin).max(10.0);
    let obb_h = (vmax - vmin).max(10.0);
    let u_mid = 0.5 * (umin + umax);
    let v_mid = 0.5 * (vmin + vmax);
    let obb_cx = tm.x0 as f64 + mx + u_mid * cos_t - v_mid * sin_t;
    let obb_cy = tm.y0 as f64 + my + u_mid * sin_t + v_mid * cos_t;
    let base_rot = (theta.to_degrees().round() as i32).rem_euclid(360);

    let edt_sq = euclidean_distance_transform_sq(&comp_mask, w, h);
    let mut peak_idx = best_comp[0];
    let mut peak_d2 = -1.0f32;
    for &idx in &best_comp {
        if edt_sq[idx] > peak_d2 {
            peak_d2 = edt_sq[idx];
            peak_idx = idx;
        }
    }
    let peak_r = peak_d2.sqrt().max(5.0) as f64;
    let peak_cx = tm.x0 as f64 + (peak_idx % w) as f64 + 0.5;
    let peak_cy = tm.y0 as f64 + (peak_idx / w) as f64 + 0.5;

    let contour = moore_boundary_trace(&comp_mask, w, h);
    let simplified = if contour.len() >= 6 {
        douglas_peucker(&contour, (obb_w.min(obb_h) * 0.06).clamp(1.5, 8.0))
    } else {
        contour
    };

    let eval_step = if best_comp.len() > 28_000 {
        4
    } else if best_comp.len() > 6_000 {
        3
    } else if best_comp.len() > 1_200 {
        2
    } else {
        1
    };

    let score_adaptive = |s: &Sticker, step: usize| -> (f64, usize, usize) {
        let (raw_sc, hit, out) =
            score_primitive_on_trimask(s, tm, uncovered, step, out_penalty, protect_boxes);
        let mult = shape_angularity_weight(s.shape_id, angularity, solver_mode);
        let weighted = if raw_sc > 0.0 { raw_sc * mult } else { raw_sc };
        (weighted, hit, out)
    };

    let candidate_shapes: &[i32] = if angularity >= 0.52 {
        &ANGULAR_SHAPES
    } else {
        &CLEAN_SHAPES
    };

    let mut seeds: Vec<Sticker> = Vec::with_capacity(64);
    for &sh in candidate_shapes {
        for &rot_off in &[0, 90, 180, 270] {
            let (sw, sh_dim) = if rot_off == 90 || rot_off == 270 {
                (obb_h, obb_w)
            } else {
                (obb_w, obb_h)
            };
            let rot = (base_rot + rot_off).rem_euclid(360);
            seeds.push(Sticker::new_centered(
                sh, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, 100,
            ));
            if sh == SHAPE_ELLIPSE || sh == SHAPE_RECT || sh == SHAPE_TRIANGLE {
                if rot_off == 0 || rot_off == 180 {
                    seeds.push(Sticker::new_centered(
                        sh,
                        paster_id,
                        peak_cx,
                        peak_cy,
                        (peak_r * 2.4).max(10.0),
                        (peak_r * 2.0).max(10.0),
                        rot,
                        100,
                    ));
                }
            }
        }
    }
    if angularity >= 0.52 {
        seeds.extend(build_angular_contour_seeds(
            &simplified,
            tm,
            paster_id,
            obb_cx,
            obb_cy,
            obb_w,
            obb_h,
        ));
    }

    let mut best_s = seeds[0].clone();
    let mut best_score = -1e18f64;
    let mut best_hit = 0usize;

    for s in seeds {
        let (sc, hit, _) = score_adaptive(&s, eval_step);
        if sc > best_score {
            best_score = sc;
            best_s = s;
            best_hit = hit;
        }
    }

    if best_score <= 14.0 {
        return None;
    }

    let init_step = (obb_w.max(obb_h) * 0.16).clamp(3.0, 28.0);
    let step_scales = [1.0, 0.5, 0.25, 0.12];
    let rot_steps = [12, 6, 3, 1];

    for (si, &mult) in step_scales.iter().enumerate() {
        let d = (init_step * mult).max(0.6);
        let dr = rot_steps[si];
        let mut improved = true;
        let mut iter = 0;
        while improved && iter < 3 {
            improved = false;
            iter += 1;
            let rad = (best_s.rotation as f64).to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let (bcx, bcy) = best_s.center();

            let mut props: Vec<Sticker> = Vec::with_capacity(18);
            for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                let mut c = best_s.clone();
                c.position_x += dx;
                c.position_y += dy;
                props.push(c);
            }
            for &(dw, dh) in &[
                (d * 1.5, 0.0),
                (-d * 1.5, 0.0),
                (0.0, d * 1.5),
                (0.0, -d * 1.5),
                (d, d),
                (-d, -d),
            ] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx,
                    bcy,
                    (best_s.size_x + dw).max(10.0),
                    (best_s.size_y + dh).max(10.0),
                    best_s.rotation,
                    100,
                ));
            }
            for &dir in &[-1.0f64, 1.0] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx + 0.5 * dir * d * cs,
                    bcy + 0.5 * dir * d * sn,
                    (best_s.size_x + d).max(10.0),
                    best_s.size_y,
                    best_s.rotation,
                    100,
                ));
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx - 0.5 * dir * d * sn,
                    bcy + 0.5 * dir * d * cs,
                    best_s.size_x,
                    (best_s.size_y + d).max(10.0),
                    best_s.rotation,
                    100,
                ));
            }
            for &rd in &[dr, -dr] {
                let mut c = best_s.clone();
                c.rotation = (c.rotation + rd).rem_euclid(360);
                props.push(c);
            }

            for mut cand in props {
                clamp_sticker(&mut cand);
                let (sc, hit, _) = score_adaptive(&cand, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = cand;
                    best_hit = hit;
                    improved = true;
                }
            }
        }
        if si == 1 {
            for &sh in candidate_shapes {
                if sh == best_s.shape_id {
                    continue;
                }
                let mut c = best_s.clone();
                c.shape_id = sh;
                clamp_sticker(&mut c);
                let (sc, hit, _) = score_adaptive(&c, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = c;
                    best_hit = hit;
                }
            }
        }
    }

    if allow_rare_icon_shapes && best_comp.len() >= 120 && best_comp.len() <= 1600 {
        let (_, clean_hit, clean_out) =
            score_primitive_on_trimask(&best_s, tm, uncovered, 1, 1.0, protect_boxes);
        let clean_iou = clean_hit as f64 / (best_comp.len() + clean_out).max(1) as f64;
        for &rare_sh in &[SHAPE_HEART, SHAPE_STAR] {
            let mut c = Sticker::new_centered(
                rare_sh,
                paster_id,
                obb_cx,
                obb_cy,
                obb_w.max(24.0),
                obb_h.max(24.0),
                base_rot,
                100,
            );
            clamp_sticker(&mut c);
            let (sc, hit, out) =
                score_primitive_on_trimask(&c, tm, uncovered, 1, 1.0, protect_boxes);
            let rare_iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
            if rare_iou >= clean_iou + 0.18 && sc > best_score {
                best_score = sc;
                best_s = c;
                best_hit = hit;
            }
        }
    }

    if best_hit < 20 || best_score <= 14.0 {
        return None;
    }
    Some((best_s, best_score, best_hit))
}

/// 在 `TriMask` 上对单枚候选几何做多尺度坐标微调，严惩 `M_out` 外溢，允许 `M_free` 自由延展。
fn refine_sticker_on_trimask(
    init: Sticker,
    tm: &TriMask,
    uncovered: &[bool],
    eval_step: usize,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
    angularity: f32,
    solver_mode: SolverMode,
    lock_shape: bool,
) -> (Sticker, f64, usize) {
    let score_adaptive = |s: &Sticker| -> (f64, usize, usize) {
        let (raw_sc, hit, out) =
            score_primitive_on_trimask(s, tm, uncovered, eval_step, out_penalty, protect_boxes);
        let mult = shape_angularity_weight(s.shape_id, angularity, solver_mode);
        let weighted = if raw_sc > 0.0 { raw_sc * mult } else { raw_sc };
        (weighted, hit, out)
    };

    let mut best_s = init;
    clamp_sticker(&mut best_s);
    let (mut best_sc, mut best_hit, _) = score_adaptive(&best_s);
    let init_step = (best_s.size_x.max(best_s.size_y) * 0.16).clamp(2.5, 22.0);
    for &(mult, dr) in &[(1.0f64, 10i32), (0.45, 5), (0.18, 2), (0.08, 1)] {
        let d = (init_step * mult).max(0.6);
        for _ in 0..2 {
            let mut imp = false;
            let (cx, cy) = best_s.center();
            let rad = (best_s.rotation as f64).to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let mut props = vec![
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, (best_s.size_x + d * 1.5).max(MIN_SIZE), best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, (best_s.size_x - d * 1.5).max(MIN_SIZE), best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, best_s.size_x, (best_s.size_y + d * 1.5).max(MIN_SIZE), best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, best_s.size_x, (best_s.size_y - d * 1.5).max(MIN_SIZE), best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx + 0.5 * d * cs, cy + 0.5 * d * sn, (best_s.size_x + d).max(MIN_SIZE), best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx - 0.5 * d * cs, cy - 0.5 * d * sn, (best_s.size_x + d).max(MIN_SIZE), best_s.size_y, best_s.rotation, 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), 100),
                Sticker::new_centered(best_s.shape_id, best_s.paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), 100),
            ];
            if !lock_shape && mult <= 0.5 && angularity >= 0.52 {
                for &sh in &ANGULAR_SHAPES {
                    if sh != best_s.shape_id {
                        let mut c = best_s.clone();
                        c.shape_id = sh;
                        props.push(c);
                    }
                }
            }
            for mut c in props {
                clamp_sticker(&mut c);
                let (sc, hit, _) = score_adaptive(&c);
                if sc > best_sc + 0.5 {
                    best_sc = sc;
                    best_s = c;
                    best_hit = hit;
                    imp = true;
                }
            }
            if !imp {
                break;
            }
        }
    }
    (best_s, best_sc, best_hit)
}

/// 拟合前轻量形态学闭合平滑：
/// 1. 清除 `M_in` 孤立 1px 毛刺；
/// 2. 填补 `< 4px` 内部针孔与锯齿凹坑（向 `M_free` / 多数邻域闭合），确保后续椭圆链铺出整洁连续无碎孔块面。
pub fn smooth_trimask_morphological_close(tm: &mut TriMask) {
    let w = tm.w;
    let h = tm.h;
    let n = w * h;
    if w < 3 || h < 3 || tm.data.len() != n {
        return;
    }

    // Pass 1: 3×3 邻域投票闭合凹坑与毛刺（含边缘 0..h / 0..w 孤立毛刺清理）
    let orig = tm.data.clone();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let mut in_cnt = 0u8;
            let mut occ_cnt = 0u8;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let nr = ny as usize * w;
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w as isize {
                        continue;
                    }
                    let v = orig[nr + nx as usize];
                    if v == 1 {
                        in_cnt += 1;
                        occ_cnt += 1;
                    } else if v == 2 {
                        occ_cnt += 1;
                    }
                }
            }
            if orig[idx] == 0 && (in_cnt >= 6 || (occ_cnt >= 6 && in_cnt >= 3)) {
                tm.data[idx] = 1;
            } else if orig[idx] == 1 && occ_cnt <= 1 {
                tm.data[idx] = 0;
            }
        }
    }

    // Pass 2: 闭合严格被 M_in/M_free 包围的小内部针孔 (<= 12 px)
    let mut vis = vec![false; n];
    let mut q = VecDeque::new();
    for i in 0..n {
        if tm.data[i] != 0 || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        let mut touches_border = false;
        let mut adj_m_in = false;
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches_border = true;
            }
            for nb in [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < w { Some(c + 1) } else { None },
                if y > 0 { Some(c - w) } else { None },
                if y + 1 < h { Some(c + w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if tm.data[nb] == 0 {
                    if !vis[nb] {
                        vis[nb] = true;
                        q.push_back(nb);
                    }
                } else if tm.data[nb] == 1 {
                    adj_m_in = true;
                }
            }
        }
        if !touches_border && adj_m_in && comp.len() <= 12 {
            for c in comp {
                tm.data[c] = 1;
            }
        }
    }
    tm.m_in_count = tm.data.iter().filter(|&&v| v == 1).count();
}

/// $G^1$ 平滑轮廓 / 中轴椭圆链分解（用于 `angularity < 0.52` 曲线区）：
/// 1. 沿欧氏距离变换 `EDT` 骨架脊线提取法向半径 $r(s)$ 与局部切线角 $\theta(s)$；
/// 2. 沿主骨架按曲率自适应步进生成互切重叠 `SHAPE_ELLIPSE` 链 + 核心填充，确保外轮廓 $G^1$ 连续零凸包；
/// 3. 对 `M_out` 重罚（`4.2..5.5×`），对 `M_free`（高 Z 遮挡区）零惩罚允许自然延展防漏底。
pub fn fit_g1_ellipse_chain(
    tm: &TriMask,
    uncovered: &mut [bool],
    paster_id: i32,
    max_prims: usize,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
    solver_mode: SolverMode,
) -> Vec<Sticker> {
    let mut emitted = Vec::new();
    if max_prims == 0 || tm.m_in_count < 8 {
        return emitted;
    }
    let w = tm.w;
    let h = tm.h;
    let eff_pen = out_penalty.clamp(3.5, 6.0);
    let mut m_in_mask: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
    // 构建平滑骨架前填补 <4px 内部微孔与 1px 凹痕，使 EDT 脊线连续不碎裂
    if w >= 3 && h >= 3 {
        let orig_m = m_in_mask.clone();
        for y in 1..h - 1 {
            let row = y * w;
            for x in 1..w - 1 {
                let idx = row + x;
                if !orig_m[idx] {
                    let mut cnt = 0u8;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if (dx != 0 || dy != 0)
                                && orig_m[((y as isize + dy) as usize) * w + (x as isize + dx) as usize]
                            {
                                cnt += 1;
                            }
                        }
                    }
                    if cnt >= 6 {
                        m_in_mask[idx] = true;
                    }
                }
            }
        }
    }
    let edt_sq = euclidean_distance_transform_sq(&m_in_mask, w, h);

    // 1. 提取 EDT 局部极脊线（8 邻域方向极大值），按距离与连通链排序
    let mut ridge_pts: Vec<(f64, f64, f64)> = Vec::new();
    for y in 1..h.saturating_sub(1) {
        let row = y * w;
        for x in 1..w.saturating_sub(1) {
            let idx = row + x;
            if !m_in_mask[idx] {
                continue;
            }
            let d2 = edt_sq[idx];
            if d2 < 4.8 {
                continue;
            }
            let is_h_max = d2 >= edt_sq[idx - 1] && d2 >= edt_sq[idx + 1];
            let is_v_max = d2 >= edt_sq[idx - w] && d2 >= edt_sq[idx + w];
            let is_d1 = d2 >= edt_sq[idx - w - 1] && d2 >= edt_sq[idx + w + 1];
            let is_d2 = d2 >= edt_sq[idx - w + 1] && d2 >= edt_sq[idx + w - 1];
            let ridges = (is_h_max as u8) + (is_v_max as u8) + (is_d1 as u8) + (is_d2 as u8);
            if ridges >= 2 {
                ridge_pts.push((x as f64 + 0.5, y as f64 + 0.5, d2.sqrt() as f64));
            }
        }
    }

    // 2. 先放 1 枚核心最大内接/PCA 主椭圆稳固芯部
    let stop_rem = ((tm.m_in_count as f64) * 0.035).max(6.0) as usize;
    let mut rem_in = uncovered.iter().filter(|&&u| u).count();

    if let Some((core_s, _sc, _hit, _r)) = fit_smooth_primitive(
        tm,
        uncovered,
        paster_id,
        false,
        eff_pen,
        protect_boxes,
        0.18,
        solver_mode,
    ) {
        let newly = mark_covered(&core_s, tm, uncovered);
        if newly >= 8 {
            emitted.push(core_s);
            rem_in = rem_in.saturating_sub(newly);
        }
    }

    // 3. 沿 EDT 脊线构造 G¹ 切线连续重叠椭圆链覆盖外围弯月与延展臂
    if !ridge_pts.is_empty() && emitted.len() < max_prims && rem_in > stop_rem {
        // 以未覆盖脊线点为主，按贪心最近邻连成有序骨架弧
        let mut spine_pts: Vec<(f64, f64, f64)> = ridge_pts
            .into_iter()
            .filter(|&(x, y, _)| {
                let ix = (x as usize).min(w - 1);
                let iy = (y as usize).min(h - 1);
                uncovered[iy * w + ix]
            })
            .collect();

        if spine_pts.len() >= 6 {
            // 抽样至 <= 120 个代表性骨架站
            let stride = (spine_pts.len() / 96).max(1);
            spine_pts = spine_pts.into_iter().step_by(stride).collect();
            let mut used = vec![false; spine_pts.len()];
            // 从离已覆盖中心最远的一端出发
            let mut start_i = 0usize;
            if let Some(first_core) = emitted.first() {
                let (fcx, fcy) = first_core.center();
                let mut max_d = -1.0f64;
                for (i, &(sx, sy, _)) in spine_pts.iter().enumerate() {
                    let d = (tm.x0 as f64 + sx - fcx).hypot(tm.y0 as f64 + sy - fcy);
                    if d > max_d {
                        max_d = d;
                        start_i = i;
                    }
                }
            }
            let mut ordered: Vec<(f64, f64, f64)> = Vec::with_capacity(spine_pts.len());
            let mut cur_i = start_i;
            loop {
                used[cur_i] = true;
                ordered.push(spine_pts[cur_i]);
                let (cx, cy, _) = spine_pts[cur_i];
                let mut best_next = None;
                let mut best_d = 36.0f64;
                for (j, &(nx, ny, _)) in spine_pts.iter().enumerate() {
                    if used[j] {
                        continue;
                    }
                    let d = (nx - cx).hypot(ny - cy);
                    if d < best_d {
                        best_d = d;
                        best_next = Some(j);
                    }
                }
                if let Some(ni) = best_next {
                    cur_i = ni;
                } else {
                    break;
                }
            }

            let mut last_station: Option<(f64, f64, f64)> = None;
            for (k, &(sx, sy, r)) in ordered.iter().enumerate() {
                if emitted.len() >= max_prims || rem_in <= stop_rem {
                    break;
                }
                let ix = (sx as usize).min(w - 1);
                let iy = (sy as usize).min(h - 1);
                if !uncovered[iy * w + ix] {
                    continue;
                }
                if let Some((lx, ly, lr)) = last_station {
                    if (sx - lx).hypot(sy - ly) < (0.85 * r.max(lr)).max(6.0) {
                        continue;
                    }
                }
                let p_prev = ordered[k.saturating_sub(2)];
                let p_next = ordered[(k + 2).min(ordered.len() - 1)];
                let tx = p_next.0 - p_prev.0;
                let ty = p_next.1 - p_prev.1;
                let rot = if tx.hypot(ty) > 1.5 {
                    (ty.atan2(tx).to_degrees().round() as i32).rem_euclid(360)
                } else {
                    0
                };
                let minor = (2.05 * r).clamp(MIN_SIZE, 180.0);
                let major = (minor * 1.65).clamp(minor, 260.0);
                let seed = Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    paster_id,
                    tm.x0 as f64 + sx,
                    tm.y0 as f64 + sy,
                    major,
                    minor,
                    rot,
                    100,
                );
                let eval_step = if rem_in > 12_000 { 3 } else if rem_in > 2_000 { 2 } else { 1 };
                let (refined, sc, _) = refine_sticker_on_trimask(
                    seed,
                    tm,
                    uncovered,
                    eval_step,
                    eff_pen,
                    protect_boxes,
                    0.18,
                    solver_mode,
                    true,
                );
                if sc > 18.0 {
                    let newly = mark_covered(&refined, tm, uncovered);
                    if newly >= 8 {
                        rem_in = rem_in.saturating_sub(newly);
                        last_station = Some((sx, sy, r));
                        emitted.push(refined);
                    }
                }
            }
        }
    }

    // 4. 残余弯月 / 弧瓣由残差连通域拟合平滑椭圆补齐
    while emitted.len() < max_prims && rem_in > stop_rem {
        let Some((prim, sc, _hit, _r)) = fit_smooth_primitive(
            tm,
            uncovered,
            paster_id,
            false,
            eff_pen,
            protect_boxes,
            0.18,
            solver_mode,
        ) else {
            break;
        };
        if sc <= 16.0 {
            break;
        }
        let newly = mark_covered(&prim, tm, uncovered);
        if newly < 8 {
            break;
        }
        rem_in = rem_in.saturating_sub(newly);
        emitted.push(prim);
    }

    // 半分辨率极小块 (< 28px) 兜底：若上述未产出但 m_in_count >= 8，直接用 PCA 椭圆拟合
    if emitted.is_empty() && rem_in >= 8 {
        let mut pts = Vec::with_capacity(rem_in);
        for ly in 0..h {
            for lx in 0..w {
                if uncovered[ly * w + lx] {
                    pts.push((tm.x0 as f64 + lx as f64 + 0.5, tm.y0 as f64 + ly as f64 + 0.5));
                }
            }
        }
        if pts.len() >= 8 {
            let n_p = pts.len() as f64;
            let mx = pts.iter().map(|p| p.0).sum::<f64>() / n_p;
            let my = pts.iter().map(|p| p.1).sum::<f64>() / n_p;
            let mut cxx = 0.0f64;
            let mut cyy = 0.0f64;
            let mut cxy = 0.0f64;
            for &(x, y) in &pts {
                cxx += (x - mx) * (x - mx);
                cyy += (y - my) * (y - my);
                cxy += (x - mx) * (y - my);
            }
            let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
            let ux = theta.cos();
            let uy = theta.sin();
            let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for &(x, y) in &pts {
                let u = (x - mx) * ux + (y - my) * uy;
                let v = -(x - mx) * uy + (y - my) * ux;
                umin = umin.min(u);
                umax = umax.max(u);
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let mut s = Sticker::new_centered(
                SHAPE_ELLIPSE,
                paster_id,
                mx,
                my,
                (umax - umin + 1.5).max(MIN_SIZE),
                (vmax - vmin + 1.5).max(MIN_SIZE),
                (theta.to_degrees().round() as i32).rem_euclid(360),
                100,
            );
            clamp_sticker(&mut s);
            let newly = mark_covered(&s, tm, uncovered);
            if newly >= 4 {
                emitted.push(s);
            }
        }
    }

    emitted
}

/// 折纸直边多边形分解（用于 `angularity >= 0.52` 或 `FineCarve` 高锐角区）：
/// 1. 闭合 Douglas-Peucker 提取锐角顶点与直线边；
/// 2. 构建 `TRI` / `RECT` / `TRAP` / `PARA` 候选并利用 `M_free` 遮挡裁剪非等腰斜边；
/// 3. 对 `M_out` 外溢施以 `3.8..5.5×` 重罚，避免角点刺出可见底面。
pub fn fit_angular_polygon_chain(
    tm: &TriMask,
    uncovered: &mut [bool],
    paster_id: i32,
    max_prims: usize,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
    angularity: f32,
    solver_mode: SolverMode,
) -> Vec<Sticker> {
    let mut emitted = Vec::new();
    if max_prims == 0 || tm.m_in_count < 8 {
        return emitted;
    }
    let w = tm.w;
    let h = tm.h;
    let eff_pen = out_penalty.clamp(3.5, 6.0);
    let m_in_mask: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
    let contour = moore_boundary_trace(&m_in_mask, w, h);
    let stop_rem = ((tm.m_in_count as f64) * 0.04).max(6.0) as usize;
    let mut rem_in = uncovered.iter().filter(|&&u| u).count();

    // 1. 闭合 Douglas-Peucker 提取锐角顶点并生成对齐直线边与 M_free 裁剪的非等腰斜角种子
    if contour.len() >= 8 && emitted.len() < max_prims {
        // 寻找最远对跖点拆开闭合环
        let mut opp_i = 1usize;
        let mut max_d2 = -1.0f64;
        for (i, p) in contour.iter().enumerate().skip(1) {
            let d2 = (p[0] - contour[0][0]).powi(2) + (p[1] - contour[0][1]).powi(2);
            if d2 > max_d2 {
                max_d2 = d2;
                opp_i = i;
            }
        }
        let eps = (w.min(h) as f64 * 0.04).clamp(1.8, 5.5);
        let mut poly = douglas_peucker(&contour[..=opp_i], eps);
        let mut back = contour[opp_i..].to_vec();
        back.push(contour[0]);
        let poly2 = douglas_peucker(&back, eps);
        let poly2_len = poly2.len();
        if poly2_len > 2 {
            poly.pop();
            poly.extend(poly2.into_iter().take(poly2_len - 1));
        }

        if poly.len() >= 3 {
            // 识别每条边邻接 M_free (可向内延伸裁切) 还是 M_out (必须严格对齐贴边)
            let is_free_edge = |a: [f64; 2], b: [f64; 2]| -> bool {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = dx.hypot(dy).max(1.0);
                let nx = -dy / len;
                let ny = dx / len;
                let mut free_hits = 0usize;
                let mut out_hits = 0usize;
                for &t in &[0.25, 0.5, 0.75] {
                    let mx = a[0] + dx * t;
                    let my = a[1] + dy * t;
                    for &s in &[-3.0, 3.0] {
                        let px = (mx + nx * s).round() as i32;
                        let py = (my + ny * s).round() as i32;
                        if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                            let st = tm.data[(py as usize) * w + (px as usize)];
                            if st == 2 {
                                free_hits += 1;
                            } else if st == 0 {
                                out_hits += 1;
                            }
                        }
                    }
                }
                free_hits > out_hits
            };

            // 由多边形顶点构造对齐直线边/三角形面的锐角种子
            let mut poly_seeds: Vec<Sticker> = Vec::new();
            let k_v = poly.len();

            for i in 0..k_v {
                let a = poly[i];
                let b = poly[(i + 1) % k_v];
                let c = poly[(i + 2) % k_v];
                let ab_len = (b[0] - a[0]).hypot(b[1] - a[1]);
                if ab_len < 8.0 {
                    continue;
                }
                let deg = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees();
                let rot = (deg.round() as i32).rem_euclid(360);
                let free_ab = is_free_edge(a, b);
                let tcx = tm.x0 as f64 + (a[0] + b[0] + c[0]) / 3.0;
                let tcy = tm.y0 as f64 + (a[1] + b[1] + c[1]) / 3.0;
                let tri_h = (((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])).abs()
                    / ab_len)
                    .clamp(MIN_SIZE, 480.0);
                let tri_w = if free_ab { ab_len * 1.18 } else { ab_len }.clamp(MIN_SIZE, 480.0);
                // 仅三角形置于三角重心 (a+b+c)/3；矩形/梯形/平行四边形沿 ab 边内法向偏移置入内部
                let mid_x = 0.5 * (a[0] + b[0]);
                let mid_y = 0.5 * (a[1] + b[1]);
                let dx_ab = (b[0] - a[0]) / ab_len;
                let dy_ab = (b[1] - a[1]) / ab_len;
                let mut nx_in = -dy_ab;
                let mut ny_in = dx_ab;
                if (c[0] - mid_x) * nx_in + (c[1] - mid_y) * ny_in < 0.0 {
                    nx_in = -nx_in;
                    ny_in = -ny_in;
                }
                let quad_cx = tm.x0 as f64 + mid_x + nx_in * (tri_h * 0.45);
                let quad_cy = tm.y0 as f64 + mid_y + ny_in * (tri_h * 0.45);

                for &sh in &[SHAPE_TRIANGLE, SHAPE_RECT, SHAPE_TRAPEZOID, SHAPE_PARALLELOGRAM] {
                    let (pcx, pcy) = if sh == SHAPE_TRIANGLE {
                        (tcx, tcy)
                    } else {
                        (quad_cx, quad_cy)
                    };
                    for &off in &[0, 90, 180, 270] {
                        let (sw, sh_d) = if off == 90 || off == 270 {
                            (tri_h, tri_w)
                        } else {
                            (tri_w, tri_h)
                        };
                        poly_seeds.push(Sticker::new_centered(
                            sh,
                            paster_id,
                            pcx,
                            pcy,
                            sw,
                            sh_d,
                            (rot + off).rem_euclid(360),
                            100,
                        ));
                    }
                }
            }

            // 择优精修最多 max_prims / 2 个多边形对齐面片
            let eval_step = if rem_in > 16_000 { 3 } else if rem_in > 2_500 { 2 } else { 1 };
            while emitted.len() < max_prims && rem_in > stop_rem && !poly_seeds.is_empty() {
                let mut best_seed: Option<(Sticker, f64)> = None;
                for s in &poly_seeds {
                    let (sc, hit, _) = score_primitive_on_trimask(
                        s,
                        tm,
                        uncovered,
                        eval_step,
                        eff_pen,
                        protect_boxes,
                    );
                    let w_sc = if sc > 0.0 {
                        sc * shape_angularity_weight(s.shape_id, angularity, solver_mode)
                    } else {
                        sc
                    };
                    if hit >= 8 && best_seed.as_ref().map(|b| w_sc > b.1).unwrap_or(true) {
                        best_seed = Some((s.clone(), w_sc));
                    }
                }
                let Some((seed, best_sc0)) = best_seed else {
                    break;
                };
                if best_sc0 <= 12.0 {
                    break;
                }
                let (refined, sc, _) = refine_sticker_on_trimask(
                    seed,
                    tm,
                    uncovered,
                    eval_step,
                    eff_pen,
                    protect_boxes,
                    angularity,
                    solver_mode,
                    false,
                );
                if sc <= 12.0 {
                    break;
                }
                let newly = mark_covered(&refined, tm, uncovered);
                if newly < 8 {
                    break;
                }
                rem_in = rem_in.saturating_sub(newly);
                emitted.push(refined);
            }
        }
    }

    // 2. 残余角隅用 TriMask 锐角分解补全
    while emitted.len() < max_prims && rem_in > stop_rem {
        let Some((prim, _sc, _hit)) = fit_best_clean_primitive(
            tm,
            uncovered,
            paster_id,
            false,
            eff_pen,
            protect_boxes,
            angularity.max(0.55),
            SolverMode::FineCarve,
        ) else {
            break;
        };
        let newly = mark_covered(&prim, tm, uncovered);
        if newly < 8 {
            break;
        }
        rem_in = rem_in.saturating_sub(newly);
        emitted.push(prim);
    }

    emitted
}

/// 检查外扩描边是否过度探出透明前景剪影之外（防止垫底切线在外轮廓产生锯齿溢色！）。
fn outline_spills_outside_fg(s: &Sticker, fg_mask: &[u8]) -> bool {
    let (cx, cy) = s.center();
    let rad = 0.5 * s.size_x.hypot(s.size_y) + 1.0;
    let gx0 = (cx - rad).floor().max(0.0) as u32;
    let gy0 = (cy - rad).floor().max(0.0) as u32;
    let gx1 = (cx + rad).ceil().min(CANVAS_W as f64) as u32;
    let gy1 = (cy + rad).ceil().min(CANVAS_H as f64) as u32;
    let mut total = 0usize;
    let mut outside = 0usize;
    let mut y = gy0;
    while y < gy1 {
        let row = (y as usize) * (CANVAS_W as usize);
        let mut x = gx0;
        while x < gx1 {
            let d = eval_shape_sdf(
                s.shape_id,
                x as f32 + 0.5,
                y as f32 + 0.5,
                cx as f32,
                cy as f32,
                s.size_x as f32,
                s.size_y as f32,
                s.rotation as f32,
            );
            if d <= 0.0 {
                total += 1;
                if fg_mask[row + x as usize] < 128 {
                    outside += 1;
                }
            }
            x += 3;
        }
        y += 3;
    }
    total > 0 && outside * 100 > total * 14
}

/// 将 Stage 1 `CelDraft` + Stage 2 `DepthPlan` 确定性分解为 100% 纯实色 (`Transparency = 100`)
/// 有序 `L0..L4` 语义矢量贴纸栈（消费 `angularity`、`is_bg_band`、`z_tier (0..=4)` 与 `FeatureRoi`）。
pub fn decompose_cel_draft(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
) -> Vec<ArtisanSticker> {
    let face_guide = build_face_guidance(draft);
    let roi_layers = seed_feature_rois(
        draft,
        plan,
        (subject_budget / 5).clamp(6, 36),
        SolverMode::FineCarve,
    );
    let face_reserved = roi_layers.len() + 4;
    let region_budget = subject_budget.saturating_sub(face_reserved).max(20);

    let mut protect_boxes: Vec<[u32; 4]> = Vec::new();
    for roi in &face_guide.feature_rois {
        if matches!(roi.name.as_str(), "left_eye" | "right_eye" | "mouth") {
            protect_boxes.push(roi.bbox);
        }
    }

    let mut ranked_plans: Vec<(usize, f64)> = plan
        .ordered
        .iter()
        .enumerate()
        .filter_map(|(ord_i, lp)| {
            if draft.is_boundary_region(lp.region_id) {
                return None;
            }
            let reg = &draft.regions[lp.region_id];
            if reg.is_lineart
                || lp.group == SemanticGroup::Frame
                || (lp.group == SemanticGroup::Background && draft.bg_mode != BgMode::Keep)
            {
                return None;
            }
            if reg.slot == ColorSlot::Eyes && !roi_layers.is_empty() && reg.area < 3200 {
                return None;
            }
            if reg.area < 95 {
                return None;
            }
            let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
            let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
            let fill = reg.area as f64 / (bw * bh);
            if fill < 0.14 && reg.area < 4000 {
                return None;
            }
            let imp = (reg.area as f64)
                * if reg.slot == ColorSlot::Skin || reg.slot == ColorSlot::SkinShadow {
                    1.8
                } else if reg.slot == ColorSlot::OutfitAccent || reg.angularity >= 0.55 {
                    1.5
                } else {
                    1.0
                };
            Some((ord_i, imp))
        })
        .collect();

    ranked_plans.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_regions = ((region_budget as f64) * 0.60).round().clamp(16.0, 84.0) as usize;
    ranked_plans.truncate(max_regions);
    ranked_plans.sort_by_key(|&(ord_i, _)| ord_i);

    let total_weight: f64 = ranked_plans
        .iter()
        .map(|&(ord_i, _)| (draft.regions[plan.ordered[ord_i].region_id].area as f64).powf(0.48))
        .sum::<f64>()
        .max(1.0);

    let fbox = draft.face.as_ref().map(|f| f.face_box);

    let per_region: Vec<(u8, SemanticGroup, Vec<ArtisanSticker>)> = ranked_plans
        .par_iter()
        .map(|&(ord_i, _)| {
            let lp = &plan.ordered[ord_i];
            let reg = &draft.regions[lp.region_id];
            let rec = &draft.recipes[reg.recipe_idx];
            // 100% 纯实色（Transparency = 100），严格禁止半透明混色！
            let fill_pid = PALETTE_IDS[rec.base_idx];

            let w_share = (reg.area as f64).powf(0.48);
            let raw_quota = (region_budget as f64 * 0.80) * (w_share / total_weight);
            let max_prims = (raw_quota.round() as usize).clamp(
                1,
                if reg.area > 35_000 {
                    8
                } else if reg.area > 7_000 {
                    5
                } else {
                    2
                },
            );

            let pad = if lp.has_dark_border { 6 } else { 4 };
            let tm = plan.build_tri_mask(draft, lp.region_id, pad);
            let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
            let mut rem_in: usize;
            let stop_rem = ((tm.m_in_count as f64) * 0.08).max(32.0) as usize;

            let in_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            let allow_rare_icon =
                !in_face && !reg.is_lineart && reg.slot == ColorSlot::OutfitAccent;

            let pboxes: &[[u32; 4]] = if matches!(
                reg.slot,
                ColorSlot::Eyes | ColorSlot::Skin | ColorSlot::SkinShadow
            ) {
                &[]
            } else {
                &protect_boxes
            };
            let out_pen = if reg.angularity >= 0.52 { 4.5 } else { 4.2 };

            let mut fitted_prims: Vec<Sticker> = if reg.angularity >= 0.52 {
                fit_angular_polygon_chain(
                    &tm,
                    &mut uncovered,
                    fill_pid,
                    max_prims,
                    out_pen,
                    pboxes,
                    reg.angularity,
                    SolverMode::FineCarve,
                )
            } else {
                fit_g1_ellipse_chain(
                    &tm,
                    &mut uncovered,
                    fill_pid,
                    max_prims,
                    out_pen,
                    pboxes,
                    SolverMode::FineCarve,
                )
            };
            rem_in = uncovered.iter().filter(|&&u| u).count();
            for _ in fitted_prims.len()..max_prims {
                if rem_in <= stop_rem {
                    break;
                }
                let Some((prim, _sc, _hit)) = fit_best_clean_primitive(
                    &tm,
                    &uncovered,
                    fill_pid,
                    allow_rare_icon,
                    out_pen,
                    pboxes,
                    reg.angularity,
                    SolverMode::FineCarve,
                ) else {
                    break;
                };
                let newly = mark_covered(&prim, &tm, &mut uncovered);
                if newly < 28 {
                    break;
                }
                rem_in = rem_in.saturating_sub(newly);
                fitted_prims.push(prim);
            }

            let mut emitted: Vec<ArtisanSticker> = Vec::new();
            let use_offset_carve = lp.has_dark_border
                && draft.lineart_style != LineartStyle::None
                && reg.area >= 900
                && !reg.is_skin_glaze_member
                && fitted_prims.len() <= 3;

            if use_offset_carve {
                for (pi, p) in fitted_prims.iter().enumerate() {
                    let (cx, cy) = p.center();
                    let outline = Sticker::new_centered(
                        p.shape_id,
                        draft.lineart_paster_id,
                        cx,
                        cy,
                        (p.size_x + 4.4).min(CANVAS_W as f64),
                        (p.size_y + 4.4).min(CANVAS_H as f64),
                        p.rotation,
                        100,
                    );
                    if !outline_spills_outside_fg(&outline, &draft.fg_mask) {
                        emitted.push(ArtisanSticker {
                            sticker: outline,
                            meta: SemanticLayerMeta {
                                id: format!("reg{}_outline_{pi}", reg.id),
                                name: format!("{}·垫底切线", reg.slot.display_name()),
                                group: lp.group,
                                color_slot: ColorSlot::Lineart,
                                visible: true,
                                locked: false,
                                is_glaze: false,
                                role: "offset_lineart".to_string(),
                            },
                        });
                    }
                }
            }

            for (pi, mut p) in fitted_prims.into_iter().enumerate() {
                p.transparency = 100;
                emitted.push(ArtisanSticker {
                    sticker: p,
                    meta: SemanticLayerMeta {
                        id: format!("reg{}_fill_{pi}", reg.id),
                        name: format!("{}·纯实色面 #{}", reg.slot.display_name(), reg.id),
                        group: lp.group,
                        color_slot: reg.slot.clone(),
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "cel_fill".to_string(),
                    },
                });
            }

            (lp.z_tier, lp.group, emitted)
        })
        .collect();

    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(subject_budget);
    let mut inserted_rois = false;

    for (tier, _grp, batch) in per_region {
        if !inserted_rois && tier >= 3 {
            for item in &roi_layers {
                if out.len() < subject_budget {
                    out.push(item.clone());
                }
            }
            inserted_rois = true;
        }
        for item in batch {
            if out.len() + face_reserved < subject_budget || inserted_rois {
                if out.len() < subject_budget {
                    out.push(item);
                }
            }
        }
    }

    if !inserted_rois {
        for item in roi_layers {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }

    out
}

// =============================================================================
// 形状自适应纯实色遮挡引擎（支持 SmoothVector 与 FineCarve 统一路由）
// =============================================================================

/// 光滑矢量分解产物（含同步描边配对表与主体外轮廓大图形，用于 SDF 联动贴边与模切外描边）。
#[derive(Debug, Clone)]
pub struct SmoothDecompResult {
    pub layers: Vec<ArtisanSticker>,
    pub outline_fill_pairs: Vec<(usize, usize, f64)>,
    pub silhouette_prims: Vec<Sticker>,
}

/// 针对单个连通色块拟合 1 张纯实色 (`Transparency = 100`) 自适应几何体。
#[allow(clippy::too_many_arguments)]
fn fit_smooth_primitive(
    tm: &TriMask,
    uncovered: &[bool],
    paster_id: i32,
    allow_rare_icon: bool,
    out_penalty: f64,
    protect_boxes: &[[u32; 4]],
    angularity: f32,
    solver_mode: SolverMode,
) -> Option<(Sticker, f64, usize, f64)> {
    let w = tm.w;
    let h = tm.h;
    let n = w * h;

    let mut vis = vec![false; n];
    let mut q: VecDeque<usize> = VecDeque::with_capacity(1024);
    let mut best_comp: Vec<usize> = Vec::new();
    for i in 0..n {
        if !uncovered[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.push_back(i);
        let mut comp = Vec::new();
        while let Some(c) = q.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            if x > 0 && uncovered[c - 1] && !vis[c - 1] {
                vis[c - 1] = true;
                q.push_back(c - 1);
            }
            if x + 1 < w && uncovered[c + 1] && !vis[c + 1] {
                vis[c + 1] = true;
                q.push_back(c + 1);
            }
            if y > 0 && uncovered[c - w] && !vis[c - w] {
                vis[c - w] = true;
                q.push_back(c - w);
            }
            if y + 1 < h && uncovered[c + w] && !vis[c + w] {
                vis[c + w] = true;
                q.push_back(c + w);
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    if best_comp.len() < 8 {
        return None;
    }

    let mut comp_mask = vec![false; n];
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for &idx in &best_comp {
        comp_mask[idx] = true;
        mx += (idx % w) as f64;
        my += (idx / w) as f64;
    }
    let cnt = best_comp.len() as f64;
    mx /= cnt;
    my /= cnt;

    let edt_sq = euclidean_distance_transform_sq(&comp_mask, w, h);
    let mut peak_idx = best_comp[0];
    let mut peak_d2 = -1.0f32;
    for &idx in &best_comp {
        if edt_sq[idx] > peak_d2 {
            peak_d2 = edt_sq[idx];
            peak_idx = idx;
        }
    }
    let peak_r = (peak_d2.max(0.0)).sqrt() as f64;
    if peak_r < 1.2 && best_comp.len() < 24 {
        return None;
    }

    let peak_cx = tm.x0 as f64 + (peak_idx % w) as f64 + 0.5;
    let peak_cy = tm.y0 as f64 + (peak_idx / w) as f64 + 0.5;

    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &idx in &best_comp {
        let dx = (idx % w) as f64 - mx;
        let dy = (idx / w) as f64 - my;
        let u = dx * cos_t + dy * sin_t;
        let v = -dx * sin_t + dy * cos_t;
        if u < umin {
            umin = u;
        }
        if u > umax {
            umax = u;
        }
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    let obb_w = (umax - umin).max(10.0);
    let obb_h = (vmax - vmin).max(10.0);
    let u_mid = 0.5 * (umin + umax);
    let v_mid = 0.5 * (vmin + vmax);
    let obb_cx = tm.x0 as f64 + mx + u_mid * cos_t - v_mid * sin_t;
    let obb_cy = tm.y0 as f64 + my + u_mid * sin_t + v_mid * cos_t;
    let base_rot = (theta.to_degrees().round() as i32).rem_euclid(360);

    let eval_step = if best_comp.len() > 28_000 {
        4
    } else if best_comp.len() > 6_000 {
        3
    } else if best_comp.len() > 1_200 {
        2
    } else {
        1
    };

    let score_smooth = |s: &Sticker, step: usize| -> (f64, usize, usize) {
        let (raw_sc, hit, out) =
            score_primitive_on_trimask(s, tm, uncovered, step, out_penalty, protect_boxes);
        if hit > 0 && out * 100 > (hit + out) * 22 {
            return (raw_sc - (out as f64) * 6.0, hit, out);
        }
        let mult = shape_angularity_weight(s.shape_id, angularity, solver_mode);
        let weighted = if raw_sc > 0.0 { raw_sc * mult } else { raw_sc };
        (weighted, hit, out)
    };

    let is_angular = angularity >= 0.52;
    let smooth_rect_ok = solver_mode == SolverMode::SmoothVector
        && !is_angular
        && obb_w / obb_h.max(1.0) >= 2.2
        && count_corner_protrusions_in_mout(
            &Sticker::new_centered(SHAPE_RECT, paster_id, obb_cx, obb_cy, obb_w, obb_h, base_rot, 100),
            tm,
        ) == 0;
    let candidate_shapes: &[i32] = if is_angular {
        &ANGULAR_SHAPES
    } else if solver_mode == SolverMode::SmoothVector {
        if smooth_rect_ok {
            &[SHAPE_ELLIPSE, SHAPE_RECT]
        } else {
            &SMOOTH_CURVE_SHAPES
        }
    } else {
        &CLEAN_SHAPES
    };

    let mut seeds: Vec<Sticker> = Vec::with_capacity(72);
    if !is_angular {
        for &rot_off in &[0, 30, 60, 90, 120, 150] {
            let (sw, sh_dim) = if rot_off == 90 {
                (obb_h, obb_w)
            } else {
                (obb_w, obb_h)
            };
            let rot = (base_rot + rot_off).rem_euclid(360);
            if rot_off == 0 || rot_off == 90 {
                seeds.push(Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    paster_id,
                    peak_cx,
                    peak_cy,
                    (peak_r * 1.95).max(10.0),
                    (peak_r * 1.95).max(10.0),
                    rot,
                    100,
                ));
                seeds.push(Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    paster_id,
                    peak_cx,
                    peak_cy,
                    (peak_r * 2.5).max(10.0),
                    (peak_r * 1.85).max(10.0),
                    rot,
                    100,
                ));
                seeds.push(Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    paster_id,
                    peak_cx,
                    peak_cy,
                    (peak_r * 3.4).max(10.0),
                    (peak_r * 1.75).max(10.0),
                    rot,
                    100,
                ));
                if solver_mode != SolverMode::SmoothVector || smooth_rect_ok {
                    seeds.push(Sticker::new_centered(
                        SHAPE_RECT,
                        paster_id,
                        peak_cx,
                        peak_cy,
                        (peak_r * 1.75).max(10.0),
                        (peak_r * 1.75).max(10.0),
                        rot,
                        100,
                    ));
                }
            }
            seeds.push(Sticker::new_centered(
                SHAPE_ELLIPSE, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, 100,
            ));
            seeds.push(Sticker::new_centered(
                SHAPE_ELLIPSE,
                paster_id,
                obb_cx,
                obb_cy,
                (sw * 0.84).max(10.0),
                (sh_dim * 0.84).max(10.0),
                rot,
                100,
            ));
        }
    } else {
        let contour = moore_boundary_trace(&comp_mask, w, h);
        let simplified = if contour.len() >= 6 {
            douglas_peucker(&contour, (obb_w.min(obb_h) * 0.06).clamp(1.5, 8.0))
        } else {
            contour
        };
        seeds.extend(build_angular_contour_seeds(
            &simplified,
            tm,
            paster_id,
            obb_cx,
            obb_cy,
            obb_w,
            obb_h,
        ));
        seeds.push(Sticker::new_centered(
            SHAPE_TRIANGLE,
            paster_id,
            peak_cx,
            peak_cy,
            (peak_r * 2.4).max(10.0),
            (peak_r * 2.2).max(10.0),
            base_rot,
            100,
        ));
    }

    for &sh in candidate_shapes {
        let offs: &[i32] = if sh == SHAPE_RECT || sh == SHAPE_HEXAGON {
            &[0, 45, 90]
        } else {
            &[0, 90, 180, 270]
        };
        for &rot_off in offs {
            let (sw, sh_dim) = if rot_off == 90 || rot_off == 270 {
                (obb_h, obb_w)
            } else {
                (obb_w, obb_h)
            };
            let rot = (base_rot + rot_off).rem_euclid(360);
            seeds.push(Sticker::new_centered(
                sh, paster_id, obb_cx, obb_cy, sw, sh_dim, rot, 100,
            ));
        }
    }

    let mut best_s = seeds[0].clone();
    let mut best_score = -1e18f64;
    let mut best_hit = 0usize;
    for s in seeds {
        let (sc, hit, _) = score_smooth(&s, eval_step);
        if sc > best_score {
            best_score = sc;
            best_s = s;
            best_hit = hit;
        }
    }

    let steps = [18.0f64, 8.5, 3.8, 1.6, 0.65];
    let rsteps = [16i32, 8, 4, 2, 1];
    for (si, &d) in steps.iter().enumerate() {
        let dr = rsteps[si];
        let mut improved = true;
        let mut iter = 0;
        while improved && iter < 3 {
            improved = false;
            iter += 1;
            let (bcx, bcy) = best_s.center();
            let rad = (best_s.rotation as f64).to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let mut props: Vec<Sticker> = Vec::with_capacity(20);
            for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                let mut c = best_s.clone();
                c.position_x += dx;
                c.position_y += dy;
                props.push(c);
            }
            for &(dw, dh) in &[
                (d * 1.6, 0.0),
                (-d * 1.6, 0.0),
                (0.0, d * 1.6),
                (0.0, -d * 1.6),
                (d, d),
                (-d, -d),
            ] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx,
                    bcy,
                    (best_s.size_x + dw).max(10.0),
                    (best_s.size_y + dh).max(10.0),
                    best_s.rotation,
                    100,
                ));
            }
            for &dir in &[-1.0f64, 1.0] {
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx + 0.5 * dir * d * cs,
                    bcy + 0.5 * dir * d * sn,
                    (best_s.size_x + d).max(10.0),
                    best_s.size_y,
                    best_s.rotation,
                    100,
                ));
                props.push(Sticker::new_centered(
                    best_s.shape_id,
                    paster_id,
                    bcx - 0.5 * dir * d * sn,
                    bcy + 0.5 * dir * d * cs,
                    best_s.size_x,
                    (best_s.size_y + d).max(10.0),
                    best_s.rotation,
                    100,
                ));
            }
            for &rd in &[dr, -dr] {
                let mut c = best_s.clone();
                c.rotation = (c.rotation + rd).rem_euclid(360);
                props.push(c);
            }
            for mut cand in props {
                clamp_sticker(&mut cand);
                let (sc, hit, _) = score_smooth(&cand, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = cand;
                    best_hit = hit;
                    improved = true;
                }
            }
        }
        if si == 1 {
            for &sh in candidate_shapes {
                if sh == best_s.shape_id {
                    continue;
                }
                let mut c = best_s.clone();
                c.shape_id = sh;
                clamp_sticker(&mut c);
                let (sc, hit, _) = score_smooth(&c, eval_step);
                if sc > best_score + 0.5 {
                    best_score = sc;
                    best_s = c;
                    best_hit = hit;
                }
            }
        }
    }

    let obb_aspect = obb_w / obb_h.max(1.0);
    let obb_fill = (best_comp.len() as f64) / (obb_w * obb_h).max(1.0);
    if allow_rare_icon
        && best_comp.len() >= 140
        && best_comp.len() <= 26_000
        && (0.70..=1.42).contains(&obb_aspect)
        && obb_fill <= 0.74
    {
        let (_, clean_hit, clean_out) =
            score_primitive_on_trimask(&best_s, tm, uncovered, 1, 1.0, protect_boxes);
        let clean_iou = clean_hit as f64 / (best_comp.len() + clean_out).max(1) as f64;
        let sq_sz = (obb_w.max(obb_h) * 1.06).max(22.0);
        let mut best_star: Option<(Sticker, f64, usize, f64)> = None;
        let mut best_heart: Option<(Sticker, f64, usize, f64)> = None;
        for &rare_sh in &[SHAPE_STAR, SHAPE_HEART] {
            let rots: &[i32] = if rare_sh == SHAPE_STAR {
                &[0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66]
            } else {
                &[0, 15, 345]
            };
            for &rot_off in rots {
                let rot = if rare_sh == SHAPE_STAR {
                    rot_off
                } else {
                    (base_rot + rot_off).rem_euclid(360)
                };
                for &(sw, sh_d) in &[
                    (obb_w.max(20.0), obb_h.max(20.0)),
                    (sq_sz, sq_sz),
                    (sq_sz * 1.14, sq_sz * 1.14),
                ] {
                    let mut c = Sticker::new_centered(
                        rare_sh, paster_id, obb_cx, obb_cy, sw, sh_d, rot, 100,
                    );
                    clamp_sticker(&mut c);
                    let (sc, hit, out) =
                        score_primitive_on_trimask(&c, tm, uncovered, 1, 1.0, protect_boxes);
                    let iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
                    if rare_sh == SHAPE_STAR {
                        if best_star.as_ref().map(|r| iou > r.3).unwrap_or(true) {
                            best_star = Some((c, sc, hit, iou));
                        }
                    } else if best_heart.as_ref().map(|r| iou > r.3).unwrap_or(true) {
                        best_heart = Some((c, sc, hit, iou));
                    }
                }
            }
        }
        let mut star_is_real = false;
        let mut heart_is_real = false;
        if let Some(ref st) = best_star {
            if st.3 >= clean_iou - 0.05 && st.3 >= 0.65 && obb_fill <= 0.68 {
                star_is_real = true;
            }
        }
        if !star_is_real {
            if let Some(ref ht) = best_heart {
                if ht.3 >= clean_iou + 0.07 && ht.3 >= 0.74 {
                    heart_is_real = true;
                }
            }
        }
        let best_rare = if star_is_real {
            best_star
        } else if heart_is_real {
            best_heart
        } else {
            None
        };
        if let Some((mut rc, mut rsc, mut rhit, mut riou)) = best_rare {
            for &(d, dr) in &[(6.0f64, 5i32), (2.5, 2), (1.0, 1)] {
                let (cx, cy) = rc.center();
                let props = [
                    Sticker::new_centered(rc.shape_id, paster_id, cx + d, cy, rc.size_x, rc.size_y, rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx - d, cy, rc.size_x, rc.size_y, rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy + d, rc.size_x, rc.size_y, rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy - d, rc.size_x, rc.size_y, rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, (rc.size_x + d * 1.4).max(18.0), (rc.size_y + d * 1.4).max(18.0), rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, (rc.size_x - d * 1.4).max(18.0), (rc.size_y - d * 1.4).max(18.0), rc.rotation, 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, rc.size_x, rc.size_y, (rc.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(rc.shape_id, paster_id, cx, cy, rc.size_x, rc.size_y, (rc.rotation - dr).rem_euclid(360), 100),
                ];
                for mut cand in props {
                    clamp_sticker(&mut cand);
                    let (sc, hit, out) =
                        score_primitive_on_trimask(&cand, tm, uncovered, 1, 1.0, protect_boxes);
                    let iou = hit as f64 / (best_comp.len() + out).max(1) as f64;
                    if iou > riou + 0.002 {
                        rc = cand;
                        rsc = sc;
                        rhit = hit;
                        riou = iou;
                    }
                }
            }
            if (rc.shape_id == SHAPE_STAR
                && riou >= clean_iou - 0.05
                && riou >= 0.66
                && obb_fill <= 0.68)
                || (rc.shape_id == SHAPE_HEART && riou >= clean_iou + 0.07 && riou >= 0.74)
            {
                best_s = rc;
                best_score = rsc;
                best_hit = rhit;
            }
        }
    }

    if best_hit < 24 || best_score <= 16.0 {
        return None;
    }
    Some((best_s, best_score, best_hit, peak_r))
}

/// 纯实色矢量叠层分解主入口。
pub fn decompose_smooth_vector(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
    outline_width: f32,
    transparent_mode: bool,
) -> SmoothDecompResult {
    decompose_smooth_vector_excluding(
        draft,
        plan,
        subject_budget,
        outline_width,
        transparent_mode,
        &[],
    )
}

/// 带跳过区域清单（`handled_region_ids`）的纯实色矢量分解器。
pub fn decompose_smooth_vector_excluding(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
    outline_width: f32,
    transparent_mode: bool,
    handled_region_ids: &[usize],
) -> SmoothDecompResult {
    let face_guide = build_face_guidance(draft);
    let roi_layers = seed_feature_rois(
        draft,
        plan,
        (subject_budget / 6).clamp(6, 36),
        SolverMode::SmoothVector,
    );
    let face_reserved = roi_layers.len() + 4;
    let region_budget = subject_budget.saturating_sub(face_reserved).max(20);

    let mut is_handled = vec![false; draft.regions.len()];
    for &id in handled_region_ids {
        if id < is_handled.len() {
            is_handled[id] = true;
        }
    }

    let mut protect_boxes: Vec<[u32; 4]> = Vec::new();
    for roi in &face_guide.feature_rois {
        if matches!(roi.name.as_str(), "left_eye" | "right_eye" | "mouth") {
            protect_boxes.push(roi.bbox);
        }
    }

    let mut ranked_plans: Vec<(usize, f64)> = plan
        .ordered
        .iter()
        .enumerate()
        .filter_map(|(ord_i, lp)| {
            if lp.region_id < is_handled.len() && is_handled[lp.region_id] {
                return None;
            }
            if draft.is_boundary_region(lp.region_id) {
                return None;
            }
            let reg = &draft.regions[lp.region_id];
            if reg.is_lineart
                || lp.group == SemanticGroup::Frame
                || lp.group == SemanticGroup::Background
            {
                return None;
            }
            if reg.slot == ColorSlot::Eyes && !roi_layers.is_empty() && reg.area < 4500 {
                return None;
            }
            if reg.area < 85 {
                return None;
            }
            let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
            let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
            let fill = reg.area as f64 / (bw * bh);
            if fill < 0.13 && reg.area < 3600 {
                return None;
            }
            let imp = (reg.area as f64)
                * if reg.slot == ColorSlot::Skin || reg.slot == ColorSlot::SkinShadow {
                    4.0
                } else if reg.slot == ColorSlot::OutfitAccent || reg.slot == ColorSlot::Highlight {
                    3.5
                } else if lp.group == SemanticGroup::FrontHair {
                    2.4
                } else {
                    1.0
                };
            Some((ord_i, imp))
        })
        .collect();

    ranked_plans.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_regions = ((region_budget as f64) * 0.72).round().clamp(32.0, 120.0) as usize;
    ranked_plans.truncate(max_regions);
    ranked_plans.sort_by_key(|&(ord_i, _)| ord_i);

    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let expand_px = (outline_width.clamp(0.0, 8.0) as f64) * 2.0;
    let builtin_frame_bbox: Option<[u32; 4]> = plan
        .ordered
        .iter()
        .find(|lp| lp.group == SemanticGroup::Frame)
        .map(|lp| draft.regions[lp.region_id].bbox);

    struct RegionBatch {
        tier: u8,
        group: SemanticGroup,
        outlines: Vec<ArtisanSticker>,
        fills: Vec<ArtisanSticker>,
        sil_prims: Vec<Sticker>,
    }

    let batches: Vec<RegionBatch> = ranked_plans
        .par_iter()
        .map(|&(ord_i, _)| {
            let lp = &plan.ordered[ord_i];
            let reg = &draft.regions[lp.region_id];
            let rec = &draft.recipes[reg.recipe_idx];
            let fill_pid = PALETTE_IDS[rec.base_idx];

            let max_prims: usize = if reg.slot == ColorSlot::Skin {
                4
            } else if lp.group == SemanticGroup::Frame {
                10
            } else if reg.area > 60_000 {
                12
            } else if reg.area > 20_000 {
                8
            } else if reg.area > 4_500 {
                5
            } else if reg.area > 900 {
                3
            } else {
                2
            };

            let pad = if lp.has_dark_border { 8 } else { 5 };
            let tm = plan.build_tri_mask_smooth(draft, lp.region_id, pad);
            let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
            let mut rem_in: usize;
            let stop_rem = ((tm.m_in_count as f64) * 0.025).max(32.0) as usize;

            let in_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            let allow_rare_icon = !in_face && !reg.is_lineart && reg.slot == ColorSlot::OutfitAccent;

            let pboxes: &[[u32; 4]] = if matches!(
                reg.slot,
                ColorSlot::Eyes | ColorSlot::Skin | ColorSlot::SkinShadow
            ) {
                &[]
            } else {
                &protect_boxes
            };
            let out_pen = if reg.angularity >= 0.52 { 4.6 } else { 4.2 };

            let mut fitted_prims: Vec<Sticker> = if reg.angularity >= 0.52 {
                fit_angular_polygon_chain(
                    &tm,
                    &mut uncovered,
                    fill_pid,
                    max_prims,
                    out_pen,
                    pboxes,
                    reg.angularity,
                    SolverMode::SmoothVector,
                )
            } else {
                fit_g1_ellipse_chain(
                    &tm,
                    &mut uncovered,
                    fill_pid,
                    max_prims,
                    out_pen,
                    pboxes,
                    SolverMode::SmoothVector,
                )
            };
            rem_in = uncovered.iter().filter(|&&u| u).count();
            for _ in fitted_prims.len()..max_prims {
                if rem_in <= stop_rem {
                    break;
                }
                let Some((prim, _sc, _hit, peak_r)) = fit_smooth_primitive(
                    &tm,
                    &uncovered,
                    fill_pid,
                    allow_rare_icon,
                    out_pen,
                    pboxes,
                    reg.angularity,
                    SolverMode::SmoothVector,
                ) else {
                    break;
                };
                let newly = mark_covered(&prim, &tm, &mut uncovered);
                if newly < 28 {
                    break;
                }
                rem_in = rem_in.saturating_sub(newly);
                fitted_prims.push(prim);
                if peak_r < 2.2 && rem_in * 100 < tm.m_in_count * 4 {
                    break;
                }
            }

            let mut outlines: Vec<ArtisanSticker> = Vec::new();
            let want_group_outline = expand_px > 0.5
                && lp.has_dark_border
                && draft.lineart_style != LineartStyle::None
                && !reg.is_skin_glaze_member
                && lp.group != SemanticGroup::Background
                && lp.group != SemanticGroup::Frame
                && reg.area >= 750
                && !fitted_prims.is_empty();

            if want_group_outline {
                let raw_outlines = build_concentric_offset_stickers(
                    &fitted_prims,
                    expand_px,
                    draft.lineart_paster_id,
                );
                for (pi, o_s) in raw_outlines.into_iter().enumerate() {
                    if transparent_mode && outline_spills_outside_fg(&o_s, &draft.fg_mask) {
                        continue;
                    }
                    outlines.push(ArtisanSticker {
                        sticker: o_s,
                        meta: SemanticLayerMeta {
                            id: format!("smooth_reg{}_out_{pi}", reg.id),
                            name: format!("{}·同形粗描边", reg.slot.display_name()),
                            group: lp.group,
                            color_slot: ColorSlot::Lineart,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "smooth_concentric_outline".to_string(),
                        },
                    });
                }
            }

            let mut sil_prims: Vec<Sticker> = Vec::new();
            let in_subject_frame = builtin_frame_bbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let rcx = (reg.bbox[0] + reg.bbox[2]) / 2;
                    let rcy = (reg.bbox[1] + reg.bbox[3]) / 2;
                    rcx >= fx0 && rcx <= fx1 && rcy >= fy0 && rcy <= fy1
                })
                .unwrap_or(true);
            if in_subject_frame
                && lp.group != SemanticGroup::Background
                && lp.group != SemanticGroup::Frame
                && reg.slot != ColorSlot::Eyes
            {
                for p in &fitted_prims {
                    if p.area() >= 600.0 {
                        sil_prims.push(p.clone());
                    }
                }
            }

            let mut fills: Vec<ArtisanSticker> = Vec::with_capacity(fitted_prims.len());
            for (pi, mut p) in fitted_prims.into_iter().enumerate() {
                p.transparency = 100;
                fills.push(ArtisanSticker {
                    sticker: p,
                    meta: SemanticLayerMeta {
                        id: format!("smooth_reg{}_fill_{pi}", reg.id),
                        name: format!("{}·纯实色面 #{}", reg.slot.display_name(), reg.id),
                        group: lp.group,
                        color_slot: reg.slot.clone(),
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "smooth_fill".to_string(),
                    },
                });
            }

            RegionBatch {
                tier: lp.z_tier,
                group: lp.group,
                outlines,
                fills,
                sil_prims,
            }
        })
        .collect();

    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(subject_budget);
    let mut outline_fill_pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut raw_sil: Vec<Sticker> = Vec::new();
    let mut inserted_rois = false;

    let mut i = 0usize;
    while i < batches.len() {
        let cur_tier = batches[i].tier;
        let cur_group = batches[i].group;
        let mut j = i + 1;
        while j < batches.len() && batches[j].tier == cur_tier && batches[j].group == cur_group {
            j += 1;
        }

        if !inserted_rois && cur_tier >= 3 {
            for item in &roi_layers {
                if out.len() < subject_budget {
                    out.push(item.clone());
                }
            }
            inserted_rois = true;
        }

        let mut group_outlines: Vec<(ArtisanSticker, Option<usize>)> = Vec::new();
        let mut group_fills: Vec<ArtisanSticker> = Vec::new();

        for b in &batches[i..j] {
            raw_sil.extend(b.sil_prims.iter().cloned());
            let same_count = b.outlines.len() == b.fills.len() && !b.outlines.is_empty();
            let fill_base = group_fills.len();
            for (k, o) in b.outlines.iter().enumerate() {
                group_outlines.push((
                    o.clone(),
                    if same_count {
                        Some(fill_base + k)
                    } else {
                        None
                    },
                ));
            }
            group_fills.extend(b.fills.iter().cloned());
        }

        let mut emitted_out_links: Vec<(usize, usize)> = Vec::new();
        for (o, fill_rel) in group_outlines {
            if out.len() + face_reserved < subject_budget || inserted_rois {
                if out.len() < subject_budget {
                    let oi = out.len();
                    out.push(o);
                    if let Some(rel) = fill_rel {
                        emitted_out_links.push((oi, rel));
                    }
                }
            }
        }
        let fill_start = out.len();
        for f in group_fills {
            if out.len() + face_reserved < subject_budget || inserted_rois {
                if out.len() < subject_budget {
                    out.push(f);
                }
            }
        }
        let fill_end = out.len();
        for (oi, rel) in emitted_out_links {
            let fi = fill_start + rel;
            if fi < fill_end {
                outline_fill_pairs.push((oi, fi, expand_px));
            }
        }

        i = j;
    }

    if !inserted_rois {
        for item in roi_layers {
            if out.len() < subject_budget {
                out.push(item);
            }
        }
    }

    raw_sil.sort_by(|a, b| b.area().total_cmp(&a.area()));
    let mut silhouette_prims: Vec<Sticker> = Vec::with_capacity(26);
    for cand in raw_sil {
        let (cx, cy) = cand.center();
        let rc = 0.45 * cand.size_x.min(cand.size_y);
        let contained = silhouette_prims.iter().any(|big| {
            let (bx, by) = big.center();
            let rb = 0.42 * big.size_x.min(big.size_y);
            big.area() > cand.area() * 1.6 && (cx - bx).hypot(cy - by) + rc * 0.85 <= rb
        });
        if !contained {
            silhouette_prims.push(cand);
            if silhouette_prims.len() >= 26 {
                break;
            }
        }
    }

    SmoothDecompResult {
        layers: out,
        outline_fill_pairs,
        silhouette_prims,
    }
}

// =============================================================================
// L0 多层次背景 + 装饰件提取 & 数据驱动 FeatureRoi 纯实色冷启动
// =============================================================================

/// 背景与装饰件（多层次条带/弧环/射线/五角星/圆点/菱形）提取结果。
#[derive(Debug, Clone)]
pub struct PosterBgResult {
    /// `L0` 背景贴纸（纯实色 `Transparency = 100`）
    pub bg_layers: Vec<ArtisanSticker>,
    /// 背景中精准识别的独立装饰件（5 尖角真五角星 `361367`、圆点 `361362`、旋转菱形 `361360`）
    pub ornament_layers: Vec<ArtisanSticker>,
    /// 已被提取为背景/装饰件的区域 ID
    pub handled_region_ids: Vec<usize>,
    /// 纯人物主体的紧致 ROI 包围盒
    pub subject_roi: [u32; 4],
}

fn count_radial_peaks(
    draft: &CelDraft,
    region_id: usize,
    bbox: [u32; 4],
) -> (usize, f64, f64, f64, f64, f64, f64, f64, f64) {
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut cnt = 0usize;
    let w = CANVAS_W as usize;

    for y in bbox[1]..bbox[3] {
        let row = (y as usize) * w;
        for x in bbox[0]..bbox[2] {
            if draft.label_map[row + x as usize] == region_id as i32 {
                sx += x as f64 + 0.5;
                sy += y as f64 + 0.5;
                cnt += 1;
            }
        }
    }
    if cnt < 20 {
        return (0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    }
    let cx = sx / cnt as f64;
    let cy = sy / cnt as f64;

    const BINS: usize = 72;
    let mut max_r = [0.0f64; BINS];
    for y in bbox[1]..bbox[3] {
        let row = (y as usize) * w;
        for x in bbox[0]..bbox[2] {
            if draft.label_map[row + x as usize] == region_id as i32 {
                let dx = (x as f64 + 0.5) - cx;
                let dy = (y as f64 + 0.5) - cy;
                let r = dx.hypot(dy);
                let mut ang = dy.atan2(dx).to_degrees();
                if ang < 0.0 {
                    ang += 360.0;
                }
                let b = ((ang / 5.0).floor() as usize) % BINS;
                if r > max_r[b] {
                    max_r[b] = r;
                }
            }
        }
    }
    for i in 0..BINS {
        if max_r[i] < 1e-3 {
            let prev = max_r[(i + BINS - 1) % BINS];
            let next = max_r[(i + 1) % BINS];
            max_r[i] = 0.5 * (prev + next);
        }
    }
    let mut sm = [0.0f64; BINS];
    for i in 0..BINS {
        sm[i] = 0.25 * max_r[(i + BINS - 1) % BINS]
            + 0.5 * max_r[i]
            + 0.25 * max_r[(i + 1) % BINS];
    }
    let mean_r = (sm.iter().sum::<f64>() / BINS as f64).max(1e-3);
    let mut min_val = f64::MAX;
    let mut max_val = 0.0f64;
    for &v in &sm {
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
    }
    let ratio = if max_val > 1e-3 { min_val / max_val } else { 1.0 };

    let harm = |k: usize| -> f64 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &rv) in sm.iter().enumerate() {
            let ang = 2.0 * std::f64::consts::PI * (k * i) as f64 / BINS as f64;
            re += rv * ang.cos();
            im += rv * ang.sin();
        }
        (2.0 / BINS as f64) * re.hypot(im) / mean_r
    };
    let a3 = harm(3);
    let a4 = harm(4);
    let a5 = harm(5);
    let a6 = harm(6);

    let mut cand_peaks: Vec<(usize, f64)> = Vec::new();
    for i in 0..BINS {
        let p = sm[(i + BINS - 1) % BINS];
        let c = sm[i];
        let n = sm[(i + 1) % BINS];
        if c >= p && c >= n && c >= mean_r * 1.025 && c >= min_val * 1.075 {
            cand_peaks.push((i, c));
        }
    }
    cand_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut kept: Vec<usize> = Vec::new();
    for (idx, _) in cand_peaks {
        let far = kept.iter().all(|&k| {
            let d = idx.abs_diff(k);
            d.min(BINS - d) >= 8
        });
        if far {
            kept.push(idx);
        }
    }
    (kept.len(), cx, cy, max_val, ratio, a4, a5, a3, a6)
}

/// 向后兼容入口：使用默认 `L0` 预算提取背景与装饰件。
pub fn extract_smooth_poster_bg_and_ornaments(
    draft: &CelDraft,
    plan: &DepthPlan,
) -> PosterBgResult {
    extract_l0_background_and_ornaments(draft, plan, 260)
}

/// 对局部一段有序点集拟合“同色外弧椭圆 + 背景色内弧椭圆”双椭圆月牙遮挡组合。
fn fit_crescent_arc_on_points(
    draft: &CelDraft,
    rid: usize,
    pts: &[[f64; 2]],
    fg_pid: i32,
    bg_pid: i32,
    min_hit_frac: f64,
) -> Option<(Sticker, Sticker)> {
    if fg_pid == bg_pid || pts.len() < 40 {
        return None;
    }
    let w_full = CANVAS_W as usize;
    let n = pts.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx /= n;
    my /= n;
    let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let ux = theta.cos();
    let uy = theta.sin();
    let nx = -uy;
    let ny = ux;

    let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    let (mut bx0, mut by0, mut bx1, mut by1) = (CANVAS_W as f64, CANVAS_H as f64, 0.0f64, 0.0f64);
    for p in pts {
        bx0 = bx0.min(p[0]);
        by0 = by0.min(p[1]);
        bx1 = bx1.max(p[0]);
        by1 = by1.max(p[1]);
        let dx = p[0] - mx;
        let dy = p[1] - my;
        let u = dx * ux + dy * uy;
        let v = dx * nx + dy * ny;
        umin = umin.min(u);
        umax = umax.max(u);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let chord = (umax - umin).max(16.0);
    let span_v = (vmax - vmin).max(4.0);
    let mut u_end_sum_v = 0.0f64;
    let mut u_end_cnt = 0usize;
    let mut u_mid_sum_v = 0.0f64;
    let mut u_mid_cnt = 0usize;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        let u = dx * ux + dy * uy;
        let v = dx * nx + dy * ny;
        let rel_u = ((u - umin) / chord) - 0.5;
        if rel_u.abs() >= 0.34 {
            u_end_sum_v += v;
            u_end_cnt += 1;
        } else if rel_u.abs() <= 0.16 {
            u_mid_sum_v += v;
            u_mid_cnt += 1;
        }
    }
    if u_end_cnt < 3 || u_mid_cnt < 3 {
        return None;
    }
    let v_end = u_end_sum_v / u_end_cnt as f64;
    let v_mid = u_mid_sum_v / u_mid_cnt as f64;
    let arc_bow = v_mid - v_end;
    if arc_bow.abs() < 2.2 {
        return None;
    }
    let concave_sign = if arc_bow > 0.0 { -1.0 } else { 1.0 };
    let est_thick = (pts.len() as f64 / chord).clamp(2.4, 11.5);
    let rot = (theta.to_degrees().round() as i32).rem_euclid(360);

    let pad = 16usize;
    let gx0 = (bx0.floor() as usize).saturating_sub(pad);
    let gy0 = (by0.floor() as usize).saturating_sub(pad);
    let gx1 = (bx1.ceil() as usize + pad).min(w_full);
    let gy1 = (by1.ceil() as usize + pad).min(CANVAS_H as usize);

    let score_pair = |outer: &Sticker, inner: &Sticker| -> (f64, usize, usize) {
        let (ocx, ocy) = outer.center();
        let (icx, icy) = inner.center();
        let mut hit = 0usize;
        let mut out_err = 0usize;
        for y in (gy0..gy1).step_by(2) {
            let py = y as f32 + 0.5;
            let row = y * w_full;
            for x in (gx0..gx1).step_by(2) {
                let px = x as f32 + 0.5;
                let d_out = eval_shape_sdf(
                    SHAPE_ELLIPSE,
                    px,
                    py,
                    ocx as f32,
                    ocy as f32,
                    outer.size_x as f32,
                    outer.size_y as f32,
                    outer.rotation as f32,
                );
                if d_out > 0.0 {
                    continue;
                }
                let d_in = eval_shape_sdf(
                    SHAPE_ELLIPSE,
                    px,
                    py,
                    icx as f32,
                    icy as f32,
                    inner.size_x as f32,
                    inner.size_y as f32,
                    inner.rotation as f32,
                );
                if d_in <= 0.0 {
                    continue;
                }
                if draft.label_map[row + x] == rid as i32 {
                    hit += 1;
                } else {
                    out_err += 1;
                }
            }
        }
        let sc = hit as f64 - 1.35 * out_err as f64;
        (sc, hit, out_err)
    };

    let umid = 0.5 * (umin + umax);
    let v_outer_center = v_mid + concave_sign * span_v * 0.65;
    let base_cx = mx + umid * ux + v_outer_center * nx;
    let base_cy = my + umid * uy + v_outer_center * ny;

    let mut best_pair: Option<(Sticker, Sticker)> = None;
    let mut best_sc = 18.0f64;
    for &w_mul in &[1.02, 1.15, 1.30] {
        for &h_mul in &[1.45, 1.95, 2.55] {
            let ow = (chord * w_mul).clamp(16.0, 420.0);
            let oh = (span_v * h_mul).clamp(14.0, 320.0);
            for &shift_mul in &[0.75, 1.05, 1.45] {
                let shift = (est_thick * shift_mul).clamp(2.2, 14.0);
                let mut outer =
                    Sticker::new_centered(SHAPE_ELLIPSE, fg_pid, base_cx, base_cy, ow, oh, rot, 100);
                let mut inner = Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    bg_pid,
                    base_cx + concave_sign * shift * nx,
                    base_cy + concave_sign * shift * ny,
                    (ow * 0.96).max(12.0),
                    (oh * 0.94).max(10.0),
                    rot,
                    100,
                );
                if !enforce_paired_carve_joint_bounds(&mut outer, &mut inner, 1.5) {
                    continue;
                }
                let (sc, hit, out_err) = score_pair(&outer, &inner);
                if sc > best_sc
                    && (hit as f64) * 4.0 >= (pts.len() as f64) * min_hit_frac
                    && out_err < hit * 2
                {
                    best_sc = sc;
                    best_pair = Some((outer, inner));
                }
            }
        }
    }
    best_pair
}

/// 分段双椭圆月牙弧线拟合：长弧（`> 90°` 或单对拟合覆盖不足）自动按主轴分段切分为 2~3 对切向连续的月牙组合。
fn fit_multi_crescent_arcs(
    draft: &CelDraft,
    rid: usize,
    fg_pid: i32,
    bg_pid: i32,
) -> Vec<(Sticker, Sticker)> {
    if fg_pid == bg_pid {
        return Vec::new();
    }
    let Some(reg) = draft.regions.get(rid) else {
        return Vec::new();
    };
    let [x0, y0, x1, y1] = reg.bbox;
    let bw = (x1 - x0).max(1) as f64;
    let bh = (y1 - y0).max(1) as f64;
    let bbox_fill = reg.area as f64 / (bw * bh);
    if reg.area < 120 || reg.area > 22_000 || bbox_fill > 0.36 {
        return Vec::new();
    }

    let w_full = CANVAS_W as usize;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(reg.area);
    for y in y0..y1 {
        let row = (y as usize) * w_full;
        for x in x0..x1 {
            if draft.label_map[row + x as usize] == rid as i32 {
                pts.push([x as f64 + 0.5, y as f64 + 0.5]);
            }
        }
    }
    if pts.len() < 80 {
        return Vec::new();
    }

    // 先尝试整体单对双椭圆月牙
    if pts.len() < 1_800 {
        if let Some(pair) = fit_crescent_arc_on_points(draft, rid, &pts, fg_pid, bg_pid, 0.35) {
            return vec![pair];
        }
    }

    // 按主轴排序并拆分为 2~3 段切向连续子弧（解决 >90° 长弧曲率拐折）
    let n = pts.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for p in &pts {
        mx += p[0];
        my += p[1];
    }
    mx /= n;
    my /= n;
    let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
    for p in &pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let ux = theta.cos();
    let uy = theta.sin();
    let mut proj: Vec<(f64, [f64; 2])> = pts
        .iter()
        .map(|&p| ((p[0] - mx) * ux + (p[1] - my) * uy, p))
        .collect();
    proj.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n_segs = if pts.len() >= 1_400 { 3 } else { 2 };
    let chunk_sz = (proj.len() / n_segs).max(1);
    let mut pairs = Vec::with_capacity(n_segs);
    for chunk in proj.chunks(chunk_sz).take(n_segs) {
        let sub_pts: Vec<[f64; 2]> = chunk.iter().map(|x| x.1).collect();
        if let Some(pair) = fit_crescent_arc_on_points(draft, rid, &sub_pts, fg_pid, bg_pid, 0.25) {
            pairs.push(pair);
        }
    }
    if pairs.is_empty() {
        if let Some(pair) = fit_crescent_arc_on_points(draft, rid, &pts, fg_pid, bg_pid, 0.18) {
            pairs.push(pair);
        }
    }
    if pairs.is_empty() {
        return pairs;
    }

    // 门控：校验所有双椭圆月牙合集相对原区域的 IoU >= 0.45，且不溢出区域 bbox > 35%（防 gojo 虚假巨型青圆月）
    let [rx0, ry0, rx1, ry1] = reg.bbox;
    let mut ux0 = rx0 as f64;
    let mut uy0 = ry0 as f64;
    let mut ux1 = rx1 as f64;
    let mut uy1 = ry1 as f64;
    for (outer, _) in &pairs {
        let (ocx, ocy) = outer.center();
        let rad = 0.5 * outer.size_x.hypot(outer.size_y);
        ux0 = ux0.min((ocx - rad).floor());
        uy0 = uy0.min((ocy - rad).floor());
        ux1 = ux1.max((ocx + rad).ceil());
        uy1 = uy1.max((ocy + rad).ceil());
    }
    let gx0 = (ux0.max(0.0) as usize).min(w_full);
    let gy0 = (uy0.max(0.0) as usize).min(CANVAS_H as usize);
    let gx1 = (ux1.ceil() as usize).min(w_full);
    let gy1 = (uy1.ceil() as usize).min(CANVAS_H as usize);
    let mut hit = 0usize;
    let mut arc_union = 0usize;
    let mut spill_bbox = 0usize;
    let mut reg_cnt = 0usize;
    for y in (gy0..gy1).step_by(2) {
        let py = y as f32 + 0.5;
        let row = y * w_full;
        for x in (gx0..gx1).step_by(2) {
            let px = x as f32 + 0.5;
            let in_reg = draft.label_map[row + x] == rid as i32;
            if in_reg {
                reg_cnt += 1;
            }
            let in_arc = pairs.iter().any(|(outer, inner)| {
                let (ocx, ocy) = outer.center();
                let d_out = eval_shape_sdf(
                    SHAPE_ELLIPSE,
                    px,
                    py,
                    ocx as f32,
                    ocy as f32,
                    outer.size_x as f32,
                    outer.size_y as f32,
                    outer.rotation as f32,
                );
                if d_out > 0.0 {
                    return false;
                }
                let (icx, icy) = inner.center();
                let d_in = eval_shape_sdf(
                    SHAPE_ELLIPSE,
                    px,
                    py,
                    icx as f32,
                    icy as f32,
                    inner.size_x as f32,
                    inner.size_y as f32,
                    inner.rotation as f32,
                );
                d_in > 0.0
            });
            if in_arc {
                arc_union += 1;
                if in_reg {
                    hit += 1;
                }
                if (x as u32) < rx0 || (x as u32) >= rx1 || (y as u32) < ry0 || (y as u32) >= ry1 {
                    spill_bbox += 1;
                }
            }
        }
    }
    let union_cnt = reg_cnt + arc_union.saturating_sub(hit);
    let iou = if union_cnt > 0 { hit as f64 / union_cnt as f64 } else { 0.0 };
    if iou < 0.45 || arc_union == 0 || spill_bbox * 100 > arc_union * 35 {
        return Vec::new();
    }
    pairs
}

/// 在 `BgMode::Keep` 下按 `z_tier == 0` / `is_bg_band` 分配 `10–25%` 自适应预算，
/// 铺设多层渐变条带、彩虹横条、外围弧环、射线及独立装饰件（全部 `Transparency = 100` 纯实色）；
/// 在 `BgMode::Transparent` 下亦直接提取独立漂浮几何装饰件，防止模切扩边引出灰环。
pub fn extract_l0_background_and_ornaments(
    draft: &CelDraft,
    plan: &DepthPlan,
    subject_budget: usize,
) -> PosterBgResult {
    let mut res = PosterBgResult {
        bg_layers: Vec::new(),
        ornament_layers: Vec::new(),
        handled_region_ids: Vec::new(),
        subject_roi: draft.fg_bbox,
    };

    // 1. 收集所有 L0 区域（仅 BgMode::Keep 铺设多层背景带/弧环）
    let l0_plans: Vec<_> = if draft.bg_mode == BgMode::Keep {
        plan.ordered
            .iter()
            .filter(|lp| {
                if draft.is_boundary_region(lp.region_id) {
                    return false;
                }
                let reg = &draft.regions[lp.region_id];
                !reg.is_lineart && (lp.z_tier == 0 || reg.is_bg_band || lp.group == SemanticGroup::Background)
            })
            .collect()
    } else {
        Vec::new()
    };

    let l0_budget = if draft.bg_mode == BgMode::Keep {
        subject_budget.clamp(1, 48)
    } else {
        0
    };

    // 找出最大铺满/跨半画布主背景，用于铺全画布纯实色底板
    let base_lp_opt = l0_plans
        .iter()
        .copied()
        .max_by_key(|lp| draft.regions[lp.region_id].area);

    let mut base_bg_rid: Option<usize> = None;
    let mut base_bg_pid: i32 = PALETTE_IDS[find_nearest_palette_idx(draft.bg_rgb)];
    if let Some(base_lp) = base_lp_opt {
        let reg = &draft.regions[base_lp.region_id];
        if reg.area >= 12_000 {
            let rec = &draft.recipes[reg.recipe_idx];
            base_bg_pid = PALETTE_IDS[rec.base_idx];
            let base_rect = Sticker::new_centered(
                SHAPE_RECT,
                base_bg_pid,
                CANVAS_W as f64 * 0.5,
                CANVAS_H as f64 * 0.5,
                CANVAS_W as f64,
                CANVAS_H as f64,
                0,
                100,
            );
            res.bg_layers.push(ArtisanSticker {
                sticker: base_rect,
                meta: SemanticLayerMeta {
                    id: "l0_bg_base".to_string(),
                    name: format!("L0 背景纯色底·{}", rec.name),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::Background,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "smooth_bg_base".to_string(),
                },
            });
            res.handled_region_ids.push(base_lp.region_id);
            base_bg_rid = Some(base_lp.region_id);
        }
    }

    // 2. 多层次背景条带、彩虹横条、弧环与射线（利用 M_free 允许贴边条带从主体背后无缝穿过！）
    let mut stripe_plans: Vec<_> = l0_plans
        .iter()
        .copied()
        .filter(|lp| {
            Some(lp.region_id) != base_bg_rid && draft.regions[lp.region_id].area >= 140
        })
        .collect();
    stripe_plans.sort_by(|a, b| {
        draft.regions[b.region_id]
            .area
            .cmp(&draft.regions[a.region_id].area)
    });

    for lp in stripe_plans {
        if res.bg_layers.len() >= l0_budget {
            break;
        }
        let rid = lp.region_id;
        let reg = &draft.regions[rid];
        let rec = &draft.recipes[reg.recipe_idx];
        let pid = PALETTE_IDS[rec.base_idx];

        // 高曲率能量细弧线（bbox_fill <= 0.36）优先采用分段双椭圆月牙遮挡组合（五条悟青/紫能量弧）
        if reg.is_bg_band {
            let arc_pairs = fit_multi_crescent_arcs(draft, rid, pid, base_bg_pid);
            if !arc_pairs.is_empty() && res.bg_layers.len() + arc_pairs.len() * 2 <= l0_budget {
                for (ai, (outer_arc, inner_arc)) in arc_pairs.into_iter().enumerate() {
                    res.bg_layers.push(ArtisanSticker {
                        sticker: outer_arc,
                        meta: SemanticLayerMeta {
                            id: format!("l0_arc_out_{rid}_{ai}"),
                            name: format!("L0 弧线外弧 #{rid}-{ai}"),
                            group: SemanticGroup::Background,
                            color_slot: ColorSlot::Background,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "l0_arc_crescent".to_string(),
                        },
                    });
                    res.bg_layers.push(ArtisanSticker {
                        sticker: inner_arc,
                        meta: SemanticLayerMeta {
                            id: format!("l0_arc_in_{rid}_{ai}"),
                            name: format!("L0 弧线内切 #{rid}-{ai}"),
                            group: SemanticGroup::Background,
                            color_slot: ColorSlot::Background,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "l0_arc_crescent".to_string(),
                        },
                    });
                }
                res.handled_region_ids.push(rid);
                continue;
            }
        }

        let mut tm = plan.build_tri_mask(draft, rid, 6);
        // L0 层的 M_free 扩展至所有主体 (z_tier >= 1)，允许渐变横条/射线无缝延展在角色背后！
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
                    let other_z = plan.region_z_rank[lbl as usize];
                    let other_tier = plan
                        .ordered
                        .iter()
                        .find(|x| x.region_id == lbl as usize)
                        .map(|x| x.z_tier)
                        .unwrap_or(1);
                    if other_tier >= 1 || other_z > lp.z_order {
                        tm.data[row + sx] = 2;
                    }
                }
            }
        }
        if tm.m_in_count < 160 {
            continue;
        }
        let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
        let reg_bw = (reg.bbox[2].saturating_sub(reg.bbox[0])).max(1) as f64;
        let reg_bh = (reg.bbox[3].saturating_sub(reg.bbox[1])).max(1) as f64;
        let is_rect_stripe = reg.area >= 1_200 && (reg_bw >= reg_bh * 2.0 || reg_bh >= reg_bw * 2.0 || reg.angularity >= 0.45);
        let mut rem = tm.m_in_count;
        let stop_rem = ((tm.m_in_count as f64) * 0.05).max(32.0) as usize;
        let max_prims = if reg.area >= 40_000 { 4 } else if reg.area >= 8_000 { 3 } else { 2 };
        let mut fitted_any = false;
        let mut prims_emit: Vec<Sticker> = Vec::new();
        if is_rect_stripe {
            let poly = fit_angular_polygon_chain(
                &tm,
                &mut uncovered,
                pid,
                max_prims,
                2.2,
                &[],
                reg.angularity.max(0.55),
                SolverMode::FineCarve,
            );
            for mut p in poly {
                p.transparency = 100;
                prims_emit.push(p);
            }
            rem = uncovered.iter().filter(|&&u| u).count();
        }
        for _pi in prims_emit.len()..max_prims {
            if rem <= stop_rem || res.bg_layers.len() + prims_emit.len() >= l0_budget {
                break;
            }
            let Some((mut prim, _, _, _)) = fit_smooth_primitive(
                &tm,
                &uncovered,
                pid,
                false,
                2.2,
                &[],
                if is_rect_stripe { reg.angularity.max(0.55) } else { reg.angularity },
                if is_rect_stripe { SolverMode::FineCarve } else { SolverMode::SmoothVector },
            ) else {
                break;
            };
            prim.transparency = 100;
            let newly = mark_covered(&prim, &tm, &mut uncovered);
            if newly < 36 {
                break;
            }
            rem = rem.saturating_sub(newly);
            prims_emit.push(prim);
        }
        for (pi, prim) in prims_emit.into_iter().enumerate() {
            if res.bg_layers.len() >= l0_budget {
                break;
            }
            fitted_any = true;
            res.bg_layers.push(ArtisanSticker {
                sticker: prim,
                meta: SemanticLayerMeta {
                    id: format!("l0_band_{rid}_{pi}"),
                    name: format!("L0 背景带/弧环 #{rid}-{pi}"),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::Background,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "l0_bg_band".to_string(),
                },
            });
        }
        if fitted_any {
            res.handled_region_ids.push(rid);
        }
    }

    // 3. 独立漂浮几何装饰件识别（5 尖角真五角星 / 4 角星芒 / 圆点 / 旋转菱形）
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let mut subj_x0 = CANVAS_W;
    let mut subj_y0 = CANVAS_H;
    let mut subj_x1 = 0u32;
    let mut subj_y1 = 0u32;
    let handled_set: Vec<bool> = {
        let mut v = vec![false; draft.regions.len()];
        for &id in &res.handled_region_ids {
            if id < v.len() {
                v[id] = true;
            }
        }
        v
    };

    for lp in &plan.ordered {
        let rid = lp.region_id;
        if (rid < handled_set.len() && handled_set[rid]) || draft.is_boundary_region(rid) {
            continue;
        }
        let reg = &draft.regions[rid];
        if reg.is_lineart || reg.area < 120 || reg.area > 28_000 {
            if !reg.is_lineart && lp.group != SemanticGroup::Frame && reg.area >= 300 {
                subj_x0 = subj_x0.min(reg.bbox[0]);
                subj_y0 = subj_y0.min(reg.bbox[1]);
                subj_x1 = subj_x1.max(reg.bbox[2]);
                subj_y1 = subj_y1.max(reg.bbox[3]);
            }
            continue;
        }
        let in_face = fbox
            .map(|[fx0, fy0, fx1, fy1]| {
                reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
            })
            .unwrap_or(false);
        if in_face || lp.group == SemanticGroup::Frame {
            subj_x0 = subj_x0.min(reg.bbox[0]);
            subj_y0 = subj_y0.min(reg.bbox[1]);
            subj_x1 = subj_x1.max(reg.bbox[2]);
            subj_y1 = subj_y1.max(reg.bbox[3]);
            continue;
        }

        let mut edge_total = 0usize;
        let mut edge_bg = 0usize;
        let is_l0_bg = |l: i32, p_idx: usize| -> bool {
            if l < 0 {
                draft.bg_mode == BgMode::Transparent || draft.fg_mask[p_idx] < 128
            } else {
                let lu = l as usize;
                (lu < handled_set.len() && handled_set[lu]) || draft.regions[lu].is_bg_band
            }
        };
        for y in reg.bbox[1]..reg.bbox[3] {
            let row = (y as usize) * w;
            for x in reg.bbox[0]..reg.bbox[2] {
                let idx = row + x as usize;
                if draft.label_map[idx] != rid as i32 {
                    continue;
                }
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nx1 = x as i32 + dx;
                    let ny1 = y as i32 + dy;
                    if nx1 < 0 || nx1 >= w as i32 || ny1 < 0 || ny1 >= h as i32 {
                        continue;
                    }
                    let nidx1 = (ny1 as usize) * w + (nx1 as usize);
                    let nl1 = draft.label_map[nidx1];
                    if nl1 == rid as i32 {
                        continue;
                    }
                    edge_total += 1;
                    if is_l0_bg(nl1, nidx1) {
                        edge_bg += 1;
                    }
                }
            }
        }
        // 严格独立装饰件门控：edge_bg >= 92%（消除 4cb56b46 26 碎片误锁！）
        if edge_total < 12 || edge_bg * 100 < edge_total * 92 {
            subj_x0 = subj_x0.min(reg.bbox[0]);
            subj_y0 = subj_y0.min(reg.bbox[1]);
            subj_x1 = subj_x1.max(reg.bbox[2]);
            subj_y1 = subj_y1.max(reg.bbox[3]);
            continue;
        }

        let rec = &draft.recipes[reg.recipe_idx];
        let reg_bw = (reg.bbox[2] - reg.bbox[0]).max(1) as f64;
        let reg_bh = (reg.bbox[3] - reg.bbox[1]).max(1) as f64;
        let reg_fill = reg.area as f64 / (reg_bw * reg_bh);
        // 严禁把透明底散落亮点/黄星外围的抗锯齿烟灰/灰绿/古金残环当成独立装饰层发射
        if (matches!(rec.base_idx, 5 | 18) && (draft.bg_mode == BgMode::Transparent || reg.area < 1400))
            || (rec.base_idx == 14 && reg.area < 1400 && reg_fill < 0.36)
        {
            res.handled_region_ids.push(rid);
            continue;
        }
        let base_pid = PALETTE_IDS[rec.base_idx];
        let (peaks, cx, cy, max_r, r_ratio, a4, a5, a3, a6) =
            count_radial_peaks(draft, rid, reg.bbox);
        let bw = (reg.bbox[2] - reg.bbox[0]).max(10) as f64;
        let bh = (reg.bbox[3] - reg.bbox[1]).max(10) as f64;
        let tm = plan.build_tri_mask(draft, rid, 6);
        let uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();

        let fit_best_single =
            |shape_id: i32, rots: &[i32], sz_mults: &[f64]| -> (Sticker, f64) {
                let mut best = Sticker::new_centered(shape_id, base_pid, cx, cy, bw, bh, 0, 100);
                let mut best_iou = -1.0f64;
                for &rot in rots {
                    for &sm in sz_mults {
                        let s_dim = (max_r * 2.0 * sm).max(10.0);
                        for &(sw, sh) in &[(s_dim, s_dim), (bw * sm, bh * sm)] {
                            let mut c =
                                Sticker::new_centered(shape_id, base_pid, cx, cy, sw, sh, rot, 100);
                            clamp_sticker(&mut c);
                            let (_, hit, out) =
                                score_primitive_on_trimask(&c, &tm, &uncovered, 1, 1.0, &[]);
                            let iou = hit as f64 / (reg.area + out).max(1) as f64;
                            if iou > best_iou {
                                best_iou = iou;
                                best = c;
                            }
                        }
                    }
                }
                for &(d, dr) in &[(4.0f64, 4i32), (1.5, 2), (0.6, 1)] {
                    let (bcx, bcy) = best.center();
                    let props = [
                        Sticker::new_centered(shape_id, base_pid, bcx + d, bcy, best.size_x, best.size_y, best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx - d, bcy, best.size_x, best.size_y, best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy + d, best.size_x, best.size_y, best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy - d, best.size_x, best.size_y, best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy, (best.size_x + d * 1.4).max(10.0), (best.size_y + d * 1.4).max(10.0), best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy, (best.size_x - d * 1.4).max(10.0), (best.size_y - d * 1.4).max(10.0), best.rotation, 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy, best.size_x, best.size_y, (best.rotation + dr).rem_euclid(360), 100),
                        Sticker::new_centered(shape_id, base_pid, bcx, bcy, best.size_x, best.size_y, (best.rotation - dr).rem_euclid(360), 100),
                    ];
                    for mut c in props {
                        clamp_sticker(&mut c);
                        let (_, hit, out) =
                            score_primitive_on_trimask(&c, &tm, &uncovered, 1, 1.0, &[]);
                        let iou = hit as f64 / (reg.area + out).max(1) as f64;
                        if iou > best_iou + 0.001 {
                            best_iou = iou;
                            best = c;
                        }
                    }
                }
                (best, best_iou)
            };

        let mut emitted_prims: Vec<Sticker> = Vec::new();
        let rots_star: Vec<i32> = (0..72).step_by(3).collect();
        let (st_cand, iou_star) = fit_best_single(SHAPE_STAR, &rots_star, &[1.02, 1.12, 1.22]);
        let (ell, iou_e) = fit_best_single(SHAPE_ELLIPSE, &[0, 30, 60, 90], &[0.96, 1.02]);
        let (rect, iou_r) =
            fit_best_single(SHAPE_RECT, &[0, 15, 30, 45, 60, 75], &[0.86, 0.96, 1.02]);
        let is_five_point_star = (a5 >= 0.024 && a5 > a4 * 1.15 && a5 > a3 * 1.15 && a5 > a6 * 1.15)
            || (peaks == 5 && r_ratio < 0.88 && a5 >= a4 * 0.95)
            || (iou_star >= 0.72
                && iou_star > iou_e + 0.02
                && iou_star > iou_r + 0.02
                && a5 >= a4);
        let mut is_four_point_sparkle =
            !is_five_point_star && reg.area >= 220 && a4 >= 0.125 && a4 > a5 * 1.40 && r_ratio < 0.64;
        let sparkle_pair = if is_four_point_sparkle {
            let span = (max_r * 1.92).max(14.0);
            let thick = (span * 0.36).max(10.0);
            let s1 = Sticker::new_centered(SHAPE_ELLIPSE, base_pid, cx, cy, span, thick, 0, 100);
            let s2 = Sticker::new_centered(SHAPE_ELLIPSE, base_pid, cx, cy, thick, span, 0, 100);
            let (mut hit2, mut out2) = (0usize, 0usize);
            for ly in 0..tm.h {
                let py = (tm.y0 as usize + ly) as f32 + 0.5;
                for lx in 0..tm.w {
                    let px = (tm.x0 as usize + lx) as f32 + 0.5;
                    let d1 = eval_shape_sdf(SHAPE_ELLIPSE, px, py, cx as f32, cy as f32, s1.size_x as f32, s1.size_y as f32, 0.0);
                    let d2 = eval_shape_sdf(SHAPE_ELLIPSE, px, py, cx as f32, cy as f32, s2.size_x as f32, s2.size_y as f32, 0.0);
                    let inside = d1 <= 0.0 || d2 <= 0.0;
                    if inside {
                        if tm.data[ly * tm.w + lx] == 1 {
                            hit2 += 1;
                        } else {
                            out2 += 1;
                        }
                    }
                }
            }
            let iou2 = hit2 as f64 / (reg.area + out2).max(1) as f64;
            if iou2 >= 0.62 {
                Some((s1, s2))
            } else {
                is_four_point_sparkle = false;
                None
            }
        } else {
            None
        };
        if is_five_point_star {
            emitted_prims.push(st_cand);
        } else if let Some((s1, s2)) = sparkle_pair.filter(|_| is_four_point_sparkle) {
            emitted_prims.push(s1);
            emitted_prims.push(s2);
        } else if (a4 >= 0.045 && a4 > a5 * 1.35 && iou_r >= iou_e - 0.02) || iou_r > iou_e + 0.03
        {
            emitted_prims.push(rect);
        } else {
            emitted_prims.push(ell);
        }

        res.handled_region_ids.push(rid);
        for (pi, mut p) in emitted_prims.into_iter().enumerate() {
            p.transparency = 100;
            res.ornament_layers.push(ArtisanSticker {
                sticker: p,
                meta: SemanticLayerMeta {
                    id: format!("poster_orn_{rid}_{pi}"),
                    name: format!("背景几何装饰 #{}", rid),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::OutfitAccent,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "poster_ornament".to_string(),
                },
            });
        }
    }

    if subj_x1 > subj_x0 + 20 && subj_y1 > subj_y0 + 20 {
        res.subject_roi = [
            subj_x0.saturating_sub(18),
            subj_y0.saturating_sub(18),
            (subj_x1 + 18).min(CANVAS_W),
            (subj_y1 + 18).min(CANVAS_H),
        ];
    }
    res
}

/// 原生双层爱心（`SHAPE_HEART 361366`）自动识别产物。
#[derive(Debug, Clone)]
pub struct NativeHeartsResult {
    pub heart_layers: Vec<ArtisanSticker>,
    pub handled_region_ids: Vec<usize>,
    pub heart_covered_q4: Vec<bool>,
}

/// 精准识别画面中独立或位于角色背后的双层/单层真爱心（`361366`），严格排除 5 角星与脸部区域。
pub fn extract_native_hearts(
    draft: &CelDraft,
    plan: &DepthPlan,
    already_handled: &[usize],
) -> NativeHeartsResult {
    let sw = (CANVAS_W / 4) as usize;
    let sh = (CANVAS_H / 4) as usize;
    let sn = sw * sh;
    let mut res = NativeHeartsResult {
        heart_layers: Vec::new(),
        handled_region_ids: Vec::new(),
        heart_covered_q4: vec![false; sn],
    };

    let n_reg = draft.regions.len();
    if n_reg == 0 {
        return res;
    }

    let mut is_done = vec![false; n_reg];
    for &id in already_handled {
        if id < n_reg {
            is_done[id] = true;
        }
    }

    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let mut adj: Vec<HashMap<i32, usize>> = vec![HashMap::new(); n_reg];
    let mut perim = vec![0usize; n_reg];
    for y in (0..h).step_by(2) {
        let row = y * w;
        for x in (0..w).step_by(2) {
            let idx = row + x;
            let r = draft.label_map[idx];
            if r < 0 {
                continue;
            }
            let ru = r as usize;
            let mut is_edge = false;
            for nb in [
                if x + 2 < w { Some(idx + 2) } else { None },
                if x >= 2 { Some(idx - 2) } else { None },
                if y + 2 < h { Some(idx + w * 2) } else { None },
                if y >= 2 { Some(idx - w * 2) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                let nr = draft.label_map[nb];
                if nr != r {
                    is_edge = true;
                    *adj[ru].entry(nr).or_insert(0) += 1;
                }
            }
            if is_edge {
                perim[ru] += 1;
            }
        }
    }

    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let overlaps_face = |bb: [u32; 4]| -> bool {
        fbox.map(|[fx0, fy0, fx1, fy1]| bb[2] > fx0 && bb[0] < fx1 && bb[3] > fy0 && bb[1] < fy1)
            .unwrap_or(false)
    };
    let is_pink_region = |rid: usize| -> bool {
        let reg = &draft.regions[rid];
        if reg.is_lineart {
            return false;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        let r = rec.rgb[0] as i32;
        let g = rec.rgb[1] as i32;
        let b = rec.rgb[2] as i32;
        matches!(rec.base_idx, 0 | 1 | 2) || (r >= 200 && (r - g) >= 18 && (r - b) >= 14)
    };
    let is_white_region = |rid: usize| -> bool {
        let reg = &draft.regions[rid];
        if reg.is_lineart {
            return false;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        rec.base_idx == 17
    };

    let fit_heart_on_q4 = |state: &[u8],
                           pid: i32,
                           init_cx: f64,
                           init_cy: f64,
                           init_w: f64,
                           init_h: f64,
                           rots: &[i32],
                           out_pen: f64|
     -> (Sticker, f64, f64, f64) {
        let score = |s: &Sticker| -> (f64, usize, usize) {
            let (cx, cy) = s.center();
            let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
            let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
            let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
            let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
            let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
            let mut hit_in = 0usize;
            let mut hit_out = 0usize;
            for y in gy0..gy1 {
                let py = y as f32 * 4.0 + 2.0;
                let row = y * sw;
                for x in gx0..gx1 {
                    let d = eval_shape_sdf(
                        s.shape_id,
                        x as f32 * 4.0 + 2.0,
                        py,
                        cx as f32,
                        cy as f32,
                        s.size_x as f32,
                        s.size_y as f32,
                        s.rotation as f32,
                    );
                    if d <= 0.0 {
                        let st = state[row + x];
                        if st == 1 {
                            hit_in += 1;
                        } else if st == 0 {
                            hit_out += 1;
                        }
                    }
                }
            }
            (hit_in as f64 - out_pen * hit_out as f64, hit_in, hit_out)
        };

        let mut total_in = 0usize;
        for &st in state {
            if st == 1 {
                total_in += 1;
            }
        }
        let sq = init_w.max(init_h).max(20.0);
        let mut best_s = Sticker::new_centered(SHAPE_HEART, pid, init_cx, init_cy, sq, sq, 0, 100);
        let mut best_sc = -1e18f64;
        let mut best_hit = 0usize;
        let mut best_out = 0usize;

        for &rot in rots {
            for &(kw, kh) in &[
                (0.72, 0.90),
                (0.86, 1.08),
                (1.00, 1.25),
                (1.16, 1.45),
                (0.95, 0.95),
                (0.78, 1.18),
            ] {
                let mut c = Sticker::new_centered(
                    SHAPE_HEART,
                    pid,
                    init_cx,
                    init_cy,
                    (sq * kw).max(16.0),
                    (sq * kh).max(16.0),
                    rot.rem_euclid(360),
                    100,
                );
                clamp_sticker(&mut c);
                let (sc, hi, ho) = score(&c);
                if sc > best_sc {
                    best_sc = sc;
                    best_s = c;
                    best_hit = hi;
                    best_out = ho;
                }
            }
        }

        let step_schedule: &[(f64, i32)] = if sq < 180.0 {
            &[(14.0, 10), (6.0, 4), (2.5, 2), (1.0, 1)]
        } else {
            &[(28.0, 12), (14.0, 6), (6.0, 3), (2.5, 1), (1.0, 1)]
        };
        for &(d, dr) in step_schedule {
            for _ in 0..3 {
                let mut imp = false;
                let (cx, cy) = best_s.center();
                let props = [
                    Sticker::new_centered(SHAPE_HEART, pid, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x + d * 1.8).max(16.0), (best_s.size_y + d * 1.8).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x - d * 1.8).max(16.0), (best_s.size_y - d * 1.8).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x + d * 1.4).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, (best_s.size_x - d * 1.4).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, (best_s.size_y + d * 1.4).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, (best_s.size_y - d * 1.4).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(SHAPE_HEART, pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), 100),
                ];
                for mut c in props {
                    clamp_sticker(&mut c);
                    let (sc, hi, ho) = score(&c);
                    if sc > best_sc + 0.5 {
                        best_sc = sc;
                        best_s = c;
                        best_hit = hi;
                        best_out = ho;
                        imp = true;
                    }
                }
                if !imp {
                    break;
                }
            }
        }

        let recall = best_hit as f64 / total_in.max(1) as f64;
        let iou = best_hit as f64 / (total_in + best_out).max(1) as f64;
        let spill = best_out as f64 / (best_hit + best_out).max(1) as f64;
        (best_s, recall, iou, spill)
    };

    let mark_q4 = |s: &Sticker, dst: &mut [bool]| {
        let (cx, cy) = s.center();
        let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
        let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
        let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
        let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
        let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
        for y in gy0..gy1 {
            let py = y as f32 * 4.0 + 2.0;
            let row = y * sw;
            for x in gx0..gx1 {
                if eval_shape_sdf(
                    s.shape_id,
                    x as f32 * 4.0 + 2.0,
                    py,
                    cx as f32,
                    cy as f32,
                    s.size_x as f32,
                    s.size_y as f32,
                    s.rotation as f32,
                ) <= 1.0
                {
                    dst[row + x] = true;
                }
            }
        }
    };

    let main_bg_rid: Option<usize> = if draft.bg_mode == BgMode::Keep {
        plan.ordered
            .iter()
            .filter(|lp| {
                let reg = &draft.regions[lp.region_id];
                !reg.is_lineart
                    && (lp.z_tier == 0
                        || reg.is_bg_band
                        || lp.group == SemanticGroup::Background)
            })
            .max_by_key(|lp| draft.regions[lp.region_id].area)
            .map(|lp| lp.region_id)
    } else {
        None
    };

    // 对齐 HEART_HALF 尖端朝下优先搜索直立角度，防止歪斜至 108°
    let rots_wide: Vec<i32> = {
        let mut r: Vec<i32> = (-36i32..=36).step_by(4).map(|d: i32| d.rem_euclid(360)).collect();
        for a in (0..360).step_by(8) {
            if !r.contains(&a) {
                r.push(a);
            }
        }
        r
    };
    let mut heart_idx = 0usize;

    // 辅助：沿 4 邻域穿透 1..=6px 黑描边，识别被黑色描边包围的粉/白双层爱心
    let collect_pierced_neighbors = |rid: usize| -> (usize, usize, HashMap<usize, usize>, Vec<usize>) {
        let reg = &draft.regions[rid];
        let [bx0, by0, bx1, by1] = reg.bbox;
        let mut bg_hits = 0usize;
        let mut tot_edges = 0usize;
        let mut pierced_counts: HashMap<usize, usize> = HashMap::new();
        let mut lineart_borders: Vec<usize> = Vec::new();
        for y in by0..by1 {
            let row = (y as usize) * w;
            for x in bx0..bx1 {
                if draft.label_map[row + x as usize] != rid as i32 {
                    continue;
                }
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nx1 = x as i32 + dx;
                    let ny1 = y as i32 + dy;
                    if nx1 < 0 || ny1 < 0 || nx1 >= w as i32 || ny1 >= h as i32 {
                        continue;
                    }
                    let nl1 = draft.label_map[(ny1 as usize) * w + (nx1 as usize)];
                    if nl1 == rid as i32 {
                        continue;
                    }
                    tot_edges += 1;
                    let mut found_lbl = nl1;
                    if nl1 >= 0 && draft.regions[nl1 as usize].is_lineart {
                        let lu = nl1 as usize;
                        if !lineart_borders.contains(&lu) {
                            lineart_borders.push(lu);
                        }
                        for step in 2..=6i32 {
                            let sx = x as i32 + dx * step;
                            let sy = y as i32 + dy * step;
                            if sx < 0 || sy < 0 || sx >= w as i32 || sy >= h as i32 {
                                found_lbl = -1;
                                break;
                            }
                            let sl = draft.label_map[(sy as usize) * w + (sx as usize)];
                            if sl < 0 {
                                found_lbl = -1;
                                break;
                            }
                            let slu = sl as usize;
                            if slu == rid {
                                continue;
                            }
                            if draft.regions[slu].is_lineart {
                                if !lineart_borders.contains(&slu) {
                                    lineart_borders.push(slu);
                                }
                                continue;
                            }
                            found_lbl = sl;
                            break;
                        }
                    }
                    if found_lbl < 0 {
                        bg_hits += 1;
                    } else {
                        let fu = found_lbl as usize;
                        if draft.regions[fu].is_bg_band || Some(fu) == main_bg_rid {
                            bg_hits += 1;
                        } else if !draft.regions[fu].is_lineart {
                            *pierced_counts.entry(fu).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        (bg_hits, tot_edges.max(1), pierced_counts, lineart_borders)
    };

    let validate_heart_geometry = |state: &[u8], cand_heart: &Sticker, allow_partial_occ: bool| -> bool {
        let (hcx, hcy) = cand_heart.center();
        let rad = (cand_heart.rotation as f64).to_radians();
        let cs = rad.cos();
        let sn = rad.sin();

        let mut sym_match = 0usize;
        let mut sym_union = 0usize;
        let mut local_pts: Vec<(f64, f64)> = Vec::new();
        let mut min_lx = f64::MAX;
        let mut max_lx = f64::MIN;
        let mut min_ly = f64::MAX;
        let mut max_ly = f64::MIN;

        let half_span = 0.60 * cand_heart.size_x.max(cand_heart.size_y);
        let gx0 = ((hcx - half_span) * 0.25).floor().max(0.0) as usize;
        let gy0 = ((hcy - half_span) * 0.25).floor().max(0.0) as usize;
        let gx1 = ((hcx + half_span) * 0.25).ceil().min(sw as f64) as usize;
        let gy1 = ((hcy + half_span) * 0.25).ceil().min(sh as f64) as usize;

        for y in gy0..gy1 {
            let fy = y as f64 * 4.0 + 2.0;
            let srow = y * sw;
            for x in gx0..gx1 {
                let st = state[srow + x];
                if st != 1 {
                    continue;
                }
                let fx = x as f64 * 4.0 + 2.0;
                let dx = fx - hcx;
                let dy = fy - hcy;
                let lx = dx * cs + dy * sn;
                let ly = -dx * sn + dy * cs;
                local_pts.push((lx, ly));
                min_lx = min_lx.min(lx);
                max_lx = max_lx.max(lx);
                min_ly = min_ly.min(ly);
                max_ly = max_ly.max(ly);

                // 对称映射点 (-lx, ly) 转回画布坐标检查对称 IoU
                let mx = hcx - lx * cs - ly * sn;
                let my = hcy - lx * sn + ly * cs;
                let mix = (mx * 0.25).round() as i32;
                let miy = (my * 0.25).round() as i32;
                if mix >= 0 && miy >= 0 && (mix as usize) < sw && (miy as usize) < sh {
                    let mst = state[(miy as usize) * sw + (mix as usize)];
                    if mst == 2 && allow_partial_occ {
                        continue;
                    }
                    sym_union += 1;
                    if mst == 1 {
                        sym_match += 1;
                    }
                } else {
                    sym_union += 1;
                }
            }
        }
        if local_pts.len() < 10 || sym_union < 8 {
            return false;
        }
        let sym_iou = sym_match as f64 / sym_union as f64;
        if sym_iou < 0.72 {
            return false;
        }

        let lw = (max_lx - min_lx).max(8.0);
        let lh = (max_ly - min_ly).max(8.0);
        if !allow_partial_occ {
            // 1. 顶部内凹裂口检验：中心区 (|lx| <= 0.14*lw) 最上缘明显低于左右双瓣 (0.18..0.42*lw) 最上缘
            let mut center_top = f64::MAX;
            let mut left_top = f64::MAX;
            let mut right_top = f64::MAX;
            let mut bot_min_x = f64::MAX;
            let mut bot_max_x = f64::MIN;
            let mut bot_cnt = 0usize;
            for &(lx, ly) in &local_pts {
                if lx.abs() <= 0.14 * lw {
                    center_top = center_top.min(ly);
                } else if lx <= -0.16 * lw && lx >= -0.44 * lw {
                    left_top = left_top.min(ly);
                } else if lx >= 0.16 * lw && lx <= 0.44 * lw {
                    right_top = right_top.min(ly);
                }
                if ly >= max_ly - 0.16 * lh {
                    bot_min_x = bot_min_x.min(lx);
                    bot_max_x = bot_max_x.max(lx);
                    bot_cnt += 1;
                }
            }
            if center_top == f64::MAX || left_top == f64::MAX || right_top == f64::MAX {
                return false;
            }
            let lobe_top = left_top.max(right_top);
            if center_top - lobe_top < (0.04 * lh).max(3.0) {
                return false;
            }
            // 2. 底部单一尖端检验：底部 16% 高度范围内宽度显著收束至单一尖端
            if bot_cnt == 0 || (bot_max_x - bot_min_x) > 0.40 * lw {
                return false;
            }
        }

        // 3. 相对最佳椭圆与最佳三角形 IoU 净增益 >= +0.12
        let mut total_in = 0usize;
        for &st in state {
            if st == 1 {
                total_in += 1;
            }
        }
        let mut best_base_iou = 0.0f64;
        for &base_sh in &[SHAPE_ELLIPSE, SHAPE_TRIANGLE] {
            for &rot_off in &[0, 90, 180, 270] {
                for &(kx, ky) in &[(0.88, 0.88), (1.0, 1.0), (1.08, 0.96), (0.96, 1.08)] {
                    let mut hit = 0usize;
                    let mut out = 0usize;
                    let rot_test = (cand_heart.rotation + rot_off).rem_euclid(360) as f32;
                    let sx = (cand_heart.size_x * kx) as f32;
                    let sy = (cand_heart.size_y * ky) as f32;
                    for y in gy0..gy1 {
                        let py = y as f32 * 4.0 + 2.0;
                        let srow = y * sw;
                        for x in gx0..gx1 {
                            if eval_shape_sdf(
                                base_sh,
                                x as f32 * 4.0 + 2.0,
                                py,
                                hcx as f32,
                                hcy as f32,
                                sx,
                                sy,
                                rot_test,
                            ) <= 0.0
                            {
                                let st = state[srow + x];
                                if st == 1 {
                                    hit += 1;
                                } else if st == 0 {
                                    out += 1;
                                }
                            }
                        }
                    }
                    let base_iou = hit as f64 / (total_in + out).max(1) as f64;
                    if base_iou > best_base_iou {
                        best_base_iou = base_iou;
                    }
                }
            }
        }

        let mut h_hit = 0usize;
        let mut h_out = 0usize;
        for y in gy0..gy1 {
            let py = y as f32 * 4.0 + 2.0;
            let srow = y * sw;
            for x in gx0..gx1 {
                if eval_shape_sdf(
                    SHAPE_HEART,
                    x as f32 * 4.0 + 2.0,
                    py,
                    hcx as f32,
                    hcy as f32,
                    cand_heart.size_x as f32,
                    cand_heart.size_y as f32,
                    cand_heart.rotation as f32,
                ) <= 0.0
                {
                    let st = state[srow + x];
                    if st == 1 {
                        h_hit += 1;
                    } else if st == 0 {
                        h_out += 1;
                    }
                }
            }
        }
        let h_iou = h_hit as f64 / (total_in + h_out).max(1) as f64;
        h_iou >= best_base_iou + 0.12
    };

    // A) 独立浮空粉白双层爱心（支持 180px 以上小爱心及穿透黑边邻接）
    for rid in 0..n_reg {
        if is_done[rid] || draft.is_boundary_region(rid) || !is_pink_region(rid) {
            continue;
        }
        let reg = &draft.regions[rid];
        if reg.area < 180 || reg.area > 35_000 || overlaps_face(reg.bbox) {
            continue;
        }
        if plan
            .ordered
            .iter()
            .any(|lp| lp.region_id == rid && lp.group == SemanticGroup::Frame)
        {
            continue;
        }
        let (bg_touch, p_tot, pierced_nbrs, lineart_borders) = collect_pierced_neighbors(rid);
        let mut inner_whites: Vec<usize> = Vec::new();
        let mut inner_w_touch = 0usize;
        for (wr, cnt) in pierced_nbrs {
            if is_white_region(wr) && !is_done[wr] && draft.regions[wr].area < reg.area * 2 {
                let w_perim = perim[wr].max(1);
                if cnt * 100 >= w_perim * 40 || cnt >= 18 {
                    inner_whites.push(wr);
                    inner_w_touch += cnt;
                }
            }
        }
        if (bg_touch + inner_w_touch) * 100 < p_tot * 48 {
            continue;
        }
        for lb in lineart_borders {
            if draft.regions[lb].area <= 4_500 && !res.handled_region_ids.contains(&lb) {
                res.handled_region_ids.push(lb);
            }
        }

        let (peaks, _, _, _, _, _, a5, _, _) = count_radial_peaks(draft, rid, reg.bbox);
        if inner_whites.is_empty() {
            if peaks == 5 || a5 >= 0.042 {
                continue;
            }
        } else if peaks == 5 && a5 >= 0.095 {
            continue;
        }

        let mut state_outer = vec![0u8; sn];
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut cnt_in = 0usize;
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l == rid as i32 || (l >= 0 && inner_whites.contains(&(l as usize))) {
                    state_outer[srow + x] = 1;
                    sx += fx as f64;
                    sy += fy as f64;
                    cnt_in += 1;
                }
            }
        }
        if cnt_in < 12 {
            continue;
        }
        let cx = sx / cnt_in as f64;
        let cy = sy / cnt_in as f64;
        let bw = (reg.bbox[2] - reg.bbox[0]).max(14) as f64;
        let bh = (reg.bbox[3] - reg.bbox[1]).max(14) as f64;
        let rec_outer = &draft.recipes[reg.recipe_idx];
        let outer_pid = PALETTE_IDS[rec_outer.base_idx];

        let (outer_heart, recall, iou, spill) =
            fit_heart_on_q4(&state_outer, outer_pid, cx, cy, bw, bh, &rots_wide, 1.5);
        let min_iou = if inner_whites.is_empty() { 0.68 } else { 0.54 };
        let min_rec = if inner_whites.is_empty() { 0.70 } else { 0.60 };
        let max_sp = if inner_whites.is_empty() { 0.25 } else { 0.34 };
        if recall < min_rec || iou < min_iou || spill > max_sp {
            continue;
        }

        if !validate_heart_geometry(&state_outer, &outer_heart, false) {
            continue;
        }

        heart_idx += 1;
        mark_q4(&outer_heart, &mut res.heart_covered_q4);
        is_done[rid] = true;
        res.handled_region_ids.push(rid);
        res.heart_layers.push(ArtisanSticker {
            sticker: outer_heart.clone(),
            meta: SemanticLayerMeta {
                id: format!("native_heart_{heart_idx}_outer"),
                name: format!("原生粉白爱心 #{heart_idx}·外心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::OutfitAccent,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });

        for &wr in &inner_whites {
            let wreg = &draft.regions[wr];
            let mut state_in = vec![0u8; sn];
            let mut wsx = 0.0f64;
            let mut wsy = 0.0f64;
            let mut wcnt = 0usize;
            for y in 0..sh {
                let fy = (y * 4 + 2).min(h - 1);
                let frow = fy * w;
                let srow = y * sw;
                for x in 0..sw {
                    let fx = (x * 4 + 2).min(w - 1);
                    if draft.label_map[frow + fx] == wr as i32 {
                        state_in[srow + x] = 1;
                        wsx += fx as f64;
                        wsy += fy as f64;
                        wcnt += 1;
                    }
                }
            }
            if wcnt >= 8 {
                let wcx = wsx / wcnt as f64;
                let wcy = wsy / wcnt as f64;
                let wbw = (wreg.bbox[2] - wreg.bbox[0]).max(12) as f64;
                let wbh = (wreg.bbox[3] - wreg.bbox[1]).max(12) as f64;
                let fine_rots = [
                    outer_heart.rotation - 6,
                    outer_heart.rotation - 3,
                    outer_heart.rotation,
                    outer_heart.rotation + 3,
                    outer_heart.rotation + 6,
                ];
                let (inner_heart, _, _, _) =
                    fit_heart_on_q4(&state_in, 364341, wcx, wcy, wbw, wbh, &fine_rots, 1.8);
                is_done[wr] = true;
                res.handled_region_ids.push(wr);
                res.heart_layers.push(ArtisanSticker {
                    sticker: inner_heart,
                    meta: SemanticLayerMeta {
                        id: format!("native_heart_{heart_idx}_inner"),
                        name: format!("原生粉白爱心 #{heart_idx}·内白心"),
                        group: SemanticGroup::Background,
                        color_slot: ColorSlot::Highlight,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "native_heart".to_string(),
                    },
                });
            }
        }
    }

    // B) 角色背后被部分遮挡的巨型粉白双层爱心（支持穿透 1..=6px 黑描边识别被线稿隔开的白芯与外粉心！）
    for wr in 0..n_reg {
        if is_done[wr] || draft.is_boundary_region(wr) || !is_white_region(wr) {
            continue;
        }
        let wreg = &draft.regions[wr];
        if wreg.area < 1_800 || overlaps_face(wreg.bbox) {
            continue;
        }
        if plan
            .ordered
            .iter()
            .any(|lp| lp.region_id == wr && lp.group == SemanticGroup::Frame)
        {
            continue;
        }
        let (_, p_tot, pierced_nbrs, lineart_borders) = collect_pierced_neighbors(wr);
        let mut pink_touch = 0usize;
        for (nu, cnt) in pierced_nbrs {
            if is_pink_region(nu) {
                pink_touch += cnt;
            }
        }
        if pink_touch * 100 < p_tot * 42 {
            continue;
        }

        let mut state_in = vec![0u8; sn];
        let mut wsx = 0.0f64;
        let mut wsy = 0.0f64;
        let mut wcnt = 0usize;
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l == wr as i32 {
                    state_in[srow + x] = 1;
                    wsx += fx as f64;
                    wsy += fy as f64;
                    wcnt += 1;
                } else if l >= 0 && !is_pink_region(l as usize) {
                    state_in[srow + x] = 2;
                }
            }
        }
        if wcnt < 120 {
            continue;
        }
        let wcx = wsx / wcnt as f64;
        let wcy = wsy / wcnt as f64;
        let wbw = (wreg.bbox[2] - wreg.bbox[0]).max(40) as f64;
        let wbh = (wreg.bbox[3] - wreg.bbox[1]).max(40) as f64;

        let (inner_heart, in_recall, _in_iou, in_spill) =
            fit_heart_on_q4(&state_in, 364341, wcx, wcy, wbw, wbh, &rots_wide, 2.0);
        if in_recall < 0.62 || in_spill > 0.28 {
            continue;
        }

        let (icx, icy) = inner_heart.center();
        let search_rad = inner_heart.size_x.max(inner_heart.size_y) * 1.05;
        let mut state_out = vec![0u8; sn];
        let mut p_in_cnt = 0usize;
        let mut outer_pink_rids: Vec<usize> = Vec::new();
        for y in 0..sh {
            let fy = (y * 4 + 2).min(h - 1);
            let frow = fy * w;
            let srow = y * sw;
            let dy = fy as f64 - icy;
            for x in 0..sw {
                let fx = (x * 4 + 2).min(w - 1);
                let l = draft.label_map[frow + fx];
                if l < 0 {
                    state_out[srow + x] = 0;
                } else if l == wr as i32 || !is_pink_region(l as usize) {
                    state_out[srow + x] = 2;
                } else {
                    let dx = fx as f64 - icx;
                    if dx * dx + dy * dy <= search_rad * search_rad {
                        state_out[srow + x] = 1;
                        p_in_cnt += 1;
                        let lu = l as usize;
                        if !outer_pink_rids.contains(&lu) {
                            outer_pink_rids.push(lu);
                        }
                    } else {
                        state_out[srow + x] = 2;
                    }
                }
            }
        }
        if p_in_cnt < 80 {
            continue;
        }
        let fine_rots: Vec<i32> = (-24..=24)
            .step_by(3)
            .map(|d| (inner_heart.rotation + d).rem_euclid(360))
            .collect();
        let (outer_heart, out_recall, _, out_spill) = fit_heart_on_q4(
            &state_out,
            354530,
            icx,
            icy,
            inner_heart.size_x * 1.45,
            inner_heart.size_y * 1.45,
            &fine_rots,
            2.4,
        );
        if out_recall < 0.42 || out_spill > 0.28 {
            continue;
        }
        if !validate_heart_geometry(&state_in, &inner_heart, true) {
            continue;
        }

        // 让内白心对齐外粉心的对称主轴，保证同心嵌套不偏斜
        let inner_rots: Vec<i32> = (-6..=6)
            .step_by(2)
            .map(|d| (outer_heart.rotation + d).rem_euclid(360))
            .collect();
        let (aligned_inner, al_rec, _, al_spill) =
            fit_heart_on_q4(&state_in, 364341, wcx, wcy, wbw, wbh, &inner_rots, 2.0);
        let inner_heart = if al_rec >= in_recall * 0.90 && al_spill <= 0.30 {
            aligned_inner
        } else {
            inner_heart
        };

        heart_idx += 1;
        mark_q4(&outer_heart, &mut res.heart_covered_q4);
        is_done[wr] = true;
        res.handled_region_ids.push(wr);
        for pr in outer_pink_rids {
            is_done[pr] = true;
            if !res.handled_region_ids.contains(&pr) {
                res.handled_region_ids.push(pr);
            }
        }
        for lb in lineart_borders {
            if draft.regions[lb].area <= 6_500 && !res.handled_region_ids.contains(&lb) {
                res.handled_region_ids.push(lb);
            }
        }

        res.heart_layers.push(ArtisanSticker {
            sticker: outer_heart.clone(),
            meta: SemanticLayerMeta {
                id: format!("native_big_heart_{heart_idx}_outer"),
                name: format!("背景巨型粉白爱心 #{heart_idx}·外粉心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::OutfitAccent,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });
        if out_recall < 0.94 {
            let mut rem_pink = vec![false; sn];
            let mut rem_cnt = 0usize;
            for i in 0..sn {
                if state_out[i] == 1 && !res.heart_covered_q4[i] {
                    rem_pink[i] = true;
                    rem_cnt += 1;
                }
            }
            for patch_i in 0..2 {
                if rem_cnt < 20 {
                    break;
                }
                let mut px_s = 0.0f64;
                let mut py_s = 0.0f64;
                let mut x0 = sw;
                let mut y0 = sh;
                let mut x1 = 0usize;
                let mut y1 = 0usize;
                for y in 0..sh {
                    for x in 0..sw {
                        if rem_pink[y * sw + x] {
                            px_s += x as f64 * 4.0 + 2.0;
                            py_s += y as f64 * 4.0 + 2.0;
                            if x < x0 {
                                x0 = x;
                            }
                            if y < y0 {
                                y0 = y;
                            }
                            if x + 1 > x1 {
                                x1 = x + 1;
                            }
                            if y + 1 > y1 {
                                y1 = y + 1;
                            }
                        }
                    }
                }
                let pcx = px_s / rem_cnt as f64;
                let pcy = py_s / rem_cnt as f64;
                let pbw = ((x1 - x0) * 4).max(24) as f64;
                let pbh = ((y1 - y0) * 4).max(24) as f64;
                let mut best_p =
                    Sticker::new_centered(SHAPE_ELLIPSE, 354530, pcx, pcy, pbw, pbh, 0, 100);
                let mut best_ps = -1e18f64;
                let score_p = |s: &Sticker| -> f64 {
                    let (cx, cy) = s.center();
                    let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
                    let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
                    let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
                    let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
                    let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
                    let mut hi = 0.0f64;
                    let mut ho = 0.0f64;
                    for y in gy0..gy1 {
                        let py = y as f32 * 4.0 + 2.0;
                        let row = y * sw;
                        for x in gx0..gx1 {
                            if eval_shape_sdf(
                                SHAPE_ELLIPSE,
                                x as f32 * 4.0 + 2.0,
                                py,
                                cx as f32,
                                cy as f32,
                                s.size_x as f32,
                                s.size_y as f32,
                                s.rotation as f32,
                            ) <= 0.0
                            {
                                if rem_pink[row + x] {
                                    hi += 1.0;
                                } else if state_out[row + x] == 0 {
                                    ho += 1.0;
                                }
                            }
                        }
                    }
                    hi - 2.8 * ho
                };
                for &rot in &[0, 30, 60, 90, 120, 150] {
                    for &(kx, ky) in &[(0.85, 0.85), (1.05, 0.90), (0.90, 1.05), (1.20, 1.15)] {
                        let mut c = Sticker::new_centered(
                            SHAPE_ELLIPSE,
                            354530,
                            pcx,
                            pcy,
                            (pbw * kx).max(20.0),
                            (pbh * ky).max(20.0),
                            rot,
                            100,
                        );
                        clamp_sticker(&mut c);
                        let sc = score_p(&c);
                        if sc > best_ps {
                            best_ps = sc;
                            best_p = c;
                        }
                    }
                }
                if best_ps <= 15.0 {
                    break;
                }
                mark_q4(&best_p, &mut res.heart_covered_q4);
                rem_cnt = 0;
                for i in 0..sn {
                    if rem_pink[i] && res.heart_covered_q4[i] {
                        rem_pink[i] = false;
                    }
                    if rem_pink[i] {
                        rem_cnt += 1;
                    }
                }
                res.heart_layers.push(ArtisanSticker {
                    sticker: best_p,
                    meta: SemanticLayerMeta {
                        id: format!("native_big_heart_{heart_idx}_lobe_{patch_i}"),
                        name: format!("背景巨型粉白爱心 #{heart_idx}·外瓣补齐"),
                        group: SemanticGroup::Background,
                        color_slot: ColorSlot::OutfitAccent,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "native_heart".to_string(),
                    },
                });
            }
        }
        res.heart_layers.push(ArtisanSticker {
            sticker: inner_heart,
            meta: SemanticLayerMeta {
                id: format!("native_big_heart_{heart_idx}_inner"),
                name: format!("背景巨型粉白爱心 #{heart_idx}·内白心"),
                group: SemanticGroup::Background,
                color_slot: ColorSlot::Highlight,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "native_heart".to_string(),
            },
        });
    }

    res
}

/// 构建 `L2` 脸颈纯实色底形与阴影二分（`Transparency = 100`）：
/// - 严格使用 `CelDraft` 语义配方颜色（如 `米黄 364336` / `象牙白 364341` / `樱粉 354530` 纯实色），
///   杜绝冷白粘连与半透明涂抹；
/// - 保持 `locked: false`，交由 `L3` 前发刘海自然反压裁剪与 Stage 4 联合微调！
pub fn build_face_base_and_shadow_layers(
    draft: &CelDraft,
    plan: &DepthPlan,
) -> (Vec<ArtisanSticker>, Vec<ArtisanSticker>) {
    let mut base_out = Vec::new();
    let mut shadow_out = Vec::new();
    let Some(face) = draft.face.as_ref() else {
        return (base_out, shadow_out);
    };

    let fw = face.face_box[2].saturating_sub(face.face_box[0]);
    let fh = face.face_box[3].saturating_sub(face.face_box[1]);
    let lim_x0 = face.face_box[0].saturating_sub(fw / 3);
    let lim_y0 = face.face_box[1].saturating_sub(fh / 4);
    let lim_x1 = (face.face_box[2] + fw / 3).min(CANVAS_W);
    let lim_y1 = (face.face_box[3] + fh).min(CANVAS_H);

    let mut sx0 = CANVAS_W;
    let mut sy0 = CANVAS_H;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    let mut skin_rids: Vec<usize> = Vec::new();
    let mut shadow_rids: Vec<usize> = Vec::new();
    let mut skin_pid_votes: HashMap<i32, usize> = HashMap::new();
    let mut skin_ang_sum = 0.0f64;
    let mut skin_ang_w = 0.0f64;

    for lp in &plan.ordered {
        let reg = &draft.regions[lp.region_id];
        if reg.is_lineart || reg.area < 80 {
            continue;
        }
        let in_fn = reg.bbox[2] > lim_x0
            && reg.bbox[0] < lim_x1
            && reg.bbox[3] > lim_y0
            && reg.bbox[1] < lim_y1;
        if !in_fn {
            continue;
        }
        if reg.is_skin_glaze_member || reg.slot == ColorSlot::Skin {
            let rec = &draft.recipes[reg.recipe_idx];
            *skin_pid_votes.entry(PALETTE_IDS[rec.base_idx]).or_insert(0) += reg.area;
            skin_ang_sum += reg.angularity as f64 * reg.area as f64;
            skin_ang_w += reg.area as f64;
            skin_rids.push(lp.region_id);
            sx0 = sx0.min(reg.bbox[0].max(lim_x0));
            sy0 = sy0.min(reg.bbox[1].max(lim_y0));
            sx1 = sx1.max(reg.bbox[2].min(lim_x1));
            sy1 = sy1.max(reg.bbox[3].min(lim_y1));
        } else if reg.slot == ColorSlot::SkinShadow {
            shadow_rids.push(lp.region_id);
            sx0 = sx0.min(reg.bbox[0].max(lim_x0));
            sy0 = sy0.min(reg.bbox[1].max(lim_y0));
            sx1 = sx1.max(reg.bbox[2].min(lim_x1));
            sy1 = sy1.max(reg.bbox[3].min(lim_y1));
        }
    }

    let primary_skin_pid = skin_pid_votes
        .into_iter()
        .max_by_key(|&(_, cnt)| cnt)
        .map(|(pid, _)| pid)
        .unwrap_or_else(|| {
            // 按原图脸框中心色择优实色（避开无脑硬编码象牙白导致与白发粘连）
            let cx = (face.face_box[0] + face.face_box[2]) / 2;
            let cy = (face.face_box[1] + face.face_box[3]) / 2;
            let p = draft.canvas_rgba.get_pixel(cx.min(CANVAS_W - 1), cy.min(CANVAS_H - 1)).0;
            PALETTE_IDS[find_nearest_palette_idx([p[0], p[1], p[2]])]
        });
    let skin_ang = if skin_ang_w > 1.0 {
        (skin_ang_sum / skin_ang_w) as f32
    } else {
        0.2
    };

    if skin_rids.is_empty() || sx1 <= sx0 + 12 || sy1 <= sy0 + 12 {
        let cx = 0.5 * (face.face_box[0] + face.face_box[2]) as f64;
        let cy = 0.5 * (face.face_box[1] + face.face_box[3]) as f64;
        let w = (face.face_box[2] - face.face_box[0]).max(24) as f64 * 0.96;
        let h = (face.face_box[3] - face.face_box[1]).max(24) as f64 * 0.96;
        base_out.push(ArtisanSticker {
            sticker: Sticker::new_centered(
                if skin_ang >= 0.55 { SHAPE_TRIANGLE } else { SHAPE_ELLIPSE },
                primary_skin_pid,
                cx,
                cy,
                w,
                h,
                face.eye_tilt_deg.round() as i32,
                100,
            ),
            meta: SemanticLayerMeta {
                id: "face_base_0".to_string(),
                name: "L2 脸部纯实色大底 #1".to_string(),
                group: SemanticGroup::FaceBase,
                color_slot: ColorSlot::Skin,
                visible: true,
                locked: false,
                is_glaze: false,
                role: "face_base_solid".to_string(),
            },
        });
        return (base_out, shadow_out);
    }

    // L2 三态掩码：1 = 肤色/肤影, 2 = 上层 L3/L4 不透明前发/双眼/线稿 M_free, 0 = 背景/深色服饰 M_out
    let pad = 14u32;
    let x0 = sx0.saturating_sub(pad);
    let y0 = sy0.saturating_sub(pad);
    let x1 = (sx1 + pad).min(CANVAS_W);
    let y1 = (sy1 + pad).min(CANVAS_H);
    let w = (x1 - x0) as usize;
    let h = (y1 - y0) as usize;
    let mut data = vec![0u8; w * h];
    let mut m_in_count = 0usize;
    for sy in 0..h {
        let gy = (y0 as usize + sy) * (CANVAS_W as usize);
        for sx in 0..w {
            let gx = x0 as usize + sx;
            let rid = draft.label_map[gy + gx];
            if rid < 0 {
                data[sy * w + sx] = 0;
            } else {
                let ru = rid as usize;
                let reg = &draft.regions[ru];
                if skin_rids.contains(&ru) || shadow_rids.contains(&ru) {
                    data[sy * w + sx] = 1;
                    m_in_count += 1;
                } else if reg.is_lineart
                    || reg.slot == ColorSlot::HairBase
                    || reg.slot == ColorSlot::HairShadow
                    || reg.slot == ColorSlot::Eyes
                    || reg.slot == ColorSlot::OutfitAccent
                {
                    data[sy * w + sx] = 2;
                } else {
                    data[sy * w + sx] = 0;
                }
            }
        }
    }
    let tm = TriMask {
        x0,
        y0,
        w,
        h,
        data,
        m_in_count,
    };
    let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
    let mut rem = tm.m_in_count;
    let stop_rem = ((tm.m_in_count as f64) * 0.012).max(24.0) as usize;

    for bi in 0..6 {
        if rem <= stop_rem {
            break;
        }
        let Some((mut prim, _, _, _)) = fit_smooth_primitive(
            &tm,
            &uncovered,
            primary_skin_pid,
            false,
            3.2,
            &[],
            skin_ang,
            SolverMode::SmoothVector,
        ) else {
            break;
        };
        prim.transparency = 100;
        let newly = mark_covered(&prim, &tm, &mut uncovered);
        if newly < 28 {
            break;
        }
        rem = rem.saturating_sub(newly);
        base_out.push(ArtisanSticker {
            sticker: prim,
            meta: SemanticLayerMeta {
                id: format!("face_base_{bi}"),
                name: format!("L2 脸颈纯实色底 #{}", bi + 1),
                group: SemanticGroup::FaceBase,
                color_slot: ColorSlot::Skin,
                visible: true,
                locked: false,
                is_glaze: false,
                role: "face_base_solid".to_string(),
            },
        });
    }

    // L2 脸侧/下巴纯实色阴影二分（取自真实区域配方色，Transparency = 100，绝不使用半透明脏块！）
    for &srid in &shadow_rids {
        let sreg = &draft.regions[srid];
        if sreg.area < 180 {
            continue;
        }
        let s_pid = PALETTE_IDS[draft.recipes[sreg.recipe_idx].base_idx];
        if s_pid == primary_skin_pid {
            continue;
        }
        let stm = plan.build_tri_mask_smooth(draft, srid, 6);
        let mut s_uncov: Vec<bool> = stm.data.iter().map(|&v| v == 1).collect();
        let mut s_rem = stm.m_in_count;
        let s_stop = ((stm.m_in_count as f64) * 0.05).max(32.0) as usize;
        for si in 0..3 {
            if s_rem <= s_stop {
                break;
            }
            let Some((mut prim, _, _, _)) = fit_smooth_primitive(
                &stm,
                &s_uncov,
                s_pid,
                false,
                2.8,
                &[],
                sreg.angularity,
                SolverMode::SmoothVector,
            ) else {
                break;
            };
            prim.transparency = 100;
            let newly = mark_covered(&prim, &stm, &mut s_uncov);
            if newly < 28 {
                break;
            }
            s_rem = s_rem.saturating_sub(newly);
            shadow_out.push(ArtisanSticker {
                sticker: prim,
                meta: SemanticLayerMeta {
                    id: format!("face_shadow_{srid}_{si}"),
                    name: format!("L2 面部硬阴影 #{}", si + 1),
                    group: SemanticGroup::FaceShadow,
                    color_slot: ColorSlot::SkinShadow,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "face_shadow_solid".to_string(),
                },
            });
        }
    }

    (base_out, shadow_out)
}

/// 数据驱动 `FeatureRoi` 纯实色五官拟合冷启动（彻底替代刚性五官模板）：
/// 在 `left_eye` / `right_eye` / `mouth` / `nose` ROI 内，从实际检出像素出发，
/// 按 **数据驱动由底向顶纯实色 `SHAPE_ELLIPSE` 遮挡** 构建五官结构：
/// - 严禁 `灰绿 5` / `烟灰 18` 抗锯齿污染（除非该 ROI 内部本身存在大面积真实深灰/灰绿区块）；
/// - 对低折角五官区域（包括折纸图中的圆润双眼）禁用三角/梯形/平行四边形/六边形，仅使用 `SHAPE_ELLIPSE`；
/// - 眼部顺序：`上睫毛底弧（前置） -> 眼白底椭圆 -> 虹膜主椭圆 + 下亮半月椭圆 -> 瞳孔深色椭圆 -> 顶层圆高光`；
/// - 嘴部/睫毛细弧采用 **大椭圆底 + 错位肤色/眼白椭圆遮挡裁切（`>= 10px` 露出 `2..4px` 弧线）**！
pub fn seed_feature_rois(
    draft: &CelDraft,
    _plan: &DepthPlan,
    max_layers: usize,
    _solver_mode: SolverMode,
) -> Vec<ArtisanSticker> {
    let mut out = Vec::new();
    if max_layers == 0 {
        return out;
    }
    let guide = build_face_guidance(draft);
    if guide.feature_rois.is_empty() {
        return out;
    }

    let w_full = CANVAS_W as usize;
    let raw_orig = draft.canvas_rgba.as_raw();

    let overlaps_detail_roi = |bb: [u32; 4]| -> bool {
        guide.feature_rois.iter().any(|r| {
            r.name != "face"
                && bb[2] > r.bbox[0]
                && bb[0] < r.bbox[2]
                && bb[3] > r.bbox[1]
                && bb[1] < r.bbox[3]
        })
    };
    let has_real_gray_in_roi = |idx: usize| -> bool {
        draft.regions.iter().any(|reg| {
            !reg.is_lineart
                && reg.area >= 320
                && draft.recipes[reg.recipe_idx].base_idx == idx
                && overlaps_detail_roi(reg.bbox)
        })
    };
    let allow_roi_5 = has_real_gray_in_roi(5);
    let allow_roi_18 = has_real_gray_in_roi(18);

    // 收集本图真实存在的纯实色索引（杜绝无中生有塞入灰绿 5 / 烟灰 18 等杂色）
    let mut allowed_indices: Vec<usize> = Vec::new();
    let mut recipe_area = vec![0usize; draft.recipes.len()];
    for reg in &draft.regions {
        if reg.recipe_idx < recipe_area.len() {
            recipe_area[reg.recipe_idx] += reg.area;
        }
    }
    for (ri, r) in draft.recipes.iter().enumerate() {
        if recipe_area[ri] >= 180 && r.base_idx < 20 && !allowed_indices.contains(&r.base_idx) {
            if (r.base_idx == 5 && !allow_roi_5) || (r.base_idx == 18 && !allow_roi_18) {
                continue;
            }
            allowed_indices.push(r.base_idx);
        }
    }
    if !allowed_indices.contains(&17) {
        allowed_indices.push(17);
    }
    let raw_lineart_ci = paster_id_to_index(draft.lineart_paster_id).unwrap_or(19);
    let lineart_ci = if raw_lineart_ci == 18 && !allow_roi_18 {
        19
    } else {
        raw_lineart_ci
    };
    if !allowed_indices.contains(&lineart_ci) {
        allowed_indices.push(lineart_ci);
    }
    if !allowed_indices.contains(&19) {
        allowed_indices.push(19);
    }
    // 补充真实高饱和虹膜/唇色像素的纯实色（排除 5/18）
    if let Some(f) = &draft.face {
        for eb in [f.left_eye, f.right_eye, f.mouth_box].into_iter().flatten() {
            for y in (eb[1]..eb[3]).step_by(2) {
                for x in (eb[0]..eb[2]).step_by(2) {
                    let o = ((y as usize) * w_full + (x as usize)) * 4;
                    let r = raw_orig[o] as f32;
                    let g = raw_orig[o + 1] as f32;
                    let b = raw_orig[o + 2] as f32;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    if sat >= 45.0 && lum < 185.0 {
                        let ci = find_nearest_palette_idx([raw_orig[o], raw_orig[o + 1], raw_orig[o + 2]]);
                        if (ci == 5 && !allow_roi_5) || (ci == 18 && !allow_roi_18) {
                            continue;
                        }
                        if !allowed_indices.contains(&ci) {
                            allowed_indices.push(ci);
                        }
                    }
                }
            }
        }
    }

    let nearest_allowed_ci = |rgb: [u8; 3]| -> usize {
        let r = rgb[0] as f32;
        let g = rgb[1] as f32;
        let b = rgb[2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        if sat < 40.0 {
            if lum >= 186.0 {
                return 17;
            }
            if lum < 92.0 {
                return lineart_ci;
            }
        }
        let mut best_ci = allowed_indices[0];
        let mut best_d = f32::MAX;
        for &ci in &allowed_indices {
            if (ci == 5 && !allow_roi_5) || (ci == 18 && !allow_roi_18) {
                continue;
            }
            let d = zx_core::palette::perceptual_dist_sq(rgb, PALETTE_RGB[ci]);
            if d < best_d {
                best_d = d;
                best_ci = ci;
            }
        }
        best_ci
    };

    // 主肤色色板索引（用于睫毛/嘴弧遮挡裁切与排除周围皮肤）
    let mut skin_idx_votes = [0usize; 20];
    if let Some(f) = &draft.face {
        let [fx0, fy0, fx1, fy1] = f.face_box;
        for y in (fy0..fy1).step_by(3) {
            for x in (fx0..fx1).step_by(3) {
                let fi = (y as usize) * w_full + (x as usize);
                if draft.fg_mask[fi] < 128 {
                    continue;
                }
                let rid = draft.label_map[fi];
                if rid >= 0 {
                    let reg = &draft.regions[rid as usize];
                    if matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
                        let bi = draft.recipes[reg.recipe_idx].base_idx;
                        if bi < 20 && bi != 5 && bi != 18 {
                            skin_idx_votes[bi] += 1;
                        }
                    }
                }
            }
        }
    }
    let dom_skin_ci = skin_idx_votes
        .iter()
        .enumerate()
        .max_by_key(|&(_, v)| *v)
        .filter(|&(_, v)| *v > 0)
        .map(|(i, _)| i)
        .unwrap_or(17);
    let dom_skin_rgb = PALETTE_RGB[dom_skin_ci];
    let dom_skin_lum =
        0.299 * dom_skin_rgb[0] as f32 + 0.587 * dom_skin_rgb[1] as f32 + 0.114 * dom_skin_rgb[2] as f32;

    // PCA 辅助：从点云直接拟合洁净 SHAPE_ELLIPSE
    let fit_pca_ellipse = |pts: &[(f64, f64)],
                           pid: i32,
                           pad_u: f64,
                           pad_v: f64,
                           min_w: f64,
                           min_h: f64,
                           max_w: f64,
                           max_h: f64,
                           aspect_clamp: Option<(f64, f64)>|
     -> Option<(Sticker, f64, f64, f64, f64)> {
        if pts.len() < 4 {
            return None;
        }
        let n = pts.len() as f64;
        let (mut mx, mut my) = (0.0, 0.0);
        for &(x, y) in pts {
            mx += x;
            my += y;
        }
        mx /= n;
        my /= n;
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        for &(x, y) in pts {
            let dx = x - mx;
            let dy = y - my;
            cxx += dx * dx;
            cyy += dy * dy;
            cxy += dx * dy;
        }
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let ux = theta.cos();
        let uy = theta.sin();
        let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &(x, y) in pts {
            let dx = x - mx;
            let dy = y - my;
            let u = dx * ux + dy * uy;
            let v = -dx * uy + dy * ux;
            umin = umin.min(u);
            umax = umax.max(u);
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let mut w_el = (umax - umin + pad_u).clamp(min_w.max(MIN_SIZE), max_w.max(min_w.max(MIN_SIZE)));
        let mut h_el = (vmax - vmin + pad_v).clamp(min_h.max(MIN_SIZE), max_h.max(min_h.max(MIN_SIZE)));
        if let Some((amin, amax)) = aspect_clamp {
            let asp = w_el / h_el.max(1.0);
            if asp < amin {
                w_el = (h_el * amin).clamp(min_w.max(MIN_SIZE), max_w);
            } else if asp > amax {
                h_el = (w_el / amax).clamp(min_h.max(MIN_SIZE), max_h);
            }
        }
        let umid = 0.5 * (umin + umax);
        let vmid = 0.5 * (vmin + vmax);
        let cx = mx + umid * ux - vmid * uy;
        let cy = my + umid * uy + vmid * ux;
        let rot = (theta.to_degrees().round() as i32).rem_euclid(360);
        let mut s = Sticker::new_centered(SHAPE_ELLIPSE, pid, cx, cy, w_el, h_el, rot, 100);
        clamp_sticker(&mut s);
        Some((s, ux, uy, -uy, ux))
    };

    let mut roi_buckets: Vec<(String, Vec<ArtisanSticker>)> = Vec::new();
    for roi in &guide.feature_rois {
        if roi.name == "face" {
            continue;
        }
        let [x0, y0, x1, y1] = roi.bbox;
        if x1 <= x0 + 6 || y1 <= y0 + 6 {
            continue;
        }
        let rw = (x1 - x0) as usize;
        let rh = (y1 - y0) as usize;
        let rn = rw * rh;
        let min_sz = roi.min_prim_px.max(MIN_SIZE);
        let max_sz = roi.max_prim_px.max(min_sz + 8.0);

        let mut p_idx = vec![-1i32; rn];
        let mut is_lineart_px = vec![false; rn];
        let mut is_hi_px = vec![false; rn];
        let mut eye_lums: Vec<f32> = Vec::with_capacity(rn / 2);
        let mut px_lum = vec![-1.0f32; rn];
        let mut px_sat = vec![0.0f32; rn];
        for sy in 0..rh {
            let gy = (y0 as usize + sy) * w_full;
            for sx in 0..rw {
                let gx = x0 as usize + sx;
                let fi = gy + gx;
                if draft.fg_mask[fi] < 128 {
                    continue;
                }
                let rid = draft.label_map[fi];
                let o = fi * 4;
                let r = raw_orig[o] as f32;
                let g = raw_orig[o + 1] as f32;
                let b = raw_orig[o + 2] as f32;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                let sat = r.max(g).max(b) - r.min(g).min(b);

                if rid >= 0 {
                    let reg = &draft.regions[rid as usize];
                    if reg.slot == ColorSlot::HairBase || reg.slot == ColorSlot::HairShadow {
                        continue;
                    }
                    if matches!(reg.slot, ColorSlot::Skin)
                        && draft.lineart_mask[fi] < 95
                        && lum >= 158.0
                        && sat < 58.0
                    {
                        continue;
                    }
                }
                let idx = sy * rw + sx;
                px_lum[idx] = lum;
                px_sat[idx] = sat;
                eye_lums.push(lum);
                if draft.lineart_mask[fi] >= 105 || (lum < 82.0 && sat < 50.0) {
                    is_lineart_px[idx] = true;
                    p_idx[idx] = lineart_ci as i32;
                    continue;
                }
                let ci = nearest_allowed_ci([raw_orig[o], raw_orig[o + 1], raw_orig[o + 2]]);
                if ci == dom_skin_ci && sat < 52.0 {
                    continue;
                }
                p_idx[idx] = ci as i32;
            }
        }
        // 每只眼独立局部相对高亮阈值，确保左右眼均能稳定捕捉高光点
        let eye_median_lum = if eye_lums.is_empty() {
            145.0f32
        } else {
            eye_lums.sort_by(|a, b| a.total_cmp(b));
            eye_lums[eye_lums.len() / 2]
        };
        let hi_lum_thresh = (eye_median_lum + 55.0).clamp(185.0, 212.0);
        for idx in 0..rn {
            if px_lum[idx] >= hi_lum_thresh && px_sat[idx] < 48.0 {
                is_hi_px[idx] = true;
            }
        }

        let is_eye = roi.name == "left_eye" || roi.name == "right_eye";
        if is_eye {
            // 统计整个眼 ROI 内深色非皮肤像素占比，拦截被眼罩/前发遮挡或 >< 闭眼情况
            let mut total_eye_fg_px = 0usize;
            let mut dark_non_skin_px = 0usize;
            let mut orig_bright_px = 0usize;
            let mut vivid_iris_px = 0usize;
            for sy in 0..rh {
                let gy = (y0 as usize + sy) * w_full;
                for sx in 0..rw {
                    let fi = gy + (x0 as usize + sx);
                    if draft.fg_mask[fi] < 128 {
                        continue;
                    }
                    total_eye_fg_px += 1;
                    let o = fi * 4;
                    let r = raw_orig[o] as f32;
                    let g = raw_orig[o + 1] as f32;
                    let b = raw_orig[o + 2] as f32;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    if lum < 95.0 && sat < 65.0 {
                        dark_non_skin_px += 1;
                    }
                    if lum >= 215.0 && sat < 32.0 && !(r > g + 14.0 && r > b + 18.0) {
                        orig_bright_px += 1;
                    }
                    if sat >= 55.0 && lum < 185.0 {
                        vivid_iris_px += 1;
                    }
                }
            }

            // 收集眼白、虹膜各色、瞳孔深色、上睫毛弧线与顶层高光点云
            let mut sclera_pts: Vec<(f64, f64)> = Vec::new();
            let mut iris_all_pts: Vec<(f64, f64)> = Vec::new();
            let mut iris_by_ci: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
            let mut upper_lash_pts: Vec<(f64, f64)> = Vec::new();
            let mut lower_lash_pts: Vec<(f64, f64)> = Vec::new();
            let mut eye_min_x = rw as f64;
            let mut eye_max_x = 0.0f64;
            let mut eye_min_y = rh as f64;
            let mut eye_max_y = 0.0f64;

            for sy in 0..rh {
                for sx in 0..rw {
                    let idx = sy * rw + sx;
                    let ci = p_idx[idx];
                    if ci < 0 {
                        continue;
                    }
                    let gx = x0 as f64 + sx as f64 + 0.5;
                    let gy = y0 as f64 + sy as f64 + 0.5;
                    eye_min_x = eye_min_x.min(sx as f64);
                    eye_max_x = eye_max_x.max(sx as f64);
                    eye_min_y = eye_min_y.min(sy as f64);
                    eye_max_y = eye_max_y.max(sy as f64);

                    if is_lineart_px[idx] || ci as usize == 19 || ci as usize == lineart_ci {
                        if sy * 100 <= rh * 46 {
                            upper_lash_pts.push((gx, gy));
                        } else if sy * 100 >= rh * 74 {
                            lower_lash_pts.push((gx, gy));
                        } else {
                            iris_all_pts.push((gx, gy));
                            iris_by_ci.entry(ci as usize).or_default().push((gx, gy));
                        }
                    } else if ci as usize == 17 {
                        sclera_pts.push((gx, gy));
                    } else {
                        iris_all_pts.push((gx, gy));
                        iris_by_ci.entry(ci as usize).or_default().push((gx, gy));
                    }
                }
            }

            // 严格真睁眼门控：被眼罩/刘海遮挡（深色占比 >=45% 且眼白 <18）或闭眼/chevron `><`（眼白 <16 或虹膜 <20）时彻底禁用眼睛/高光模板
            // 注：含高彩度实色虹膜+原图高光的无明显眼白风格大眼也准予放行
            let dark_ratio_pct = if total_eye_fg_px > 0 {
                dark_non_skin_px * 100 / total_eye_fg_px
            } else {
                100
            };
            let has_vivid_iris_eye =
                vivid_iris_px >= 80 && orig_bright_px >= 20 && dark_ratio_pct < 60;
            if !has_vivid_iris_eye
                && (sclera_pts.len() < 16
                    || iris_all_pts.len() < 20
                    || (dark_ratio_pct >= 45 && sclera_pts.len() < 18))
            {
                continue;
            }

            let mut local_layers: Vec<ArtisanSticker> = Vec::new();
            let push_local = |list: &mut Vec<ArtisanSticker>,
                              s: Sticker,
                              role: &str,
                              slot: ColorSlot,
                              label: &str| {
                list.push(ArtisanSticker {
                    sticker: s,
                    meta: SemanticLayerMeta {
                        id: format!("roi_{}_{}_{}", roi.name, list.len(), role),
                        name: format!("{}·{}", roi.name, label),
                        group: SemanticGroup::Eyes,
                        color_slot: slot,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: role.to_string(),
                    },
                });
            };

            // 1) 上睫毛底弧（前置放置，交由随后铺设的眼白与虹膜自然遮挡削成 2..4px 流畅上睫毛弧！）
            if upper_lash_pts.len() >= 10 {
                if let Some((mut lash_s, _, _, _, _)) = fit_pca_ellipse(
                    &upper_lash_pts,
                    PALETTE_IDS[lineart_ci],
                    4.0,
                    2.0,
                    min_sz,
                    MIN_SIZE,
                    max_sz,
                    (max_sz * 0.45).max(14.0),
                    None,
                ) {
                    lash_s.size_y = lash_s.size_y.clamp(MIN_SIZE, 18.0);
                    clamp_sticker(&mut lash_s);
                    // 取消向睫毛下方/外侧切入的 -y 肤色盖帽，由下方眼白/虹膜自然向上裁出拱形 `⌒` 上睫毛
                    push_local(
                        &mut local_layers,
                        lash_s,
                        "roi_eyelash",
                        ColorSlot::Lineart,
                        "上睫毛弧",
                    );
                }
            }

            // 2) 眼白底椭圆（略放宽外延，自然承接上层睫毛与虹膜遮挡裁切）
            if sclera_pts.len() >= 12 || !iris_all_pts.is_empty() {
                let mut sc_union = sclera_pts.clone();
                if sc_union.len() < 12 {
                    sc_union.extend_from_slice(&iris_all_pts);
                } else {
                    // 仅用非高亮部分构建整体眼白轮廓
                    sc_union.extend(iris_all_pts.iter().step_by(3).copied());
                }
                let sclera_max_w = (rw as f64 * 1.15).min(max_sz).max(min_sz);
                let sclera_max_h = (rh as f64 * 0.95).min(max_sz * 0.85).max(min_sz);
                if let Some((mut sc_s, _, _, _, _)) = fit_pca_ellipse(
                    &sc_union,
                    364341,
                    2.5,
                    1.5,
                    min_sz.min(sclera_max_w),
                    min_sz.min(sclera_max_h),
                    sclera_max_w,
                    sclera_max_h,
                    Some((0.72, 1.95)),
                ) {
                    clamp_sticker(&mut sc_s);
                    push_local(
                        &mut local_layers,
                        sc_s,
                        "roi_sclera",
                        ColorSlot::Eyes,
                        "眼白底椭圆",
                    );
                }
            }

            // 3) 虹膜主椭圆 + 下半月亮反光椭圆
            let mut iris_ranked: Vec<(usize, Vec<(f64, f64)>, f32)> = iris_by_ci
                .into_iter()
                .filter(|(_, v)| v.len() >= 6)
                .map(|(ci, v)| {
                    let rgb = PALETTE_RGB[ci];
                    let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
                    (ci, v, lum)
                })
                .collect();
            iris_ranked.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

            let main_iris_ci = iris_ranked
                .iter()
                .find(|(ci, _, _)| *ci != 19 && *ci != lineart_ci)
                .or_else(|| iris_ranked.first())
                .map(|x| x.0);

            if let Some(m_ci) = main_iris_ci {
                if let Some((iris_s, _, _, _, _)) = fit_pca_ellipse(
                    &iris_all_pts,
                    PALETTE_IDS[m_ci],
                    1.5,
                    1.5,
                    min_sz,
                    min_sz,
                    max_sz * 0.88,
                    max_sz * 0.92,
                    Some((0.68, 1.48)),
                ) {
                    push_local(
                        &mut local_layers,
                        iris_s,
                        "roi_iris",
                        ColorSlot::Eyes,
                        "虹膜主椭圆",
                    );
                }
                // 寻找虹膜内同色系亮区做下亮半月椭圆（严禁选用肤色/无关粉色）
                if let Some((bright_ci, bright_pts, _)) = iris_ranked
                    .iter()
                    .filter(|(ci, pts, lum)| {
                        *ci != m_ci
                            && *ci != 19
                            && *ci != lineart_ci
                            && *ci != dom_skin_ci
                            && !matches!(*ci, 16 | 17 | 18)
                            && (matches!(m_ci, 0 | 1 | 2) || !matches!(*ci, 0 | 1 | 2))
                            && pts.len() >= 10
                            && *lum > {
                                let mrgb = PALETTE_RGB[m_ci];
                                0.299 * mrgb[0] as f32 + 0.587 * mrgb[1] as f32 + 0.114 * mrgb[2] as f32
                            }
                    })
                    .max_by_key(|(_, pts, _)| pts.len())
                {
                    if let Some((cres_s, _, _, _, _)) = fit_pca_ellipse(
                        bright_pts,
                        PALETTE_IDS[*bright_ci],
                        1.0,
                        1.0,
                        MIN_SIZE,
                        MIN_SIZE,
                        max_sz * 0.72,
                        max_sz * 0.65,
                        Some((0.65, 1.85)),
                    ) {
                        push_local(
                            &mut local_layers,
                            cres_s,
                            "roi_iris_crescent",
                            ColorSlot::Eyes,
                            "虹膜下亮半月",
                        );
                    }
                }
            }

            // 4) 瞳孔深色核心椭圆（尺寸严格 <= 34px，同时记录瞳孔中心与半径锁死高光点！）
            let mut pupil_anchor: Option<(f64, f64, f64, f32)> = None;
            let mut dark_pupil_core_cnt = 0usize;
            if !iris_all_pts.is_empty() {
                let n_ir = iris_all_pts.len() as f64;
                let ir_cx = iris_all_pts.iter().map(|p| p.0).sum::<f64>() / n_ir;
                let ir_cy = iris_all_pts.iter().map(|p| p.1).sum::<f64>() / n_ir;
                let dark_core_pts: Vec<(f64, f64)> = (0..rn)
                    .filter_map(|idx| {
                        let sx = idx % rw;
                        let sy = idx / rw;
                        if sy * 100 < rh * 26 || sy * 100 > rh * 78 {
                            return None;
                        }
                        let gx = x0 as f64 + sx as f64 + 0.5;
                        let gy = y0 as f64 + sy as f64 + 0.5;
                        if (gx - ir_cx).hypot(gy - ir_cy) > max_sz * 0.34 {
                            return None;
                        }
                        let ci = p_idx[idx];
                        if ci < 0 {
                            return None;
                        }
                        let rgb = PALETTE_RGB[ci as usize];
                        let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
                        if lum < 92.0 {
                            Some((gx, gy))
                        } else {
                            None
                        }
                    })
                    .collect();
                dark_pupil_core_cnt = dark_core_pts.len();
                if dark_core_pts.len() >= 12 {
                    let pupil_ci = if iris_ranked.iter().any(|(ci, _, _)| *ci == 19) {
                        19
                    } else {
                        lineart_ci
                    };
                    let pupil_max = (max_sz * 0.42).clamp(12.0, 34.0);
                    if let Some((pupil_s, _, _, _, _)) = fit_pca_ellipse(
                        &dark_core_pts,
                        PALETTE_IDS[pupil_ci],
                        0.0,
                        0.0,
                        MIN_SIZE,
                        MIN_SIZE,
                        pupil_max,
                        pupil_max,
                        Some((0.68, 1.45)),
                    ) {
                        let (pcx, pcy) = pupil_s.center();
                        let pr = 0.5 * pupil_s.size_x.max(pupil_s.size_y);
                        let p_rgb = PALETTE_RGB[pupil_ci];
                        let p_lum = 0.299 * p_rgb[0] as f32 + 0.587 * p_rgb[1] as f32 + 0.114 * p_rgb[2] as f32;
                        pupil_anchor = Some((pcx, pcy, pr.max(7.5), p_lum));
                        push_local(
                            &mut local_layers,
                            pupil_s,
                            "roi_pupil",
                            ColorSlot::Eyes,
                            "瞳孔核心",
                        );
                    }
                }
            }

            // 5) 下眼睑细弧（双椭圆互遮，仅当明显存在下睫毛时）
            if lower_lash_pts.len() >= 10 {
                if let Some((mut lo_s, _, _, nx, ny)) = fit_pca_ellipse(
                    &lower_lash_pts,
                    PALETTE_IDS[lineart_ci],
                    2.0,
                    1.0,
                    MIN_SIZE,
                    MIN_SIZE,
                    max_sz * 0.78,
                    14.0,
                    None,
                ) {
                    let down_sign = if ny > 0.0 { 1.0 } else { -1.0 };
                    let (lcx, lcy) = lo_s.center();
                    let mut lo_carve = Sticker::new_centered(
                        SHAPE_ELLIPSE,
                        364341,
                        lcx - down_sign * nx * 2.8,
                        lcy - down_sign * ny * 2.8,
                        lo_s.size_x,
                        MIN_SIZE,
                        lo_s.rotation,
                        100,
                    );
                    if enforce_paired_carve_joint_bounds(&mut lo_s, &mut lo_carve, 1.5) {
                        push_local(
                            &mut local_layers,
                            lo_s,
                            "roi_lower_lash",
                            ColorSlot::Lineart,
                            "下眼睑弧",
                        );
                        push_local(
                            &mut local_layers,
                            lo_carve,
                            "roi_lower_lash_carve",
                            ColorSlot::Eyes,
                            "下眼睑裁切",
                        );
                    }
                }
            }

            // 6) 顶层白色高光圆点（严格要求真实暗瞳孔 >=12px 且眼白 >=16px，严禁盲贴！）
            if dark_pupil_core_cnt >= 12 && sclera_pts.len() >= 16 {
                if let Some((pcx, pcy, pr, p_lum)) = pupil_anchor {
                    let mut hi_vis = vec![false; rn];
                    let mut hi_dots: Vec<Vec<(f64, f64)>> = Vec::new();
                    let mut q = VecDeque::new();
                    for i in 0..rn {
                        if !is_hi_px[i] || hi_vis[i] {
                            continue;
                        }
                        let sy0 = i / rw;
                        if sy0 * 100 > rh * 78 {
                            continue;
                        }
                        hi_vis[i] = true;
                        q.push_back(i);
                        let mut pts = Vec::new();
                        while let Some(c) = q.pop_front() {
                            let x = c % rw;
                            let y = c / rw;
                            pts.push((x0 as f64 + x as f64 + 0.5, y0 as f64 + y as f64 + 0.5));
                            for nb in [
                                if x > 0 { Some(c - 1) } else { None },
                                if x + 1 < rw { Some(c + 1) } else { None },
                                if y > 0 { Some(c - rw) } else { None },
                                if y + 1 < rh { Some(c + rw) } else { None },
                            ]
                            .into_iter()
                            .flatten()
                            {
                                if is_hi_px[nb] && !hi_vis[nb] {
                                    hi_vis[nb] = true;
                                    q.push_back(nb);
                                }
                            }
                        }
                        if pts.len() >= 2 && pts.len() <= 140 {
                            let mx = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
                            let my = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
                            if (mx - pcx).hypot(my - pcy) <= pr * 1.15 {
                                hi_dots.push(pts);
                            }
                        }
                    }
                    if hi_dots.is_empty() {
                        let fallback_thresh = (p_lum + 38.0).min(198.0);
                        let mut fb_pts: Vec<(f64, f64)> = Vec::new();
                        for sy in 0..rh {
                            let gy = y0 as f64 + sy as f64 + 0.5;
                            if gy > pcy + pr * 0.35 {
                                continue;
                            }
                            for sx in 0..rw {
                                let gx = x0 as f64 + sx as f64 + 0.5;
                                if (gx - pcx).hypot(gy - pcy) > pr * 1.05 {
                                    continue;
                                }
                                let idx = sy * rw + sx;
                                if px_lum[idx] >= fallback_thresh && px_sat[idx] < 54.0 {
                                    fb_pts.push((gx, gy));
                                }
                            }
                        }
                        if fb_pts.len() >= 2 {
                            hi_dots.push(fb_pts);
                        }
                    }
                    hi_dots.sort_by(|a, b| b.len().cmp(&a.len()));
                    for pts in hi_dots.into_iter().take(2) {
                        if let Some((mut hi_s, _, _, _, _)) = fit_pca_ellipse(
                            &pts,
                            364341,
                            0.0,
                            0.0,
                            MIN_SIZE,
                            MIN_SIZE,
                            15.0,
                            15.0,
                            Some((0.80, 1.25)),
                        ) {
                            let diam = ((pts.len() as f64 * 4.0 / std::f64::consts::PI).sqrt() * 1.15)
                                .clamp(MIN_SIZE, 15.0);
                            hi_s.size_x = diam;
                            hi_s.size_y = diam;
                            let (mut hcx, mut hcy) = hi_s.center();
                            hcx = hcx.clamp(pcx - pr * 0.72, pcx + pr * 0.72);
                            hcy = hcy.clamp(pcy - pr * 0.75, pcy + pr * 0.18);
                            hi_s.position_x = hcx - hi_s.size_x * 0.5;
                            hi_s.position_y = hcy - hi_s.size_y * 0.5;
                            clamp_sticker(&mut hi_s);
                            local_layers.push(ArtisanSticker {
                                sticker: hi_s,
                                meta: SemanticLayerMeta {
                                    id: format!("roi_{}_{}_roi_highlight", roi.name, local_layers.len()),
                                    name: format!("{}·眼神高光", roi.name),
                                    group: SemanticGroup::Eyes,
                                    color_slot: ColorSlot::Highlight,
                                    visible: true,
                                    locked: true,
                                    is_glaze: false,
                                    role: "roi_highlight".to_string(),
                                },
                            });
                        }
                    }
                }
            }

            let limit = roi.budget_hint.max(5);
            let mut hi_items: Vec<ArtisanSticker> = Vec::new();
            let mut base_items: Vec<ArtisanSticker> = Vec::new();
            for item in local_layers {
                if item.meta.role == "roi_highlight" {
                    hi_items.push(item);
                } else {
                    base_items.push(item);
                }
            }
            let base_cap = limit.saturating_sub(hi_items.len());
            let mut eye_bucket: Vec<ArtisanSticker> = base_items.into_iter().take(base_cap).collect();
            eye_bucket.extend(hi_items);
            if !eye_bucket.is_empty() {
                roi_buckets.push((roi.name.clone(), eye_bucket));
            }
            continue;
        }

        // 嘴部 / 鼻部：纯 SHAPE_ELLIPSE + 双椭圆遮挡切细微笑唇弧
        if roi.name == "mouth" {
            let mut mouth_bucket: Vec<ArtisanSticker> = Vec::new();
            let mw = rw as f64;
            let mut fill_pts: Vec<(f64, f64)> = Vec::new();
            let mut line_pts: Vec<(f64, f64)> = Vec::new();
            let mut fill_votes = [0usize; 20];
            for sy in 0..rh {
                let gy_row = (y0 as usize + sy) * w_full;
                for sx in 0..rw {
                    let idx = sy * rw + sx;
                    let fi = gy_row + (x0 as usize + sx);
                    if draft.fg_mask[fi] < 128 {
                        continue;
                    }
                    let o = fi * 4;
                    let r = raw_orig[o] as f32;
                    let g = raw_orig[o + 1] as f32;
                    let b = raw_orig[o + 2] as f32;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    let gx = x0 as f64 + sx as f64 + 0.5;
                    let gy = y0 as f64 + sy as f64 + 0.5;
                    if is_lineart_px[idx]
                        || draft.lineart_mask[fi] >= 48
                        || draft.thin_ridge_mask[fi] >= 18
                        || (dom_skin_lum - lum >= 18.0 && sat < 68.0)
                    {
                        line_pts.push((gx, gy));
                        continue;
                    }
                    let ci = p_idx[idx];
                    if ci < 0 {
                        continue;
                    }
                    if ci as usize == lineart_ci || ci as usize == 19 {
                        line_pts.push((gx, gy));
                    } else if ci as usize != 17 && ci as usize != dom_skin_ci {
                        fill_pts.push((gx, gy));
                        fill_votes[ci as usize] += 1;
                    }
                }
            }
            let is_open_mouth = fill_pts.len() >= 18;
            if is_open_mouth {
                let fill_ci = fill_votes
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, v)| *v)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                if let Some((m_s, _, _, _, _)) = fit_pca_ellipse(
                    &fill_pts,
                    PALETTE_IDS[fill_ci],
                    1.0,
                    1.0,
                    MIN_SIZE,
                    MIN_SIZE,
                    (mw * 1.05).min(max_sz).max(MIN_SIZE),
                    max_sz * 0.75,
                    Some((0.75, 2.8)),
                ) {
                    mouth_bucket.push(ArtisanSticker {
                        sticker: m_s,
                        meta: SemanticLayerMeta {
                            id: format!("roi_mouth_fill_{}", mouth_bucket.len()),
                            name: "mouth·唇内填充".to_string(),
                            group: SemanticGroup::FaceLineart,
                            color_slot: ColorSlot::OutfitAccent,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "roi_mouth".to_string(),
                        },
                    });
                }
            }
            if line_pts.len() >= 8 {
                let n_lp = line_pts.len() as f64;
                let mx_l = line_pts.iter().map(|p| p.0).sum::<f64>() / n_lp;
                let left_arc: Vec<(f64, f64)> = line_pts.iter().copied().filter(|p| p.0 <= mx_l + 1.5).collect();
                let right_arc: Vec<(f64, f64)> = line_pts.iter().copied().filter(|p| p.0 >= mx_l - 1.5).collect();
                let span_x_l = line_pts.iter().map(|p| p.0).fold(f64::MIN, f64::max)
                    - line_pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
                let center_y = line_pts
                    .iter()
                    .filter(|p| (p.0 - mx_l).abs() <= (span_x_l * 0.16).max(2.0))
                    .map(|p| p.1)
                    .fold(f64::MAX, f64::min);
                let side_trough_y = line_pts
                    .iter()
                    .filter(|p| (p.0 - mx_l).abs() >= span_x_l * 0.18 && (p.0 - mx_l).abs() <= span_x_l * 0.42)
                    .map(|p| p.1)
                    .fold(0.0f64, f64::max);
                let is_double_arc_mouth = left_arc.len() >= 5
                    && right_arc.len() >= 5
                    && span_x_l >= 18.0
                    && (side_trough_y - center_y >= 2.0 || span_x_l >= 28.0);

                let mouth_max_w = (mw * 1.05).min(max_sz).max(MIN_SIZE);
                let mouth_max_h = (rh as f64 * 0.65).clamp(MIN_SIZE, 14.0);
                let mut emit_mouth_arc = |pts_sub: &[(f64, f64)], tag: &str| {
                    if let Some((mut m_line, _, _, nx, ny)) = fit_pca_ellipse(
                        pts_sub,
                        PALETTE_IDS[lineart_ci],
                        2.0,
                        1.0,
                        min_sz.min(mouth_max_w),
                        MIN_SIZE,
                        mouth_max_w,
                        mouth_max_h,
                        None,
                    ) {
                        m_line.size_x = m_line.size_x.clamp(MIN_SIZE, mouth_max_w);
                        m_line.size_y = m_line.size_y.clamp(MIN_SIZE, mouth_max_h);
                        clamp_sticker(&mut m_line);
                        let rot_mod = m_line.rotation.rem_euclid(180);
                        let is_steep_vertical = rot_mod > 35 && rot_mod < 145;
                        // 严禁在张嘴大笑或陡峭竖向唇弧发射竖直白条 `roi_mouth_carve` 劈嘴劈眼！
                        if is_steep_vertical && mw > rh as f64 {
                            return;
                        }
                        let (mcx, mcy) = m_line.center();
                        let up_sign = if ny < 0.0 { 1.0 } else { -1.0 };
                        let mut m_carve = Sticker::new_centered(
                            SHAPE_ELLIPSE,
                            PALETTE_IDS[dom_skin_ci],
                            mcx + up_sign * nx * 2.6,
                            mcy + up_sign * ny * 2.6,
                            (m_line.size_x + 2.0).min(mouth_max_w),
                            (m_line.size_y + 1.0).clamp(MIN_SIZE, mouth_max_h),
                            m_line.rotation,
                            100,
                        );
                        let allow_carve = !is_open_mouth
                            && !is_steep_vertical
                            && m_line.size_x <= mw * 1.15
                            && dom_skin_ci != lineart_ci
                            && enforce_paired_carve_joint_bounds(&mut m_line, &mut m_carve, 1.5);
                        if allow_carve {
                            mouth_bucket.push(ArtisanSticker {
                                sticker: m_line,
                                meta: SemanticLayerMeta {
                                    id: format!("roi_mouth_line_{tag}_{}", mouth_bucket.len()),
                                    name: format!("mouth·唇线底弧({tag})"),
                                    group: SemanticGroup::FaceLineart,
                                    color_slot: ColorSlot::Lineart,
                                    visible: true,
                                    locked: false,
                                    is_glaze: false,
                                    role: "roi_mouth".to_string(),
                                },
                            });
                            mouth_bucket.push(ArtisanSticker {
                                sticker: m_carve,
                                meta: SemanticLayerMeta {
                                    id: format!("roi_mouth_carve_{tag}_{}", mouth_bucket.len()),
                                    name: format!("mouth·唇弧裁切({tag})"),
                                    group: SemanticGroup::FaceLineart,
                                    color_slot: ColorSlot::Skin,
                                    visible: true,
                                    locked: false,
                                    is_glaze: false,
                                    role: "roi_mouth_carve".to_string(),
                                },
                            });
                        } else {
                            mouth_bucket.push(ArtisanSticker {
                                sticker: m_line,
                                meta: SemanticLayerMeta {
                                    id: format!("roi_mouth_line_{tag}_{}", mouth_bucket.len()),
                                    name: format!("mouth·唇线({tag})"),
                                    group: SemanticGroup::FaceLineart,
                                    color_slot: ColorSlot::Lineart,
                                    visible: true,
                                    locked: false,
                                    is_glaze: false,
                                    role: "roi_mouth".to_string(),
                                },
                            });
                        }
                    }
                };

                if is_double_arc_mouth {
                    emit_mouth_arc(&left_arc, "L");
                    emit_mouth_arc(&right_arc, "R");
                } else {
                    emit_mouth_arc(&line_pts, "C");
                }
            }
            if !mouth_bucket.is_empty() {
                roi_buckets.push((roi.name.clone(), mouth_bucket));
            }
            continue;
        }

        // 其余 FeatureRoi（如鼻影或高折角特征）：提取洁净连通块并严格遵守 SHAPE_ELLIPSE（低折角）或锐角几何（高折角）
        let mut vis = vec![false; rn];
        let mut comps: Vec<(usize, Vec<usize>, f32)> = Vec::new();
        let mut q = VecDeque::new();
        for i in 0..rn {
            let ci = p_idx[i];
            if ci < 0 || vis[i] {
                continue;
            }
            vis[i] = true;
            q.push_back(i);
            let mut pts = Vec::new();
            while let Some(c) = q.pop_front() {
                pts.push(c);
                let x = c % rw;
                let y = c / rw;
                if x > 0 && p_idx[c - 1] == ci && !vis[c - 1] {
                    vis[c - 1] = true;
                    q.push_back(c - 1);
                }
                if x + 1 < rw && p_idx[c + 1] == ci && !vis[c + 1] {
                    vis[c + 1] = true;
                    q.push_back(c + 1);
                }
                if y > 0 && p_idx[c - rw] == ci && !vis[c - rw] {
                    vis[c - rw] = true;
                    q.push_back(c - rw);
                }
                if y + 1 < rh && p_idx[c + rw] == ci && !vis[c + rw] {
                    vis[c + rw] = true;
                    q.push_back(c + rw);
                }
            }
            if pts.len() >= 10 {
                let rgb = PALETTE_RGB[ci as usize];
                let lum = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
                comps.push((ci as usize, pts, lum));
            }
        }
        comps.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.2.total_cmp(&b.2)));

        let mut other_bucket: Vec<ArtisanSticker> = Vec::new();
        let mut roi_added = 0usize;
        for (ci, pts, _) in comps.into_iter().take(roi.budget_hint.min(3)) {
            if roi_added >= 3 {
                break;
            }
            let pid = PALETTE_IDS[ci];
            let f_pts: Vec<(f64, f64)> = pts
                .iter()
                .map(|&idx| (x0 as f64 + (idx % rw) as f64 + 0.5, y0 as f64 + (idx / rw) as f64 + 0.5))
                .collect();
            let s_opt = if roi.angularity < 0.52 {
                fit_pca_ellipse(&f_pts, pid, 0.5, 0.5, min_sz, min_sz, max_sz, max_sz, None)
                    .map(|x| x.0)
            } else {
                let mut data = vec![0u8; rn];
                for &idx in &pts {
                    data[idx] = 1;
                }
                let tm = TriMask {
                    x0,
                    y0,
                    w: rw,
                    h: rh,
                    data,
                    m_in_count: pts.len(),
                };
                let uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
                fit_smooth_primitive(
                    &tm,
                    &uncovered,
                    pid,
                    false,
                    1.8,
                    &[],
                    roi.angularity,
                    SolverMode::FineCarve,
                )
                .map(|x| x.0)
            };
            if let Some(mut best) = s_opt {
                best.size_x = best.size_x.clamp(min_sz, max_sz);
                best.size_y = best.size_y.clamp(min_sz, max_sz);
                best.transparency = 100;
                clamp_sticker(&mut best);
                other_bucket.push(ArtisanSticker {
                    sticker: best,
                    meta: SemanticLayerMeta {
                        id: format!("roi_{}_{}_{}", roi.name, roi_added, ci),
                        name: format!("{}·实色特征", roi.name),
                        group: SemanticGroup::FaceLineart,
                        color_slot: ColorSlot::Lineart,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: format!("roi_{}", roi.name),
                    },
                });
                roi_added += 1;
            }
        }
        if !other_bucket.is_empty() {
            roi_buckets.push((roi.name.clone(), other_bucket));
        }
    }

    // 低预算防独占公平分配：先按 ROI 轮转保底（left_eye / right_eye / mouth 各至少分得 1..2 层，眼部优先保留虹膜与高光），再放开其余预算
    let n_buckets = roi_buckets.len().max(1);
    let fair_quota = if max_layers <= 24 {
        (max_layers / n_buckets).clamp(1, 2)
    } else {
        usize::MAX
    };
    let mut emitted_per_bucket: Vec<Vec<ArtisanSticker>> = vec![Vec::new(); roi_buckets.len()];
    for (bi, (_, bucket)) in roi_buckets.iter().enumerate() {
        let take_n = fair_quota.min(bucket.len());
        if take_n >= bucket.len() {
            emitted_per_bucket[bi].extend(bucket.iter().cloned());
        } else {
            let mut chosen_idx: Vec<usize> = Vec::with_capacity(take_n);
            if let Some(hi_i) = bucket.iter().rposition(|x| x.meta.role == "roi_highlight") {
                chosen_idx.push(hi_i);
            }
            if chosen_idx.len() < take_n {
                if let Some(iris_i) = bucket.iter().position(|x| x.meta.role == "roi_iris" || x.meta.role == "roi_mouth") {
                    if !chosen_idx.contains(&iris_i) {
                        chosen_idx.push(iris_i);
                    }
                }
            }
            for i in 0..bucket.len() {
                if chosen_idx.len() >= take_n {
                    break;
                }
                if !chosen_idx.contains(&i) {
                    chosen_idx.push(i);
                }
            }
            chosen_idx.sort_unstable();
            for i in chosen_idx {
                emitted_per_bucket[bi].push(bucket[i].clone());
            }
        }
    }
    let mut picked_total = 0usize;
    for b in &emitted_per_bucket {
        for item in b {
            if out.len() >= max_layers {
                break;
            }
            out.push(item.clone());
            picked_total += 1;
        }
    }
    if picked_total < max_layers {
        let mut cursor = vec![0usize; roi_buckets.len()];
        loop {
            let mut progressed = false;
            for (bi, (_, bucket)) in roi_buckets.iter().enumerate() {
                while cursor[bi] < bucket.len() {
                    let cand = &bucket[cursor[bi]];
                    cursor[bi] += 1;
                    let already = emitted_per_bucket[bi].iter().any(|x| x.meta.id == cand.meta.id);
                    if already {
                        continue;
                    }
                    if out.len() < max_layers {
                        out.push(cand.clone());
                        progressed = true;
                        break;
                    }
                }
                if out.len() >= max_layers {
                    break;
                }
            }
            if !progressed || out.len() >= max_layers {
                break;
            }
        }
    }

    // 补充 face_box 内独立暖粉脸颊腮红椭圆种子（如鲸鱼娘 // 腮红，area ∈ [20, 260]，避免被 min_reg_area 丢弃）
    if let Some(f) = &draft.face {
        let [fx0, fy0, fx1, fy1] = f.face_box;
        let fw = (fx1.saturating_sub(fx0)) as usize;
        let fh = (fy1.saturating_sub(fy0)) as usize;
        if fw > 16 && fh > 16 && out.len() < max_layers {
            let fn_pix = fw * fh;
            let mut blush_mask = vec![false; fn_pix];
            let in_eye_or_mouth = |gx: u32, gy: u32| -> bool {
                [f.left_eye, f.right_eye, f.mouth_box]
                    .into_iter()
                    .flatten()
                    .any(|b| gx >= b[0] && gx < b[2] && gy >= b[1] && gy < b[3])
            };
            for sy in 0..fh {
                let gy = fy0 + sy as u32;
                let rel_y = sy as f32 / fh as f32;
                if !(0.42..=0.72).contains(&rel_y) {
                    continue;
                }
                for sx in 0..fw {
                    let gx = fx0 + sx as u32;
                    if in_eye_or_mouth(gx, gy) {
                        continue;
                    }
                    let fi = (gy as usize) * w_full + (gx as usize);
                    if draft.fg_mask[fi] < 128 {
                        continue;
                    }
                    let o = fi * 4;
                    let r = raw_orig[o] as i32;
                    let g = raw_orig[o + 1] as i32;
                    let b = raw_orig[o + 2] as i32;
                    // 仅接受高饱和粉红/桃红腮红，杜绝浅肤阴影或嘴唇误触
                    if r >= 190 && (r - g) >= 14 && (r - b) >= 14 {
                        blush_mask[sy * fw + sx] = true;
                    }
                }
            }
            let mut b_vis = vec![false; fn_pix];
            let mut b_comps: Vec<Vec<(f64, f64)>> = Vec::new();
            let mut q = VecDeque::new();
            for i in 0..fn_pix {
                if !blush_mask[i] || b_vis[i] {
                    continue;
                }
                b_vis[i] = true;
                q.push_back(i);
                let mut pts = Vec::new();
                while let Some(c) = q.pop_front() {
                    let x = c % fw;
                    let y = c / fw;
                    pts.push((fx0 as f64 + x as f64 + 0.5, fy0 as f64 + y as f64 + 0.5));
                    for nb in [
                        if x > 0 { Some(c - 1) } else { None },
                        if x + 1 < fw { Some(c + 1) } else { None },
                        if y > 0 { Some(c - fw) } else { None },
                        if y + 1 < fh { Some(c + fw) } else { None },
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if blush_mask[nb] && !b_vis[nb] {
                            b_vis[nb] = true;
                            q.push_back(nb);
                        }
                    }
                }
                if (16..=2400).contains(&pts.len()) {
                    b_comps.push(pts);
                }
            }
            b_comps.sort_by(|a, b| b.len().cmp(&a.len()));
            for (bi, pts) in b_comps.into_iter().take(6).enumerate() {
                if out.len() >= max_layers {
                    break;
                }
                if let Some((b_s, _, _, _, _)) = fit_pca_ellipse(
                    &pts,
                    354530,
                    1.0,
                    1.0,
                    MIN_SIZE,
                    MIN_SIZE,
                    64.0,
                    44.0,
                    None,
                ) {
                    out.push(ArtisanSticker {
                        sticker: b_s,
                        meta: SemanticLayerMeta {
                            id: format!("roi_blush_{bi}"),
                            name: format!("脸颊腮红 #{}", bi + 1),
                            group: SemanticGroup::FaceShadow,
                            color_slot: ColorSlot::OutfitAccent,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "roi_blush".to_string(),
                        },
                    });
                }
            }
        }
    }

    out
}

/// 纯椭圆丝滑模切贴纸外描边生成器（`Transparency = 100`）。
pub fn fit_smooth_ellipse_die_cut_border(
    draft: &CelDraft,
    plan: &DepthPlan,
    kind: zx_core::palette::DieCutBorderKind,
    accent_paster_id: i32,
    white_expand_px: f64,
    accent_expand_px: f64,
    handled_bg_ids: &[usize],
) -> Vec<ArtisanSticker> {
    fit_smooth_ellipse_die_cut_border_colored(
        draft,
        plan,
        kind,
        364341,
        accent_paster_id,
        white_expand_px,
        accent_expand_px,
        handled_bg_ids,
        None,
    )
}

/// 支持自定义内层模切底色与 Z0 原生爱心掩码排除的丝滑模切边生成器。
#[allow(clippy::too_many_arguments)]
pub fn fit_smooth_ellipse_die_cut_border_colored(
    draft: &CelDraft,
    plan: &DepthPlan,
    kind: zx_core::palette::DieCutBorderKind,
    base_border_paster_id: i32,
    accent_paster_id: i32,
    white_expand_px: f64,
    accent_expand_px: f64,
    handled_bg_ids: &[usize],
    exclude_q4: Option<&[bool]>,
) -> Vec<ArtisanSticker> {
    if kind == zx_core::palette::DieCutBorderKind::None {
        return Vec::new();
    }
    // 严禁选用 烟灰(364342) / 灰绿(364329) 作为透明底模切外衬或外描边色
    let base_border_paster_id = if matches!(base_border_paster_id, 364342 | 364329) {
        364341
    } else {
        base_border_paster_id
    };
    let accent_paster_id = if matches!(accent_paster_id, 364342 | 364329) {
        364337
    } else {
        accent_paster_id
    };

    let sw = (CANVAS_W / 4) as usize;
    let sh = (CANVAS_H / 4) as usize;
    let sn = sw * sh;

    let mut is_handled_bg = vec![false; draft.regions.len()];
    for &id in handled_bg_ids {
        if id < is_handled_bg.len() {
            is_handled_bg[id] = true;
        }
    }
    let mut is_builtin_frame = vec![false; draft.regions.len()];
    let mut has_builtin_frame = false;
    for lp in &plan.ordered {
        if lp.group == SemanticGroup::Frame && lp.region_id < is_builtin_frame.len() {
            is_builtin_frame[lp.region_id] = true;
            has_builtin_frame = true;
        }
    }

    let mut raw_fg_q4 = vec![false; sn];
    let mut is_main_seed_q4 = vec![false; sn];
    let fbox = draft.face.as_ref().map(|f| f.face_box);
    for sy in 0..sh {
        let fy = (sy * 4 + 2).min(CANVAS_H as usize - 1);
        let frow = fy * CANVAS_W as usize;
        let srow = sy * sw;
        for sx in 0..sw {
            let sidx = srow + sx;
            if exclude_q4
                .map(|m| m.get(sidx).copied().unwrap_or(false))
                .unwrap_or(false)
            {
                continue;
            }
            let fx = (sx * 4 + 2).min(CANVAS_W as usize - 1);
            let fi = frow + fx;
            if draft.fg_mask[fi] < 128 {
                continue;
            }
            let rid = draft.label_map[fi];
            if rid < 0 {
                continue;
            }
            let ru = rid as usize;
            if is_handled_bg[ru] {
                continue;
            }
            raw_fg_q4[sidx] = true;
            if is_builtin_frame[ru]
                || fbox
                    .map(|[fx0, fy0, fx1, fy1]| {
                        (fx as u32) >= fx0
                            && (fx as u32) < fx1
                            && (fy as u32) >= fy0
                            && (fy as u32) < fy1
                    })
                    .unwrap_or(false)
            {
                is_main_seed_q4[sidx] = true;
            }
        }
    }

    // 仅纳入主人物连通域（含 face / Frame 或面积 >= 6000 px² -> q4 >= 375），严禁给四周孤立小装饰做 +16px 模切扩边！
    let mut keep_main_q4 = vec![false; sn];
    let mut vis_q4 = vec![false; sn];
    let mut q_cc = VecDeque::new();
    for i in 0..sn {
        if !raw_fg_q4[i] || vis_q4[i] {
            continue;
        }
        vis_q4[i] = true;
        q_cc.push_back(i);
        let mut comp = Vec::new();
        let mut touches_main_seed = false;
        while let Some(c) = q_cc.pop_front() {
            if is_main_seed_q4[c] {
                touches_main_seed = true;
            }
            comp.push(c);
            let cx = (c % sw) as i32;
            let cy = (c / sw) as i32;
            for dy in -2..=2 {
                let ny = cy + dy;
                if ny < 0 || ny >= sh as i32 {
                    continue;
                }
                for dx in -2..=2 {
                    let nx = cx + dx;
                    if nx < 0 || nx >= sw as i32 {
                        continue;
                    }
                    let nb = (ny as usize) * sw + (nx as usize);
                    if raw_fg_q4[nb] && !vis_q4[nb] {
                        vis_q4[nb] = true;
                        q_cc.push_back(nb);
                    }
                }
            }
        }
        if touches_main_seed || comp.len() >= 375 {
            for idx in comp {
                keep_main_q4[idx] = true;
            }
        }
    }

    let mut inner_char = vec![false; sn];
    let mut builtin_union = vec![false; sn];
    for sy in 0..sh {
        let fy = (sy * 4 + 2).min(CANVAS_H as usize - 1);
        let frow = fy * CANVAS_W as usize;
        let srow = sy * sw;
        for sx in 0..sw {
            let sidx = srow + sx;
            if !keep_main_q4[sidx] {
                continue;
            }
            let fx = (sx * 4 + 2).min(CANVAS_W as usize - 1);
            let fi = frow + fx;
            let rid = draft.label_map[fi];
            if rid < 0 {
                continue;
            }
            let ru = rid as usize;
            builtin_union[sidx] = true;
            if !is_builtin_frame[ru] {
                inner_char[sidx] = true;
            }
        }
    }

    let dilate_disk = |src: &[bool], rad_f: f64| -> Vec<bool> {
        let r = rad_f.round().clamp(1.0, 12.0) as i32;
        let r2 = (rad_f * rad_f).max(1.0);
        let mut dst = vec![false; sn];
        for y in 0..sh {
            for x in 0..sw {
                if !src[y * sw + x] {
                    continue;
                }
                let y0 = (y as i32 - r).max(0) as usize;
                let y1 = (y as i32 + r).min(sh as i32 - 1) as usize;
                let x0 = (x as i32 - r).max(0) as usize;
                let x1 = (x as i32 + r).min(sw as i32 - 1) as usize;
                for yy in y0..=y1 {
                    let dy = yy as f64 - y as f64;
                    let row = yy * sw;
                    for xx in x0..=x1 {
                        let dx = xx as f64 - x as f64;
                        if dx * dx + dy * dy <= r2 {
                            dst[row + xx] = true;
                        }
                    }
                }
            }
        }
        dst
    };

    let target_white: Vec<bool> = if has_builtin_frame {
        let min_dil = dilate_disk(&inner_char, (white_expand_px * 0.72) / 4.0);
        (0..sn).map(|i| builtin_union[i] || min_dil[i]).collect()
    } else {
        dilate_disk(&inner_char, white_expand_px / 4.0)
    };

    let mut ring_uncovered = vec![false; sn];
    let mut rem_ring = 0usize;
    for i in 0..sn {
        if target_white[i] && !inner_char[i] {
            ring_uncovered[i] = true;
            rem_ring += 1;
        }
    }
    if rem_ring < 20 {
        return Vec::new();
    }

    let edt_tw = euclidean_distance_transform_sq(&target_white, sw, sh);
    let max_dc_ellipses = if kind == zx_core::palette::DieCutBorderKind::DoubleAccentWhite {
        11usize
    } else {
        15usize
    };
    let mut white_ellipses: Vec<Sticker> = Vec::with_capacity(max_dc_ellipses);
    let stop_ring = (rem_ring as f64 * 0.028).max(6.0) as usize;

    for _ in 0..max_dc_ellipses {
        if rem_ring <= stop_ring {
            break;
        }
        let mut vis = vec![false; sn];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut q = VecDeque::new();
        for i in 0..sn {
            if !ring_uncovered[i] || vis[i] {
                continue;
            }
            vis[i] = true;
            q.push_back(i);
            let mut comp = Vec::new();
            while let Some(c) = q.pop_front() {
                comp.push(c);
                let x = c % sw;
                let y = c / sw;
                for nb in [
                    if x > 0 { Some(c - 1) } else { None },
                    if x + 1 < sw { Some(c + 1) } else { None },
                    if y > 0 { Some(c - sw) } else { None },
                    if y + 1 < sh { Some(c + sw) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    if ring_uncovered[nb] && !vis[nb] {
                        vis[nb] = true;
                        q.push_back(nb);
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
        if best_comp.len() < 5 {
            break;
        }

        let mut mx = 0.0f64;
        let mut my = 0.0f64;
        for &idx in &best_comp {
            mx += (idx % sw) as f64 + 0.5;
            my += (idx / sw) as f64 + 0.5;
        }
        mx /= best_comp.len() as f64;
        my /= best_comp.len() as f64;

        let mut best_anchor = (mx, my, 8.0f64);
        let search_r = 22i32;
        let y0 = (my as i32 - search_r).max(0) as usize;
        let y1 = (my as i32 + search_r).min(sh as i32 - 1) as usize;
        let x0 = (mx as i32 - search_r).max(0) as usize;
        let x1 = (mx as i32 + search_r).min(sw as i32 - 1) as usize;
        for y in (y0..=y1).step_by(2) {
            for x in (x0..=x1).step_by(2) {
                let d2 = edt_tw[y * sw + x] as f64;
                if d2 > best_anchor.2 * best_anchor.2 {
                    best_anchor = (x as f64 + 0.5, y as f64 + 0.5, d2.sqrt());
                }
            }
        }

        let score_dc = |s: &Sticker| -> (f64, usize) {
            let (cx, cy) = s.center();
            let rad = 0.5 * s.size_x.hypot(s.size_y) + 4.0;
            let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
            let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
            let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
            let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
            let mut hit_ring = 0usize;
            let mut out = 0usize;
            for y in gy0..gy1 {
                let py = y as f32 * 4.0 + 2.0;
                let row = y * sw;
                for x in gx0..gx1 {
                    let d = eval_shape_sdf(
                        s.shape_id,
                        x as f32 * 4.0 + 2.0,
                        py,
                        cx as f32,
                        cy as f32,
                        s.size_x as f32,
                        s.size_y as f32,
                        s.rotation as f32,
                    );
                    if d <= 0.0 {
                        let idx = row + x;
                        if ring_uncovered[idx] {
                            hit_ring += 1;
                        } else if !target_white[idx] {
                            out += 1;
                        }
                    }
                }
            }
            (hit_ring as f64 - 3.0 * out as f64, hit_ring)
        };

        // 沿 target_white 外轮廓采样的平滑密切切线椭圆包络种子，消除呆毛突兀正圆鼓包
        let tw_contour = moore_boundary_trace(&target_white, sw, sh);
        let mut contour_seeds: Vec<Sticker> = Vec::new();
        if tw_contour.len() >= 12 {
            let stride = (tw_contour.len() / 16).clamp(6, 18);
            for k in (0..tw_contour.len()).step_by(stride) {
                let p_prev = tw_contour[(k + tw_contour.len() - 4) % tw_contour.len()];
                let p_cur = tw_contour[k];
                let p_next = tw_contour[(k + 4) % tw_contour.len()];
                let tx = p_next[0] - p_prev[0];
                let ty = p_next[1] - p_prev[1];
                let t_len = tx.hypot(ty);
                if t_len < 1e-3 {
                    continue;
                }
                let ux = tx / t_len;
                let uy = ty / t_len;
                let trot = (uy.atan2(ux).to_degrees().round() as i32).rem_euclid(360);
                // 朝轮廓内侧轻微收进 1.5*4px，贴合外切线包络
                let nx = -uy;
                let ny = ux;
                for &sign in &[-1.0f64, 1.0] {
                    let test_x = (p_cur[0] + sign * 2.0 * nx).round() as i32;
                    let test_y = (p_cur[1] + sign * 2.0 * ny).round() as i32;
                    if test_x >= 0
                        && test_y >= 0
                        && (test_x as usize) < sw
                        && (test_y as usize) < sh
                        && target_white[(test_y as usize) * sw + (test_x as usize)]
                    {
                        let r_in = edt_tw[(test_y as usize) * sw + (test_x as usize)]
                            .max(4.0)
                            .sqrt() as f64
                            * 4.0;
                        let cx = (p_cur[0] + sign * 1.4 * nx) * 4.0;
                        let cy = (p_cur[1] + sign * 1.4 * ny) * 4.0;
                        for &asp in &[1.6, 2.4] {
                            let mut c = Sticker::new_centered(
                                SHAPE_ELLIPSE,
                                base_border_paster_id,
                                cx,
                                cy,
                                (r_in * asp).clamp(24.0, 220.0),
                                (r_in * 1.35).clamp(18.0, 140.0),
                                trot,
                                100,
                            );
                            clamp_sticker(&mut c);
                            contour_seeds.push(c);
                        }
                    }
                }
            }
        }

        let mut best_s = Sticker::new_centered(
            SHAPE_ELLIPSE,
            base_border_paster_id,
            best_anchor.0 * 4.0,
            best_anchor.1 * 4.0,
            (best_anchor.2 * 8.0).max(24.0),
            (best_anchor.2 * 8.0).max(24.0),
            0,
            100,
        );
        let mut best_sc = -1e18f64;
        let mut best_hit = 0usize;

        for c in contour_seeds {
            let (sc, hit) = score_dc(&c);
            if sc > best_sc {
                best_sc = sc;
                best_s = c;
                best_hit = hit;
            }
        }
        for &(ax, ay, ar) in &[
            (
                best_anchor.0 * 4.0,
                best_anchor.1 * 4.0,
                (best_anchor.2 * 8.0).max(24.0),
            ),
            (mx * 4.0, my * 4.0, 48.0),
            (mx * 4.0, my * 4.0, 96.0),
        ] {
            for &rot in &[0, 30, 60, 90, 120, 150] {
                for &(kx, ky) in &[(1.0, 1.0), (1.45, 0.82), (1.9, 0.72)] {
                    let mut c = Sticker::new_centered(
                        SHAPE_ELLIPSE,
                        base_border_paster_id,
                        ax,
                        ay,
                        (ar * kx).max(16.0),
                        (ar * ky).max(16.0),
                        rot,
                        100,
                    );
                    clamp_sticker(&mut c);
                    let (sc, hit) = score_dc(&c);
                    if sc > best_sc {
                        best_sc = sc;
                        best_s = c;
                        best_hit = hit;
                    }
                }
            }
        }
        if best_hit < 5 || best_sc <= 2.0 {
            break;
        }

        for &(d, dr) in &[(20.0f64, 12i32), (8.0, 5), (3.0, 2)] {
            for _ in 0..2 {
                let mut imp = false;
                let (cx, cy) = best_s.center();
                let props = [
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, (best_s.size_x + d * 1.6).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, (best_s.size_x - d * 1.6).max(16.0), best_s.size_y, best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, (best_s.size_y + d * 1.6).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, (best_s.size_y - d * 1.6).max(16.0), best_s.rotation, 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), 100),
                    Sticker::new_centered(SHAPE_ELLIPSE, base_border_paster_id, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), 100),
                ];
                for mut c in props {
                    clamp_sticker(&mut c);
                    let (sc, _) = score_dc(&c);
                    if sc > best_sc + 0.5 {
                        best_sc = sc;
                        best_s = c;
                        imp = true;
                    }
                }
                if !imp {
                    break;
                }
            }
        }

        let (cx, cy) = best_s.center();
        let rad = 0.5 * best_s.size_x.hypot(best_s.size_y) + 4.0;
        let gx0 = ((cx - rad) * 0.25).floor().max(0.0) as usize;
        let gy0 = ((cy - rad) * 0.25).floor().max(0.0) as usize;
        let gx1 = ((cx + rad) * 0.25).ceil().min(sw as f64) as usize;
        let gy1 = ((cy + rad) * 0.25).ceil().min(sh as f64) as usize;
        let mut newly = 0usize;
        for y in gy0..gy1 {
            let py = y as f32 * 4.0 + 2.0;
            let row = y * sw;
            for x in gx0..gx1 {
                let idx = row + x;
                if !ring_uncovered[idx] {
                    continue;
                }
                let d = eval_shape_sdf(
                    best_s.shape_id,
                    x as f32 * 4.0 + 2.0,
                    py,
                    cx as f32,
                    cy as f32,
                    best_s.size_x as f32,
                    best_s.size_y as f32,
                    best_s.rotation as f32,
                );
                if d <= 0.5 {
                    ring_uncovered[idx] = false;
                    newly += 1;
                }
            }
        }
        if newly < 4 {
            break;
        }
        rem_ring = rem_ring.saturating_sub(newly);
        white_ellipses.push(best_s);
    }

    if white_ellipses.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    if kind == zx_core::palette::DieCutBorderKind::DoubleAccentWhite {
        let extra = ((accent_expand_px - white_expand_px).max(6.0)) * 2.0;
        let accent_ellipses =
            build_concentric_offset_stickers(&white_ellipses, extra, accent_paster_id);
        for (i, s) in accent_ellipses.into_iter().enumerate() {
            out.push(ArtisanSticker {
                sticker: s,
                meta: SemanticLayerMeta {
                    id: format!("die_cut_accent_{i:02}"),
                    name: format!("模切外彩边 #{}", i + 1),
                    group: SemanticGroup::Frame,
                    color_slot: ColorSlot::Frame,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "die_cut_border".to_string(),
                },
            });
        }
    }
    for (i, s) in white_ellipses.into_iter().enumerate() {
        out.push(ArtisanSticker {
            sticker: s,
            meta: SemanticLayerMeta {
                id: format!("die_cut_white_{i:02}"),
                name: format!("模切纯白边 #{}", i + 1),
                group: SemanticGroup::Frame,
                color_slot: ColorSlot::Frame,
                visible: true,
                locked: true,
                is_glaze: false,
                role: "die_cut_border".to_string(),
            },
        });
    }
    out
}

/// 为指定区域组执行纯实色 (`Transparency = 100`) 自适应几何冷启动（消费 `angularity` 路由与 `M_free` 防露角）。
pub fn seed_smooth_band_regions(
    draft: &CelDraft,
    plan: &DepthPlan,
    region_ids: &[usize],
    max_layers: usize,
    max_per_region: usize,
    id_prefix: &str,
) -> Vec<ArtisanSticker> {
    seed_smooth_band_regions_with_outlines(
        draft,
        plan,
        region_ids,
        max_layers,
        max_per_region,
        0.0,
        true,
        id_prefix,
    )
}

/// 支持同形外扩描边（`Offset-Silhouette Carving`）的纯实色冷启动生成器。
#[allow(clippy::too_many_arguments)]
pub fn seed_smooth_band_regions_with_outlines(
    draft: &CelDraft,
    plan: &DepthPlan,
    region_ids: &[usize],
    max_layers: usize,
    max_per_region: usize,
    outline_width: f32,
    transparent_mode: bool,
    id_prefix: &str,
) -> Vec<ArtisanSticker> {
    let mut out: Vec<ArtisanSticker> = Vec::with_capacity(max_layers);
    if max_layers == 0 || region_ids.is_empty() {
        return out;
    }

    let expand_px = (outline_width.clamp(0.0, 6.0) as f64) * 1.45;

    for &rid in region_ids {
        if out.len() >= max_layers {
            break;
        }
        if draft.is_boundary_region(rid) {
            continue;
        }
        let reg = &draft.regions[rid];
        if reg.is_lineart
            || reg.area < 95
            || matches!(
                reg.slot,
                ColorSlot::Skin | ColorSlot::SkinShadow | ColorSlot::Eyes
            )
        {
            continue;
        }
        let rec = &draft.recipes[reg.recipe_idx];
        let base_pid = PALETTE_IDS[rec.base_idx];

        // 细长高曲率弧线（如五条悟青/紫能量弧）：用分段“同色外弧 + 背景色内弧”双椭圆月牙遮挡组合
        if !transparent_mode
            && reg.angularity < 0.68
            && reg.area <= 22_000
            && out.len() + 2 <= max_layers
        {
            let bg_pid = PALETTE_IDS[find_nearest_palette_idx(draft.bg_rgb)];
            let arc_pairs = fit_multi_crescent_arcs(draft, rid, base_pid, bg_pid);
            if !arc_pairs.is_empty() && out.len() + arc_pairs.len() * 2 <= max_layers {
                let lp_opt = plan.ordered.iter().find(|lp| lp.region_id == rid);
                let grp = lp_opt.map(|lp| lp.group).unwrap_or(SemanticGroup::Outfit);
                for (ai, (outer_arc, inner_arc)) in arc_pairs.into_iter().enumerate() {
                    out.push(ArtisanSticker {
                        sticker: outer_arc,
                        meta: SemanticLayerMeta {
                            id: format!("{id_prefix}_arc_out_{rid}_{ai}"),
                            name: format!("双椭圆月牙外弧 #{rid}-{ai}"),
                            group: grp,
                            color_slot: reg.slot.clone(),
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "smooth_arc_crescent".to_string(),
                        },
                    });
                    out.push(ArtisanSticker {
                        sticker: inner_arc,
                        meta: SemanticLayerMeta {
                            id: format!("{id_prefix}_arc_in_{rid}_{ai}"),
                            name: format!("双椭圆月牙内切 #{rid}-{ai}"),
                            group: grp,
                            color_slot: ColorSlot::Background,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "smooth_arc_crescent".to_string(),
                        },
                    });
                }
                continue;
            }
        }
        if reg.area < 95 {
            continue;
        }
        let mut tm = plan.build_tri_mask_smooth(draft, rid, 6);
        smooth_trimask_morphological_close(&mut tm);
        if tm.m_in_count < 70 {
            continue;
        }
        let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
        let mut rem: usize;
        let stop_rem = ((tm.m_in_count as f64) * 0.08).max(28.0) as usize;
        let k_lim = if reg.area >= 35_000 {
            max_per_region.clamp(6, 12)
        } else if reg.area >= 10_000 {
            max_per_region.clamp(5, 8)
        } else if reg.area >= 2_500 {
            max_per_region.clamp(4, 6)
        } else if reg.area >= 500 {
            max_per_region.clamp(2, 4)
        } else {
            max_per_region.clamp(1, 2)
        };

        let lp_opt = plan.ordered.iter().find(|lp| lp.region_id == rid);
        let grp = lp_opt.map(|lp| lp.group).unwrap_or(SemanticGroup::Outfit);
        let has_dark_border = lp_opt.map(|lp| lp.has_dark_border).unwrap_or(false);

        let bw_reg = (reg.bbox[2].saturating_sub(reg.bbox[0])).max(1) as f64;
        let bh_reg = (reg.bbox[3].saturating_sub(reg.bbox[1])).max(1) as f64;
        let bbox_fill_reg = reg.area as f64 / (bw_reg * bh_reg);
        let mut prims: Vec<Sticker> = if reg.angularity < 0.52 || (reg.angularity < 0.68 && bbox_fill_reg <= 0.38) {
            fit_g1_ellipse_chain(
                &tm,
                &mut uncovered,
                base_pid,
                k_lim,
                4.2,
                &[],
                SolverMode::SmoothVector,
            )
        } else if reg.angularity < 0.68 {
            // SmoothVector 过渡锐度区（非细弧环）：并行评估 G¹ 椭圆链与直边多边形，仅当直边显著更优才切换
            let mut unc_ell = uncovered.clone();
            let ell_prims = fit_g1_ellipse_chain(
                &tm,
                &mut unc_ell,
                base_pid,
                k_lim,
                4.2,
                &[],
                SolverMode::SmoothVector,
            );
            let mut unc_poly = uncovered.clone();
            let poly_prims = fit_angular_polygon_chain(
                &tm,
                &mut unc_poly,
                base_pid,
                k_lim,
                4.5,
                &[],
                reg.angularity,
                SolverMode::SmoothVector,
            );
            let cov_ell = uncovered.iter().zip(unc_ell.iter()).filter(|(&a, &b)| a && !b).count();
            let cov_poly = uncovered.iter().zip(unc_poly.iter()).filter(|(&a, &b)| a && !b).count();
            if cov_poly > (cov_ell * 120) / 100 && !poly_prims.is_empty() {
                uncovered = unc_poly;
                poly_prims
            } else {
                uncovered = unc_ell;
                ell_prims
            }
        } else {
            fit_angular_polygon_chain(
                &tm,
                &mut uncovered,
                base_pid,
                k_lim,
                4.5,
                &[],
                reg.angularity,
                SolverMode::SmoothVector,
            )
        };
        rem = uncovered.iter().filter(|&&u| u).count();
        for _ in prims.len()..k_lim {
            if out.len() + prims.len() >= max_layers || rem <= stop_rem {
                break;
            }
            let Some((mut prim, _, _, _)) = fit_smooth_primitive(
                &tm,
                &uncovered,
                base_pid,
                false,
                4.2,
                &[],
                reg.angularity,
                SolverMode::SmoothVector,
            ) else {
                break;
            };
            prim.transparency = 100;
            let newly = mark_covered(&prim, &tm, &mut uncovered);
            if newly < 28 {
                break;
            }
            rem = rem.saturating_sub(newly);
            prims.push(prim);
        }

        // 垫底切线（Offset-Silhouette Carving）：对带清晰暗边的块先垫外扩纯实色暗描边再盖本体
        // 严禁使用 烟灰(364342) 或 灰绿(364329) 作为外衬描边色，也禁止对透明底小装饰件套圈！
        let want_outline = expand_px > 0.5
            && has_dark_border
            && draft.lineart_style != LineartStyle::None
            && !matches!(draft.lineart_paster_id, 364342 | 364329)
            && reg.area >= if transparent_mode { 2_600 } else { 1_200 }
            && reg.angularity < 0.65
            && !prims.is_empty()
            && out.len() + prims.len() * 2 <= max_layers;
        if want_outline {
            let outlines =
                build_concentric_offset_stickers(&prims, expand_px, draft.lineart_paster_id);
            for (pi, o_s) in outlines.into_iter().enumerate() {
                if transparent_mode && outline_spills_outside_fg(&o_s, &draft.fg_mask) {
                    continue;
                }
                out.push(ArtisanSticker {
                    sticker: o_s,
                    meta: SemanticLayerMeta {
                        id: format!("{id_prefix}_r{rid}_out_{pi}"),
                        name: format!("纯实色垫底描边 #{rid}-{pi}"),
                        group: grp,
                        color_slot: ColorSlot::Lineart,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "smooth_concentric_outline".to_string(),
                    },
                });
            }
        }

        for (pi, prim) in prims.into_iter().enumerate() {
            if out.len() >= max_layers {
                break;
            }
            out.push(ArtisanSticker {
                sticker: prim,
                meta: SemanticLayerMeta {
                    id: format!("{id_prefix}_r{rid}_{pi}"),
                    name: format!("纯实色底形 #{rid}-{pi}"),
                    group: grp,
                    color_slot: reg.slot.clone(),
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "smooth_seed".to_string(),
                },
            });
        }
    }
    out
}

/// 1px Zhang-Suen 形态学细化骨架提取（用于曲线描边与细发丝中轴链有序追踪）。
fn thin_binary_mask_zhang_suen(src: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut img = vec![0u8; w * h];
    for i in 0..(w * h) {
        if src[i] {
            img[i] = 1;
        }
    }
    let mut to_del = Vec::with_capacity(256);
    for _iter in 0..24 {
        let mut changed = false;
        for step in 0..2 {
            to_del.clear();
            for y in 1..h.saturating_sub(1) {
                let row = y * w;
                for x in 1..w.saturating_sub(1) {
                    let idx = row + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    let p2 = img[idx - w];
                    let p3 = img[idx - w + 1];
                    let p4 = img[idx + 1];
                    let p5 = img[idx + w + 1];
                    let p6 = img[idx + w];
                    let p7 = img[idx + w - 1];
                    let p8 = img[idx - 1];
                    let p9 = img[idx - w - 1];
                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let nb = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let mut a = 0u8;
                    for k in 0..8 {
                        if nb[k] == 0 && nb[k + 1] == 1 {
                            a += 1;
                        }
                    }
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_del.push(idx);
                    }
                }
            }
            if !to_del.is_empty() {
                changed = true;
                for &idx in &to_del {
                    img[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    img.into_iter().map(|v| v != 0).collect()
}

/// 从 1px 细化骨架追踪有序中轴点链，并按局部转向角 `> 36°` 或曲率拐点切分为平滑圆弧子段。
fn extract_skeleton_chains_split_by_inflection(
    skel: &[bool],
    w: usize,
    h: usize,
    x0: u32,
    y0: u32,
) -> Vec<Vec<[f64; 2]>> {
    const NB8: [(i32, i32); 8] = [
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
        (1, 1),
        (-1, 1),
        (-1, -1),
        (1, -1),
    ];
    let deg = |x: usize, y: usize| -> usize {
        let mut c = 0;
        for &(dx, dy) in &NB8 {
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                if skel[(ny as usize) * w + (nx as usize)] {
                    c += 1;
                }
            }
        }
        c
    };

    let mut vis = vec![false; w * h];
    let mut raw_chains: Vec<Vec<[f64; 2]>> = Vec::new();
    let trace_from = |sx: usize, sy: usize, vis: &mut [bool]| -> Vec<[f64; 2]> {
        let mut chain = Vec::new();
        let mut cx = sx;
        let mut cy = sy;
        let mut prev_dir: Option<[f64; 2]> = None;
        loop {
            vis[cy * w + cx] = true;
            chain.push([x0 as f64 + cx as f64 + 0.5, y0 as f64 + cy as f64 + 0.5]);
            let mut best_next: Option<(usize, usize, f64)> = None;
            for &(dx, dy) in &NB8 {
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                    continue;
                }
                let nux = nx as usize;
                let nuy = ny as usize;
                if !skel[nuy * w + nux] || vis[nuy * w + nux] {
                    continue;
                }
                let d_len = (dx as f64).hypot(dy as f64);
                let score = if let Some(pd) = prev_dir {
                    (dx as f64 * pd[0] + dy as f64 * pd[1]) / d_len - 0.1 * d_len
                } else {
                    -d_len
                };
                if best_next.as_ref().map(|b| score > b.2).unwrap_or(true) {
                    best_next = Some((nux, nuy, score));
                }
            }
            let Some((nx, ny, _)) = best_next else {
                break;
            };
            let ddx = nx as f64 - cx as f64;
            let ddy = ny as f64 - cy as f64;
            let dl = ddx.hypot(ddy).max(1.0);
            prev_dir = Some([ddx / dl, ddy / dl]);
            cx = nx;
            cy = ny;
        }
        chain
    };

    // 先从端点与分支点出发
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel[idx] && !vis[idx] && deg(x, y) != 2 {
                let ch = trace_from(x, y, &mut vis);
                if ch.len() >= 8 {
                    raw_chains.push(ch);
                }
            }
        }
    }
    // 再追踪闭合环
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if skel[idx] && !vis[idx] {
                let ch = trace_from(x, y, &mut vis);
                if ch.len() >= 8 {
                    raw_chains.push(ch);
                }
            }
        }
    }

    // 3-tap 平滑后按局部转向角 > 36° 或曲率拐点切分
    let mut sub_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    for ch in raw_chains {
        let m = ch.len();
        let mut sm = ch.clone();
        for i in 1..m.saturating_sub(1) {
            sm[i] = [
                0.25 * ch[i - 1][0] + 0.5 * ch[i][0] + 0.25 * ch[i + 1][0],
                0.25 * ch[i - 1][1] + 0.5 * ch[i][1] + 0.25 * ch[i + 1][1],
            ];
        }
        let step = 4usize;
        let mut start = 0usize;
        let mut prev_sign = 0i8;
        let mut arc_len = 0.0f64;
        for i in step..m.saturating_sub(step) {
            arc_len += (sm[i][0] - sm[i - 1][0]).hypot(sm[i][1] - sm[i - 1][1]);
            let v1x = sm[i][0] - sm[i - step][0];
            let v1y = sm[i][1] - sm[i - step][1];
            let v2x = sm[i + step][0] - sm[i][0];
            let v2y = sm[i + step][1] - sm[i][1];
            let l1 = v1x.hypot(v1y);
            let l2 = v2x.hypot(v2y);
            if l1 < 1.0 || l2 < 1.0 {
                continue;
            }
            let dot = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            let turn_deg = dot.acos().to_degrees();
            let cross = (v1x * v2y - v1y * v2x) / (l1 * l2);
            let cur_sign = if cross > 0.14 {
                1i8
            } else if cross < -0.14 {
                -1i8
            } else {
                0i8
            };
            let inflection = prev_sign != 0 && cur_sign != 0 && cur_sign != prev_sign;
            if cur_sign != 0 {
                prev_sign = cur_sign;
            }
            if (turn_deg > 36.0 || inflection || arc_len >= 130.0) && i >= start + 8 {
                sub_arcs.push(sm[start..=i].to_vec());
                start = i;
                arc_len = 0.0;
                prev_sign = 0;
            }
        }
        if m > start + 7 {
            sub_arcs.push(sm[start..].to_vec());
        }
    }
    sub_arcs
}

/// 曲率拐点切分的 `paired_carve_ellipse` 曲线描边与细弧线合成：
/// - 彻底废除弯曲线条使用 `SHAPE_RECT`！
/// - 对每条 `is_lineart`（及未归类的细弯带）做 1px 细化有序中轴链提取，按转向角 `> 36°` / 曲率拐点切分；
/// - 拟合双 `SHAPE_ELLIPSE`（线条底弧 + 法向偏移 `1.8..3.4px` 邻接主色裁切椭圆）并过 `enforce_paired_carve_joint_bounds`。
pub fn seed_curved_lineart_arcs(
    draft: &CelDraft,
    plan: &DepthPlan,
    max_pairs: usize,
    transparent_mode: bool,
) -> Vec<ArtisanSticker> {
    let mut out = Vec::new();
    if max_pairs == 0 || draft.lineart_style == LineartStyle::None {
        return out;
    }

    let w_full = CANVAS_W as usize;
    let h_full = CANVAS_H as usize;

    let fbox = draft.face.as_ref().map(|f| f.face_box);
    let mut la_rids: Vec<(usize, usize)> = plan
        .ordered
        .iter()
        .filter_map(|lp| {
            if draft.is_boundary_region(lp.region_id) {
                return None;
            }
            let reg = &draft.regions[lp.region_id];
            let bw = reg.bbox[2].saturating_sub(reg.bbox[0]).max(1) as f64;
            let bh = reg.bbox[3].saturating_sub(reg.bbox[1]).max(1) as f64;
            let is_thin_band = !reg.is_lineart
                && !reg.is_bg_band
                && reg.area >= 90
                && reg.area <= 4_500
                && (reg.area as f64) / (bw * bh) <= 0.18
                && !matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow | ColorSlot::Eyes);
            if (!reg.is_lineart && !is_thin_band) || reg.area < 40 || reg.area > 22_000 {
                return None;
            }
            let in_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let cx = (reg.bbox[0] + reg.bbox[2]) / 2;
                    let cy = (reg.bbox[1] + reg.bbox[3]) / 2;
                    cx >= fx0 + 14 && cx <= fx1.saturating_sub(14) && cy >= fy0 + 14 && cy <= fy1.saturating_sub(14)
                })
                .unwrap_or(false);
            if in_face && reg.area < 180 {
                return None;
            }
            Some((lp.region_id, reg.area))
        })
        .collect();
    la_rids.sort_by(|a, b| b.1.cmp(&a.1));

    let mut pairs_emitted = 0usize;
    for (rid, _) in la_rids {
        if pairs_emitted >= max_pairs {
            break;
        }
        let reg = &draft.regions[rid];
        let stroke_pid = if reg.is_lineart {
            draft.lineart_paster_id
        } else {
            PALETTE_IDS[draft.recipes[reg.recipe_idx].base_idx]
        };
        let [x0, y0, x1, y1] = reg.bbox;
        let rw = (x1 - x0) as usize;
        let rh = (y1 - y0) as usize;
        if rw < 4 || rh < 4 {
            continue;
        }
        let mut local_mask = vec![false; rw * rh];
        for sy in 0..rh {
            let row = (y0 as usize + sy) * w_full;
            for sx in 0..rw {
                if draft.label_map[row + x0 as usize + sx] == rid as i32 {
                    local_mask[sy * rw + sx] = true;
                }
            }
        }
        let skel = thin_binary_mask_zhang_suen(&local_mask, rw, rh);
        let mut sub_arcs = extract_skeleton_chains_split_by_inflection(&skel, rw, rh, x0, y0);
        if sub_arcs.is_empty() {
            // 退化兜底：直接从掩码收集点云按主轴排序切分
            let mut pts = Vec::new();
            for sy in 0..rh {
                for sx in 0..rw {
                    if local_mask[sy * rw + sx] {
                        pts.push([x0 as f64 + sx as f64 + 0.5, y0 as f64 + sy as f64 + 0.5]);
                    }
                }
            }
            if pts.len() >= 16 {
                sub_arcs.push(pts);
            }
        }

        for pts in sub_arcs {
            if pairs_emitted >= max_pairs || pts.len() < 8 {
                break;
            }
            let n_f = pts.len() as f64;
            let (mut cmx, mut cmy) = (0.0, 0.0);
            for p in &pts {
                cmx += p[0];
                cmy += p[1];
            }
            cmx /= n_f;
            cmy /= n_f;
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for p in &pts {
                let dx = p[0] - cmx;
                let dy = p[1] - cmy;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let seg_theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            let sux = seg_theta.cos();
            let suy = seg_theta.sin();
            let snx = -suy;
            let sny = sux;

            let (mut umin, mut umax, mut vmin, mut vmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            let (mut v_end_sum, mut v_end_cnt, mut v_mid_sum, mut v_mid_cnt) = (0.0, 0usize, 0.0, 0usize);
            for p in &pts {
                let dx = p[0] - cmx;
                let dy = p[1] - cmy;
                let u = dx * sux + dy * suy;
                let v = dx * snx + dy * sny;
                umin = umin.min(u);
                umax = umax.max(u);
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let chord = (umax - umin).max(10.0);
            for p in &pts {
                let dx = p[0] - cmx;
                let dy = p[1] - cmy;
                let u = dx * sux + dy * suy;
                let v = dx * snx + dy * sny;
                let rel_u = ((u - umin) / chord) - 0.5;
                if rel_u.abs() >= 0.34 {
                    v_end_sum += v;
                    v_end_cnt += 1;
                } else if rel_u.abs() <= 0.16 {
                    v_mid_sum += v;
                    v_mid_cnt += 1;
                }
            }
            let sagitta_signed = if v_end_cnt >= 2 && v_mid_cnt >= 2 {
                (v_mid_sum / v_mid_cnt as f64) - (v_end_sum / v_end_cnt as f64)
            } else {
                0.0
            };
            let sagitta = sagitta_signed.abs();
            let u_mid = 0.5 * (umin + umax);
            let scx = cmx + u_mid * sux;
            let scy = cmy + u_mid * suy;
            let rot = (seg_theta.to_degrees().round() as i32).rem_euclid(360);

            let probe_side = |sign: f64| -> (usize, Option<(i32, ColorSlot)>) {
                let mut fg_hits = 0usize;
                let mut pid_votes: HashMap<(i32, ColorSlot), usize> = HashMap::new();
                for &u_t in &[-0.25 * chord, 0.0, 0.25 * chord] {
                    for &d_n in &[4.0, 7.0, 10.0] {
                        let px = (scx + u_t * sux + sign * d_n * snx).round() as i32;
                        let py = (scy + u_t * suy + sign * d_n * sny).round() as i32;
                        if px < 0 || py < 0 || px >= w_full as i32 || py >= h_full as i32 {
                            continue;
                        }
                        let fi = (py as usize) * w_full + (px as usize);
                        if draft.fg_mask[fi] >= 128 {
                            fg_hits += 1;
                            let r_nb = draft.label_map[fi];
                            if r_nb >= 0 {
                                let nb_reg = &draft.regions[r_nb as usize];
                                if !nb_reg.is_lineart && nb_reg.id != rid {
                                    let pid = PALETTE_IDS[draft.recipes[nb_reg.recipe_idx].base_idx];
                                    *pid_votes.entry((pid, nb_reg.slot.clone())).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
                let best = pid_votes.into_iter().max_by_key(|&(_, c)| c).map(|(k, _)| k);
                (fg_hits, best)
            };

            let (pos_fg, pos_info) = probe_side(1.0);
            let (neg_fg, neg_info) = probe_side(-1.0);
            let (mask_sign, mask_pid, mask_slot, is_outer_sil) =
                match (pos_info.as_ref(), neg_info.as_ref()) {
                    (Some((pp, ps)), Some((np, ns))) => {
                        if pos_fg >= neg_fg {
                            (1.0, *pp, ps.clone(), false)
                        } else {
                            (-1.0, *np, ns.clone(), false)
                        }
                    }
                    (Some((pp, ps)), None) => (1.0, *pp, ps.clone(), neg_fg == 0),
                    (None, Some((np, ns))) => (-1.0, *np, ns.clone(), pos_fg == 0),
                    (None, None) => continue,
                };

            // 严禁对弯曲线条使用 SHAPE_RECT！仅极直的折纸折线 (sagitta < 1.2 && ang >= 0.65) 才许用 SHAPE_RECT
            let strictly_straight_crease = sagitta < 1.2 && reg.angularity >= 0.65;
            if strictly_straight_crease {
                let stroke_inward = if transparent_mode && is_outer_sil { 3.5 } else { 0.0 };
                let seg_len = (chord + 3.0).clamp(MIN_SIZE, 145.0);
                let mut s1 = Sticker::new_centered(
                    SHAPE_RECT,
                    stroke_pid,
                    scx + mask_sign * stroke_inward * snx,
                    scy + mask_sign * stroke_inward * sny,
                    seg_len,
                    MIN_SIZE,
                    rot,
                    100,
                );
                let mut s2 = Sticker::new_centered(
                    SHAPE_RECT,
                    mask_pid,
                    scx + mask_sign * (stroke_inward + 2.5) * snx,
                    scy + mask_sign * (stroke_inward + 2.5) * sny,
                    (seg_len + 1.5).min(CANVAS_W as f64),
                    MIN_SIZE,
                    rot,
                    100,
                );
                if !enforce_paired_carve_joint_bounds(&mut s1, &mut s2, 1.5) {
                    continue;
                }
                out.push(ArtisanSticker {
                    sticker: s1,
                    meta: SemanticLayerMeta {
                        id: format!("la_stroke_{rid}_{pairs_emitted}"),
                        name: format!("直线折痕 #{rid}"),
                        group: SemanticGroup::Accessories,
                        color_slot: ColorSlot::Lineart,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "paired_carve".to_string(),
                    },
                });
                out.push(ArtisanSticker {
                    sticker: s2,
                    meta: SemanticLayerMeta {
                        id: format!("la_mask_{rid}_{pairs_emitted}"),
                        name: format!("直线折痕遮罩 #{rid}"),
                        group: SemanticGroup::Accessories,
                        color_slot: mask_slot,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "paired_carve".to_string(),
                    },
                });
                pairs_emitted += 1;
                continue;
            }

            // 曲线圆弧/发丝/盆沿：最小二乘圆弧/椭圆参数，发射双 SHAPE_ELLIPSE（法向偏移 1.8..3.4px）
            let concave_sign = if sagitta_signed > 0.0 {
                -1.0
            } else if sagitta_signed < 0.0 {
                1.0
            } else {
                mask_sign
            };
            let r_osc = if sagitta >= 1.0 {
                ((chord * chord) / (8.0 * sagitta) + 0.5 * sagitta).clamp(14.0, 260.0)
            } else {
                (chord * 1.45).clamp(18.0, 220.0)
            };
            let ew = (r_osc * 2.0).clamp(16.0, 320.0);
            let eh = ((vmax - vmin).max(sagitta * 1.5) * 2.05)
                .max(r_osc * 1.15)
                .clamp(14.0, 260.0);
            let v_mid_c = if v_mid_cnt > 0 { v_mid_sum / v_mid_cnt as f64 } else { 0.0 };
            let carve_sign = if is_outer_sil { mask_sign } else { concave_sign };
            let base_cx = scx + (v_mid_c + concave_sign * eh * 0.44) * snx;
            let base_cy = scy + (v_mid_c + concave_sign * eh * 0.44) * sny;
            let mask_offset = (2.6_f64).clamp(1.8, 3.4);
            let (mask_pid_use, mask_slot_use) = if carve_sign > 0.0 {
                pos_info.unwrap_or((mask_pid, mask_slot.clone()))
            } else {
                neg_info.unwrap_or((mask_pid, mask_slot.clone()))
            };

            let mut s1 =
                Sticker::new_centered(SHAPE_ELLIPSE, stroke_pid, base_cx, base_cy, ew, eh, rot, 100);
            let mut s2 = Sticker::new_centered(
                SHAPE_ELLIPSE,
                mask_pid_use,
                base_cx + carve_sign * mask_offset * snx,
                base_cy + carve_sign * mask_offset * sny,
                (ew * 0.98).max(MIN_SIZE),
                (eh * 0.96).max(MIN_SIZE),
                rot,
                100,
            );
            if !enforce_paired_carve_joint_bounds(&mut s1, &mut s2, 1.5) {
                continue;
            }
            out.push(ArtisanSticker {
                sticker: s1,
                meta: SemanticLayerMeta {
                    id: format!("la_arc_stroke_{rid}_{pairs_emitted}"),
                    name: format!("曲线圆弧线 #{rid}"),
                    group: SemanticGroup::Accessories,
                    color_slot: ColorSlot::Lineart,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "paired_carve_ellipse".to_string(),
                },
            });
            out.push(ArtisanSticker {
                sticker: s2,
                meta: SemanticLayerMeta {
                    id: format!("la_arc_mask_{rid}_{pairs_emitted}"),
                    name: format!("曲线圆弧遮罩 #{rid}"),
                    group: SemanticGroup::Accessories,
                    color_slot: mask_slot_use,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "paired_carve_ellipse".to_string(),
                },
            });
            pairs_emitted += 1;
        }
    }

    out
}

/// 确定性 `lineart` 轮廓与细线矢量化（`paired_carve_ellipse` 优先，兼容既有签名）。
pub fn seed_lineart_regions(
    draft: &CelDraft,
    plan: &DepthPlan,
    max_pairs: usize,
    transparent_mode: bool,
) -> Vec<ArtisanSticker> {
    seed_curved_lineart_arcs(draft, plan, max_pairs, transparent_mode)
}

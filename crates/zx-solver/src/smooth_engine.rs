//! 面向原图的轮廓光滑与纯实色遮挡拟合引擎 (`smooth_engine`)。
//!
//! 设计原则：
//! 1. 绝不使用破坏性的预量化 `CelDraft` 平面色块替代原图损失，直接在 `loss[k][i] - min_loss[i]`
//!    下对齐原图 20 个官方纯实色 (`Transparency = 100`)。
//! 2. 仅用 `simplify_structure` (`512×384`) 挖掘干净连通域 PCA 种子、3 点 RANSAC 圆弧/凹弧反切
//!    (`curves`/`anchors`)、轮廓切线窄椭圆与高对比微点缀 (`marks=3`)。
//! 3. `1280×960` 全分辨率严格门控 `portrait_features` + `small_eye_parts` + `face_marks`，
//!    杜绝眼罩/闭眼出现幻觉瞳孔，且所有 `< 10px` 亚尺寸细节仅以 `>= 10.0` 双层遮挡裁切实现。
//! 4. $O(H)$ 行前缀扫描线 + 评分前 V1 几何合法化 + 全 8 种官方形状（6 凸单区间 + 2 非凸多区间）
//!    + Rayon 并行多起点精修 + `under`/`refine_under` 动态底层插层 + `pair_gain` 双层反切 +
//!    非破坏性大块完整度补全。
//! 5. `tidy_contours` 各向异性 MRF 边缘光滑逆序剥离精修。

use crate::pipeline::QualityPreset;
use image::RgbaImage;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::PI;
use zx_core::palette::{
    shape_verts, Sticker, CANVAS_H, CANVAS_W, MIN_SIZE, PALETTE_IDS, PALETTE_RGB, SAFETY_MARGIN,
    SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR,
    SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_vision::{BgMode, CelDraft, SolverMode};

pub const NUM_PALETTE: usize = 20;
const EMPTY_COLOR: usize = 20;
const STRUCT_W: usize = 512;
const STRUCT_H: usize = 384;
const STRUCT_UNIT: f64 = 2.5;

/// `smooth_engine` 配置参数。
#[derive(Debug, Clone)]
pub struct SmoothEngineConfig {
    pub solver_mode: SolverMode,
    pub preset: QualityPreset,
    pub bg_mode: BgMode,
    pub max_layers: usize,
    pub seed: u32,
    pub allow_polish: bool,
}

impl Default for SmoothEngineConfig {
    fn default() -> Self {
        Self {
            solver_mode: SolverMode::SmoothVector,
            preset: QualityPreset::Artisan,
            bg_mode: BgMode::Transparent,
            max_layers: 396,
            seed: 20250401,
            allow_polish: true,
        }
    }
}

/// `smooth_engine` 求解输出。
#[derive(Debug, Clone)]
pub struct SmoothEngineOutput {
    pub stickers: Vec<Sticker>,
    pub protected_indices: Vec<usize>,
    pub highlight_indices: Vec<usize>,
    pub verified_eye_count: usize,
    pub verified_mouth_count: usize,
    pub verified_eye_boxes: Vec<[f64; 4]>,
}

#[derive(Clone, Copy)]
struct Lcg32(u32);

impl Lcg32 {
    #[inline]
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as f64) / 4294967296.0
    }

    #[inline]
    fn next_usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        ((self.next_f64() * n as f64) as usize).min(n - 1)
    }
}

/// 内部形状编码：统一在 `1280×960` 官方坐标系下保存中心、宽高、整数角度与色号索引。
#[derive(Debug, Clone, Copy)]
struct SmoothStep {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    rot: i32,
    shape_id: i32,
    k: usize,
    full_bg: bool,
    protected: bool,
    is_highlight: bool,
}

impl SmoothStep {
    fn to_sticker(&self) -> Sticker {
        if self.full_bg {
            return Sticker {
                flip_type: 0,
                group_id: -1,
                paster_id: PALETTE_IDS[self.k],
                position_x: 0.0,
                position_y: 0.0,
                rotation: 0,
                shape_id: SHAPE_RECT,
                size_x: CANVAS_W as f64,
                size_y: CANVAS_H as f64,
                transparency: 100,
            };
        }
        Sticker::new_centered(
            self.shape_id,
            PALETTE_IDS[self.k],
            self.cx,
            self.cy,
            self.w,
            self.h,
            self.rot,
            100,
        )
    }
}

/// 评分前 V1 几何合法化（Pre-Scoring V1 Invariant）：
/// 在任何扫描线评估与 `tidy_contours` 打分前，强制 `size >= 10.0`、整数 `rot ∈ 0..=359`，
/// 且旋转后四角全部落在 `[SAFETY_MARGIN, 1280 - SAFETY_MARGIN] × [SAFETY_MARGIN, 960 - SAFETY_MARGIN]` 内。
#[inline]
fn legalize_1280(
    shape_id: i32,
    k: usize,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    rot: i32,
) -> SmoothStep {
    let mut r = rot.rem_euclid(360);
    let max_w = CANVAS_W as f64 - 2.0 * SAFETY_MARGIN;
    let max_h = CANVAS_H as f64 - 2.0 * SAFETY_MARGIN;
    let mut sw = w.clamp(MIN_SIZE, max_w);
    let mut sh = h.clamp(MIN_SIZE, max_h);

    let rad = (r as f64).to_radians();
    let cs = rad.cos().abs();
    let sn = rad.sin().abs();
    let mut ext_x = 0.5 * (sw * cs + sh * sn);
    let mut ext_y = 0.5 * (sw * sn + sh * cs);

    if 2.0 * ext_x > max_w || 2.0 * ext_y > max_h {
        let scale_x = if 2.0 * ext_x > max_w {
            (max_w - 0.1) / (2.0 * ext_x).max(1e-6)
        } else {
            1.0
        };
        let scale_y = if 2.0 * ext_y > max_h {
            (max_h - 0.1) / (2.0 * ext_y).max(1e-6)
        } else {
            1.0
        };
        let s = scale_x.min(scale_y);
        sw *= s;
        sh *= s;
        if sw < MIN_SIZE || sh < MIN_SIZE {
            // 若旋转后无法保持最小 10px 尺寸，对齐正交方向避免越界
            r = ((r + 45) / 90 * 90).rem_euclid(360);
            let rad2 = (r as f64).to_radians();
            let cs2 = rad2.cos().abs();
            let sn2 = rad2.sin().abs();
            sw = w.clamp(MIN_SIZE, max_w);
            sh = h.clamp(MIN_SIZE, max_h);
            ext_x = 0.5 * (sw * cs2 + sh * sn2);
            ext_y = 0.5 * (sw * sn2 + sh * cs2);
            if 2.0 * ext_x > max_w {
                let f = (max_w - 0.1) / (2.0 * ext_x);
                sw = (sw * f).max(MIN_SIZE);
                sh = (sh * f).max(MIN_SIZE);
            }
            if 2.0 * ext_y > max_h {
                let f = (max_h - 0.1) / (2.0 * ext_y);
                sw = (sw * f).max(MIN_SIZE);
                sh = (sh * f).max(MIN_SIZE);
            }
            let rad3 = (r as f64).to_radians();
            ext_x = 0.5 * (sw * rad3.cos().abs() + sh * rad3.sin().abs());
            ext_y = 0.5 * (sw * rad3.sin().abs() + sh * rad3.cos().abs());
        } else {
            ext_x = 0.5 * (sw * cs + sh * sn);
            ext_y = 0.5 * (sw * sn + sh * cs);
        }
    }

    let min_cx = SAFETY_MARGIN + ext_x;
    let max_cx = (CANVAS_W as f64 - SAFETY_MARGIN - ext_x).max(min_cx);
    let min_cy = SAFETY_MARGIN + ext_y;
    let max_cy = (CANVAS_H as f64 - SAFETY_MARGIN - ext_y).max(min_cy);

    SmoothStep {
        cx: cx.clamp(min_cx, max_cx),
        cy: cy.clamp(min_cy, max_cy),
        w: sw,
        h: sh,
        rot: r,
        shape_id,
        k: k.min(NUM_PALETTE - 1),
        full_bg: false,
        protected: false,
        is_highlight: false,
    }
}

#[inline]
fn color_diff(dr: f64, dg: f64, db: f64) -> f64 {
    dr * dr
        + dg * dg * 1.28
        + db * db * 0.83
        + 0.8 * ((dr - dg).powi(2) + (db - dg).powi(2) + (dr - db).powi(2))
}

#[inline]
fn palette_penalty_bias(r: f64, g: f64, b: f64, k: usize) -> f64 {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
    if k == 5 {
        // 严禁把中性金属灰、冷调青白/冰蓝、或暖调高光推向 5 灰绿 (364329 [164, 202, 182])
        if (max_c - min_c) < 28.0 || b >= g - 3.0 || r > g + 6.0 || (luma > 188.0 && g <= b + 10.0) {
            return 240.0;
        }
    } else if k == 8 || k == 9 {
        // 反抗锯齿绿色污染：防止藏蓝/黑青/中性轮廓被误映射为 8 草绿 / 9 墨绿
        if b >= g - 12.0 || (max_c - min_c) < 24.0 {
            return 160.0;
        }
    } else if k == 7 {
        // 反抗锯齿青绿污染：防止冷蓝高光/发丝边缘渗入 7 翠青
        if b >= g - 4.0 {
            return 90.0;
        }
    }
    0.0
}

#[inline]
fn nearest_palette_raw_rgb(r: f64, g: f64, b: f64) -> usize {
    let mut best_k = 0usize;
    let mut best_d = f64::INFINITY;
    for (k, rgb) in PALETTE_RGB.iter().enumerate() {
        let d = color_diff(r - rgb[0] as f64, g - rgb[1] as f64, b - rgb[2] as f64);
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    best_k
}

#[inline]
fn nearest_palette_rgb(r: f64, g: f64, b: f64) -> usize {
    let mut best_k = 0usize;
    let mut best_d = f64::INFINITY;
    for (k, rgb) in PALETTE_RGB.iter().enumerate() {
        let d = color_diff(r - rgb[0] as f64, g - rgb[1] as f64, b - rgb[2] as f64).sqrt()
            + palette_penalty_bias(r, g, b, k);
        if d < best_d {
            best_d = d;
            best_k = k;
        }
    }
    best_k
}

/// 扫描线覆盖区间（支持 6 凸单区间 + `HEART`/`STAR` 非凸多段区间，避免任何单区间截断）。
#[derive(Clone, Default)]
struct ScanSpans {
    lo: usize,
    hi: usize,
    l: Vec<i32>,
    r: Vec<i32>,
    is_multi: bool,
    multi: Vec<(usize, i32, i32)>,
}

impl ScanSpans {
    fn new(h: usize) -> Self {
        Self {
            lo: 0,
            hi: 0,
            l: vec![0; h],
            r: vec![0; h],
            is_multi: false,
            multi: Vec::with_capacity(h * 2),
        }
    }

    /// 计算 `step` 在工作网格 `(grid_w, grid_h, unit)` 下的精确像素扫描线。
    fn compute(&mut self, step: &SmoothStep, grid_w: usize, grid_h: usize, unit: f64) {
        self.multi.clear();
        if step.full_bg {
            self.is_multi = false;
            self.lo = 0;
            self.hi = grid_h;
            for y in 0..grid_h {
                self.l[y] = 0;
                self.r[y] = grid_w as i32;
            }
            return;
        }

        let inv_u = 1.0 / unit;
        let cx = step.cx * inv_u;
        let cy = step.cy * inv_u;
        let w = step.w * inv_u;
        let h = step.h * inv_u;
        let a = w * 0.5;
        let b = h * 0.5;
        let theta = (step.rot as f64).to_radians();
        let sn = theta.sin();
        let cs = theta.cos();
        let gw_i = grid_w as i32;

        if step.shape_id == SHAPE_ELLIPSE {
            self.is_multi = false;
            let ry = (a * sn).hypot(b * cs);
            let lo = (cy - ry - 0.5).floor().max(0.0) as usize;
            let hi = ((cy + ry + 0.5).ceil() as usize).min(grid_h);
            self.lo = lo;
            self.hi = hi;
            let inv_a2 = 1.0 / (a * a).max(1e-8);
            let inv_b2 = 1.0 / (b * b).max(1e-8);
            let q_a = cs * cs * inv_a2 + sn * sn * inv_b2;
            let q_b = 2.0 * cs * sn * (inv_a2 - inv_b2);
            let q_c = sn * sn * inv_a2 + cs * cs * inv_b2;
            for y in lo..hi {
                let dy = y as f64 + 0.5 - cy;
                let disc = q_b * q_b * dy * dy - 4.0 * q_a * (q_c * dy * dy - 1.0);
                if disc <= 0.0 {
                    self.l[y] = 0;
                    self.r[y] = 0;
                } else {
                    let s = disc.sqrt();
                    let x0 = cx + (-q_b * dy - s) / (2.0 * q_a);
                    let x1 = cx + (-q_b * dy + s) / (2.0 * q_a);
                    let li = (x0 - 0.5).ceil().max(0.0) as i32;
                    let ri = ((x1 + 0.5).floor() as i32).min(gw_i);
                    self.l[y] = li;
                    self.r[y] = ri.max(li);
                }
            }
            return;
        }

        if step.shape_id == SHAPE_RECT && (step.rot % 90 == 0) {
            self.is_multi = false;
            let (hw, hh) = if step.rot % 180 == 0 { (a, b) } else { (b, a) };
            let lo = (cy - hh - 0.5).ceil().max(0.0) as usize;
            let hi = ((cy + hh + 0.5).floor() as usize).min(grid_h);
            let li = (cx - hw - 0.5).ceil().max(0.0) as i32;
            let ri = ((cx + hw + 0.5).floor() as i32).min(gw_i).max(li);
            self.lo = lo;
            self.hi = hi;
            for y in lo..hi {
                self.l[y] = li;
                self.r[y] = ri;
            }
            return;
        }

        // 多边形精确顶点扫描（对齐 `zx_core::palette::shape_verts`）
        let verts = shape_verts(step.shape_id, 32);
        let nv = verts.len();
        let mut px_buf = [0.0f64; 48];
        let mut py_buf = [0.0f64; 48];
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..nv.min(48) {
            let lx = verts[i][0] * w;
            let ly = verts[i][1] * h;
            let rx = cx + lx * cs - ly * sn;
            let ry = cy + lx * sn + ly * cs;
            px_buf[i] = rx;
            py_buf[i] = ry;
            if ry < min_y {
                min_y = ry;
            }
            if ry > max_y {
                max_y = ry;
            }
        }
        let n_used = nv.min(48);
        let lo = (min_y - 0.5).floor().max(0.0) as usize;
        let hi = ((max_y + 0.5).ceil() as usize).min(grid_h);
        self.lo = lo;
        self.hi = hi;

        let non_convex = matches!(step.shape_id, SHAPE_HEART | SHAPE_STAR);
        self.is_multi = non_convex;

        let mut xs = [0.0f64; 24];
        for y in lo..hi {
            let sy = y as f64 + 0.5;
            if !non_convex {
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                let mut hits = 0usize;
                for i in 0..n_used {
                    let j = if i + 1 < n_used { i + 1 } else { 0 };
                    let y0 = py_buf[i];
                    let y1 = py_buf[j];
                    if (y0 <= sy && y1 > sy) || (y1 <= sy && y0 > sy) {
                        let t = (sy - y0) / (y1 - y0);
                        let x = px_buf[i] + t * (px_buf[j] - px_buf[i]);
                        if x < x_min {
                            x_min = x;
                        }
                        if x > x_max {
                            x_max = x;
                        }
                        hits += 1;
                    }
                }
                if hits >= 2 && x_max > x_min {
                    let li = (x_min - 0.5).ceil().max(0.0) as i32;
                    let ri = ((x_max + 0.5).floor() as i32).min(gw_i);
                    self.l[y] = li;
                    self.r[y] = ri.max(li);
                } else {
                    self.l[y] = 0;
                    self.r[y] = 0;
                }
            } else {
                let mut cnt = 0usize;
                for i in 0..n_used {
                    let j = if i + 1 < n_used { i + 1 } else { 0 };
                    let y0 = py_buf[i];
                    let y1 = py_buf[j];
                    if (y0 <= sy && y1 > sy) || (y1 <= sy && y0 > sy) {
                        let t = (sy - y0) / (y1 - y0);
                        if cnt < xs.len() {
                            xs[cnt] = px_buf[i] + t * (px_buf[j] - px_buf[i]);
                            cnt += 1;
                        }
                    }
                }
                if cnt >= 2 {
                    xs[..cnt].sort_by(|a, b| a.total_cmp(b));
                    let mut p = 0;
                    while p + 1 < cnt {
                        let li = (xs[p] - 0.5).ceil().max(0.0) as i32;
                        let ri = ((xs[p + 1] + 0.5).floor() as i32).min(gw_i);
                        if ri > li {
                            self.multi.push((y, li, ri));
                        }
                        p += 2;
                    }
                }
            }
        }
    }

    #[inline]
    fn for_each_row<F: FnMut(usize, usize, usize)>(&self, mut f: F) {
        if !self.is_multi {
            for y in self.lo..self.hi {
                let l = self.l[y];
                let r = self.r[y];
                if r > l {
                    f(y, l as usize, r as usize);
                }
            }
        } else {
            for &(y, l, r) in &self.multi {
                if r > l {
                    f(y, l as usize, r as usize);
                }
            }
        }
    }
}

/// 抽取/降采样 `1280×960` 原图及前景掩码至任意工作网格 `(w, h)`。
struct WorkingImage {
    w: usize,
    h: usize,
    unit: f64,
    rgb: Vec<[f64; 3]>,
    rgba_u8: Vec<u8>,
    visible: Vec<bool>,
}

fn build_fg_mask_1280(orig: &RgbaImage, draft: Option<&CelDraft>, bg_mode: BgMode) -> Vec<u8> {
    let n = (CANVAS_W * CANVAS_H) as usize;
    if bg_mode == BgMode::Keep {
        return vec![255u8; n];
    }
    if let Some(d) = draft {
        if d.fg_mask.len() == n {
            return d.fg_mask.clone();
        }
    }
    let raw = orig.as_raw();
    let mut has_alpha_hole = false;
    for i in 0..n {
        if raw[i * 4 + 3] < 245 {
            has_alpha_hole = true;
            break;
        }
    }
    let mut mask = vec![255u8; n];
    if has_alpha_hole {
        for i in 0..n {
            mask[i] = if raw[i * 4 + 3] >= 128 { 255 } else { 0 };
        }
        return mask;
    }
    // 无透明通道且无 CelDraft 时，四角洪水填充分离纯色背景
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let bg = [raw[0] as i32, raw[1] as i32, raw[2] as i32];
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for x in 0..cw {
        q.push_back(x);
        q.push_back((ch - 1) * cw + x);
    }
    for y in 1..ch - 1 {
        q.push_back(y * cw);
        q.push_back(y * cw + cw - 1);
    }
    while let Some(idx) = q.pop_front() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        let o = idx * 4;
        let d2 = (raw[o] as i32 - bg[0]).pow(2)
            + (raw[o + 1] as i32 - bg[1]).pow(2)
            + (raw[o + 2] as i32 - bg[2]).pow(2);
        if d2 <= 22 * 22 {
            mask[idx] = 0;
            let x = idx % cw;
            let y = idx / cw;
            if x > 0 {
                q.push_back(idx - 1);
            }
            if x + 1 < cw {
                q.push_back(idx + 1);
            }
            if y > 0 {
                q.push_back(idx - cw);
            }
            if y + 1 < ch {
                q.push_back(idx + cw);
            }
        }
    }
    mask
}

fn downsample_orig(
    orig: &RgbaImage,
    fg_mask_1280: &[u8],
    w: usize,
    h: usize,
    bg_mode: BgMode,
) -> WorkingImage {
    let unit = (CANVAS_W as f64) / (w as f64);
    let n = w * h;
    let mut rgb = vec![[0.0; 3]; n];
    let mut rgba_u8 = vec![0u8; n * 4];
    let mut visible = vec![bg_mode == BgMode::Keep; n];
    let raw = orig.as_raw();
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;

    for gy in 0..h {
        let y0 = ((gy as f64) * unit).floor() as usize;
        let y1 = (((gy + 1) as f64) * unit).ceil().min(ch as f64) as usize;
        for gx in 0..w {
            let x0 = ((gx as f64) * unit).floor() as usize;
            let x1 = (((gx + 1) as f64) * unit).ceil().min(cw as f64) as usize;
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            let mut sa = 0.0f64;
            let mut fg_sum = 0.0f64;
            let mut cnt = 0.0f64;
            let mut fg_r = 0.0f64;
            let mut fg_g = 0.0f64;
            let mut fg_b = 0.0f64;
            for py in y0..y1.max(y0 + 1) {
                let row = py * cw;
                for px in x0..x1.max(x0 + 1) {
                    let idx = row + px;
                    let o = idx * 4;
                    let r = raw[o] as f64;
                    let g = raw[o + 1] as f64;
                    let b = raw[o + 2] as f64;
                    let a = raw[o + 3] as f64;
                    sr += r;
                    sg += g;
                    sb += b;
                    sa += a;
                    cnt += 1.0;
                    if fg_mask_1280[idx] >= 128 {
                        fg_sum += 1.0;
                        fg_r += r;
                        fg_g += g;
                        fg_b += b;
                    }
                }
            }
            let gi = gy * w + gx;
            let is_vis = bg_mode == BgMode::Keep || fg_sum >= cnt * 0.5;
            visible[gi] = is_vis;
            let (mr, mg, mb) = if is_vis && fg_sum > 0.0 && bg_mode == BgMode::Transparent {
                (fg_r / fg_sum, fg_g / fg_sum, fg_b / fg_sum)
            } else {
                (sr / cnt.max(1.0), sg / cnt.max(1.0), sb / cnt.max(1.0))
            };
            rgb[gi] = [mr, mg, mb];
            rgba_u8[gi * 4] = mr.round().clamp(0.0, 255.0) as u8;
            rgba_u8[gi * 4 + 1] = mg.round().clamp(0.0, 255.0) as u8;
            rgba_u8[gi * 4 + 2] = mb.round().clamp(0.0, 255.0) as u8;
            rgba_u8[gi * 4 + 3] = if is_vis {
                (sa / cnt.max(1.0)).round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
        }
    }

    WorkingImage {
        w,
        h,
        unit,
        rgb,
        rgba_u8,
        visible,
    }
}

#[inline]
pub(crate) fn hybrid_pixel_params_at(
    orig: &RgbaImage,
    draft: &CelDraft,
    fx: usize,
    fy: usize,
    verified_eye_boxes: &[[f64; 4]],
) -> (f64, [f64; 3], [f64; 3]) {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    if orig.width() != CANVAS_W
        || orig.height() != CANVAS_H
        || fx >= cw
        || fy >= ch
    {
        return (0.0, [255.0, 255.0, 255.0], [255.0, 255.0, 255.0]);
    }
    let raw_o = orig.as_raw();
    let fi = fy * cw + fx;
    let o = fi * 4;
    let ro = raw_o[o] as f64;
    let go = raw_o[o + 1] as f64;
    let bo = raw_o[o + 2] as f64;
    if draft.cel_preview_rgba.width() != CANVAS_W
        || draft.cel_preview_rgba.height() != CANVAS_H
    {
        return (0.0, [ro, go, bo], [ro, go, bo]);
    }
    let raw_d = draft.cel_preview_rgba.as_raw();
    let rd = raw_d[o] as f64;
    let gd = raw_d[o + 1] as f64;
    let bd = raw_d[o + 2] as f64;

    // Case B: Keep 模式角落 UI 水印强抑制（绝对不触碰人物前景）
    let is_wm_corner = draft.bg_mode == BgMode::Keep
        && draft.fg_mask.get(fi).copied().unwrap_or(255) == 0
        && (fy < 140 || (fy > 820 && fx < 420) || (fy < 140 && fx > 880));
    if is_wm_corner {
        return (0.92, [ro, go, bo], [rd, gd, bd]);
    }

    let is_thin_ridge = draft.thin_ridge_mask.get(fi).copied().unwrap_or(0) > 128;
    let fxf = fx as f64 + 0.5;
    let fyf = fy as f64 + 0.5;
    let in_eye = verified_eye_boxes
        .iter()
        .any(|&[x0, y0, x1, y1]| fxf >= x0 && fxf <= x1 && fyf >= y0 && fyf <= y1);
    let in_mouth = draft
        .face
        .as_ref()
        .and_then(|f| f.mouth_box)
        .map_or(false, |[x0, y0, x1, y1]| {
            (fx as u32) >= x0 && (fx as u32) < x1 && (fy as u32) >= y0 && (fy as u32) < y1
        });
    let in_face = draft.face.as_ref().map_or(false, |f| {
        let [x0, y0, x1, y1] = f.face_box;
        (fx as u32) >= x0 && (fx as u32) < x1 && (fy as u32) >= y0 && (fy as u32) < y1
    });

    // 仅在原图与色稿差异显著或局部存在边缘梯度时才评估调色板序号
    let mut local_orig_grad = 0.0f64;
    if (ro - rd).abs() >= 3.0 || (go - gd).abs() >= 3.0 || (bo - bd).abs() >= 3.0 {
        for (nx, ny) in [
            (fx.saturating_sub(2), fy),
            ((fx + 2).min(cw - 1), fy),
            (fx, fy.saturating_sub(2)),
            (fx, (fy + 2).min(ch - 1)),
        ] {
            let no = (ny * cw + nx) * 4;
            let dr = ro - raw_o[no] as f64;
            let dg = go - raw_o[no + 1] as f64;
            let db = bo - raw_o[no + 2] as f64;
            let g = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
            if g > local_orig_grad {
                local_orig_grad = g;
            }
        }
    }

    let diff_sum = (ro - rd).abs() + (go - gd).abs() + (bo - bd).abs();
    if local_orig_grad > 22.0 || diff_sum >= 24.0 {
        let raw_orig_k = nearest_palette_raw_rgb(ro, go, bo);
        let draft_k = nearest_palette_raw_rgb(rd, gd, bd);

        // Case A: 2px 抗锯齿过渡杂色精准去边（1 玫红 / 5 灰绿 / 8 草绿 / 9 墨绿 / 10 碧青）
        if local_orig_grad > 22.0
            && !is_thin_ridge
            && raw_orig_k != draft_k
            && matches!(raw_orig_k, 1 | 5 | 8 | 9 | 10)
        {
            return (0.88, [ro, go, bo], [rd, gd, bd]);
        }

        // Case C: 外科级对比度抬升（仅修复原图塌缩但色稿清晰保留的眼罩折痕 / 紫弧 / 夜空）
        let orig_lum = 0.299 * ro + 0.587 * go + 0.114 * bo;
        let c1_dark_fold = raw_orig_k == 19 && draft_k == 18 && orig_lum >= 44.0;
        let c2_violet_arc = !in_face
            && matches!(raw_orig_k, 18 | 11)
            && matches!(draft_k, 1 | 11)
            && draft_k != raw_orig_k
            && (bo > go + 6.0 || ro > go + 10.0);
        let c3_navy_sky = raw_orig_k == 19 && draft_k == 11 && bo > ro + 10.0;
        if c1_dark_fold || c2_violet_arc || c3_navy_sky {
            return (0.72, [ro, go, bo], [rd, gd, bd]);
        }
    }

    // Case D: 非脸部带水印服饰/彩虹高噪平滑（原图 3x3 梯度高而 draft 在 >=25pxClean 大区光滑）
    if !in_face && !in_eye && !in_mouth && local_orig_grad > 30.0 {
        let large_clean = draft
            .label_map
            .get(fi)
            .and_then(|&rid| draft.regions.get(rid as usize))
            .map_or(false, |r| r.area >= 300);
        if large_clean {
            let mut d_grad = 0.0f64;
            for (nx, ny) in [
                (fx.saturating_sub(3), fy),
                ((fx + 3).min(cw - 1), fy),
                (fx, fy.saturating_sub(3)),
                (fx, (fy + 3).min(ch - 1)),
            ] {
                let no = (ny * cw + nx) * 4;
                let dr = rd - raw_d[no] as f64;
                let dg = gd - raw_d[no + 1] as f64;
                let db = bd - raw_d[no + 2] as f64;
                let g = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
                if g > d_grad {
                    d_grad = g;
                }
            }
            if d_grad <= 12.0 {
                return (0.42, [ro, go, bo], [rd, gd, bd]);
            }
        }
    }

    // 默认：92% 原图 1:1 忠实度（彻底保留鲸鱼黑眉/腮红/:3嘴、232e0d14 20.6dB 脸/领、卡比波点、4cb56b46 黄袖口与小花）
    (0.08, [ro, go, bo], [rd, gd, bd])
}

#[inline]
pub(crate) fn hybrid_rgb_at_pixel(
    orig: &RgbaImage,
    draft: &CelDraft,
    fx: usize,
    fy: usize,
    verified_eye_boxes: &[[f64; 4]],
) -> [f64; 3] {
    let (alpha_d, orig_rgb, draft_rgb) =
        hybrid_pixel_params_at(orig, draft, fx, fy, verified_eye_boxes);
    let oma = 1.0 - alpha_d;
    [
        alpha_d * draft_rgb[0] + oma * orig_rgb[0],
        alpha_d * draft_rgb[1] + oma * orig_rgb[1],
        alpha_d * draft_rgb[2] + oma * orig_rgb[2],
    ]
}

fn build_hybrid_1280(
    orig: &RgbaImage,
    draft: Option<&CelDraft>,
    verified_eye_boxes: &[[f64; 4]],
) -> (RgbaImage, Vec<f32>) {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let n = cw * ch;
    let Some(d) = draft else {
        return (orig.clone(), vec![0.0f32; n]);
    };
    if d.cel_preview_rgba.width() != CANVAS_W
        || d.cel_preview_rgba.height() != CANVAS_H
        || orig.width() != CANVAS_W
        || orig.height() != CANVAS_H
    {
        return (orig.clone(), vec![0.0f32; n]);
    }
    let raw_o = orig.as_raw();
    let mut out_raw = vec![0u8; n * 4];
    let mut alpha_map = vec![0.0f32; n];
    out_raw
        .par_chunks_mut(cw * 4)
        .zip(alpha_map.par_chunks_mut(cw))
        .enumerate()
        .for_each(|(fy, (row_out, row_alpha))| {
            let fbase = fy * cw;
            for fx in 0..cw {
                let (alpha_d, orig_rgb, draft_rgb) =
                    hybrid_pixel_params_at(orig, d, fx, fy, verified_eye_boxes);
                let oma = 1.0 - alpha_d;
                let o = fx * 4;
                row_out[o] = (alpha_d * draft_rgb[0] + oma * orig_rgb[0])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                row_out[o + 1] = (alpha_d * draft_rgb[1] + oma * orig_rgb[1])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                row_out[o + 2] = (alpha_d * draft_rgb[2] + oma * orig_rgb[2])
                    .round()
                    .clamp(0.0, 255.0) as u8;
                row_out[o + 3] = raw_o[(fbase + fx) * 4 + 3];
                row_alpha[fx] = alpha_d as f32;
            }
        });
    let img = RgbaImage::from_raw(CANVAS_W, CANVAS_H, out_raw)
        .unwrap_or_else(|| orig.clone());
    (img, alpha_map)
}

fn downsample_alpha(alpha_1280: &[f32], w: usize, h: usize) -> Vec<f64> {
    let unit = (CANVAS_W as f64) / (w as f64);
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let mut out = vec![0.0f64; w * h];
    for gy in 0..h {
        let y0 = ((gy as f64) * unit).floor() as usize;
        let y1 = (((gy + 1) as f64) * unit).ceil().min(ch as f64) as usize;
        for gx in 0..w {
            let x0 = ((gx as f64) * unit).floor() as usize;
            let x1 = (((gx + 1) as f64) * unit).ceil().min(cw as f64) as usize;
            let mut sum = 0.0f64;
            let mut cnt = 0.0f64;
            for py in y0..y1.max(y0 + 1) {
                let row = py * cw;
                for px in x0..x1.max(x0 + 1) {
                    sum += alpha_1280[row + px] as f64;
                    cnt += 1.0;
                }
            }
            out[gy * w + gx] = sum / cnt.max(1.0);
        }
    }
    out
}

// ============================================================================
// Part B: simplify_structure (512×384 干净结构挖矿 — 仅用于几何种子，绝不代替原图损失)
// ============================================================================

struct StructureInfo {
    w: usize,
    h: usize,
    labels: Vec<i32>,
    colors: Vec<[f64; 3]>,
    none_label: i32,
    marks: Vec<u8>,
    visible: Vec<bool>,
}

fn bilateral_delta(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    let lum = 0.28 * dr + 0.55 * dg + 0.17 * db;
    lum * lum + 0.88 * ((dr - dg).powi(2) + (dg - db).powi(2) + (db - dr).powi(2))
}

fn simplify_structure(orig: &RgbaImage, fg_mask_1280: &[u8], bg_mode: BgMode) -> StructureInfo {
    let img = downsample_orig(orig, fg_mask_1280, STRUCT_W, STRUCT_H, bg_mode);
    let w = STRUCT_W;
    let h = STRUCT_H;
    let n = w * h;

    let mut cur = img.rgb.clone();
    let mut nxt = cur.clone();

    // 快速通道：纯色/近似纯色画布跳过 7 轮双边滤波，避免调试模式下无谓耗时
    let mut vis_cnt = 0usize;
    let mut c_min = [255.0f64; 3];
    let mut c_max = [0.0f64; 3];
    for (i, &v) in img.visible.iter().enumerate() {
        if v {
            vis_cnt += 1;
            for ch in 0..3 {
                c_min[ch] = c_min[ch].min(cur[i][ch]);
                c_max[ch] = c_max[ch].max(cur[i][ch]);
            }
        }
    }
    if vis_cnt < 64
        || (c_max[0] - c_min[0] <= 8.0 && c_max[1] - c_min[1] <= 8.0 && c_max[2] - c_min[2] <= 8.0)
    {
        let mut mean_c = [0.0f64; 3];
        if vis_cnt > 0 {
            for (i, &v) in img.visible.iter().enumerate() {
                if v {
                    mean_c[0] += cur[i][0];
                    mean_c[1] += cur[i][1];
                    mean_c[2] += cur[i][2];
                }
            }
            for ch in 0..3 {
                mean_c[ch] /= vis_cnt as f64;
            }
        }
        let labels = img.visible.iter().map(|&v| if v { 0 } else { 1 }).collect();
        return StructureInfo {
            w,
            h,
            labels,
            colors: vec![mean_c],
            none_label: 1,
            marks: vec![0; n],
            visible: img.visible,
        };
    }

    // 1. 多尺度保边双边平滑（d ∈ [1, 2, 4, 8, 4, 2, 1]）
    let radii = [1usize, 2, 4, 8, 4, 2, 1];
    let sigmas = [2400.0f64, 1800.0, 1400.0, 1100.0, 900.0, 750.0, 620.0];
    for (&rad, &sig) in radii.iter().zip(sigmas.iter()) {
        let ir = rad as isize;
        let offsets = [(-ir, 0isize), (ir, 0), (0, -ir), (0, ir), (-ir, -ir), (ir, -ir), (-ir, ir), (ir, ir)];
        nxt.par_iter_mut().enumerate().for_each(|(i, out_c)| {
            if !img.visible[i] {
                *out_c = cur[i];
                return;
            }
            let x = (i % w) as isize;
            let y = (i / w) as isize;
            let center = cur[i];
            let mut sr = center[0];
            let mut sg = center[1];
            let mut sb = center[2];
            let mut sw = 1.0f64;
            for &(dx, dy) in &offsets {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                if !img.visible[ni] {
                    continue;
                }
                let nc = cur[ni];
                let d2 = bilateral_delta(center, nc);
                let wt = 1.0 / (1.0 + d2 / sig);
                sr += nc[0] * wt;
                sg += nc[1] * wt;
                sb += nc[2] * wt;
                sw += wt;
            }
            *out_c = [sr / sw, sg / sw, sb / sw];
        });
        std::mem::swap(&mut cur, &mut nxt);
    }

    // 2. 最远点色簇初始化 (<= 13 簇) + 8 轮 K-Means
    let mut vis_indices = Vec::with_capacity(n);
    for (i, &v) in img.visible.iter().enumerate() {
        if v {
            vis_indices.push(i);
        }
    }
    if vis_indices.is_empty() {
        return StructureInfo {
            w,
            h,
            labels: vec![0; n],
            colors: vec![[238.0, 247.0, 242.0]],
            none_label: 0,
            marks: vec![0; n],
            visible: img.visible,
        };
    }

    let max_k = 13usize;
    let step_sample = (vis_indices.len() / 2400).max(1);
    let mut centers: Vec<[f64; 3]> = Vec::with_capacity(max_k);
    centers.push(cur[vis_indices[0]]);
    let mut min_dist = vec![f64::INFINITY; vis_indices.len()];
    for _ in 1..max_k {
        let last = *centers.last().unwrap();
        let mut best_d = -1.0f64;
        let mut best_c = last;
        for (si, &pi) in vis_indices.iter().enumerate().step_by(step_sample) {
            let d = bilateral_delta(cur[pi], last);
            if d < min_dist[si] {
                min_dist[si] = d;
            }
            if min_dist[si] > best_d {
                best_d = min_dist[si];
                best_c = cur[pi];
            }
        }
        if best_d < 360.0 {
            break;
        }
        centers.push(best_c);
    }

    let kc = centers.len();
    let mut labels = vec![kc as i32; n];
    for _iter in 0..8 {
        labels.par_iter_mut().enumerate().for_each(|(i, lbl)| {
            if !img.visible[i] {
                *lbl = kc as i32;
                return;
            }
            let c = cur[i];
            let mut bk = 0usize;
            let mut bd = f64::INFINITY;
            for (k, ctr) in centers.iter().enumerate() {
                let d = bilateral_delta(c, *ctr);
                if d < bd {
                    bd = d;
                    bk = k;
                }
            }
            *lbl = bk as i32;
        });

        let mut sum_rgb = vec![[0.0f64; 3]; kc];
        let mut cnts = vec![0usize; kc];
        for &pi in &vis_indices {
            let k = labels[pi] as usize;
            if k < kc {
                sum_rgb[k][0] += cur[pi][0];
                sum_rgb[k][1] += cur[pi][1];
                sum_rgb[k][2] += cur[pi][2];
                cnts[k] += 1;
            }
        }
        for k in 0..kc {
            if cnts[k] > 0 {
                let f = 1.0 / cnts[k] as f64;
                centers[k] = [sum_rgb[k][0] * f, sum_rgb[k][1] * f, sum_rgb[k][2] * f];
            }
        }
    }

    // 3. 极小碎区平坦并入 + 边界渐变吸收 + marks=1/3 局部高对比特征检测
    let mut marks = vec![0u8; n];
    let mut intensity = vec![0.0f64; n];
    for i in 0..n {
        let c = img.rgb[i];
        intensity[i] = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    }

    // 提取孤立小暗点 marks = 3（外圈明亮区中的小暗斑）以及边缘强反差 marks = 1
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(256);
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            if !img.visible[i] || visited[i] {
                continue;
            }
            let k = labels[i];
            if k as usize >= kc {
                continue;
            }
            let ctr_lum = intensity[i];
            let mut dark_nb = 0usize;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let ni = ((y as isize + dy) as usize) * w + ((x as isize + dx) as usize);
                if labels[ni] != k {
                    marks[i] = 1;
                }
                if intensity[ni] - ctr_lum > 35.0 {
                    dark_nb += 1;
                }
            }
            if dark_nb == 0 && ctr_lum < 140.0 {
                // 检测孤立暗块连通域
                queue.clear();
                queue.push(i);
                visited[i] = true;
                let mut qh = 0usize;
                let mut perimeter = 0usize;
                let mut bright_border = 0usize;
                while qh < queue.len() && queue.len() <= 140 {
                    let cur_i = queue[qh];
                    qh += 1;
                    let cx = cur_i % w;
                    let cy = cur_i / w;
                    for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                            continue;
                        }
                        let ni = (ny as usize) * w + (nx as usize);
                        if !img.visible[ni] {
                            continue;
                        }
                        if labels[ni] == k {
                            if !visited[ni] {
                                visited[ni] = true;
                                queue.push(ni);
                            }
                        } else {
                            perimeter += 1;
                            if intensity[ni] - intensity[cur_i] > 28.0 {
                                bright_border += 1;
                            }
                        }
                    }
                }
                if (10..=115).contains(&queue.len()) && perimeter > 0 && bright_border * 4 >= perimeter * 3 {
                    for &qi in &queue {
                        marks[qi] = 3;
                    }
                }
            }
        }
    }

    StructureInfo {
        w,
        h,
        labels,
        colors: centers,
        none_label: kc as i32,
        marks,
        visible: img.visible,
    }
}

// ============================================================================
// Part C: 1280×960 严格门控五官与嘴部实测 (portrait_features + small_eye_parts + face_marks)
// ============================================================================

#[derive(Clone, Debug)]
struct EyeCandidate512 {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Debug)]
struct FacePair512 {
    left: EyeCandidate512,
    right: EyeCandidate512,
    face_box_1280: [f64; 4],
}

#[inline]
fn is_warm_skin_rgb(r: f64, g: f64, b: f64) -> bool {
    r >= 165.0 && g >= 115.0 && b >= 85.0 && r >= g - 4.0 && r - b >= 6.0 && (r - g) <= 68.0
}

fn find_face_pairs_512(
    orig: &RgbaImage,
    st: &StructureInfo,
    draft: Option<&CelDraft>,
) -> Vec<FacePair512> {
    let w = st.w;
    let h = st.h;
    let n = w * h;
    let mut img512 = downsample_orig(
        orig,
        &vec![255u8; (CANVAS_W * CANVAS_H) as usize],
        w,
        h,
        BgMode::Keep,
    );
    for i in 0..n {
        if !st.visible[i] {
            img512.visible[i] = false;
        }
    }

    let mut pairs = Vec::new();

    // 1. 首先接入 CelDraft 已定位的眼部位置作为候选之一（仍须经 1280×960 原图硬核实测！）
    if let Some(d) = draft {
        if let Some(ref f) = d.face {
            let [fx0, fy0, fx1, fy1] = f.face_box;
            if let (Some([lx0, ly0, lx1, ly1]), Some([rx0, ry0, rx1, ry1])) =
                (f.left_eye, f.right_eye)
            {
                let lw = (lx1 - lx0) as f64;
                let lh = (ly1 - ly0) as f64;
                let rw = (rx1 - rx0) as f64;
                let rh = (ry1 - ry0) as f64;
                if lw > 8.0 && lh > 6.0 && rw > 8.0 && rh > 6.0 && lh / lw >= 0.24 && rh / rw >= 0.24
                {
                    pairs.push(FacePair512 {
                        left: EyeCandidate512 {
                            cx: (lx0 + lx1) as f64 * 0.5 / STRUCT_UNIT,
                            cy: (ly0 + ly1) as f64 * 0.5 / STRUCT_UNIT,
                            w: lw / STRUCT_UNIT,
                            h: lh / STRUCT_UNIT,
                        },
                        right: EyeCandidate512 {
                            cx: (rx0 + rx1) as f64 * 0.5 / STRUCT_UNIT,
                            cy: (ry0 + ry1) as f64 * 0.5 / STRUCT_UNIT,
                            w: rw / STRUCT_UNIT,
                            h: rh / STRUCT_UNIT,
                        },
                        face_box_1280: [fx0 as f64, fy0 as f64, fx1 as f64, fy1 as f64],
                    });
                }
            }
        }
    }

    // 2. 在 512×384 仅用暗色瞳/虹膜核心（严禁混入纯白 r,g,b>220！）寻找对称眼部候选
    let mut is_eye_cand = vec![false; n];
    for i in 0..n {
        if !st.visible[i] {
            continue;
        }
        let [r, g, b] = img512.rgb[i];
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let sat = mx - mn;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let is_dark_core = lum < 105.0 && !(r > g + 20.0 && r - b > 28.0);
        let is_vivid_iris = sat >= 42.0 && lum < 165.0 && !is_warm_skin_rgb(r, g, b);
        if is_dark_core || is_vivid_iris {
            is_eye_cand[i] = true;
        }
    }
    let mut vis = vec![false; n];
    let mut cands: Vec<EyeCandidate512> = Vec::new();
    let mut q = Vec::with_capacity(256);
    for i in 0..n {
        if !is_eye_cand[i] || vis[i] {
            continue;
        }
        vis[i] = true;
        q.clear();
        q.push(i);
        let mut x0 = i % w;
        let mut x1 = x0;
        let mut y0 = i / w;
        let mut y1 = y0;
        let mut qh = 0usize;
        while qh < q.len() && q.len() < 1400 {
            let ci = q[qh];
            qh += 1;
            let cx = ci % w;
            let cy = ci / w;
            x0 = x0.min(cx);
            x1 = x1.max(cx);
            y0 = y0.min(cy);
            y1 = y1.max(cy);
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                if is_eye_cand[ni] && !vis[ni] {
                    vis[ni] = true;
                    q.push(ni);
                }
            }
        }
        let bw = (x1 - x0 + 1) as f64;
        let bh = (y1 - y0 + 1) as f64;
        if q.len() >= 22
            && q.len() <= 1150
            && bw >= 6.0
            && bw <= 76.0
            && bh >= 5.0
            && bh <= 66.0
            && bw / bh <= 3.6
            && bh / bw <= 3.0
        {
            cands.push(EyeCandidate512 {
                cx: (x0 + x1) as f64 * 0.5 + 0.5,
                cy: (y0 + y1) as f64 * 0.5 + 0.5,
                w: bw,
                h: bh,
            });
        }
    }

    for i in 0..cands.len() {
        for j in (i + 1)..cands.len() {
            let (a, b) = if cands[i].cx <= cands[j].cx {
                (&cands[i], &cands[j])
            } else {
                (&cands[j], &cands[i])
            };
            let dx = b.cx - a.cx;
            let dy = b.cy - a.cy;
            let dist = dx.hypot(dy);
            let mean_sz = (a.w.max(a.h) + b.w.max(b.h)) * 0.5;
            if mean_sz < 6.0 {
                continue;
            }
            let gap_ratio = dist / mean_sz;
            let sz_ratio = a.w.max(a.h).min(b.w.max(b.h)) / a.w.max(a.h).max(b.w.max(b.h)).max(1.0);
            if !(1.62..=9.0).contains(&gap_ratio) || sz_ratio < 0.53 || (dy.abs() / dist.max(1.0)) > 0.25 {
                continue;
            }
            // 检查双眼中间与下方皮肤像素 + 眼周外侧是否存在皮肤包围（排除贯穿整脸的黑眼罩/发带）
            let mid_x = ((a.cx + b.cx) * 0.5).round() as usize;
            let mid_y = ((a.cy + b.cy) * 0.5 + mean_sz * 0.55).round() as usize;
            let mut skin_cnt = 0usize;
            for py in mid_y.saturating_sub(14)..(mid_y + 18).min(h) {
                for px in mid_x.saturating_sub(18)..(mid_x + 18).min(w) {
                    let [r, g, b_c] = img512.rgb[py * w + px];
                    if is_warm_skin_rgb(r, g, b_c) {
                        skin_cnt += 1;
                    }
                }
            }
            if skin_cnt < 22 {
                continue;
            }
            let fx0 = ((a.cx - dist * 0.65) * STRUCT_UNIT).clamp(0.0, CANVAS_W as f64 - 40.0);
            let fx1 = ((b.cx + dist * 0.65) * STRUCT_UNIT).clamp(fx0 + 40.0, CANVAS_W as f64);
            let fy0 = (((a.cy.min(b.cy)) - dist * 0.55) * STRUCT_UNIT).clamp(0.0, CANVAS_H as f64 - 40.0);
            let fy1 = (((a.cy.max(b.cy)) + dist * 1.15) * STRUCT_UNIT).clamp(fy0 + 40.0, CANVAS_H as f64);
            // 若与已有候选重叠：当新候选更紧凑（如像素聚类精确虹膜框优于宽松草图框）时替换旧候选，否则保留不重复写入
            let new_pair = FacePair512 {
                left: a.clone(),
                right: b.clone(),
                face_box_1280: [fx0, fy0, fx1, fy1],
            };
            if let Some(pos) = pairs.iter().position(|p| {
                (p.left.cx - a.cx).hypot(p.left.cy - a.cy) < 12.0
                    && (p.right.cx - b.cx).hypot(p.right.cy - b.cy) < 12.0
            }) {
                let old_area = pairs[pos].left.w * pairs[pos].left.h
                    + pairs[pos].right.w * pairs[pos].right.h;
                let new_area = a.w * a.h + b.w * b.h;
                if new_area < old_area * 0.85 {
                    pairs[pos] = new_pair;
                }
            } else {
                pairs.push(new_pair);
            }
        }
    }
    pairs
}

/// 在全分辨率 `1280×960` 原图上验证单只眼睛是否真正睁开且含虹膜/眼白/瞳孔（严格拦截眼罩与 `><` 闭眼）。
/// 返回 `(quality, steps)`。仅当 `quality >= 2` 才允许写入图元！
fn verify_and_build_eye_parts(
    orig: &RgbaImage,
    fg_mask_1280: &[u8],
    cx_1280: f64,
    cy_1280: f64,
    w_1280: f64,
    h_1280: f64,
) -> (u8, Vec<SmoothStep>) {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = orig.as_raw();

    let pad_x = (w_1280 * 1.15).clamp(32.0, 110.0);
    let pad_y = (h_1280 * 0.85).clamp(24.0, 90.0);
    let x0 = (cx_1280 - pad_x).floor().max(0.0) as usize;
    let x1 = ((cx_1280 + pad_x).ceil() as usize).min(cw);
    let y0 = (cy_1280 - pad_y).floor().max(0.0) as usize;
    let y1 = ((cy_1280 + pad_y).ceil() as usize).min(ch);
    if x1 <= x0 + 16 || y1 <= y0 + 12 {
        return (0, Vec::new());
    }

    let rw = x1 - x0;
    let rh = y1 - y0;
    let mut sclera_pts: Vec<(f64, f64)> = Vec::new();
    let mut dark_pts: Vec<(f64, f64)> = Vec::new();
    let mut iris_pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut row_max_contig_iris = vec![0usize; rh];
    let mut row_max_contig_dark = vec![0usize; rh];
    let mut top_band_iris_cnt = 0usize;
    let mut top_band_tot_cnt = 0usize;
    let mut glint_pts: Vec<(f64, f64)> = Vec::new();
    let mut blindfold_dark_cnt = 0usize;
    let mut flank_dark_cnt = 0usize;
    let mut flank_total_cnt = 0usize;
    let mut total_cnt = 0usize;

    for py in y0..y1 {
        let row = py * cw;
        let mut cur_contig = 0usize;
        let mut cur_dark_contig = 0usize;
        let in_top_band = py < y0 + (rh / 6).max(2);
        for px in x0..x1 {
            let idx = row + px;
            if fg_mask_1280[idx] < 128 {
                cur_contig = 0;
                cur_dark_contig = 0;
                continue;
            }
            total_cnt += 1;
            if in_top_band {
                top_band_tot_cnt += 1;
            }
            let o = idx * 4;
            let r = raw[o] as f64;
            let g = raw[o + 1] as f64;
            let b = raw[o + 2] as f64;
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let chroma = mx - mn;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;

            let fx = px as f64 + 0.5;
            let fy = py as f64 + 0.5;

            if lum < 74.0 && chroma < 26.0 {
                blindfold_dark_cnt += 1;
            }
            if (fx - cx_1280).abs() > w_1280 * 0.44 && (fy - cy_1280).abs() <= h_1280 * 0.35 {
                flank_total_cnt += 1;
                if lum < 78.0 && chroma < 26.0 {
                    flank_dark_cnt += 1;
                }
            }
            let in_eye_core = ((fx - cx_1280) / (w_1280 * 0.95).max(18.0)).powi(2)
                + ((fy - cy_1280) / (h_1280 * 0.55).max(12.0)).powi(2)
                <= 1.0;

            let is_warm_for_sclera = r > g + 3.0 && r > b + 8.0;
            let is_pale_skin_for_iris = lum >= 198.0 && r > g + 6.0 && r > b + 12.0;

            // 真实眼白判定：高亮度、低彩度、非暖浅桃肤，且必须位于眼眶核心内部
            if in_eye_core
                && lum >= 212.0
                && chroma <= 26.0
                && (r - b).abs() <= 20.0
                && !is_warm_for_sclera
            {
                sclera_pts.push((fx, fy));
            }
            // 瞳孔/睫毛极暗核（计入内部连续暗核宽度以区分 >< 细斜线）
            if lum <= 62.0 {
                dark_pts.push((fx, fy));
            }
            let in_inner_dark = !is_warm_skin_rgb(r, g, b)
                && lum <= 96.0
                && ((fx - cx_1280) / (w_1280 * 0.42).max(12.0)).powi(2)
                    + ((fy - cy_1280) / (h_1280 * 0.40).max(10.0)).powi(2)
                    <= 1.0;
            if in_inner_dark {
                cur_dark_contig += 1;
                if cur_dark_contig > row_max_contig_dark[py - y0] {
                    row_max_contig_dark[py - y0] = cur_dark_contig;
                }
            } else {
                cur_dark_contig = 0;
            }
            // 虹膜有色区域（允许真实棕色/琥珀/红色虹膜，仅排除高亮浅肤）
            let mut is_iris_px = false;
            if !is_warm_skin_rgb(r, g, b)
                && !is_pale_skin_for_iris
                && lum < 208.0
                && (chroma >= 18.0 || lum <= 135.0)
            {
                if in_top_band {
                    top_band_iris_cnt += 1;
                }
                let dx_n = (fx - cx_1280) / (w_1280 * 0.48).max(14.0);
                let dy_n = (fy - cy_1280) / (h_1280 * 0.46).max(12.0);
                if dx_n * dx_n + dy_n * dy_n <= 1.05 {
                    iris_pts.push((fx, fy, r, g, b));
                    is_iris_px = true;
                }
            }
            if is_iris_px {
                cur_contig += 1;
                if cur_contig > row_max_contig_iris[py - y0] {
                    row_max_contig_iris[py - y0] = cur_contig;
                }
            } else {
                cur_contig = 0;
            }
        }
    }

    if total_cnt < 100 {
        return (0, Vec::new());
    }

    // 1. 眼罩门控（五条悟 bv1_gojo）：大面积低彩度暗区或左右两翼横向贯穿深色带且缺乏成片眼白 -> 直接 0 票拒收
    if (blindfold_dark_cnt * 100 >= total_cnt * 42 && sclera_pts.len() < 48)
        || (flank_total_cnt >= 24 && flank_dark_cnt * 100 >= flank_total_cnt * 52 && sclera_pts.len() < 48)
    {
        return (0, Vec::new());
    }
    // 2. 闭眼 / `><` 线型眼与发丝漏入拦截：必须具有连续二维实心虹膜盘与实心暗瞳核（且顶部非 85%+ 纯发丝灌入）
    let thick_iris_rows = row_max_contig_iris.iter().filter(|&&c| c >= 10).count();
    let thick_dark_rows = row_max_contig_dark.iter().filter(|&&c| c >= 7).count();
    let top_hair_leak = top_band_tot_cnt >= 20 && top_band_iris_cnt * 100 >= top_band_tot_cnt * 86;
    if sclera_pts.len() < 32
        || iris_pts.len() < 68
        || thick_iris_rows < 5
        || thick_dark_rows < 3
        || top_hair_leak
    {
        return (0, Vec::new());
    }

    // 计算眼白 bbox 与纵横开口率
    let (mut sx0, mut sx1, mut sy0, mut sy1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in &sclera_pts {
        sx0 = sx0.min(x);
        sx1 = sx1.max(x);
        sy0 = sy0.min(y);
        sy1 = sy1.max(y);
    }
    let sc_w = (sx1 - sx0 + 1.0).max(1.0);
    let sc_h = (sy1 - sy0 + 1.0).max(1.0);
    if sc_w < 9.0 || sc_h < 7.0 || (sc_h / sc_w) < 0.24 {
        return (0, Vec::new());
    }

    // 计算虹膜重心与尺寸
    let mut ix_sum = 0.0;
    let mut iy_sum = 0.0;
    let mut ir_sum = 0.0;
    let mut ig_sum = 0.0;
    let mut ib_sum = 0.0;
    let mut iris_lums = Vec::with_capacity(iris_pts.len());
    for &(x, y, r, g, b) in &iris_pts {
        ix_sum += x;
        iy_sum += y;
        ir_sum += r;
        ig_sum += g;
        ib_sum += b;
        iris_lums.push(0.299 * r + 0.587 * g + 0.114 * b);
    }
    iris_lums.sort_by(|a, b| a.total_cmp(b));
    let lum_spread = if iris_lums.len() >= 10 {
        iris_lums[iris_lums.len() * 9 / 10] - iris_lums[iris_lums.len() / 10]
    } else {
        0.0
    };
    let icnt = iris_pts.len() as f64;
    let ir_m = ir_sum / icnt;
    let ig_m = ig_sum / icnt;
    let ib_m = ib_sum / icnt;
    let mut iris_k = nearest_palette_rgb(ir_m, ig_m, ib_m);
    if iris_k == 1 && !(ir_m > 135.0 && ib_m > 95.0 && ir_m > ig_m + 35.0) {
        let mut best_k = 4usize;
        let mut best_d = f64::INFINITY;
        for (k, rgb) in PALETTE_RGB.iter().enumerate() {
            if k == 1 {
                continue;
            }
            let d = color_diff(ir_m - rgb[0] as f64, ig_m - rgb[1] as f64, ib_m - rgb[2] as f64)
                .sqrt()
                + palette_penalty_bias(ir_m, ig_m, ib_m, k);
            if d < best_d {
                best_d = d;
                best_k = k;
            }
        }
        iris_k = best_k;
    }

    let icx = ix_sum / icnt;
    let icy = iy_sum / icnt;
    let (mut ix0, mut ix1, mut iy0, mut iy1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y, _, _, _) in &iris_pts {
        ix0 = ix0.min(x);
        ix1 = ix1.max(x);
        iy0 = iy0.min(y);
        iy1 = iy1.max(y);
    }
    let iris_w = (ix1 - ix0).clamp(11.0, (rw as f64 * 0.82).min(92.0));
    let iris_h = (iy1 - iy0).clamp(11.0, (rh as f64 * 0.86).min(98.0));
    let iris_fill = iris_pts.len() as f64 / (iris_w * iris_h).max(1.0);
    if iris_h / iris_w.max(1.0) < 0.35 || iris_fill < 0.38 {
        return (0, Vec::new());
    }

    // 检查虹膜内是否有比虹膜均值明显更暗的核心瞳孔（禁止均匀无纹理暗区误自充瞳孔）
    let mut pupil_pts = Vec::new();
    let iris_mean_lum = 0.299 * ir_m + 0.587 * ig_m + 0.114 * ib_m;
    for &(x, y, r, g, b) in &iris_pts {
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if ((x - icx) / (iris_w * 0.42)).powi(2) + ((y - icy) / (iris_h * 0.42)).powi(2) <= 1.0
            && (lum + 20.0 < iris_mean_lum || (lum <= 54.0 && lum_spread >= 14.0))
        {
            pupil_pts.push((x, y));
        }
    }

    // 检查眼白上的虹膜边缘是否存在高光点（外周被暗部包围）
    for py in (icy - iris_h * 0.45).max(y0 as f64) as usize
        ..((icy + iris_h * 0.35).min(y1 as f64) as usize)
    {
        for px in (icx - iris_w * 0.45).max(x0 as f64) as usize
            ..((icx + iris_w * 0.45).min(x1 as f64) as usize)
        {
            let idx = py * cw + px;
            if fg_mask_1280[idx] < 128 {
                continue;
            }
            let o = idx * 4;
            let lum = 0.299 * raw[o] as f64 + 0.587 * raw[o + 1] as f64 + 0.114 * raw[o + 2] as f64;
            if lum >= 220.0 {
                // 检查 8 像素半径环是否主要是较暗像素（> 4/8）
                let mut dark_ring = 0usize;
                for (dx, dy) in [(-5isize, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (4, -4), (-4, 4), (4, 4)] {
                    let nx = (px as isize + dx).clamp(0, cw as isize - 1) as usize;
                    let ny = (py as isize + dy).clamp(0, ch as isize - 1) as usize;
                    let no = (ny * cw + nx) * 4;
                    let nlum = 0.299 * raw[no] as f64 + 0.587 * raw[no + 1] as f64 + 0.114 * raw[no + 2] as f64;
                    if nlum + 45.0 < lum {
                        dark_ring += 1;
                    }
                }
                if dark_ring >= 5 {
                    glint_pts.push((px as f64 + 0.5, py as f64 + 0.5));
                }
            }
        }
    }

    // 3. 无真实高光且缺乏内部虹膜/瞳孔明暗纹理对比度（如 smooth_img 均匀暗块）直接拒收！
    if glint_pts.is_empty() && lum_spread < 16.0 {
        return (0, Vec::new());
    }
    if pupil_pts.len() < 14 && glint_pts.is_empty() && lum_spread < 22.0 {
        return (0, Vec::new());
    }

    // Quality 打分：必须同时存在眼白、清晰虹膜，以及瞳孔或高光才放行 (quality >= 2)
    let mut quality = 0u8;
    if sclera_pts.len() >= 48 {
        quality += 1;
    }
    if iris_pts.len() >= 70 && iris_w >= 12.0 && iris_h >= 12.0 && (lum_spread >= 18.0 || !glint_pts.is_empty() || pupil_pts.len() >= 14) {
        quality += 1;
    }
    if pupil_pts.len() >= 14 {
        quality += 1;
    }
    if !glint_pts.is_empty() {
        quality += 1;
    }
    if quality < 2 || (pupil_pts.is_empty() && glint_pts.is_empty()) {
        return (0, Vec::new());
    }

    let mut out = Vec::new();
    // 注意：所有眼部候选仅作为无特权局部几何种子，必须经过 fit_smooth 全局净增益竞标！
    if sclera_pts.len() > glint_pts.len() + 24 {
        let lash = legalize_1280(
            SHAPE_ELLIPSE,
            19,
            (sx0 + sx1) * 0.5,
            sy0 + 2.5,
            (sc_w * 1.12).max(12.0),
            (sc_h * 0.34).clamp(10.0, 22.0),
            0,
        );
        out.push(lash);

        let sc = legalize_1280(
            SHAPE_ELLIPSE,
            17,
            (sx0 + sx1) * 0.5,
            (sy0 + sy1) * 0.5,
            sc_w.clamp(12.0, 96.0),
            sc_h.clamp(10.0, 74.0),
            0,
        );
        out.push(sc);
    }

    if iris_k != 17 {
        let ir = legalize_1280(SHAPE_ELLIPSE, iris_k, icx, icy, iris_w, iris_h, 0);
        out.push(ir);
    }

    if pupil_pts.len() >= 16 && iris_w >= 14.0 && iris_h >= 14.0 {
        let mut px_s = 0.0;
        let mut py_s = 0.0;
        for &(x, y) in &pupil_pts {
            px_s += x;
            py_s += y;
        }
        let pcx = px_s / pupil_pts.len() as f64;
        let pcy = py_s / pupil_pts.len() as f64;
        let pw = (iris_w * 0.44).clamp(MIN_SIZE, (iris_w * 0.72).max(MIN_SIZE));
        let ph = (iris_h * 0.44).clamp(MIN_SIZE, (iris_h * 0.72).max(MIN_SIZE));
        let pup = legalize_1280(SHAPE_ELLIPSE, 19, pcx, pcy, pw, ph, 0);
        out.push(pup);
    }

    if !glint_pts.is_empty() {
        let mut gx = 0.0;
        let mut gy = 0.0;
        for &(x, y) in &glint_pts {
            gx += x;
            gy += y;
        }
        gx /= glint_pts.len() as f64;
        gy /= glint_pts.len() as f64;
        let raw_diam = (glint_pts.len() as f64 * 4.0 / PI).sqrt();
        if raw_diam >= 9.0 {
            let mut g_step = legalize_1280(
                SHAPE_ELLIPSE,
                17,
                gx,
                gy,
                raw_diam.clamp(MIN_SIZE, 22.0),
                raw_diam.clamp(MIN_SIZE, 22.0),
                0,
            );
            g_step.is_highlight = true;
            out.push(g_step);
        } else if iris_w >= 18.0 && iris_h >= 18.0 {
            // 双层遮挡裁切出 ~3.5px 亮高光：测试 8 个正交与对角遮挡偏移，对照真实原图+虹膜底色求最大正增益
            let base_w = 11.0;
            let occ_k = if pupil_pts.len() >= 16 { 19 } else { iris_k };
            if occ_k != 17 {
                let g_base_raw = legalize_1280(SHAPE_ELLIPSE, 17, gx, gy, base_w, base_w, 0);
                let mut best_gain = 0.0f64;
                let mut best_occ: Option<SmoothStep> = None;
                for &(ox, oy) in &[
                    (3.2, 0.0),
                    (-3.2, 0.0),
                    (0.0, 3.2),
                    (0.0, -3.2),
                    (3.0, 3.0),
                    (-3.0, 3.0),
                    (3.0, -3.0),
                    (-3.0, -3.0),
                ] {
                    let cand_occ = legalize_1280(
                        SHAPE_ELLIPSE,
                        occ_k,
                        gx + ox,
                        gy + oy,
                        10.5,
                        10.5,
                        0,
                    );
                    let gain = eval_pair_window_gain_1280(orig, iris_k, &g_base_raw, &cand_occ);
                    if gain > best_gain {
                        best_gain = gain;
                        best_occ = Some(cand_occ);
                    }
                }
                if let Some(g_occ) = best_occ {
                    let mut g_base = g_base_raw;
                    g_base.is_highlight = true;
                    out.push(g_base);
                    out.push(g_occ);
                }
            }
        }
    }

    (quality, out)
}

fn eval_pair_window_gain_1280(
    orig: &RgbaImage,
    under_k: usize,
    a: &SmoothStep,
    b: &SmoothStep,
) -> f64 {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = orig.as_raw();
    let x0 = (a.cx.min(b.cx) - 12.0).floor().max(0.0) as usize;
    let x1 = ((a.cx.max(b.cx) + 12.0).ceil() as usize).min(cw);
    let y0 = (a.cy.min(b.cy) - 12.0).floor().max(0.0) as usize;
    let y1 = ((a.cy.max(b.cy) + 12.0).ceil() as usize).min(ch);
    let mut gain = 0.0f64;
    let cu = PALETTE_RGB[under_k];
    let ca = PALETTE_RGB[a.k];
    let cb = PALETTE_RGB[b.k];
    for py in y0..y1 {
        let fy = py as f64 + 0.5;
        for px in x0..x1 {
            let fx = px as f64 + 0.5;
            let in_b = ((fx - b.cx) / (b.w * 0.5)).powi(2) + ((fy - b.cy) / (b.h * 0.5)).powi(2) <= 1.0;
            let in_a = ((fx - a.cx) / (a.w * 0.5)).powi(2) + ((fy - a.cy) / (a.h * 0.5)).powi(2) <= 1.0;
            if !in_a && !in_b {
                continue;
            }
            let o = (py * cw + px) * 4;
            let r = raw[o] as f64;
            let g = raw[o + 1] as f64;
            let bl = raw[o + 2] as f64;
            // 对照真实下层底色 (under_k 虹膜底色) 评估组合覆盖前后净收益
            let base_err = color_diff(r - cu[0] as f64, g - cu[1] as f64, bl - cu[2] as f64).sqrt();
            let top = if in_b { cb } else { ca };
            let new_err = color_diff(r - top[0] as f64, g - top[1] as f64, bl - top[2] as f64).sqrt();
            gain += base_err - new_err;
        }
    }
    gain
}

struct PortraitFeaturesResult {
    seeds: Vec<SmoothStep>,
    verified_eye_count: usize,
    verified_mouth_count: usize,
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: Vec<[f64; 4]>,
}

fn portrait_features_1280(
    orig: &RgbaImage,
    fg_mask_1280: &[u8],
    st: &StructureInfo,
    draft: Option<&CelDraft>,
    budget: usize,
) -> PortraitFeaturesResult {
    if budget < 12 {
        return PortraitFeaturesResult {
            seeds: Vec::new(),
            verified_eye_count: 0,
            verified_mouth_count: 0,
            face_box_1280: None,
            verified_eye_boxes: Vec::new(),
        };
    }
    let pairs = find_face_pairs_512(orig, st, draft);
    let mut best_face_box: Option<[f64; 4]> = None;
    let mut verified_steps: Vec<SmoothStep> = Vec::new();
    let mut verified_eye_count = 0usize;
    let mut verified_mouth_count = 0usize;
    let mut verified_eye_boxes: Vec<[f64; 4]> = Vec::new();

    // 选择质量最高的一对对称眼睛
    let mut best_pair_score = 0u8;
    let mut best_pair_parts: Vec<SmoothStep> = Vec::new();
    let mut best_pair_eyes = 0usize;
    for pair in &pairs {
        // 双眼鼻梁横桥连续暗带检测（拦截五条悟眼罩跨越鼻梁与眼部的暗布条）
        let cw_u = CANVAS_W as usize;
        let ch_u = CANVAS_H as usize;
        let raw_o = orig.as_raw();
        let bx0 = ((pair.left.cx + pair.left.w * 0.4) * STRUCT_UNIT).clamp(0.0, cw_u as f64) as usize;
        let bx1 = ((pair.right.cx - pair.right.w * 0.4) * STRUCT_UNIT).clamp(0.0, cw_u as f64) as usize;
        let mid_y = 0.5 * (pair.left.cy + pair.right.cy) * STRUCT_UNIT;
        let by0 = (mid_y - 8.0).clamp(0.0, ch_u as f64) as usize;
        let by1 = (mid_y + 8.0).clamp(0.0, ch_u as f64) as usize;
        if bx1 > bx0 + 8 && by1 > by0 + 4 {
            let mut br_tot = 0usize;
            let mut br_dark = 0usize;
            for py in by0..by1 {
                for px in bx0..bx1 {
                    let idx = py * cw_u + px;
                    if fg_mask_1280[idx] < 128 {
                        continue;
                    }
                    br_tot += 1;
                    let o = idx * 4;
                    let r = raw_o[o] as f64;
                    let g = raw_o[o + 1] as f64;
                    let b = raw_o[o + 2] as f64;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    let chr = r.max(g).max(b) - r.min(g).min(b);
                    if lum < 105.0 && chr < 34.0 {
                        br_dark += 1;
                    }
                }
            }
            if br_tot >= 40 && br_dark * 100 >= br_tot * 42 {
                continue;
            }
        }

        let (ql, parts_l) = verify_and_build_eye_parts(
            orig,
            fg_mask_1280,
            pair.left.cx * STRUCT_UNIT,
            pair.left.cy * STRUCT_UNIT,
            pair.left.w * STRUCT_UNIT,
            pair.left.h * STRUCT_UNIT,
        );
        let (qr, parts_r) = verify_and_build_eye_parts(
            orig,
            fg_mask_1280,
            pair.right.cx * STRUCT_UNIT,
            pair.right.cy * STRUCT_UNIT,
            pair.right.w * STRUCT_UNIT,
            pair.right.h * STRUCT_UNIT,
        );
        let total_q = ql + qr;
        if ql >= 2 && qr >= 2 && total_q > best_pair_score {
            best_pair_score = total_q;
            let mut merged = Vec::new();
            // 双侧同步降级：交替配对左眼、右眼，确保低预算绝不偏废单侧
            let max_len = parts_l.len().max(parts_r.len());
            for i in 0..max_len {
                if let Some(&s) = parts_l.get(i) {
                    merged.push(s);
                }
                if let Some(&s) = parts_r.get(i) {
                    merged.push(s);
                }
            }
            best_pair_parts = merged;
            best_pair_eyes = 2;
            best_face_box = Some(pair.face_box_1280);
            let pad_l = (pair.left.w * STRUCT_UNIT * 0.85).max(20.0);
            let pad_lh = (pair.left.h * STRUCT_UNIT * 0.85).max(16.0);
            let pad_r = (pair.right.w * STRUCT_UNIT * 0.85).max(20.0);
            let pad_rh = (pair.right.h * STRUCT_UNIT * 0.85).max(16.0);
            verified_eye_boxes = vec![
                [
                    pair.left.cx * STRUCT_UNIT - pad_l,
                    pair.left.cy * STRUCT_UNIT - pad_lh,
                    pair.left.cx * STRUCT_UNIT + pad_l,
                    pair.left.cy * STRUCT_UNIT + pad_lh,
                ],
                [
                    pair.right.cx * STRUCT_UNIT - pad_r,
                    pair.right.cy * STRUCT_UNIT - pad_rh,
                    pair.right.cx * STRUCT_UNIT + pad_r,
                    pair.right.cy * STRUCT_UNIT + pad_rh,
                ],
            ];
        }
    }

    if best_pair_eyes > 0 {
        let max_eye_budget = (budget / 6).clamp(4, 24);
        best_pair_parts.truncate(max_eye_budget);
        verified_steps.extend(best_pair_parts);
        verified_eye_count = best_pair_eyes;
    } else if let Some(d) = draft {
        if let Some(ref f) = d.face {
            best_face_box = Some([
                f.face_box[0] as f64,
                f.face_box[1] as f64,
                f.face_box[2] as f64,
                f.face_box[3] as f64,
            ]);
        }
    }

    // 实测提取腮红与嘴部微件（严格在 1280×960 皮肤包围框内确认，绝不产生竖条劈眼！）
    if let Some([fx0, fy0, fx1, fy1]) = best_face_box {
        let cw = CANVAS_W as usize;
        let raw = orig.as_raw();
        let fw = (fx1 - fx0).max(40.0);
        let fh = (fy1 - fy0).max(40.0);

        // 嘴部实测统计（仅记录 verified_mouth_count，不再向候选池硬塞粗糙轴对齐腮红/椭圆嘴块以免盖脏微件）
        let bx_mid = (fx0 + fx1) * 0.5;
        let mx0 = (bx_mid - fw * 0.22).max(0.0) as usize;
        let mx1 = (bx_mid + fw * 0.22).min(CANVAS_W as f64) as usize;
        let my0 = (fy0 + fh * 0.58).max(0.0) as usize;
        let my1 = (fy0 + fh * 0.88).min(CANVAS_H as f64) as usize;
        let mut mouth_pts = Vec::new();
        let mut skin_k_votes = [0usize; NUM_PALETTE];
        for py in my0..my1 {
            for px in mx0..mx1 {
                let idx = py * cw + px;
                if fg_mask_1280[idx] < 128 {
                    continue;
                }
                let o = idx * 4;
                let r = raw[o] as f64;
                let g = raw[o + 1] as f64;
                let b = raw[o + 2] as f64;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                if is_warm_skin_rgb(r, g, b) {
                    skin_k_votes[nearest_palette_rgb(r, g, b)] += 1;
                } else if (lum < 110.0 || (r >= 155.0 && r - g >= 35.0 && r - b >= 35.0))
                    && (px as f64 - bx_mid).abs() <= fw * 0.18
                {
                    mouth_pts.push((px as f64 + 0.5, py as f64 + 0.5, r, g, b));
                }
            }
        }
        let skin_cnt: usize = skin_k_votes.iter().sum();
        if mouth_pts.len() >= 18 && skin_cnt >= 90 {
            let mut sx0 = f64::INFINITY;
            let mut sx1 = f64::NEG_INFINITY;
            let mut sy0 = f64::INFINITY;
            let mut sy1 = f64::NEG_INFINITY;
            for &(x, y, _, _, _) in &mouth_pts {
                sx0 = sx0.min(x);
                sx1 = sx1.max(x);
                sy0 = sy0.min(y);
                sy1 = sy1.max(y);
            }
            let mw = sx1 - sx0;
            let mh = sy1 - sy0;
            if mw >= 10.0 && mw <= fw * 0.42 && mh <= fh * 0.28 {
                verified_mouth_count = 1;
            }
        }
    }

    PortraitFeaturesResult {
        seeds: verified_steps,
        verified_eye_count,
        verified_mouth_count,
        face_box_1280: best_face_box,
        verified_eye_boxes,
    }
}

// ============================================================================
// Part D: O(H) 前缀扫描线 fit_smooth + under/refine_under + pair_gain + tidy_contours
// ============================================================================

const TRANSPARENT_SPILL_PENALTY: f64 = 12000.0;
const LINE_MIN_STEP: usize = 3;

struct SmoothCanvas {
    w: usize,
    h: usize,
    n: usize,
    s: usize,
    unit: f64,
    has_keep_bg: bool,
    visible: Vec<bool>,
    orig_labels: Vec<u8>,
    loss: Vec<Vec<f64>>,
    base_loss: Vec<f64>,
    costs: Vec<Vec<f64>>,
    err: Vec<f64>,
    owner: Vec<i32>,
    current: Vec<f64>,
    ridge_indices: Vec<usize>,
    ridge_normals: Vec<[f64; 2]>,
}

impl SmoothCanvas {
    fn build(
        orig_grid: &WorkingImage,
        hybrid_grid: &WorkingImage,
        draft_grid: Option<&WorkingImage>,
        alpha_grid: &[f64],
        bg_mode: BgMode,
        bg_k: Option<usize>,
        face_box_1280: Option<[f64; 4]>,
        verified_eye_boxes: &[[f64; 4]],
        draft: Option<&CelDraft>,
    ) -> Self {
        let w = orig_grid.w;
        let h = orig_grid.h;
        let n = w * h;
        let s = w + 1;
        let unit = orig_grid.unit;

        let mut weights = vec![2.5f64; n];
        let mut ridge_indices = Vec::new();
        let mut luma = vec![0.0f64; n];
        for i in 0..n {
            let [r, g, b] = orig_grid.rgb[i];
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
        let mut ridge_normals = vec![[0.0f64, 1.0f64]; n];

        // 融合线稿细脊权 + 温和脸部/五官注意力权 + Bilibili 水印区抑制 + 结构张量细脊索引
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if !orig_grid.visible[i] {
                    continue;
                }
                let gx = (x as f64 + 0.5) * unit;
                let gy = (y as f64 + 0.5) * unit;
                let mut wt = 1.0f64;
                if let Some([fx0, fy0, fx1, fy1]) = face_box_1280 {
                    if gx >= fx0 && gx <= fx1 && gy >= fy0 && gy <= fy1 {
                        wt *= 1.40;
                    }
                }
                // 边界附近轻微提权以引导光滑贴边
                let near_border = (x > 0 && !orig_grid.visible[i - 1])
                    || (x + 1 < w && !orig_grid.visible[i + 1])
                    || (y > 0 && !orig_grid.visible[i - w])
                    || (y + 1 < h && !orig_grid.visible[i + w]);
                if near_border {
                    wt *= 1.35;
                }
                let mut is_ridge_px = false;
                if let Some(d) = draft {
                    let px = (gx as usize).min(CANVAS_W as usize - 1);
                    let py = (gy as usize).min(CANVAS_H as usize - 1);
                    let di = py * CANVAS_W as usize + px;
                    let tr_m = d.thin_ridge_mask.get(di).copied().unwrap_or(0);
                    let la_m = d.lineart_mask.get(di).copied().unwrap_or(0);
                    if tr_m > 128 {
                        wt *= 1.45;
                    } else if la_m > 128 {
                        wt *= 1.25;
                    }
                    if tr_m > 110 || la_m > 110 {
                        is_ridge_px = true;
                    }
                    if let Some(ref f) = d.face {
                        if let Some([rx0, ry0, rx1, ry1]) = f.mouth_box {
                            let ux = px as u32;
                            let uy = py as u32;
                            if ux >= rx0 && ux < rx1 && uy >= ry0 && uy < ry1 {
                                wt = wt.max(2.0);
                            }
                        }
                    }
                    // 抑制 Bilibili 边角水印 pill 抢占层数（保留前景主体与眼部折痕预算）
                    if bg_mode == BgMode::Keep
                        && d.fg_mask.get(di).copied().unwrap_or(255) == 0
                        && (py < 140 || (py > 820 && px < 420))
                    {
                        wt *= 0.40;
                    }
                }
                let in_verified_eye = verified_eye_boxes
                    .iter()
                    .any(|&[ex0, ey0, ex1, ey1]| gx >= ex0 && gx <= ex1 && gy >= ey0 && gy <= ey1);
                weights[i] = if in_verified_eye {
                    wt.max(2.0).min(2.4)
                } else {
                    wt.min(2.4)
                };

                // 计算局部渐变与 5×5 结构张量法向（支撑细脊/嘴线/手指 pair_gain 雕刻）
                let [ro, go, bo] = orig_grid.rgb[i];
                let mut loc_g = 0.0f64;
                for (nx, ny) in [
                    (x.saturating_sub(1), y),
                    ((x + 1).min(w - 1), y),
                    (x, y.saturating_sub(1)),
                    (x, (y + 1).min(h - 1)),
                ] {
                    let [nr, ng, nb] = orig_grid.rgb[ny * w + nx];
                    let gd = (((ro - nr).powi(2) + (go - ng).powi(2) + (bo - nb).powi(2)) / 3.0).sqrt();
                    if gd > loc_g {
                        loc_g = gd;
                    }
                }
                if is_ridge_px || loc_g > 28.0 {
                    ridge_indices.push(i);
                    let mut jxx = 0.0f64;
                    let mut jyy = 0.0f64;
                    let mut jxy = 0.0f64;
                    for wy in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                        for wx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                            let wi = wy * w + wx;
                            let xl = if wx > 0 { luma[wi - 1] } else { luma[wi] };
                            let xr = if wx + 1 < w { luma[wi + 1] } else { luma[wi] };
                            let yu = if wy > 0 { luma[wi - w] } else { luma[wi] };
                            let yd = if wy + 1 < h { luma[wi + w] } else { luma[wi] };
                            let gx_l = (xr - xl) * 0.5;
                            let gy_l = (yd - yu) * 0.5;
                            jxx += gx_l * gx_l;
                            jyy += gy_l * gy_l;
                            jxy += gx_l * gy_l;
                        }
                    }
                    let theta_n = 0.5 * (2.0 * jxy).atan2(jxx - jyy);
                    ridge_normals[i] = [theta_n.cos(), theta_n.sin()];
                }
            }
        }

        let mut loss = vec![vec![0.0f64; n]; NUM_PALETTE];
        let mut base_loss = vec![0.0f64; n];
        let mut orig_labels = vec![EMPTY_COLOR as u8; n];

        for i in 0..n {
            let wt = weights[i];
            if !orig_grid.visible[i] {
                // !visible[i] 透明外域：严禁减去 min_loss，直接赋透明溢出罚值！
                for k in 0..NUM_PALETTE {
                    loss[k][i] = TRANSPARENT_SPILL_PENALTY * wt;
                }
                base_loss[i] = 0.0;
            } else {
                let [ro, go, bo] = orig_grid.rgb[i];
                let [rh, gh, bh] = hybrid_grid.rgb[i];
                let (rd, gd, bd, alpha_d) = if let Some(dg) = draft_grid {
                    let [dr, dgr, db] = dg.rgb[i];
                    (dr, dgr, db, alpha_grid[i])
                } else {
                    (ro, go, bo, 0.0)
                };
                let oma = 1.0 - alpha_d;
                let mut min_d = f64::INFINITY;
                let mut min_k = 0usize;
                let mut max_d = 0.0f64;
                let mut ds = [0.0f64; NUM_PALETTE];
                for k in 0..NUM_PALETTE {
                    let pal = PALETTE_RGB[k];
                    let bias = palette_penalty_bias(rh, gh, bh, k);
                    let d_orig =
                        color_diff(ro - pal[0] as f64, go - pal[1] as f64, bo - pal[2] as f64)
                            .sqrt();
                    let d_draft = if alpha_d > 0.0 {
                        color_diff(rd - pal[0] as f64, gd - pal[1] as f64, bd - pal[2] as f64)
                            .sqrt()
                    } else {
                        d_orig
                    };
                    let d = (alpha_d * d_draft + oma * d_orig + bias) * wt;
                    ds[k] = d;
                    if d < min_d {
                        min_d = d;
                        min_k = k;
                    }
                    if d > max_d {
                        max_d = d;
                    }
                }
                orig_labels[i] = min_k as u8;
                for k in 0..NUM_PALETTE {
                    loss[k][i] = ds[k] - min_d;
                }
                if let Some(bk) = bg_k {
                    base_loss[i] = loss[bk][i];
                } else if bg_mode == BgMode::Transparent {
                    // 同一减法坐标系内定义未覆盖惩罚 `uncovered_cost - min_d > 0`
                    let uncovered_cost = max_d.max(4500.0 * wt);
                    base_loss[i] = uncovered_cost - min_d;
                }
            }
        }

        let mut costs = vec![vec![0.0f64; h * s]; NUM_PALETTE];
        costs.par_iter_mut().enumerate().for_each(|(k, table)| {
            let lk = &loss[k];
            for y in 0..h {
                let row_in = y * w;
                let row_out = y * s;
                let mut acc = 0.0f64;
                table[row_out] = 0.0;
                for x in 0..w {
                    acc += lk[row_in + x];
                    table[row_out + x + 1] = acc;
                }
            }
        });

        let err = base_loss.clone();
        let owner = vec![-1i32; n];
        let mut current = vec![0.0f64; h * s];
        for y in 0..h {
            let row_in = y * w;
            let row_out = y * s;
            let mut acc = 0.0f64;
            for x in 0..w {
                acc += err[row_in + x];
                current[row_out + x + 1] = acc;
            }
        }

        Self {
            w,
            h,
            n,
            s,
            unit,
            has_keep_bg: bg_mode == BgMode::Keep,
            visible: orig_grid.visible.clone(),
            orig_labels,
            loss,
            base_loss,
            costs,
            err,
            owner,
            current,
            ridge_indices,
            ridge_normals,
        }
    }

    #[inline]
    fn rebuild_rows(&mut self, lo: usize, hi: usize) {
        let hi_c = hi.min(self.h);
        for y in lo..hi_c {
            let row_in = y * self.w;
            let row_out = y * self.s;
            let mut acc = 0.0f64;
            self.current[row_out] = 0.0;
            for x in 0..self.w {
                acc += self.err[row_in + x];
                self.current[row_out + x + 1] = acc;
            }
        }
    }

    #[inline]
    fn eval_best_color(&self, spans: &ScanSpans) -> (usize, f64) {
        let mut cur_sum = 0.0f64;
        let mut c_sums = [0.0f64; NUM_PALETTE];
        spans.for_each_row(|y, l, r| {
            let row = y * self.s;
            cur_sum += self.current[row + r] - self.current[row + l];
            for k in 0..NUM_PALETTE {
                let ck = &self.costs[k];
                c_sums[k] += ck[row + r] - ck[row + l];
            }
        });
        let mut best_k = 0usize;
        let mut best_gain = f64::NEG_INFINITY;
        for k in 0..NUM_PALETTE {
            let g = cur_sum - c_sums[k];
            if g > best_gain {
                best_gain = g;
                best_k = k;
            }
        }
        (best_k, best_gain)
    }

    #[inline]
    fn eval_color(&self, spans: &ScanSpans, k: usize) -> f64 {
        let ck = &self.costs[k];
        let mut cur_sum = 0.0f64;
        let mut c_sum = 0.0f64;
        spans.for_each_row(|y, l, r| {
            let row = y * self.s;
            cur_sum += self.current[row + r] - self.current[row + l];
            c_sum += ck[row + r] - ck[row + l];
        });
        cur_sum - c_sum
    }

    #[allow(dead_code)]
    #[inline]
    fn eval_non_destructive_guard(&self, spans: &ScanSpans, k: usize) -> (f64, f64) {
        self.eval_non_destructive_guard_at(spans, k, i32::MAX)
    }

    fn eval_non_destructive_guard_at(
        &self,
        spans: &ScanSpans,
        k: usize,
        pos_i: i32,
    ) -> (f64, f64) {
        let lk = &self.loss[k];
        let mut good = 0.0f64;
        let mut bad = 0.0f64;
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                if self.owner[i] < pos_i {
                    let diff = self.err[i] - lk[i];
                    if diff > 0.0 {
                        good += diff;
                    } else {
                        bad += -diff;
                    }
                }
            }
        });
        (good, bad)
    }

    #[inline]
    fn exceeds_transparent_spill(&self, spans: &ScanSpans, pos_i: i32) -> bool {
        if self.has_keep_bg {
            return false;
        }
        let mut vis_gain_px = 0usize;
        let mut spill_px = 0usize;
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                if self.owner[i] < pos_i {
                    if self.visible[i] {
                        vis_gain_px += 1;
                    } else {
                        spill_px += 1;
                    }
                }
            }
        });
        spill_px > 0 && spill_px * 1000 > vis_gain_px * 15
    }

    fn apply_top_step(&mut self, step: &SmoothStep, idx: i32, spans: &mut ScanSpans) {
        spans.compute(step, self.w, self.h, self.unit);
        let lk = &self.loss[step.k];
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                self.owner[i] = idx;
                self.err[i] = lk[i];
            }
        });
        self.rebuild_rows(spans.lo, spans.hi);
    }

    fn eval_under_best_pos(
        &self,
        step: &SmoothStep,
        num_steps: usize,
        min_pos: usize,
        spans: &mut ScanSpans,
    ) -> (usize, f64) {
        spans.compute(step, self.w, self.h, self.unit);
        let lk = &self.loss[step.k];
        let mut gains = vec![0.0f64; num_steps + 1];
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                let ow = self.owner[i];
                let slot = (ow + 1).clamp(0, num_steps as i32) as usize;
                gains[slot] += self.err[i] - lk[i];
            }
        });
        let mut acc = 0.0f64;
        let mut best_pos = min_pos.min(num_steps);
        let mut best_gain = f64::NEG_INFINITY;
        for (pos, &g) in gains.iter().enumerate() {
            acc += g;
            if pos >= min_pos && acc > best_gain {
                best_gain = acc;
                best_pos = pos;
            }
        }
        if best_gain.is_finite() && self.exceeds_transparent_spill(spans, best_pos as i32) {
            return (best_pos, f64::NEG_INFINITY);
        }
        (best_pos, best_gain)
    }

    /// 局部包围盒内底层重精修 (`refine_under`)：仅在 `owner < pos` 像素上构建局部误差，重选最佳实色并做坐标下降与 ±1px 抛光。
    fn refine_under(
        &self,
        init: SmoothStep,
        pos: usize,
        mode: SolverMode,
        spans: &mut ScanSpans,
    ) -> (SmoothStep, f64, f64) {
        let pos_i = pos as i32;
        let pick_best_k_u = |cand: &SmoothStep, sp: &mut ScanSpans| -> (usize, f64) {
            sp.compute(cand, self.w, self.h, self.unit);
            let mut k_gains = [0.0f64; NUM_PALETTE];
            sp.for_each_row(|y, l, r| {
                let row = y * self.w;
                for x in l..r {
                    let i = row + x;
                    if self.owner[i] < pos_i {
                        let ei = self.err[i];
                        for k in 0..NUM_PALETTE {
                            k_gains[k] += ei - self.loss[k][i];
                        }
                    }
                }
            });
            let mut bk = cand.k;
            let mut bg = k_gains[bk];
            for (k, &g) in k_gains.iter().enumerate() {
                if g > bg {
                    bg = g;
                    bk = k;
                }
            }
            (bk, bg)
        };

        let mut best = init;
        let (init_k, mut best_raw) = pick_best_k_u(&best, spans);
        best.k = init_k;
        let bias = shape_mode_bias(best.shape_id, mode);

        let eval_u = |cand: &SmoothStep, sp: &mut ScanSpans| -> f64 {
            sp.compute(cand, self.w, self.h, self.unit);
            let lk = &self.loss[cand.k];
            let mut g = 0.0f64;
            sp.for_each_row(|y, l, r| {
                let row = y * self.w;
                for x in l..r {
                    let i = row + x;
                    if self.owner[i] < pos_i {
                        g += self.err[i] - lk[i];
                    }
                }
            });
            g
        };

        let steps_d = [28.0, 12.0, 5.0, 2.0, 1.0];
        let rot_d = [20, 8, 2, 1];
        for &d in &steps_d {
            let mut improved = true;
            let mut iters = 0usize;
            while improved && iters < 10 {
                improved = false;
                iters += 1;
                for &(dcx, dcy, dw, dh) in &[
                    (d, 0.0, 0.0, 0.0),
                    (-d, 0.0, 0.0, 0.0),
                    (0.0, d, 0.0, 0.0),
                    (0.0, -d, 0.0, 0.0),
                    (0.0, 0.0, d, 0.0),
                    (0.0, 0.0, -d, 0.0),
                    (0.0, 0.0, 0.0, d),
                    (0.0, 0.0, 0.0, -d),
                    (d * 0.5, 0.0, d, 0.0),
                    (-d * 0.5, 0.0, d, 0.0),
                ] {
                    let cand = legalize_1280(
                        best.shape_id,
                        best.k,
                        best.cx + dcx,
                        best.cy + dcy,
                        best.w + dw,
                        best.h + dh,
                        best.rot,
                    );
                    let g = eval_u(&cand, spans);
                    if g > best_raw + 1e-4 {
                        best = cand;
                        best_raw = g;
                        improved = true;
                    }
                }
            }
        }
        for &dr in &rot_d {
            for sign in [-1, 1] {
                let cand = legalize_1280(
                    best.shape_id,
                    best.k,
                    best.cx,
                    best.cy,
                    best.w,
                    best.h,
                    best.rot + sign * dr,
                );
                let g = eval_u(&cand, spans);
                if g > best_raw + 1e-4 {
                    best = cand;
                    best_raw = g;
                }
            }
        }
        let (final_k, final_raw) = pick_best_k_u(&best, spans);
        best.k = final_k;
        spans.compute(&best, self.w, self.h, self.unit);
        if self.exceeds_transparent_spill(spans, pos_i) {
            return (best, f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        (best, final_raw, final_raw * bias)
    }

    fn insert_under(&mut self, step: &SmoothStep, pos: usize, spans: &mut ScanSpans) {
        let pos_i = pos as i32;
        for ow in &mut self.owner {
            if *ow >= pos_i {
                *ow += 1;
            }
        }
        spans.compute(step, self.w, self.h, self.unit);
        let lk = &self.loss[step.k];
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                if self.owner[i] < pos_i {
                    self.owner[i] = pos_i;
                    self.err[i] = lk[i];
                }
            }
        });
        self.rebuild_rows(spans.lo, spans.hi);
    }

    fn rebuild_from_steps(
        &mut self,
        steps: &[SmoothStep],
        bg_k: Option<usize>,
        spans: &mut ScanSpans,
    ) {
        self.err.copy_from_slice(&self.base_loss);
        if bg_k.is_some() {
            self.owner.fill(0);
        } else {
            self.owner.fill(-1);
        }
        for (idx, st) in steps.iter().enumerate() {
            if st.full_bg {
                continue;
            }
            spans.compute(st, self.w, self.h, self.unit);
            let lk = &self.loss[st.k];
            let ow = idx as i32;
            spans.for_each_row(|y, l, r| {
                let row = y * self.w;
                for x in l..r {
                    let i = row + x;
                    self.owner[i] = ow;
                    self.err[i] = lk[i];
                }
            });
        }
        self.rebuild_rows(0, self.h);
    }
}

#[inline]
fn shape_mode_bias(shape_id: i32, mode: SolverMode) -> f64 {
    match mode {
        SolverMode::SmoothVector => match shape_id {
            SHAPE_ELLIPSE => 1.28,
            SHAPE_RECT => 0.76,
            _ => 0.94,
        },
        SolverMode::FineCarve => match shape_id {
            SHAPE_ELLIPSE => 1.12,
            SHAPE_RECT => 0.80,
            _ => 1.0,
        },
    }
}

#[inline]
fn point_in_box(cx: f64, cy: f64, b: Option<[f64; 4]>) -> bool {
    if let Some([x0, y0, x1, y1]) = b {
        cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1
    } else {
        false
    }
}

/// 从 `simplify_structure` 挖掘连通域 PCA 种子、3点 RANSAC 圆弧/凹弧反切 (`curves`/`anchors`) 与局部暗点 (`marks=3`)。
fn extract_structure_seeds(st: &StructureInfo) -> (Vec<SmoothStep>, Vec<SmoothStep>) {
    let w = st.w;
    let h = st.h;
    let n = w * h;
    let mut visited = vec![false; n];
    let mut seeds = Vec::with_capacity(256);
    let mut accents = Vec::with_capacity(24);
    let mut q = Vec::with_capacity(1024);

    for start in 0..n {
        if !st.visible[start] || visited[start] {
            continue;
        }
        let lbl = st.labels[start];
        if lbl == st.none_label || (lbl as usize) >= st.colors.len() {
            continue;
        }
        visited[start] = true;
        q.clear();
        q.push(start);
        let mut qh = 0usize;
        let mut border_pts: Vec<(f64, f64, i32)> = Vec::new();
        let mut is_accent_comp = st.marks[start] == 3;
        while qh < q.len() {
            let cur = q[qh];
            qh += 1;
            if st.marks[cur] != 3 {
                is_accent_comp = false;
            }
            let cx = cur % w;
            let cy = cur / w;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                if st.visible[ni] && st.labels[ni] == lbl {
                    if !visited[ni] {
                        visited[ni] = true;
                        q.push(ni);
                    }
                } else if st.visible[ni] {
                    border_pts.push((cx as f64 + 0.5, cy as f64 + 0.5, st.labels[ni]));
                }
            }
        }

        if q.len() < 12 {
            continue;
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for &idx in &q {
            let x = (idx % w) as f64 + 0.5;
            let y = (idx / w) as f64 + 0.5;
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
        }
        let nf = q.len() as f64;
        let mx = sx / nf;
        let my = sy / nf;
        let cxx = sxx / nf - mx * mx;
        let cyy = syy / nf - my * my;
        let cxy = sxy / nf - mx * my;
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let spread = (cxx - cyy).hypot(2.0 * cxy);
        let maj = (8.0 * (cxx + cyy + spread)).max(4.0).sqrt();
        let min_ax = (8.0 * (cxx + cyy - spread).max(1.0)).sqrt().max(4.0);
        let c = st.colors[lbl as usize];
        let k = nearest_palette_rgb(c[0], c[1], c[2]);
        let rot = (theta.to_degrees().round() as i32).rem_euclid(360);

        let ell = legalize_1280(
            SHAPE_ELLIPSE,
            k,
            mx * STRUCT_UNIT,
            my * STRUCT_UNIT,
            maj * STRUCT_UNIT,
            min_ax * STRUCT_UNIT,
            rot,
        );
        if is_accent_comp && (10..=115).contains(&q.len()) {
            accents.push(ell);
        } else {
            seeds.push(ell);
            if q.len() >= 40 {
                seeds.push(legalize_1280(
                    SHAPE_RECT,
                    k,
                    mx * STRUCT_UNIT,
                    my * STRUCT_UNIT,
                    maj * STRUCT_UNIT,
                    min_ax * STRUCT_UNIT,
                    rot,
                ));
            }
        }

        // 3 点 RANSAC 圆弧 / 凹弧反切提取 (curves & anchors)
        if border_pts.len() >= 24 {
            let mut rng = Lcg32::new(start as u32 ^ 0x9E37_79B9);
            let bn = border_pts.len();
            for _trial in 0..10 {
                let (x1, y1, nb1) = border_pts[rng.next_usize(bn)];
                let (x2, y2, _) = border_pts[rng.next_usize(bn)];
                let (x3, y3, _) = border_pts[rng.next_usize(bn)];
                let d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
                if d.abs() < 1e-3 {
                    continue;
                }
                let ux = ((x1 * x1 + y1 * y1) * (y2 - y3)
                    + (x2 * x2 + y2 * y2) * (y3 - y1)
                    + (x3 * x3 + y3 * y3) * (y1 - y2))
                    / d;
                let uy = ((x1 * x1 + y1 * y1) * (x3 - x2)
                    + (x2 * x2 + y2 * y2) * (x1 - x3)
                    + (x3 * x3 + y3 * y3) * (x2 - x1))
                    / d;
                let r = (x1 - ux).hypot(y1 - uy);
                if !(4.0..=180.0).contains(&r) {
                    continue;
                }
                let mut hits = 0usize;
                for &(bx, by, _) in border_pts.iter().step_by((bn / 48).max(1)) {
                    if ((bx - ux).hypot(by - uy) - r).abs() <= 1.8 {
                        hits += 1;
                    }
                }
                let sampled = (bn / (bn / 48).max(1)).max(1);
                if hits * 100 >= sampled * 59 {
                    let gx = (ux.round() as isize).clamp(0, w as isize - 1) as usize;
                    let gy = (uy.round() as isize).clamp(0, h as isize - 1) as usize;
                    let gi = gy * w + gx;
                    let ctr_lbl = st.labels[gi];
                    // 圆心落在邻色内 -> 凹弧负空间反切种子；落在自身区域 -> 高支撑 (>59%) anchor 实体圆种子
                    let chosen_k = if ctr_lbl == lbl {
                        k
                    } else if ctr_lbl >= 0 && (ctr_lbl as usize) < st.colors.len() {
                        let nc = st.colors[ctr_lbl as usize];
                        nearest_palette_rgb(nc[0], nc[1], nc[2])
                    } else if nb1 >= 0 && (nb1 as usize) < st.colors.len() {
                        let nc = st.colors[nb1 as usize];
                        nearest_palette_rgb(nc[0], nc[1], nc[2])
                    } else {
                        k
                    };
                    seeds.push(legalize_1280(
                        SHAPE_ELLIPSE,
                        chosen_k,
                        ux * STRUCT_UNIT,
                        uy * STRUCT_UNIT,
                        2.0 * r * STRUCT_UNIT,
                        2.0 * r * STRUCT_UNIT,
                        0,
                    ));
                } else if hits * 4 >= sampled {
                    seeds.push(legalize_1280(
                        SHAPE_ELLIPSE,
                        k,
                        ux * STRUCT_UNIT,
                        uy * STRUCT_UNIT,
                        2.0 * r * STRUCT_UNIT,
                        2.0 * r * STRUCT_UNIT,
                        0,
                    ));
                }
            }
        }
    }

    (seeds, accents)
}

fn refine_top_candidate(
    canvas: &SmoothCanvas,
    init: SmoothStep,
    mode: SolverMode,
    face_box_1280: Option<[f64; 4]>,
    exact: bool,
) -> (SmoothStep, f64, f64) {
    let mut spans = ScanSpans::new(canvas.h);
    let mut best = init;
    spans.compute(&best, canvas.w, canvas.h, canvas.unit);
    let (mut best_k, mut best_raw) = if init.is_highlight {
        (init.k, canvas.eval_color(&spans, init.k))
    } else {
        canvas.eval_best_color(&spans)
    };
    best.k = best_k;
    best.is_highlight = init.is_highlight;
    let mut best_score = best_raw * shape_mode_bias(best.shape_id, mode);

    let step_sizes: &[f64] = if exact {
        &[6.0, 2.5, 1.0]
    } else {
        &[36.0, 16.0, 7.0, 3.0, 1.0]
    };

    for &d in step_sizes {
        let mut improved = true;
        let mut iters = 0usize;
        while improved && iters < 10 {
            improved = false;
            iters += 1;
            for &(dcx, dcy, dw, dh) in &[
                (d, 0.0, 0.0, 0.0),
                (-d, 0.0, 0.0, 0.0),
                (0.0, d, 0.0, 0.0),
                (0.0, -d, 0.0, 0.0),
                (0.0, 0.0, d, 0.0),
                (0.0, 0.0, -d, 0.0),
                (0.0, 0.0, 0.0, d),
                (0.0, 0.0, 0.0, -d),
                (d * 0.5, 0.0, d, 0.0),
                (-d * 0.5, 0.0, d, 0.0),
                (0.0, d * 0.5, 0.0, d),
                (0.0, -d * 0.5, 0.0, d),
            ] {
                let mut cand = legalize_1280(
                    best.shape_id,
                    best.k,
                    best.cx + dcx,
                    best.cy + dcy,
                    best.w + dw,
                    best.h + dh,
                    best.rot,
                );
                cand.is_highlight = init.is_highlight;
                spans.compute(&cand, canvas.w, canvas.h, canvas.unit);
                let (ck, raw) = if init.is_highlight {
                    (init.k, canvas.eval_color(&spans, init.k))
                } else {
                    canvas.eval_best_color(&spans)
                };
                let sc = raw * shape_mode_bias(cand.shape_id, mode);
                if sc > best_score + 1e-4 {
                    cand.k = ck;
                    best = cand;
                    best_k = ck;
                    best_raw = raw;
                    best_score = sc;
                    improved = true;
                }
            }
        }
    }

    let rot_steps: &[i32] = if exact { &[6, 2, 1] } else { &[24, 9, 3, 1] };
    for &dr in rot_steps {
        for sign in [-1, 1] {
            let mut cand = legalize_1280(
                best.shape_id,
                best_k,
                best.cx,
                best.cy,
                best.w,
                best.h,
                best.rot + sign * dr,
            );
            cand.is_highlight = init.is_highlight;
            spans.compute(&cand, canvas.w, canvas.h, canvas.unit);
            let (ck, raw) = if init.is_highlight {
                (init.k, canvas.eval_color(&spans, init.k))
            } else {
                canvas.eval_best_color(&spans)
            };
            let sc = raw * shape_mode_bias(cand.shape_id, mode);
            if sc > best_score + 1e-4 {
                cand.k = ck;
                best = cand;
                best_k = ck;
                best_raw = raw;
                best_score = sc;
            }
        }
    }

    // 尝试同位置切换简洁凸几何基元（脸部区域 SmoothVector 禁用 SHAPE_RECT 方形砖）
    let in_face = mode == SolverMode::SmoothVector && point_in_box(best.cx, best.cy, face_box_1280);
    let alt_shapes = if mode == SolverMode::FineCarve {
        &[
            SHAPE_ELLIPSE,
            SHAPE_RECT,
            SHAPE_TRIANGLE,
            SHAPE_TRAPEZOID,
            SHAPE_PARALLELOGRAM,
            SHAPE_HEXAGON,
        ][..]
    } else if in_face {
        &[
            SHAPE_ELLIPSE,
            SHAPE_TRIANGLE,
            SHAPE_TRAPEZOID,
            SHAPE_PARALLELOGRAM,
        ][..]
    } else {
        &[
            SHAPE_ELLIPSE,
            SHAPE_RECT,
            SHAPE_TRIANGLE,
            SHAPE_TRAPEZOID,
            SHAPE_PARALLELOGRAM,
        ][..]
    };
    for &sid in alt_shapes {
        if sid == best.shape_id {
            continue;
        }
        let mut cand = legalize_1280(sid, best.k, best.cx, best.cy, best.w, best.h, best.rot);
        cand.is_highlight = init.is_highlight;
        spans.compute(&cand, canvas.w, canvas.h, canvas.unit);
        let (ck, raw) = if init.is_highlight {
            (init.k, canvas.eval_color(&spans, init.k))
        } else {
            canvas.eval_best_color(&spans)
        };
        let sc = raw * shape_mode_bias(sid, mode);
        if sc > best_score * 1.01 {
            cand.k = ck;
            best = cand;
            best_k = ck;
            best_raw = raw;
            best_score = sc;
        }
    }
    best.k = best_k;
    best.is_highlight = init.is_highlight;
    spans.compute(&best, canvas.w, canvas.h, canvas.unit);
    if canvas.exceeds_transparent_spill(&spans, i32::MAX) {
        return (best, f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    (best, best_raw, best_score)
}

/// 联合评估并交替微调 `(a, b)` 双层遮挡裁切对（专门用于月牙尖刺、细弧线与局部高对比结构）。
fn optimize_pair_occlude(
    canvas: &SmoothCanvas,
    init_a: SmoothStep,
    mode: SolverMode,
) -> Option<(SmoothStep, SmoothStep, f64)> {
    if init_a.w * init_a.h > 48_000.0 {
        return None;
    }
    let mut sp_a = ScanSpans::new(canvas.h);
    let mut sp_b = ScanSpans::new(canvas.h);
    sp_a.compute(&init_a, canvas.w, canvas.h, canvas.unit);
    if sp_a.is_multi {
        return None;
    }

    // 寻找包围盒内最强的不同颜色反切椭圆种子
    let mut a = init_a;
    let mut best_b = legalize_1280(
        SHAPE_ELLIPSE,
        (a.k + 1) % NUM_PALETTE,
        a.cx + 4.0,
        a.cy + 4.0,
        (a.w * 0.86).max(MIN_SIZE),
        (a.h * 0.86).max(MIN_SIZE),
        a.rot,
    );

    let eval_pair = |ca: &SmoothStep, cb: &SmoothStep, sa: &mut ScanSpans, sb: &mut ScanSpans| -> f64 {
        if ca.k == cb.k {
            return f64::NEG_INFINITY;
        }
        sa.compute(ca, canvas.w, canvas.h, canvas.unit);
        sb.compute(cb, canvas.w, canvas.h, canvas.unit);
        let mut gain = 0.0f64;
        let la = &canvas.loss[ca.k];
        let lb = &canvas.loss[cb.k];
        let lo = sa.lo.min(sb.lo);
        let hi = sa.hi.max(sb.hi);
        for y in lo..hi {
            let row = y * canvas.w;
            let (al, ar) = if !sa.is_multi && y >= sa.lo && y < sa.hi {
                (sa.l[y].max(0) as usize, sa.r[y].max(0) as usize)
            } else {
                (0, 0)
            };
            let (bl, br) = if !sb.is_multi && y >= sb.lo && y < sb.hi {
                (sb.l[y].max(0) as usize, sb.r[y].max(0) as usize)
            } else {
                (0, 0)
            };
            if al < ar {
                for x in al..ar {
                    let in_b = x >= bl && x < br;
                    let i = row + x;
                    gain += canvas.err[i] - if in_b { lb[i] } else { la[i] };
                }
            }
            if bl < br {
                for x in bl..br {
                    if x < al || x >= ar {
                        let i = row + x;
                        gain += canvas.err[i] - lb[i];
                    }
                }
            }
        }
        gain
    };

    // 先从包围盒内挑选 Top-4 最具残差改善潜力的候选色，避免盲扫 20×4=80 次全像素循环
    let mut color_gain_est = [0.0f64; NUM_PALETTE];
    sp_a.for_each_row(|y, l, r| {
        let row = y * canvas.s;
        for (k, cg) in color_gain_est.iter_mut().enumerate() {
            *cg += (canvas.current[row + r] - canvas.current[row + l])
                - (canvas.costs[k][row + r] - canvas.costs[k][row + l]);
        }
    });
    let mut top_ks: Vec<usize> = (0..NUM_PALETTE).filter(|&k| k != a.k).collect();
    top_ks.sort_by(|&x, &y| color_gain_est[y].total_cmp(&color_gain_est[x]));
    top_ks.truncate(4);

    // 选出最佳 b 颜色
    let mut best_g = f64::NEG_INFINITY;
    for k in top_ks {
        for &(dx, dy, sf) in &[
            (a.w * 0.16, a.h * 0.16, 0.92),
            (-a.w * 0.16, -a.h * 0.16, 0.92),
            (a.w * 0.18, 0.0, 0.88),
            (0.0, a.h * 0.18, 0.88),
        ] {
            let cand_b = legalize_1280(
                SHAPE_ELLIPSE,
                k,
                a.cx + dx,
                a.cy + dy,
                (a.w * sf).max(MIN_SIZE),
                (a.h * sf).max(MIN_SIZE),
                a.rot,
            );
            let g = eval_pair(&a, &cand_b, &mut sp_a, &mut sp_b);
            if g > best_g {
                best_g = g;
                best_b = cand_b;
            }
        }
    }
    if best_g <= 0.0 {
        return None;
    }

    // 3 轮交替坐标微调 (a, b)
    for &step in &[6.0, 2.5, 1.0] {
        for &(dx, dy, dw, dh) in &[
            (step, 0.0, 0.0, 0.0),
            (-step, 0.0, 0.0, 0.0),
            (0.0, step, 0.0, 0.0),
            (0.0, -step, 0.0, 0.0),
            (0.0, 0.0, step, 0.0),
            (0.0, 0.0, -step, 0.0),
            (0.0, 0.0, 0.0, step),
            (0.0, 0.0, 0.0, -step),
        ] {
            let cb = legalize_1280(
                best_b.shape_id,
                best_b.k,
                best_b.cx + dx,
                best_b.cy + dy,
                best_b.w + dw,
                best_b.h + dh,
                best_b.rot,
            );
            let g = eval_pair(&a, &cb, &mut sp_a, &mut sp_b);
            if g > best_g + 1e-4 {
                best_g = g;
                best_b = cb;
            }
            let ca = legalize_1280(
                a.shape_id,
                a.k,
                a.cx + dx,
                a.cy + dy,
                a.w + dw,
                a.h + dh,
                a.rot,
            );
            let g2 = eval_pair(&ca, &best_b, &mut sp_a, &mut sp_b);
            if g2 > best_g + 1e-4 {
                best_g = g2;
                a = ca;
            }
        }
    }

    let _ = mode;
    Some((a, best_b, best_g))
}

/// 联合微调显式给定的 `(a, b)` 细脊/嘴线/轮廓双层遮挡裁切对。
fn optimize_explicit_pair_occlude(
    canvas: &SmoothCanvas,
    init_a: SmoothStep,
    init_b: SmoothStep,
    mode: SolverMode,
) -> Option<(SmoothStep, SmoothStep, f64)> {
    let mut sp_a = ScanSpans::new(canvas.h);
    let mut sp_b = ScanSpans::new(canvas.h);
    let eval_pair = |ca: &SmoothStep, cb: &SmoothStep, sa: &mut ScanSpans, sb: &mut ScanSpans| -> f64 {
        if ca.k == cb.k {
            return f64::NEG_INFINITY;
        }
        sa.compute(ca, canvas.w, canvas.h, canvas.unit);
        sb.compute(cb, canvas.w, canvas.h, canvas.unit);
        let mut gain = 0.0f64;
        let la = &canvas.loss[ca.k];
        let lb = &canvas.loss[cb.k];
        let lo = sa.lo.min(sb.lo);
        let hi = sa.hi.max(sb.hi);
        for y in lo..hi {
            let row = y * canvas.w;
            let (al, ar) = if !sa.is_multi && y >= sa.lo && y < sa.hi {
                (sa.l[y].max(0) as usize, sa.r[y].max(0) as usize)
            } else {
                (0, 0)
            };
            let (bl, br) = if !sb.is_multi && y >= sb.lo && y < sb.hi {
                (sb.l[y].max(0) as usize, sb.r[y].max(0) as usize)
            } else {
                (0, 0)
            };
            if al < ar {
                for x in al..ar {
                    let in_b = x >= bl && x < br;
                    let i = row + x;
                    gain += canvas.err[i] - if in_b { lb[i] } else { la[i] };
                }
            }
            if bl < br {
                for x in bl..br {
                    if x < al || x >= ar {
                        let i = row + x;
                        gain += canvas.err[i] - lb[i];
                    }
                }
            }
        }
        gain
    };

    let mut a = init_a;
    let mut best_b = init_b;
    let mut best_g = eval_pair(&a, &best_b, &mut sp_a, &mut sp_b);
    if best_g <= 0.0 {
        return None;
    }

    for &step in &[4.0, 1.5] {
        for &(dx, dy, dw, dh) in &[
            (step, 0.0, 0.0, 0.0),
            (-step, 0.0, 0.0, 0.0),
            (0.0, step, 0.0, 0.0),
            (0.0, -step, 0.0, 0.0),
            (0.0, 0.0, step, 0.0),
            (0.0, 0.0, -step, 0.0),
            (0.0, 0.0, 0.0, step),
            (0.0, 0.0, 0.0, -step),
        ] {
            let cb = legalize_1280(
                best_b.shape_id,
                best_b.k,
                best_b.cx + dx,
                best_b.cy + dy,
                best_b.w + dw,
                best_b.h + dh,
                best_b.rot,
            );
            let g = eval_pair(&a, &cb, &mut sp_a, &mut sp_b);
            if g > best_g + 1e-4 {
                best_g = g;
                best_b = cb;
            }
            let ca = legalize_1280(
                a.shape_id,
                a.k,
                a.cx + dx,
                a.cy + dy,
                a.w + dw,
                a.h + dh,
                a.rot,
            );
            let g2 = eval_pair(&ca, &best_b, &mut sp_a, &mut sp_b);
            if g2 > best_g + 1e-4 {
                best_g = g2;
                a = ca;
            }
        }
    }
    for &dr in &[4, 1] {
        for sgn in [-1, 1] {
            let cb = legalize_1280(
                best_b.shape_id,
                best_b.k,
                best_b.cx,
                best_b.cy,
                best_b.w,
                best_b.h,
                best_b.rot + sgn * dr,
            );
            let ca = legalize_1280(
                a.shape_id,
                a.k,
                a.cx,
                a.cy,
                a.w,
                a.h,
                a.rot + sgn * dr,
            );
            let g = eval_pair(&ca, &cb, &mut sp_a, &mut sp_b);
            if g > best_g + 1e-4 {
                best_g = g;
                a = ca;
                best_b = cb;
            }
        }
    }
    let _ = mode;
    Some((a, best_b, best_g))
}

/// 针对 `MIN_SIZE=10.0` 无法单张拟合的 2–5px 细线/微笑/手捧花/魔杖/描边，
/// 按局部结构张量切向生成 `(a, b)` 遮挡雕刻对，并优先抽取脸部/嘴部/眼睛 ROI 内高残差细脊（占 `>= 50%` 配额）。
fn generate_ridge_pair_seeds(
    canvas: &SmoothCanvas,
    rng: &mut Lcg32,
    max_sites: usize,
    lengths: &[f64],
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
) -> Vec<(SmoothStep, SmoothStep)> {
    let mut face_high: Vec<(f64, usize)> = Vec::new();
    let mut body_high: Vec<(f64, usize)> = Vec::new();
    for &i in &canvas.ridge_indices {
        let e = canvas.err[i];
        if e <= 16.0 || canvas.orig_labels[i] >= NUM_PALETTE as u8 {
            continue;
        }
        let cx = ((i % canvas.w) as f64 + 0.5) * canvas.unit;
        let cy = ((i / canvas.w) as f64 + 0.5) * canvas.unit;
        let in_lower_face = face_box_1280.map_or(false, |[x0, y0, x1, y1]| {
            cx >= x0 && cx <= x1 && cy >= y0 && cy <= (y1 + 20.0)
        });
        let in_mouth = point_in_box(cx, cy, mouth_box_1280);
        let in_eye = verified_eye_boxes
            .iter()
            .any(|&[x0, y0, x1, y1]| cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1);
        if in_lower_face || in_mouth || in_eye {
            face_high.push((e, i));
        } else {
            body_high.push((e, i));
        }
    }
    if face_high.is_empty() && body_high.is_empty() {
        return Vec::new();
    }
    face_high.sort_by(|a, b| b.0.total_cmp(&a.0));
    body_high.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut selected = Vec::with_capacity(max_sites);
    let face_quota = if body_high.is_empty() {
        max_sites
    } else {
        (max_sites + 1) / 2
    };
    if !face_high.is_empty() {
        let f_cap = face_high.len().min(face_quota * 12);
        let f_off = rng.next_usize(f_cap.min(4).max(1));
        for step_idx in 0..f_cap {
            let (_, idx) = face_high[(f_off + step_idx) % f_cap];
            let cx = ((idx % canvas.w) as f64 + 0.5) * canvas.unit;
            let cy = ((idx / canvas.w) as f64 + 0.5) * canvas.unit;
            if selected
                .iter()
                .any(|&(px, py, _): &(f64, f64, usize)| (px - cx).hypot(py - cy) < 10.0)
            {
                continue;
            }
            selected.push((cx, cy, idx));
            if selected.len() >= face_quota {
                break;
            }
        }
    }
    if !body_high.is_empty() && selected.len() < max_sites {
        let b_cap = body_high.len().min(max_sites * 12);
        let b_off = rng.next_usize(b_cap.min(6).max(1));
        for step_idx in 0..b_cap {
            let (_, idx) = body_high[(b_off + step_idx) % b_cap];
            let cx = ((idx % canvas.w) as f64 + 0.5) * canvas.unit;
            let cy = ((idx / canvas.w) as f64 + 0.5) * canvas.unit;
            if selected
                .iter()
                .any(|&(px, py, _): &(f64, f64, usize)| (px - cx).hypot(py - cy) < 14.0)
            {
                continue;
            }
            selected.push((cx, cy, idx));
            if selected.len() >= max_sites {
                break;
            }
        }
    }

    let mut pairs = Vec::with_capacity(selected.len() * 2);
    for (cx, cy, idx) in selected {
        let k_ridge = canvas.orig_labels[idx] as usize;
        let [nx, ny] = canvas.ridge_normals[idx];
        let rot_tang = (ny.atan2(nx).to_degrees() + 90.0).round() as i32;
        for &sgn in &[1.0f64, -1.0f64] {
            let sx = ((cx + 8.0 * sgn * nx) / canvas.unit).round() as isize;
            let sy = ((cy + 8.0 * sgn * ny) / canvas.unit).round() as isize;
            if sx < 0 || sx >= canvas.w as isize || sy < 0 || sy >= canvas.h as isize {
                continue;
            }
            let ni = (sy as usize) * canvas.w + (sx as usize);
            if !canvas.visible[ni] {
                continue;
            }
            let k_cover = canvas.orig_labels[ni] as usize;
            if k_cover >= NUM_PALETTE || k_cover == k_ridge {
                continue;
            }
            for &len in lengths {
                let a = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_ridge,
                    cx + 2.5 * sgn * nx,
                    cy + 2.5 * sgn * ny,
                    len,
                    MIN_SIZE,
                    rot_tang,
                );
                let b = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_cover,
                    cx + 6.5 * sgn * nx,
                    cy + 6.5 * sgn * ny,
                    len + 4.0,
                    12.0,
                    rot_tang,
                );
                pairs.push((a, b));
            }
        }
    }
    pairs
}

fn generate_candidate_pool(
    canvas: &SmoothCanvas,
    struct_seeds: &[SmoothStep],
    face_seeds: &[SmoothStep],
    face_box_1280: Option<[f64; 4]>,
    step_num: usize,
    rng: &mut Lcg32,
    mode: SolverMode,
    pool_size: usize,
) -> Vec<SmoothStep> {
    let mut pool = Vec::with_capacity(pool_size + 64);

    // 1. err^0.87 高误差分布采样
    let mut cdf = Vec::with_capacity(canvas.n);
    let mut acc = 0.0f64;
    for &e in &canvas.err {
        let w = if e > 1.0 { e.powf(0.87) } else { 0.0 };
        acc += w;
        cdf.push(acc);
    }
    if acc <= 1e-6 {
        return pool;
    }

    // 仅使用 6 种简洁凸几何基元（彻底从通用候选池移除 SHAPE_STAR / SHAPE_HEART，杜绝杂星/误心碎斑）
    let shapes_pool: &[i32] = if mode == SolverMode::FineCarve {
        &[
            SHAPE_ELLIPSE,
            SHAPE_ELLIPSE,
            SHAPE_RECT,
            SHAPE_TRIANGLE,
            SHAPE_TRIANGLE,
            SHAPE_HEXAGON,
            SHAPE_TRAPEZOID,
            SHAPE_PARALLELOGRAM,
        ]
    } else {
        &[
            SHAPE_ELLIPSE,
            SHAPE_ELLIPSE,
            SHAPE_ELLIPSE,
            SHAPE_ELLIPSE,
            SHAPE_RECT,
            SHAPE_TRIANGLE,
            SHAPE_TRAPEZOID,
            SHAPE_PARALLELOGRAM,
            SHAPE_HEXAGON,
        ]
    };

    let sample_idx = |r: &mut Lcg32| -> usize {
        let target = r.next_f64() * acc;
        match cdf.binary_search_by(|v| v.total_cmp(&target)) {
            Ok(i) => i.min(canvas.n - 1),
            Err(i) => i.min(canvas.n - 1),
        }
    };

    // 注入结构 PCA / 弧度 / 切线种子（带有局部高误差过滤）
    let inject_n = struct_seeds.len().min(pool_size / 5);
    for _ in 0..inject_n {
        let base = struct_seeds[rng.next_usize(struct_seeds.len())];
        let gx = (base.cx / canvas.unit).clamp(0.0, (canvas.w - 1) as f64) as usize;
        let gy = (base.cy / canvas.unit).clamp(0.0, (canvas.h - 1) as f64) as usize;
        if canvas.err[gy * canvas.w + gx] > 6.0 || rng.next_f64() < 0.35 {
            pool.push(base);
        }
    }

    // 脸底打好后 (step >= 6) 注入无特权实测五官/高光/腮红候选种子（严格凭全局画布净增益竞争！）
    if step_num >= 6 {
        for &fs in face_seeds {
            pool.push(fs);
        }
    }

    // 渐进式尺度调度 spread（先定大块面，再精细收敛，同时保留 ~25% 多尺度用于新暴露块）
    let prog_spread = ((canvas.w as f64 * 0.95) / ((step_num as f64 + 1.0).powf(0.52)))
        .clamp(6.0, canvas.w as f64 * 0.85)
        * canvas.unit;

    while pool.len() < pool_size {
        let idx = sample_idx(rng);
        let gx = idx % canvas.w;
        let gy = idx / canvas.w;
        let cx = (gx as f64 + 0.5) * canvas.unit;
        let cy = (gy as f64 + 0.5) * canvas.unit;

        let el = if gx > 0 { canvas.err[idx - 1] } else { canvas.err[idx] };
        let er = if gx + 1 < canvas.w { canvas.err[idx + 1] } else { canvas.err[idx] };
        let eu = if gy > 0 { canvas.err[idx - canvas.w] } else { canvas.err[idx] };
        let ed = if gy + 1 < canvas.h { canvas.err[idx + canvas.w] } else { canvas.err[idx] };
        let gx_d = er - el;
        let gy_d = ed - eu;

        let roll = rng.next_f64();
        let in_face = mode == SolverMode::SmoothVector && point_in_box(cx, cy, face_box_1280);
        if roll < 0.24 {
            // 同色标签水平/垂直连通极值扫描框 (`x0..x1`, `y0..y1`)：优先椭圆/梯形/平行四边形，严禁裸甩 SHAPE_RECT 砖块！
            let lbl = canvas.orig_labels[idx];
            let mut x0 = gx;
            let mut x1 = gx;
            while x0 > 0 && canvas.orig_labels[gy * canvas.w + x0 - 1] == lbl && x1 - x0 < 260 {
                x0 -= 1;
            }
            while x1 + 1 < canvas.w && canvas.orig_labels[gy * canvas.w + x1 + 1] == lbl && x1 - x0 < 260 {
                x1 += 1;
            }
            let mut y0 = gy;
            let mut y1 = gy;
            while y0 > 0 && canvas.orig_labels[(y0 - 1) * canvas.w + gx] == lbl && y1 - y0 < 220 {
                y0 -= 1;
            }
            while y1 + 1 < canvas.h && canvas.orig_labels[(y1 + 1) * canvas.w + gx] == lbl && y1 - y0 < 220 {
                y1 += 1;
            }
            let bw = ((x1 - x0 + 1) as f64 * canvas.unit).max(MIN_SIZE);
            let bh = ((y1 - y0 + 1) as f64 * canvas.unit).max(MIN_SIZE);
            let bcx = ((x0 + x1) as f64 * 0.5 + 0.5) * canvas.unit;
            let bcy = ((y0 + y1) as f64 * 0.5 + 0.5) * canvas.unit;
            let r_sid = rng.next_f64();
            let sid = if r_sid < 0.85 {
                SHAPE_ELLIPSE
            } else if r_sid < 0.93 {
                SHAPE_TRAPEZOID
            } else {
                SHAPE_PARALLELOGRAM
            };
            pool.push(legalize_1280(sid, lbl as usize, bcx, bcy, bw, bh, 0));
        } else if roll < 0.48 && gx_d.hypot(gy_d) > 1.5 {
            // 沿标签轮廓 / 残差梯度切线方向的窄椭圆
            let tangent_deg = (90.0 + gy_d.atan2(gx_d).to_degrees()).round() as i32;
            let len = 14.0 + rng.next_f64().powi(2) * prog_spread.clamp(40.0, 220.0);
            let thick = 10.0 + rng.next_f64().powi(2) * 32.0;
            pool.push(legalize_1280(
                SHAPE_ELLIPSE,
                0,
                cx,
                cy,
                len,
                thick,
                tangent_deg,
            ));
        } else if roll < 0.74 {
            // 渐进 spread 尺度的平滑基元探索（脸部区 SmoothVector 禁用 SHAPE_RECT）
            let mut sid = shapes_pool[rng.next_usize(shapes_pool.len())];
            if in_face && sid == SHAPE_RECT {
                sid = SHAPE_ELLIPSE;
            }
            let s1 = (10.0 + rng.next_f64().powf(1.6) * prog_spread).max(MIN_SIZE);
            let s2 = (10.0 + rng.next_f64().powf(1.6) * (prog_spread * 0.85)).max(MIN_SIZE);
            let rot = rng.next_usize(360) as i32;
            pool.push(legalize_1280(sid, 0, cx, cy, s1, s2, rot));
        } else {
            // 多尺度广域基元（保证中后期暴露的新大色块/衣领/天空仍可被及时捕获）
            let mut sid = shapes_pool[rng.next_usize(shapes_pool.len())];
            if in_face && sid == SHAPE_RECT {
                sid = SHAPE_ELLIPSE;
            }
            let s1 = 10.0 + rng.next_f64().powf(2.2) * 440.0;
            let s2 = 10.0 + rng.next_f64().powf(2.2) * 360.0;
            let rot = if rng.next_f64() < 0.25 {
                ((rng.next_usize(8) * 45) as i32).rem_euclid(360)
            } else {
                rng.next_usize(360) as i32
            };
            pool.push(legalize_1280(sid, 0, cx, cy, s1, s2, rot));
        }
    }

    pool
}

/// 非破坏性大块完整度补全：低阈值 (`err >= 14.0`, `area >= 40`) 检测残留高误差大块，
/// 多形状优先椭圆并按 `shape_mode_bias` 严格通过 `under + refine_under` 填入底层（全插层深度透明溢流检查）。
fn macro_completeness_under_sweep(
    canvas: &mut SmoothCanvas,
    steps: &mut Vec<SmoothStep>,
    budget_left: usize,
    mode: SolverMode,
    face_box_1280: Option<[f64; 4]>,
) -> usize {
    if budget_left == 0 {
        return 0;
    }
    let w = canvas.w;
    let h = canvas.h;
    let n = canvas.n;
    let mut visited = vec![false; n];
    let mut blocks: Vec<(usize, SmoothStep)> = Vec::new();
    let mut q = Vec::with_capacity(1024);

    for i in 0..n {
        if !canvas.visible[i] || visited[i] || canvas.err[i] < 14.0 {
            continue;
        }
        visited[i] = true;
        q.clear();
        q.push(i);
        let mut qh = 0usize;
        while qh < q.len() {
            let ci = q[qh];
            qh += 1;
            let cx = ci % w;
            let cy = ci / w;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = (ny as usize) * w + (nx as usize);
                if canvas.visible[ni] && !visited[ni] && canvas.err[ni] >= 12.0 {
                    visited[ni] = true;
                    q.push(ni);
                }
            }
        }
        if q.len() < 40 {
            continue;
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for &idx in &q {
            let x = (idx % w) as f64 + 0.5;
            let y = (idx / w) as f64 + 0.5;
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
        }
        let nf = q.len() as f64;
        let mx = sx / nf;
        let my = sy / nf;
        let cxx = sxx / nf - mx * mx;
        let cyy = syy / nf - my * my;
        let cxy = sxy / nf - mx * my;
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let spread = (cxx - cyy).hypot(2.0 * cxy);
        let maj = (8.0 * (cxx + cyy + spread)).max(16.0).sqrt();
        let min_ax = (8.0 * (cxx + cyy - spread).max(16.0)).sqrt();

        let mut color_err = [0.0f64; NUM_PALETTE];
        for &idx in &q {
            for k in 0..NUM_PALETTE {
                color_err[k] += canvas.loss[k][idx];
            }
        }
        let best_k = color_err
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, _)| k)
            .unwrap_or(17);
        let rot = (theta.to_degrees().round() as i32).rem_euclid(360);
        let bcx = mx * canvas.unit;
        let bcy = my * canvas.unit;
        let in_face = mode == SolverMode::SmoothVector && point_in_box(bcx, bcy, face_box_1280);
        let sids: &[i32] = if in_face {
            &[SHAPE_ELLIPSE, SHAPE_HEXAGON, SHAPE_TRIANGLE]
        } else {
            &[SHAPE_ELLIPSE, SHAPE_HEXAGON, SHAPE_TRIANGLE, SHAPE_RECT]
        };
        for &sid in sids {
            let seed = legalize_1280(
                sid,
                best_k,
                bcx,
                bcy,
                maj * canvas.unit,
                min_ax * canvas.unit,
                rot,
            );
            blocks.push((q.len(), seed));
        }
    }

    blocks.sort_by(|a, b| b.0.cmp(&a.0));
    let mut added = 0usize;
    let mut spans = ScanSpans::new(canvas.h);
    let max_add = budget_left.min(24);

    let min_u_pos = if steps.first().map_or(false, |s| s.full_bg) { 1 } else { 0 };
    for (_, seed) in blocks.into_iter().take(48) {
        if added >= max_add {
            break;
        }
        let bias = shape_mode_bias(seed.shape_id, mode);
        let (pos, u_gain) = canvas.eval_under_best_pos(&seed, steps.len(), min_u_pos, &mut spans);
        if u_gain * bias <= 60.0 {
            continue;
        }
        let (refined, r_gain, r_weighted) = canvas.refine_under(seed, pos, mode, &mut spans);
        if r_gain <= 90.0 || r_weighted <= 90.0 {
            continue;
        }
        // 在所有插层位置 pos <= steps.len() 强制校验 !visible[i] 透明溢出与非破坏净收益
        spans.compute(&refined, canvas.w, canvas.h, canvas.unit);
        let (good_v, bad_v) = canvas.eval_non_destructive_guard_at(&spans, refined.k, pos as i32);
        if bad_v > 0.20 * good_v {
            continue;
        }
        canvas.insert_under(&refined, pos, &mut spans);
        steps.insert(pos, refined);
        added += 1;
    }
    added
}

/// 各向异性 MRF 边缘光滑逆序剥离精修 (`tidy_contours`)。
fn tidy_contours(
    orig_grid: &WorkingImage,
    canvas: &SmoothCanvas,
    steps: &mut Vec<SmoothStep>,
    passes: usize,
    has_locked_bg: bool,
) {
    if steps.len() <= 1 || passes == 0 {
        return;
    }
    let w = canvas.w;
    let h = canvas.h;
    let n = canvas.n;

    // 1. 原图局部色差梯度与各向异性边缘惩罚屏障
    let jump = |i: usize, j: usize| -> f64 {
        let a = i * 4;
        let b = j * 4;
        let dr = orig_grid.rgba_u8[a] as f64 - orig_grid.rgba_u8[b] as f64;
        let dg = orig_grid.rgba_u8[a + 1] as f64 - orig_grid.rgba_u8[b + 1] as f64;
        let db = orig_grid.rgba_u8[a + 2] as f64 - orig_grid.rgba_u8[b + 2] as f64;
        let da = orig_grid.rgba_u8[a + 3] as f64 - orig_grid.rgba_u8[b + 3] as f64;
        (dr * dr + dg * dg + db * db + da * da).sqrt() * 0.577
    };

    let mut gradient = vec![0.0f64; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut g = 0.0f64;
            if x > 0 && x + 1 < w {
                g = g.max(jump(i - 1, i + 1));
            }
            if y > 0 && y + 1 < h {
                g = g.max(jump(i - w, i + w));
            }
            gradient[i] = g;
        }
    }

    let mut barrier_x = vec![0.0f64; n];
    let mut barrier_y = vec![0.0f64; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut g_loc = 0.0f64;
            for vy in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                for ux in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                    g_loc = g_loc.max(gradient[vy * w + ux]);
                }
            }
            let wt = 0.25 + 1.1 / (1.0 + (g_loc / 16.0).powi(2));
            if x > 0 {
                barrier_x[i] = wt / (1.0 + (jump(i, i - 1) / 18.0).powi(2));
            }
            if y > 0 {
                barrier_y[i] = wt / (1.0 + (jump(i, i - w) / 18.0).powi(2));
            }
        }
    }

    let mut contrast = [[0.0f64; NUM_PALETTE + 1]; NUM_PALETTE + 1];
    for a in 0..=NUM_PALETTE {
        for b in 0..=NUM_PALETTE {
            if a == b {
                contrast[a][b] = 0.0;
            } else if a == EMPTY_COLOR || b == EMPTY_COLOR {
                contrast[a][b] = 160.0 * 0.25;
            } else {
                let pa = PALETTE_RGB[a];
                let pb = PALETTE_RGB[b];
                let d = ((pa[0] as f64 - pb[0] as f64).powi(2)
                    + (pa[1] as f64 - pb[1] as f64).powi(2)
                    + (pa[2] as f64 - pb[2] as f64).powi(2))
                .sqrt();
                contrast[a][b] = if d < 1.0 { 0.0 } else { (20.0 + d.min(120.0)) * 0.25 };
            }
        }
    }

    let mut spans = ScanSpans::new(h);
    let mut prior = vec![EMPTY_COLOR as u8; n];
    let mut front = vec![-1i16; n];
    let mut stamp = vec![0i32; n];
    let mut gain_buf = vec![0.0f64; n];
    let mut left_e = vec![0.0f64; n];
    let mut right_e = vec![0.0f64; n];
    let mut up_e = vec![0.0f64; n];
    let mut down_e = vec![0.0f64; n];
    let mut token = 0i32;

    let mut prior_stamp = vec![0i32; n];
    let mut prior_tok = 0i32;

    let start_idx = if has_locked_bg { 1 } else { 0 };

    for _pass in 0..passes {
        front.fill(-1);
        let mut drop_flags = vec![false; steps.len()];
        let inv_u = 1.0 / canvas.unit;

        // 预计算每层在本 pass 的静态跨度（避免内层 O(N^2) 重复 rasterize）
        let mut cached_spans: Vec<ScanSpans> = vec![ScanSpans::new(h); steps.len()];
        let mut cached_bbox: Vec<[usize; 4]> = vec![[0, 0, 0, 0]; steps.len()];
        for (k_idx, st) in steps.iter().enumerate() {
            cached_spans[k_idx].compute(st, w, h, canvas.unit);
            if st.full_bg {
                cached_bbox[k_idx] = [0, 0, w, h];
            } else {
                let rad_px = (0.5 * st.w.hypot(st.h) * inv_u).ceil() as usize + 2;
                let cx_g = (st.cx * inv_u) as usize;
                cached_bbox[k_idx] = [
                    cx_g.saturating_sub(rad_px),
                    cached_spans[k_idx].lo,
                    (cx_g + rad_px).min(w),
                    cached_spans[k_idx].hi,
                ];
            }
        }

        for j in (start_idx..steps.len()).rev() {
            let cur = steps[j];
            if cur.full_bg {
                continue;
            }
            let [bx0, by0, bx1, by1] = cached_bbox[j];
            let pad_y0 = by0.saturating_sub(12);
            let pad_y1 = (by1 + 12).min(h);
            let pad_x0 = bx0.saturating_sub(10);
            let pad_x1 = (bx1 + 10).min(w);
            if pad_y1 <= pad_y0 || pad_x1 <= pad_x0 {
                continue;
            }
            if cur.protected {
                let fk = cur.k as i16;
                cached_spans[j].for_each_row(|y, l, r| {
                    let row = y * w;
                    for x in l..r {
                        front[row + x] = fk;
                    }
                });
                continue;
            }

            // 逆序回溯 layers[0..j] 快速还原未锁定像素的 prior，一旦 bbox 全填满即刻早停
            prior_tok += 1;
            let ptok = prior_tok;
            let mut unset = 0usize;
            for y in pad_y0..pad_y1 {
                let row = y * w;
                for x in pad_x0..pad_x1 {
                    let i = row + x;
                    if front[i] < 0 {
                        prior[i] = EMPTY_COLOR as u8;
                        unset += 1;
                    }
                }
            }
            if unset > 0 {
                for k_idx in (0..j).rev() {
                    if unset == 0 {
                        break;
                    }
                    let prev = &steps[k_idx];
                    let [px0, py0, px1, py1] = cached_bbox[k_idx];
                    if px1 <= pad_x0 || px0 >= pad_x1 || py1 <= pad_y0 || py0 >= pad_y1 {
                        continue;
                    }
                    let pk = prev.k as u8;
                    if prev.full_bg {
                        for y in pad_y0..pad_y1 {
                            let row = y * w;
                            for x in pad_x0..pad_x1 {
                                let i = row + x;
                                if front[i] < 0 && prior_stamp[i] != ptok {
                                    prior_stamp[i] = ptok;
                                    prior[i] = pk;
                                }
                            }
                        }
                        break;
                    }
                    cached_spans[k_idx].for_each_row(|y, l, r| {
                        if y < pad_y0 || y >= pad_y1 || unset == 0 {
                            return;
                        }
                        let cl = l.max(pad_x0);
                        let cr = r.min(pad_x1);
                        if cr > cl {
                            let row = y * w;
                            for x in cl..cr {
                                let i = row + x;
                                if front[i] < 0 && prior_stamp[i] != ptok {
                                    prior_stamp[i] = ptok;
                                    prior[i] = pk;
                                    unset -= 1;
                                }
                            }
                        }
                    });
                }
            }

            // 评估含 MRF 边缘光滑屏障惩罚的候选得分
            let mut eval_mrf = |cand: &SmoothStep| -> f64 {
                token += 1;
                let tok = token;
                let ink = cand.k;
                spans.compute(cand, w, h, canvas.unit);
                let mut score = 0.0f64;

                let prepare_px = |i: usize,
                                  tok: i32,
                                  stamp: &mut [i32],
                                  gain_buf: &mut [f64],
                                  left_e: &mut [f64],
                                  right_e: &mut [f64],
                                  up_e: &mut [f64],
                                  down_e: &mut [f64]| {
                    if stamp[i] == tok {
                        return;
                    }
                    stamp[i] = tok;
                    if front[i] >= 0 {
                        gain_buf[i] = 0.0;
                        left_e[i] = 0.0;
                        right_e[i] = 0.0;
                        up_e[i] = 0.0;
                        down_e[i] = 0.0;
                        return;
                    }
                    let bef = prior[i] as usize;
                    let c_old_bef = if bef == EMPTY_COLOR {
                        canvas.base_loss[i]
                    } else {
                        canvas.loss[bef][i]
                    };
                    let mut v = c_old_bef - canvas.loss[ink][i];
                    let x = i % w;
                    let y = i / w;
                    let mut edge_fn = |j: usize, wt: f64| -> f64 {
                        if wt == 0.0 {
                            return 0.0;
                        }
                        let fj = front[j];
                        if fj >= 0 {
                            let fju = fj as usize;
                            v += wt * (contrast[bef][fju] - contrast[ink][fju]);
                            return 0.0;
                        }
                        let q = prior[j] as usize;
                        let half = 0.5 * contrast[bef][q];
                        v += wt * half;
                        wt * (half - contrast[ink][q])
                    };
                    left_e[i] = if x > 0 { edge_fn(i - 1, barrier_x[i]) } else { 0.0 };
                    right_e[i] = if x + 1 < w { edge_fn(i + 1, barrier_x[i + 1]) } else { 0.0 };
                    up_e[i] = if y > 0 { edge_fn(i - w, barrier_y[i]) } else { 0.0 };
                    down_e[i] = if y + 1 < h { edge_fn(i + w, barrier_y[i + w]) } else { 0.0 };
                    gain_buf[i] = v;
                };

                if !spans.is_multi {
                    for y in spans.lo..spans.hi {
                        let l = spans.l[y] as usize;
                        let r = spans.r[y] as usize;
                        if r <= l {
                            continue;
                        }
                        let row = y * w;
                        for x in l..r {
                            let i = row + x;
                            prepare_px(
                                i, tok, &mut stamp, &mut gain_buf, &mut left_e, &mut right_e,
                                &mut up_e, &mut down_e,
                            );
                            score += gain_buf[i];
                        }
                        score += left_e[row + l] + right_e[row + r - 1];
                        let (pl, pr) = if y > spans.lo {
                            (spans.l[y - 1] as usize, spans.r[y - 1] as usize)
                        } else {
                            (0, 0)
                        };
                        if pr <= pl {
                            for x in l..r {
                                score += up_e[row + x];
                            }
                        } else {
                            for x in l..r.min(pl) {
                                score += up_e[row + x];
                            }
                            for x in l.max(pr)..r {
                                score += up_e[row + x];
                            }
                        }
                        let (nl, nr) = if y + 1 < spans.hi {
                            (spans.l[y + 1] as usize, spans.r[y + 1] as usize)
                        } else {
                            (0, 0)
                        };
                        if nr <= nl {
                            for x in l..r {
                                score += down_e[row + x];
                            }
                        } else {
                            for x in l..r.min(nl) {
                                score += down_e[row + x];
                            }
                            for x in l.max(nr)..r {
                                score += down_e[row + x];
                            }
                        }
                    }
                } else {
                    spans.for_each_row(|y, l, r| {
                        let row = y * w;
                        for x in l..r {
                            let i = row + x;
                            prepare_px(
                                i, tok, &mut stamp, &mut gain_buf, &mut left_e, &mut right_e,
                                &mut up_e, &mut down_e,
                            );
                            score += gain_buf[i] + 0.25 * (up_e[i] + down_e[i]);
                        }
                        score += left_e[row + l] + right_e[row + r - 1];
                    });
                }
                score
            };

            let mut best = cur;
            let mut best_sc = eval_mrf(&best);

            for &d in &[8.0, 3.0, 1.0] {
                for &(dcx, dcy, dw, dh) in &[
                    (d, 0.0, 0.0, 0.0),
                    (-d, 0.0, 0.0, 0.0),
                    (0.0, d, 0.0, 0.0),
                    (0.0, -d, 0.0, 0.0),
                    (0.0, 0.0, d, 0.0),
                    (0.0, 0.0, -d, 0.0),
                    (0.0, 0.0, 0.0, d),
                    (0.0, 0.0, 0.0, -d),
                ] {
                    let mut cand = legalize_1280(
                        best.shape_id,
                        best.k,
                        best.cx + dcx,
                        best.cy + dcy,
                        best.w + dw,
                        best.h + dh,
                        best.rot,
                    );
                    cand.is_highlight = cur.is_highlight;
                    let sc = eval_mrf(&cand);
                    if sc > best_sc + 1e-3 {
                        best_sc = sc;
                        best = cand;
                    }
                }
            }
            for &dr in &[4, 1] {
                for sgn in [-1, 1] {
                    let mut cand = legalize_1280(
                        best.shape_id,
                        best.k,
                        best.cx,
                        best.cy,
                        best.w,
                        best.h,
                        best.rot + sgn * dr,
                    );
                    cand.is_highlight = cur.is_highlight;
                    let sc = eval_mrf(&cand);
                    if sc > best_sc + 1e-3 {
                        best_sc = sc;
                        best = cand;
                    }
                }
            }

            // 仅剔除完全无效/负收益的死层 (`pure_data_gain <= 10.0`)，绝不误删真实细节发丝/条纹/高亮
            spans.compute(&best, w, h, canvas.unit);
            let mut pure_data_gain = 0.0f64;
            let lk_best = &canvas.loss[best.k];
            spans.for_each_row(|y, l, r| {
                let row = y * w;
                for x in l..r {
                    let i = row + x;
                    if front[i] < 0 {
                        let bef = prior[i] as usize;
                        let c_bef = if bef == EMPTY_COLOR {
                            canvas.base_loss[i]
                        } else {
                            canvas.loss[bef][i]
                        };
                        pure_data_gain += c_bef - lk_best[i];
                    }
                }
            });

            if pure_data_gain <= 4.0 && steps.len() > 2 {
                drop_flags[j] = true;
            } else {
                best.is_highlight = cur.is_highlight;
                steps[j] = best;
                let fk = best.k as i16;
                spans.for_each_row(|y, l, r| {
                    let row = y * w;
                    for x in l..r {
                        if front[row + x] < 0 {
                            front[row + x] = fk;
                        }
                    }
                });
            }
        }

        if drop_flags.iter().any(|&f| f) {
            let mut next_steps = Vec::with_capacity(steps.len());
            for (i, st) in steps.iter().enumerate() {
                if !drop_flags[i] {
                    next_steps.push(*st);
                }
            }
            if !next_steps.is_empty() {
                *steps = next_steps;
            }
        }
    }
}

/// 统一主入口：`smooth_engine` 核心矢量分解与 MRF 光滑拟合求解器。
pub fn solve_smooth_engine(
    orig_1280: &RgbaImage,
    draft: Option<&CelDraft>,
    cfg: &SmoothEngineConfig,
    mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
) -> SmoothEngineOutput {
    let max_layers = cfg.max_layers.clamp(1, 400);
    let fg_mask_1280 = build_fg_mask_1280(orig_1280, draft, cfg.bg_mode);

    // 1. 先用原始 1280×960 进行严格五官/眼罩/闭眼门控实测，再构建混合目标图 (draft_cel + orig_1280) 挖矿 clean structure seeds
    let vis_512 = downsample_orig(orig_1280, &fg_mask_1280, STRUCT_W, STRUCT_H, cfg.bg_mode).visible;
    let st_vis = StructureInfo {
        w: STRUCT_W,
        h: STRUCT_H,
        labels: Vec::new(),
        colors: Vec::new(),
        none_label: 0,
        marks: Vec::new(),
        visible: vis_512,
    };
    let pf_res = portrait_features_1280(orig_1280, &fg_mask_1280, &st_vis, draft, max_layers);
    let verified_face_parts = pf_res.seeds;
    let verified_eye_count = pf_res.verified_eye_count;
    let verified_mouth_count = pf_res.verified_mouth_count;
    let face_box_1280 = pf_res.face_box_1280;
    let verified_eye_boxes = pf_res.verified_eye_boxes;

    let (hybrid_1280, alpha_1280) = build_hybrid_1280(orig_1280, draft, &verified_eye_boxes);
    let st = simplify_structure(&hybrid_1280, &fg_mask_1280, cfg.bg_mode);
    let (mut struct_seeds, accents_on_top) = extract_structure_seeds(&st);

    // 3. 选择拟合网格分辨率（Lean/Artisan: 512×384, Master: 640×480）
    let (gw, gh) = match cfg.preset {
        QualityPreset::Master if max_layers >= 40 => (640usize, 480usize),
        _ => (STRUCT_W, STRUCT_H),
    };
    let orig_grid = downsample_orig(orig_1280, &fg_mask_1280, gw, gh, cfg.bg_mode);
    let hybrid_grid = downsample_orig(&hybrid_1280, &fg_mask_1280, gw, gh, cfg.bg_mode);
    let draft_grid = draft.and_then(|d| {
        if d.cel_preview_rgba.width() == CANVAS_W && d.cel_preview_rgba.height() == CANVAS_H {
            Some(downsample_orig(&d.cel_preview_rgba, &fg_mask_1280, gw, gh, cfg.bg_mode))
        } else {
            None
        }
    });
    let alpha_grid = downsample_alpha(&alpha_1280, gw, gh);

    // 4. Keep 模式下计算混合目标边界主导背景色，建立Layer 0 全画布底色
    let bg_k: Option<usize> = if cfg.bg_mode == BgMode::Keep {
        let mut vote = [0usize; NUM_PALETTE];
        for y in 0..gh {
            for x in 0..gw {
                if x < 6 || y < 6 || x >= gw - 6 || y >= gh - 6 {
                    let [r, g, b] = hybrid_grid.rgb[y * gw + x];
                    vote[nearest_palette_rgb(r, g, b)] += 1;
                }
            }
        }
        Some(
            vote.iter()
                .enumerate()
                .max_by_key(|a| a.1)
                .map(|(k, _)| k)
                .unwrap_or(17),
        )
    } else {
        None
    };

    let mut canvas = SmoothCanvas::build(
        &orig_grid,
        &hybrid_grid,
        draft_grid.as_ref(),
        &alpha_grid,
        cfg.bg_mode,
        bg_k,
        face_box_1280,
        &verified_eye_boxes,
        draft,
    );
    let mut steps: Vec<SmoothStep> = Vec::with_capacity(max_layers);
    let mut spans = ScanSpans::new(gh);

    if let Some(bk) = bg_k {
        let mut bg_step = legalize_1280(
            SHAPE_RECT,
            bk,
            CANVAS_W as f64 * 0.5,
            CANVAS_H as f64 * 0.5,
            CANVAS_W as f64,
            CANVAS_H as f64,
            0,
        );
        bg_step.full_bg = true;
        steps.push(bg_step);
        canvas.owner.fill(0);
    }

    // 极端低预算 (max_layers <= 1) 快速兜底
    if steps.len() >= max_layers {
        let stickers = steps.iter().map(|s| s.to_sticker()).collect();
        return SmoothEngineOutput {
            stickers,
            protected_indices: Vec::new(),
            highlight_indices: Vec::new(),
            verified_eye_count: 0,
            verified_mouth_count: 0,
            verified_eye_boxes: Vec::new(),
        };
    }

    // 五官/高光仅作为无特权候选种子融入池中，不强行贴片、不强行加锁；预留细脊 pair_gain 雕刻槽
    let main_budget = max_layers;
    let ridge_reserve = if cfg.preset != QualityPreset::Lean
        && max_layers >= 120
        && canvas.ridge_indices.len() >= 20
    {
        20usize
    } else {
        0usize
    };
    let mut loop_cap = main_budget.saturating_sub(ridge_reserve);
    let pool_size = match cfg.preset {
        QualityPreset::Lean => 128,
        QualityPreset::Artisan => 300,
        QualityPreset::Master => 720,
    };
    let top_k_refine = match cfg.preset {
        QualityPreset::Lean => 2,
        QualityPreset::Artisan => 4,
        QualityPreset::Master => 10,
    };
    let pair_stride = match cfg.preset {
        QualityPreset::Lean => 4,
        QualityPreset::Artisan => 3,
        QualityPreset::Master => 2,
    };

    let mut rng = Lcg32::new(cfg.seed);
    let mut zero_gain_streak = 0usize;
    let mut sweep1_done = false;
    let mut sweep2_done = false;

    let mouth_box_1280 = draft
        .and_then(|d| d.face.as_ref())
        .and_then(|f| f.mouth_box)
        .map(|[x0, y0, x1, y1]| [x0 as f64, y0 as f64, x1 as f64, y1 as f64]);
    let max_ridge_rounds = if cfg.preset == QualityPreset::Master { 12usize } else { 8usize };

    for phase in 0..2 {
        if phase == 1 {
            if ridge_reserve == 0 {
                break;
            }
            if !sweep2_done && main_budget.saturating_sub(steps.len()) >= 3 {
                sweep2_done = true;
                let rem_b = main_budget - steps.len();
                let _ = macro_completeness_under_sweep(
                    &mut canvas,
                    &mut steps,
                    rem_b,
                    cfg.solver_mode,
                    face_box_1280,
                );
            }
            // 专用细脊/嘴线/小花 `pair_gain` 雕刻阶段（优先脸部/嘴/眼 ROI 占 >=50%，补齐 2–5px 细线）
            if steps.len() + 2 <= main_budget {
                let mut r_rounds = 0usize;
                while r_rounds < max_ridge_rounds && steps.len() + 2 <= main_budget {
                    r_rounds += 1;
                    let ridge_seeds = generate_ridge_pair_seeds(
                        &canvas,
                        &mut rng,
                        8,
                        &[22.0, 42.0],
                        face_box_1280,
                        &verified_eye_boxes,
                        mouth_box_1280,
                    );
                    if ridge_seeds.is_empty() {
                        break;
                    }
                    let best_ridge = ridge_seeds
                        .par_iter()
                        .filter_map(|&(sa, sb)| {
                            optimize_explicit_pair_occlude(&canvas, sa, sb, cfg.solver_mode)
                        })
                        .max_by(|a, b| a.2.total_cmp(&b.2));
                    if let Some((pa, pb, _pg)) = best_ridge.filter(|x| x.2 > 16.0) {
                        let mut sa_sp = ScanSpans::new(gh);
                        sa_sp.compute(&pa, gw, gh, canvas.unit);
                        let mut sb_sp = ScanSpans::new(gh);
                        sb_sp.compute(&pb, gw, gh, canvas.unit);
                        if canvas.exceeds_transparent_spill(&sa_sp, i32::MAX)
                            || canvas.exceeds_transparent_spill(&sb_sp, i32::MAX)
                        {
                            break;
                        }
                        canvas.apply_top_step(&pa, steps.len() as i32, &mut spans);
                        steps.push(pa);
                        canvas.apply_top_step(&pb, steps.len() as i32, &mut spans);
                        steps.push(pb);
                    } else {
                        break;
                    }
                }
            }
            loop_cap = main_budget;
            zero_gain_streak = 0;
        }
    while steps.len() < loop_cap {
        let total_err: f64 = canvas.err.iter().sum();
        if total_err <= 80.0 {
            break;
        }

        // 在预算 ~55% 与 ~82% 执行非破坏性大块完整度清扫（严格走 under/refine_under）
        let progress_frac = steps.len() as f64 / main_budget.max(1) as f64;
        if !sweep1_done && progress_frac >= 0.55 && loop_cap.saturating_sub(steps.len()) >= 3 {
            sweep1_done = true;
            let rem_b = loop_cap - steps.len();
            let added = macro_completeness_under_sweep(
                &mut canvas,
                &mut steps,
                rem_b,
                cfg.solver_mode,
                face_box_1280,
            );
            if added > 0 {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(steps.len(), max_layers);
                }
                continue;
            }
        }
        if !sweep2_done && progress_frac >= 0.82 && loop_cap.saturating_sub(steps.len()) >= 2 {
            sweep2_done = true;
            let rem_b = loop_cap - steps.len();
            let added = macro_completeness_under_sweep(
                &mut canvas,
                &mut steps,
                rem_b,
                cfg.solver_mode,
                face_box_1280,
            );
            if added > 0 {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(steps.len(), max_layers);
                }
                continue;
            }
        }

        // 第一层非背景尝试所有 PCA 主体大轮廓 & anchor 种子，快速稳定大色块结构
        if steps.len() == bg_k.is_some() as usize && !struct_seeds.is_empty() {
            let first_pool: Vec<SmoothStep> = struct_seeds.iter().take(pool_size).copied().collect();
            let mut scored_init: Vec<(f64, SmoothStep)> = first_pool
                .par_iter()
                .map(|&cand| {
                    let mut sp = ScanSpans::new(gh);
                    sp.compute(&cand, gw, gh, canvas.unit);
                    let (bk, raw) = canvas.eval_best_color(&sp);
                    let mut c = cand;
                    c.k = bk;
                    (raw * shape_mode_bias(c.shape_id, cfg.solver_mode), c)
                })
                .collect();
            scored_init.sort_by(|a, b| b.0.total_cmp(&a.0));
            if let Some((_, best0)) = scored_init.first().copied() {
                let (refined0, raw0, _) =
                    refine_top_candidate(&canvas, best0, cfg.solver_mode, face_box_1280, true);
                if raw0 > 120.0 {
                    canvas.apply_top_step(&refined0, steps.len() as i32, &mut spans);
                    steps.push(refined0);
                    continue;
                }
            }
        }

        let step_num = steps.len();
        let pool = generate_candidate_pool(
            &canvas,
            &struct_seeds,
            &verified_face_parts,
            face_box_1280,
            step_num,
            &mut rng,
            cfg.solver_mode,
            pool_size,
        );
        if pool.is_empty() {
            break;
        }

        // Rayon 并行 O(H) 扫描线评分
        let mut scored: Vec<(f64, f64, SmoothStep)> = pool
            .par_iter()
            .map(|&cand| {
                let mut sp = ScanSpans::new(gh);
                sp.compute(&cand, gw, gh, canvas.unit);
                let (bk, raw) = if cand.is_highlight {
                    (cand.k, canvas.eval_color(&sp, cand.k))
                } else {
                    canvas.eval_best_color(&sp)
                };
                let mut c = cand;
                c.k = bk;
                let weighted = raw * shape_mode_bias(c.shape_id, cfg.solver_mode);
                (weighted, raw, c)
            })
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        // 真实 `under(pool)` 探测：在未收缩候选 + 轮转结构种子上并行求最佳底层插层位，并在 refine_under 中重选最优底色
        let min_u_pos = if bg_k.is_some() { 1 } else { 0 };
        let under_win_opt: Option<(usize, SmoothStep, f64, f64)> = if steps.len() >= 2 {
            let mut unshrunk_cands: Vec<SmoothStep> =
                scored.iter().take(top_k_refine).map(|x| x.2).collect();
            if !struct_seeds.is_empty() {
                let slen = struct_seeds.len();
                let rot_off = (step_num * 5) % slen;
                let take_s = top_k_refine.min(slen);
                for idx_s in 0..take_s {
                    let mut sc = struct_seeds[(rot_off + idx_s) % slen];
                    let gx = (sc.cx / canvas.unit).clamp(0.0, (gw - 1) as f64) as usize;
                    let gy = (sc.cy / canvas.unit).clamp(0.0, (gh - 1) as f64) as usize;
                    let lbl = canvas.orig_labels[gy * gw + gx] as usize;
                    unshrunk_cands.push(sc);
                    if lbl < NUM_PALETTE && lbl != sc.k {
                        sc.k = lbl;
                        unshrunk_cands.push(sc);
                    }
                }
            }
            let under_evals: Vec<(usize, SmoothStep, f64)> = unshrunk_cands
                .par_iter()
                .filter_map(|&cand| {
                    let mut sp = ScanSpans::new(gh);
                    let (pos, ug) =
                        canvas.eval_under_best_pos(&cand, steps.len(), min_u_pos, &mut sp);
                    let bias = shape_mode_bias(cand.shape_id, cfg.solver_mode);
                    if pos >= min_u_pos && pos < steps.len() && ug * bias > 25.0 {
                        Some((pos, cand, ug * bias))
                    } else {
                        None
                    }
                })
                .collect();
            under_evals
                .into_iter()
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(u_pos, u_cand, _)| {
                    let (u_step, u_raw_gain, u_weighted) =
                        canvas.refine_under(u_cand, u_pos, cfg.solver_mode, &mut spans);
                    (u_pos, u_step, u_raw_gain, u_weighted)
                })
        } else {
            None
        };

        // Top-K 并行多起点精修 + exact 抛光
        let top_cands: Vec<SmoothStep> = scored
            .iter()
            .take(top_k_refine)
            .map(|x| x.2)
            .collect();
        let refined_list: Vec<(SmoothStep, f64, f64)> = top_cands
            .par_iter()
            .map(|&cand| refine_top_candidate(&canvas, cand, cfg.solver_mode, face_box_1280, false))
            .collect();

        let best_refined = refined_list
            .iter()
            .copied()
            .max_by(|a, b| a.2.total_cmp(&b.2));

        let (best_step, best_raw, best_weighted) = match best_refined {
            Some(v) => v,
            None => break,
        };

        let chosen_under = under_win_opt.filter(|&(_, _, u_raw, u_w)| {
            u_raw > 20.0 && u_w > best_weighted * 0.94
        });

        let best_overall_gain = chosen_under
            .map(|x| x.2.max(best_raw))
            .unwrap_or(best_raw);
        if best_overall_gain <= 14.0 {
            zero_gain_streak += 1;
            if zero_gain_streak >= LINE_MIN_STEP {
                break;
            }
            continue;
        }
        zero_gain_streak = 0;

        if let Some((u_pos, u_step, _, _)) = chosen_under {
            canvas.insert_under(&u_step, u_pos, &mut spans);
            steps.insert(u_pos, u_step);
        } else if loop_cap - steps.len() >= 2
            && steps.len() >= 4
            && (steps.len() % pair_stride == 0)
        {
            // 周期性在 Top-4 候选上尝试 `pair_gain(a, b)` 双层遮挡反切（确保 2 层总收益 >= 1.25× 单层，绝不在主块未铺完前抢占预算）
            let mut best_pair: Option<(SmoothStep, SmoothStep, f64)> = None;
            for &(ca, _, _) in refined_list.iter().take(4) {
                if let Some((pa, pb, pg)) = optimize_pair_occlude(&canvas, ca, cfg.solver_mode) {
                    if best_pair.as_ref().map_or(true, |bp| pg > bp.2) {
                        best_pair = Some((pa, pb, pg));
                    }
                }
            }
            if let Some((pa, pb, _pair_g)) = best_pair.filter(|x| x.2 > best_raw * 1.25) {
                canvas.apply_top_step(&pa, steps.len() as i32, &mut spans);
                steps.push(pa);
                canvas.apply_top_step(&pb, steps.len() as i32, &mut spans);
                steps.push(pb);
            } else {
                canvas.apply_top_step(&best_step, steps.len() as i32, &mut spans);
                steps.push(best_step);
            }
        } else {
            canvas.apply_top_step(&best_step, steps.len() as i32, &mut spans);
            steps.push(best_step);
        }

        if struct_seeds.len() > 24 && steps.len() % 12 == 0 {
            let (lcx, lcy) = (best_step.cx, best_step.cy);
            struct_seeds.retain(|s| (s.cx - lcx).hypot(s.cy - lcy) > 8.0 || rng.next_f64() < 0.5);
        }

        if let Some(cb) = on_progress.as_deref_mut() {
            if steps.len() % 8 == 0 || steps.len() >= main_budget {
                cb(steps.len(), max_layers);
            }
        }
    }
    }

    // 5. 追加孤立小暗点 accents_on_top（仅当净收益 > 0）
    for acc in accents_on_top {
        if steps.len() >= main_budget {
            break;
        }
        spans.compute(&acc, gw, gh, canvas.unit);
        let g = canvas.eval_color(&spans, acc.k);
        if g > 45.0 {
            canvas.apply_top_step(&acc, steps.len() as i32, &mut spans);
            steps.push(acc);
        }
    }

    // 6. tidy_contours MRF 光滑精修 + 死层清理后自动补足细节预算 (Post-Tidy Refill)
    if cfg.allow_polish && steps.len() > 3 {
        let passes = match cfg.preset {
            QualityPreset::Lean => 1,
            QualityPreset::Artisan => 3,
            QualityPreset::Master => 4,
        };
        tidy_contours(&hybrid_grid, &canvas, &mut steps, passes, bg_k.is_some());

        // 若 tidy_contours 清理掉冗余层后仍有充足空余预算且残差未收敛，在 Artisan/Master 下执行回填精修 + 1 轮轻抛光
        if cfg.preset != QualityPreset::Lean && steps.len() + 4 <= main_budget {
            canvas.rebuild_from_steps(&steps, bg_k, &mut spans);
            let rem_refill = main_budget.saturating_sub(steps.len());
            let _ = macro_completeness_under_sweep(
                &mut canvas,
                &mut steps,
                rem_refill,
                cfg.solver_mode,
                face_box_1280,
            );
            let mut refill_streak = 0usize;
            while steps.len() < main_budget {
                let total_err: f64 = canvas.err.iter().sum();
                if total_err <= 80.0 {
                    break;
                }
                let r_pool = generate_candidate_pool(
                    &canvas,
                    &struct_seeds,
                    &verified_face_parts,
                    face_box_1280,
                    steps.len(),
                    &mut rng,
                    cfg.solver_mode,
                    pool_size / 2,
                );
                if r_pool.is_empty() {
                    break;
                }
                let mut r_scored: Vec<(f64, SmoothStep)> = r_pool
                    .par_iter()
                    .map(|&cand| {
                        let mut sp = ScanSpans::new(gh);
                        sp.compute(&cand, gw, gh, canvas.unit);
                        let (bk, raw) = if cand.is_highlight {
                            (cand.k, canvas.eval_color(&sp, cand.k))
                        } else {
                            canvas.eval_best_color(&sp)
                        };
                        let mut c = cand;
                        c.k = bk;
                        (raw * shape_mode_bias(c.shape_id, cfg.solver_mode), c)
                    })
                    .collect();
                r_scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                let r_top: Vec<SmoothStep> = r_scored.into_iter().take(top_k_refine / 2 + 1).map(|x| x.1).collect();
                let r_best = r_top
                    .par_iter()
                    .map(|&cand| refine_top_candidate(&canvas, cand, cfg.solver_mode, face_box_1280, false))
                    .max_by(|a, b| a.2.total_cmp(&b.2));
                if let Some((rs, raw, weighted)) = r_best {
                    if raw <= 14.0 {
                        refill_streak += 1;
                        if refill_streak >= 2 {
                            break;
                        }
                        continue;
                    }
                    refill_streak = 0;
                    let (u_pos, u_gain) =
                        canvas.eval_under_best_pos(&rs, steps.len(), if bg_k.is_some() { 1 } else { 0 }, &mut spans);
                    if u_pos >= (bg_k.is_some() as usize) && u_pos < steps.len() && u_gain * shape_mode_bias(rs.shape_id, cfg.solver_mode) > weighted * 0.94 {
                        let (us, ug_raw, ug_w) = canvas.refine_under(rs, u_pos, cfg.solver_mode, &mut spans);
                        if ug_raw > 20.0 && ug_w > weighted * 0.96 {
                            canvas.insert_under(&us, u_pos, &mut spans);
                            steps.insert(u_pos, us);
                            continue;
                        }
                    }
                    canvas.apply_top_step(&rs, steps.len() as i32, &mut spans);
                    steps.push(rs);
                } else {
                    break;
                }
            }
            tidy_contours(&hybrid_grid, &canvas, &mut steps, 1, bg_k.is_some());
        }
    }

    // 7. 终极硬预算护栏 + 仅标记通过全局竞标的实测高光索引（无强制锁定 protected_indices）
    if steps.len() > max_layers {
        steps.truncate(max_layers);
    }
    if steps.is_empty() {
        steps.push(legalize_1280(
            SHAPE_RECT,
            17,
            CANVAS_W as f64 * 0.5,
            CANVAS_H as f64 * 0.5,
            64.0,
            64.0,
            0,
        ));
    }

    let mut highlight_indices = Vec::new();
    let mut stickers = Vec::with_capacity(steps.len());
    for (idx, s) in steps.iter().enumerate() {
        let in_ver_eye = verified_eye_count > 0
            && !s.full_bg
            && s.k == 17
            && s.w <= 36.0
            && s.h <= 36.0
            && verified_eye_boxes
                .iter()
                .any(|&[x0, y0, x1, y1]| s.cx >= x0 && s.cx <= x1 && s.cy >= y0 && s.cy <= y1);
        if s.is_highlight || in_ver_eye {
            highlight_indices.push(idx);
        }
        stickers.push(s.to_sticker());
    }

    SmoothEngineOutput {
        stickers,
        protected_indices: Vec::new(),
        highlight_indices,
        verified_eye_count,
        verified_mouth_count,
        verified_eye_boxes,
    }
}

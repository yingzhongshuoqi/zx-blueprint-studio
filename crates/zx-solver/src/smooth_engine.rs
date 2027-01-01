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
    shape_verts, ColorSlot, Sticker, CANVAS_H, CANVAS_W, MIN_SIZE, PALETTE_IDS, PALETTE_RGB,
    SAFETY_MARGIN, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT,
    SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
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
#[derive(Debug, Clone, Default)]
pub struct SmoothEngineOutput {
    pub stickers: Vec<Sticker>,
    pub protected_indices: Vec<usize>,
    pub highlight_indices: Vec<usize>,
    pub outline_indices: Vec<usize>,
    pub face_base_indices: Vec<usize>,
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
    is_outline_base: bool,
    is_face_base: bool,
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
        is_outline_base: false,
        is_face_base: false,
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

    /// 计算 `step` 在工作网格 `(grid_w, grid_h, unit)`（原点 `(0, 0)`）下的精确像素扫描线。
    #[allow(dead_code)]
    fn compute(&mut self, step: &SmoothStep, grid_w: usize, grid_h: usize, unit: f64) {
        self.compute_at(step, grid_w, grid_h, unit, 0.0, 0.0);
    }

    /// 计算 `step` 在局部/全局工作网格 `(grid_w, grid_h, unit, ox, oy)` 下的精确像素扫描线。
    fn compute_at(
        &mut self,
        step: &SmoothStep,
        grid_w: usize,
        grid_h: usize,
        unit: f64,
        ox: f64,
        oy: f64,
    ) {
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
        let cx = (step.cx - ox) * inv_u;
        let cy = (step.cy - oy) * inv_u;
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
    if local_orig_grad >= 16.0 || diff_sum >= 24.0 {
        let raw_orig_k = nearest_palette_raw_rgb(ro, go, bo);
        let draft_k = nearest_palette_raw_rgb(rd, gd, bd);
        let is_skin_slot = draft
            .label_map
            .get(fi)
            .and_then(|&rid| if rid >= 0 { draft.regions.get(rid as usize) } else { None })
            .map_or(false, |r| {
                matches!(
                    r.slot,
                    zx_core::palette::ColorSlot::Skin | zx_core::palette::ColorSlot::SkinShadow
                )
            });

        // Case A: 2px 抗锯齿过渡杂色精准去边（1 玫红 / 5 灰绿 / 8 草绿 / 9 墨绿 / 10 碧青）
        if local_orig_grad > 22.0
            && !is_thin_ridge
            && raw_orig_k != draft_k
            && matches!(raw_orig_k, 1 | 5 | 8 | 9 | 10)
        {
            return (0.88, [ro, go, bo], [rd, gd, bd]);
        }

        // Case B: 非皮肤高梯度抗锯齿过渡带上的 18 烟灰 / 5 灰绿碎斑向干净 Cel 主色融合
        if !is_skin_slot
            && local_orig_grad >= 16.0
            && !is_thin_ridge
            && matches!(raw_orig_k, 18 | 5)
            && !matches!(draft_k, 18 | 5)
        {
            return (0.50, [ro, go, bo], [rd, gd, bd]);
        }

        // Case C: 外科级对比度抬升（仅修复原图塌缩但色稿清晰保留的眼罩折痕 / 紫弧 / 夜空）
        let orig_lum = 0.299 * ro + 0.587 * go + 0.114 * bo;
        let c1_dark_fold = raw_orig_k == 19 && draft_k == 18 && orig_lum >= 44.0;
        let c2_violet_arc = !in_face
            && matches!(raw_orig_k, 18 | 11)
            && matches!(draft_k, 1 | 11)
            && draft_k != raw_orig_k
            && (bo > go + 6.0 || ro > go + 10.0);
        let c3_navy_sky = local_orig_grad >= 20.0
            && raw_orig_k == 19
            && draft_k == 11
            && bo > ro + 10.0;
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

    // R3.2 均质肤色柔和融合：对位于 eye_boxes/mouth_box 之外且非线稿的 Skin/SkinShadow 像素，
    // 提高 Cel 引导融合权重 (alpha_d = 0.30..0.42)，消减纯实色边界碎斑与阶梯噪点
    if !in_eye && !in_mouth && !is_thin_ridge && draft.lineart_mask.get(fi).copied().unwrap_or(0) <= 128 {
        if let Some(reg) = draft
            .label_map
            .get(fi)
            .and_then(|&rid| if rid >= 0 { draft.regions.get(rid as usize) } else { None })
        {
            if matches!(
                reg.slot,
                zx_core::palette::ColorSlot::Skin | zx_core::palette::ColorSlot::SkinShadow
            ) && reg.area >= 120
            {
                let skin_alpha = if local_orig_grad <= 16.0 { 0.38 } else { 0.32 };
                return (skin_alpha, [ro, go, bo], [rd, gd, bd]);
            }
        }
    }

    // 纯色平坦区若与色稿主色不一致（如深藏蓝背景椭圆/深色礼帽被色稿合并为藏蓝），保持 100% 原图忠实度
    if local_orig_grad <= 16.0
        && nearest_palette_raw_rgb(ro, go, bo) != nearest_palette_raw_rgb(rd, gd, bd)
    {
        return (0.0, [ro, go, bo], [rd, gd, bd]);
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
    from_authority: bool,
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

    // 1. 首先接入 CelDraft (hrnet_onnx / MS-1 多尺度权威五官) 定位的双眼作为最高优先引导候选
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
                if lw > 6.0 && lh > 4.0 && rw > 6.0 && rh > 4.0 && lh / lw >= 0.16 && rh / rw >= 0.16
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
                        from_authority: true,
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
                from_authority: false,
            };
            if let Some(pos) = pairs.iter().position(|p| {
                (p.left.cx - a.cx).hypot(p.left.cy - a.cy) < 12.0
                    && (p.right.cx - b.cx).hypot(p.right.cy - b.cy) < 12.0
            }) {
                // 绝不用纯聚类候选覆盖来自 hrnet_onnx / MS-1 的权威定位框，仅作为补充候补
                if !pairs[pos].from_authority {
                    let old_area = pairs[pos].left.w * pairs[pos].left.h
                        + pairs[pos].right.w * pairs[pos].right.h;
                    let new_area = a.w * a.h + b.w * b.h;
                    if new_area < old_area * 0.85 {
                        pairs[pos] = new_pair;
                    }
                }
            } else {
                pairs.push(new_pair);
            }
        }
    }
    pairs
}

/// 在全分辨率 `1280×960` 原图上验证单只眼睛是否真正睁开且含虹膜/眼白/瞳孔（严格拦截眼罩与 `><` 闭眼）。
/// 返回 `(quality, steps, carve_pairs)`。仅当 `quality >= 2` 才允许写入图元！
fn verify_and_build_eye_parts(
    orig: &RgbaImage,
    fg_mask_1280: &[u8],
    cx_1280: f64,
    cy_1280: f64,
    w_1280: f64,
    h_1280: f64,
    eye_tilt_deg: f64,
    from_authority: bool,
) -> (u8, Vec<SmoothStep>, Vec<(SmoothStep, SmoothStep)>) {
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let raw = orig.as_raw();

    let pad_x = if from_authority {
        (w_1280 * 0.65).clamp(18.0, 52.0)
    } else {
        (w_1280 * 0.80).clamp(22.0, 64.0)
    };
    let pad_y = if from_authority {
        (h_1280 * 0.62).clamp(16.0, 48.0)
    } else {
        (h_1280 * 0.72).clamp(18.0, 58.0)
    };
    let x0 = (cx_1280 - pad_x).floor().max(0.0) as usize;
    let x1 = ((cx_1280 + pad_x).ceil() as usize).min(cw);
    let y0 = (cy_1280 - pad_y).floor().max(0.0) as usize;
    let y1 = ((cy_1280 + pad_y).ceil() as usize).min(ch);
    if x1 <= x0 + 14 || y1 <= y0 + 10 {
        return (0, Vec::new(), Vec::new());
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
    let mut band_dark_cnt = 0usize;
    let mut band_tot_cnt = 0usize;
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

            // 眼中心水平带内暗像素统计（完全排除上方白发对眼罩检测的干扰）
            if (fy - cy_1280).abs() <= (h_1280 * 0.34).max(8.0) {
                band_tot_cnt += 1;
                if lum < 82.0 && chroma < 28.0 {
                    band_dark_cnt += 1;
                }
            }
            if (fx - cx_1280).abs() > w_1280 * 0.44 && (fy - cy_1280).abs() <= h_1280 * 0.35 {
                flank_total_cnt += 1;
                if lum < 82.0 && chroma < 28.0 {
                    flank_dark_cnt += 1;
                }
            }
            let in_eye_core = ((fx - cx_1280) / (w_1280 * 0.54).max(11.0)).powi(2)
                + ((fy - cy_1280) / (h_1280 * 0.46).max(9.0)).powi(2)
                <= 1.0;

            let is_warm_for_sclera = r > g + 8.0 && r > b + 14.0;
            let is_pale_skin_for_iris = lum >= 198.0 && r > g + 6.0 && r > b + 12.0;

            // 真实眼白判定：兼容动漫微青灰/淡蓝阴影眼白（同时屏蔽暖浅桃肤）
            let (sc_lum_min, sc_chroma_max, sc_rb_max) = if from_authority {
                (182.0, 34.0, 28.0)
            } else {
                (204.0, 26.0, 20.0)
            };
            if in_eye_core
                && lum >= sc_lum_min
                && chroma <= sc_chroma_max
                && (r - b).abs() <= sc_rb_max
                && !is_warm_for_sclera
            {
                sclera_pts.push((fx, fy));
            }
            // 瞳孔/睫毛极暗核（计入内部连续暗核宽度以区分 >< 细斜线）
            if lum <= 68.0 {
                dark_pts.push((fx, fy));
            }
            let in_inner_dark = !is_warm_skin_rgb(r, g, b)
                && lum <= if from_authority { 105.0 } else { 96.0 }
                && ((fx - cx_1280) / (w_1280 * 0.45).max(10.0)).powi(2)
                    + ((fy - cy_1280) / (h_1280 * 0.44).max(9.0)).powi(2)
                    <= 1.0;
            if in_inner_dark {
                cur_dark_contig += 1;
                if cur_dark_contig > row_max_contig_dark[py - y0] {
                    row_max_contig_dark[py - y0] = cur_dark_contig;
                }
            } else {
                cur_dark_contig = 0;
            }
            // 虹膜有色区域（允许真实棕色/琥珀/红色/深蓝虹膜，仅排除高亮浅肤）
            let mut is_iris_px = false;
            if !is_warm_skin_rgb(r, g, b)
                && !is_pale_skin_for_iris
                && lum < 208.0
                && (chroma >= 16.0 || lum <= 135.0)
            {
                if in_top_band {
                    top_band_iris_cnt += 1;
                }
                let dx_n = (fx - cx_1280) / (w_1280 * 0.50).max(12.0);
                let dy_n = (fy - cy_1280) / (h_1280 * 0.48).max(10.0);
                if dx_n * dx_n + dy_n * dy_n <= 1.08 {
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

    if total_cnt < 80 {
        return (0, Vec::new(), Vec::new());
    }

    // 1. 眼罩门控（五条悟 gojo_blindfold）：眼中心水平带或两翼横向贯穿暗带，无条件 0 票拒收（取消上方白发误充 sclera 豁免）
    if (band_tot_cnt >= 24 && band_dark_cnt * 100 >= band_tot_cnt * 42)
        || (flank_total_cnt >= 24 && flank_dark_cnt * 100 >= flank_total_cnt * 48)
    {
        return (0, Vec::new(), Vec::new());
    }
    // 校验眼下方存在真实暖肤像素（进一步拦截纯暗带/头发剪影假眼）
    let mut bottom_skin = 0usize;
    let bsy0 = (cy_1280 + h_1280 * 0.25).floor().clamp(0.0, ch as f64) as usize;
    let bsy1 = (cy_1280 + h_1280 * 1.15 + 14.0).ceil().clamp(0.0, ch as f64) as usize;
    let bsx0 = (cx_1280 - w_1280 * 0.55).floor().clamp(0.0, cw as f64) as usize;
    let bsx1 = (cx_1280 + w_1280 * 0.55).ceil().clamp(0.0, cw as f64) as usize;
    for py in bsy0..bsy1 {
        for px in bsx0..bsx1 {
            let idx = py * cw + px;
            if fg_mask_1280[idx] < 128 {
                continue;
            }
            let o = idx * 4;
            if is_warm_skin_rgb(raw[o] as f64, raw[o + 1] as f64, raw[o + 2] as f64) {
                bottom_skin += 1;
            }
        }
    }
    if bottom_skin < 10 {
        return (0, Vec::new(), Vec::new());
    }

    // 2. 闭眼 / `><` 线型眼与发丝漏入拦截：小脸/权威框自适应收缩连续像素行数门槛，但绝不放行细线闭眼
    let min_contig_iris = if from_authority {
        ((w_1280 * 0.18).round() as usize).clamp(4, 10)
    } else {
        10
    };
    let min_contig_dark = if from_authority {
        ((w_1280 * 0.14).round() as usize).clamp(3, 7)
    } else {
        7
    };
    let thick_iris_rows = row_max_contig_iris
        .iter()
        .filter(|&&c| c >= min_contig_iris)
        .count();
    let thick_dark_rows = row_max_contig_dark
        .iter()
        .filter(|&&c| c >= min_contig_dark)
        .count();
    let min_iris_rows = if from_authority {
        ((h_1280 * 0.14).round() as usize).clamp(2, 5)
    } else {
        5
    };
    let min_dark_rows = if from_authority { 2 } else { 3 };
    let min_sclera = if from_authority { 14 } else { 32 };
    let min_iris = if from_authority { 28 } else { 68 };
    let top_hair_leak =
        !from_authority && top_band_tot_cnt >= 20 && top_band_iris_cnt * 100 >= top_band_tot_cnt * 86;
    if sclera_pts.len() < min_sclera
        || iris_pts.len() < min_iris
        || thick_iris_rows < min_iris_rows
        || thick_dark_rows < min_dark_rows
        || top_hair_leak
    {
        return (0, Vec::new(), Vec::new());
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
    let min_sc_aspect = if from_authority { 0.18 } else { 0.24 };
    if sc_w < 7.0 || sc_h < 5.0 || (sc_h / sc_w) < min_sc_aspect {
        return (0, Vec::new(), Vec::new());
    }

    // 计算虹膜重心与尺寸：若有足够多彩色虹膜像素 (chroma >= 24, lum >= 42)，优先仅用彩瞳定位中心，防止粗黑上睫毛拖拽偏心
    let vivid_iris: Vec<(f64, f64, f64, f64, f64)> = iris_pts
        .iter()
        .copied()
        .filter(|&(_, _, r, g, b)| {
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            (mx - mn) >= 24.0 && lum >= 42.0
        })
        .collect();
    let geom_iris: &[(f64, f64, f64, f64, f64)] = if vivid_iris.len() >= 24 {
        &vivid_iris
    } else {
        &iris_pts
    };

    let mut ix_sum = 0.0;
    let mut iy_sum = 0.0;
    let mut ir_sum = 0.0;
    let mut ig_sum = 0.0;
    let mut ib_sum = 0.0;
    let mut inner_iris_lums = Vec::with_capacity(iris_pts.len());
    for &(x, y, r, g, b) in geom_iris {
        ix_sum += x;
        iy_sum += y;
        ir_sum += r;
        ig_sum += g;
        ib_sum += b;
    }
    // 仅统计距明亮像素 (lum >= 210) >= 2px 的纯内部虹膜像素计算明暗离散度，彻底排除靠边缘混色导致的伪纹理
    for &(x, y, r, g, b) in &iris_pts {
        let px_i = (x.floor() as isize).clamp(0, cw as isize - 1);
        let py_i = (y.floor() as isize).clamp(0, ch as isize - 1);
        let mut near_bright = false;
        'bright_chk: for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let nx = (px_i + dx).clamp(0, cw as isize - 1) as usize;
                let ny = (py_i + dy).clamp(0, ch as isize - 1) as usize;
                let no = (ny * cw + nx) * 4;
                let nlum = 0.299 * raw[no] as f64 + 0.587 * raw[no + 1] as f64 + 0.114 * raw[no + 2] as f64;
                if nlum >= 210.0 {
                    near_bright = true;
                    break 'bright_chk;
                }
            }
        }
        if !near_bright {
            inner_iris_lums.push(0.299 * r + 0.587 * g + 0.114 * b);
        }
    }
    inner_iris_lums.sort_by(|a, b| a.total_cmp(b));
    let lum_spread = if inner_iris_lums.len() >= 10 {
        inner_iris_lums[inner_iris_lums.len() * 9 / 10] - inner_iris_lums[inner_iris_lums.len() / 10]
    } else {
        0.0
    };
    let icnt = geom_iris.len() as f64;
    let ir_m = ir_sum / icnt;
    let ig_m = ig_sum / icnt;
    let ib_m = ib_sum / icnt;
    // 虹膜主色严禁选用 1 玫红（除非真红瞳）、18 烟灰 或 5 灰绿
    let mut iris_k = nearest_palette_rgb(ir_m, ig_m, ib_m);
    let allow_1 = ir_m > 135.0 && ib_m > 95.0 && ir_m > ig_m + 35.0;
    if matches!(iris_k, 18 | 5) || (iris_k == 1 && !allow_1) {
        let mut best_k = 11usize;
        let mut best_d = f64::INFINITY;
        for (k, rgb) in PALETTE_RGB.iter().enumerate() {
            if matches!(k, 18 | 5) || (k == 1 && !allow_1) {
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
    for &(x, y, _, _, _) in geom_iris {
        ix0 = ix0.min(x);
        ix1 = ix1.max(x);
        iy0 = iy0.min(y);
        iy1 = iy1.max(y);
    }
    let max_iw = (w_1280 * 0.84).clamp(12.0, 48.0);
    let max_ih = (h_1280 * 0.92).clamp(12.0, 52.0);
    let iris_w = (ix1 - ix0).clamp(10.0, (rw as f64 * 0.85).min(max_iw));
    let iris_h = (iy1 - iy0).clamp(10.0, (rh as f64 * 0.88).min(max_ih));
    let iris_fill = iris_pts.len() as f64 / (iris_w * iris_h).max(1.0);
    if iris_h / iris_w.max(1.0) < if from_authority { 0.28 } else { 0.35 }
        || iris_fill < if from_authority { 0.24 } else { 0.38 }
    {
        return (0, Vec::new(), Vec::new());
    }

    // 检查虹膜内是否有比虹膜均值明显更暗的核心瞳孔（兼容动漫深蓝瞳孔，禁止均匀无纹理暗区误自充瞳孔）
    let mut pupil_pts = Vec::new();
    let iris_mean_lum = 0.299 * ir_m + 0.587 * ig_m + 0.114 * ib_m;
    for &(x, y, r, g, b) in &iris_pts {
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if ((x - icx) / (iris_w * 0.45)).powi(2) + ((y - icy) / (iris_h * 0.45)).powi(2) <= 1.0
            && (lum + 14.0 < iris_mean_lum || (lum <= 84.0 && lum_spread >= 12.0))
        {
            pupil_pts.push((x, y));
        }
    }

    // 精准高光定位：仅在虹膜核心 (icx ± 0.36 * iris_w, icy ± 0.36 * iris_h) 内采集高亮点，
    // 按 8 邻域暗环对比度锁定最紧致的主高光簇中心，绝不被眼角外侧泛白或眼白拉偏
    let mut scored_glints: Vec<(f64, f64, f64)> = Vec::new();
    let gx_lo = (icx - iris_w * 0.36).max(x0 as f64) as usize;
    let gx_hi = ((icx + iris_w * 0.36).min(x1 as f64) as usize).max(gx_lo);
    let gy_lo = (icy - iris_h * 0.36).max(y0 as f64) as usize;
    let gy_hi = ((icy + iris_h * 0.36).min(y1 as f64) as usize).max(gy_lo);
    for py in gy_lo..gy_hi {
        for px in gx_lo..gx_hi {
            let idx = py * cw + px;
            if fg_mask_1280[idx] < 128 {
                continue;
            }
            let o = idx * 4;
            let lum = 0.299 * raw[o] as f64 + 0.587 * raw[o + 1] as f64 + 0.114 * raw[o + 2] as f64;
            if lum >= 218.0 {
                let mut dark_ring = 0usize;
                let mut ring_contrast = 0.0f64;
                for (dx, dy) in [(-5isize, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (4, -4), (-4, 4), (4, 4)] {
                    let nx = (px as isize + dx).clamp(0, cw as isize - 1) as usize;
                    let ny = (py as isize + dy).clamp(0, ch as isize - 1) as usize;
                    let no = (ny * cw + nx) * 4;
                    let nlum = 0.299 * raw[no] as f64 + 0.587 * raw[no + 1] as f64 + 0.114 * raw[no + 2] as f64;
                    if nlum + 30.0 < lum {
                        dark_ring += 1;
                        ring_contrast += lum - nlum;
                    }
                }
                if dark_ring >= 3 {
                    scored_glints.push((px as f64 + 0.5, py as f64 + 0.5, ring_contrast));
                }
            }
        }
    }
    if let Some(&(ax, ay, _)) = scored_glints.iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
        for &(gx, gy, _) in &scored_glints {
            if (gx - ax).hypot(gy - ay) <= 6.5 {
                glint_pts.push((gx, gy));
            }
        }
    }

    // 3. 无真实高光且缺乏内部虹膜/瞳孔明暗纹理对比度（如 smooth_img 均匀暗块）直接拒收！
    let min_spread = if from_authority { 11.0 } else { 16.0 };
    let min_pupil_pts = if from_authority { 7 } else { 14 };
    if glint_pts.is_empty() && lum_spread < min_spread {
        return (0, Vec::new(), Vec::new());
    }
    if pupil_pts.len() < min_pupil_pts && glint_pts.is_empty() && lum_spread < (min_spread + 6.0) {
        return (0, Vec::new(), Vec::new());
    }

    // Quality 打分：必须同时存在眼白、清晰虹膜，以及瞳孔或高光才放行 (quality >= 2)
    let mut quality = 0u8;
    if sclera_pts.len() >= if from_authority { 16 } else { 48 } {
        quality += 1;
    }
    if iris_pts.len() >= if from_authority { 32 } else { 70 }
        && iris_w >= 10.0
        && iris_h >= 10.0
        && (lum_spread >= min_spread || !glint_pts.is_empty() || pupil_pts.len() >= min_pupil_pts)
    {
        quality += 1;
    }
    if pupil_pts.len() >= min_pupil_pts {
        quality += 1;
    }
    if !glint_pts.is_empty() {
        quality += 1;
    }
    if quality < 2 || (pupil_pts.is_empty() && glint_pts.is_empty()) {
        return (0, Vec::new(), Vec::new());
    }

    let mut out = Vec::new();
    let mut eye_pairs: Vec<(SmoothStep, SmoothStep)> = Vec::new();
    let tilt_i = eye_tilt_deg.round() as i32;
    let tilt_rad = (tilt_i as f64).to_radians();
    let nx_eye = -tilt_rad.sin();
    let ny_eye = tilt_rad.cos();

    // 分层虹膜 + 眼白 + 弯弧睫毛 Paired Carve（先铺眼白，再用 Paired Carve 在虹膜下方裁切 2..3px 弯弧上睫毛，绝不压大黑眉！）
    if sclera_pts.len() > glint_pts.len() + 20 {
        let sc_cx = (sx0 + sx1) * 0.5;
        let sc_cy = (sy0 + sy1) * 0.5;
        let fit_sc_w = sc_w.clamp(12.0, (w_1280 * 1.10).clamp(16.0, 58.0));
        let fit_sc_h = sc_h.clamp(10.0, (h_1280 * 0.96).clamp(12.0, 48.0));
        let mut sc = legalize_1280(
            SHAPE_ELLIPSE,
            17,
            sc_cx,
            sc_cy,
            fit_sc_w,
            fit_sc_h,
            tilt_i,
        );
        sc.protected = true;
        out.push(sc);

        // 连续切向 Paired Carve 弯弧睫毛（置于眼白之上、虹膜之下，搜索最佳切向位置与偏移切出 2..3px 细睫毛弧）
        let lash_cx = sc_cx;
        let lash_w = (fit_sc_w * 1.04).clamp(14.0, 60.0);
        let mut best_lash_g = 5.0f64;
        let mut best_lash_pair: Option<(SmoothStep, SmoothStep)> = None;
        for &yf in &[0.42f64, 0.34, 0.26] {
            let lash_cy = sc_cy - fit_sc_h * yf;
            let cand_arc = legalize_1280(SHAPE_ELLIPSE, 19, lash_cx, lash_cy, lash_w, 11.0, tilt_i);
            for &off in &[6.6f64, 7.4, 8.2] {
                let cand_cut = legalize_1280(
                    SHAPE_ELLIPSE,
                    17,
                    lash_cx + nx_eye * off,
                    lash_cy + ny_eye * off,
                    (lash_w * 0.96).max(MIN_SIZE),
                    11.0,
                    tilt_i,
                );
                let g = eval_pair_window_gain_1280(orig, 17, &cand_arc, &cand_cut);
                if g > best_lash_g {
                    best_lash_g = g;
                    best_lash_pair = Some((cand_arc, cand_cut));
                }
            }
        }
        if let Some((mut lash_arc, mut lash_cut)) = best_lash_pair {
            lash_arc.protected = true;
            lash_cut.protected = true;
            out.push(lash_arc);
            out.push(lash_cut);
        }
    }

    if iris_k != 17 {
        // 检测上下虹膜明暗分层（如深藏蓝上虹膜 + 亮天青下虹膜半弧）
        let mut up_r = 0.0f64;
        let mut up_g = 0.0f64;
        let mut up_b = 0.0f64;
        let mut up_cnt = 0usize;
        let mut lo_r = 0.0f64;
        let mut lo_g = 0.0f64;
        let mut lo_b = 0.0f64;
        let mut lo_cnt = 0usize;
        for &(_x, y, r, g, b) in geom_iris {
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            if lum >= 208.0 {
                continue;
            }
            if y <= icy - iris_h * 0.04 {
                up_r += r;
                up_g += g;
                up_b += b;
                up_cnt += 1;
            } else if y >= icy + iris_h * 0.06 {
                lo_r += r;
                lo_g += g;
                lo_b += b;
                lo_cnt += 1;
            }
        }
        let pick_iris_k = |mr_v: f64, mg_v: f64, mb_v: f64| -> usize {
            let mut k_sel = nearest_palette_rgb(mr_v, mg_v, mb_v);
            if matches!(k_sel, 18 | 5) || (k_sel == 1 && !allow_1) {
                let mut best_k = 11usize;
                let mut best_d = f64::INFINITY;
                for (k, rgb) in PALETTE_RGB.iter().enumerate() {
                    if matches!(k, 18 | 5) || (k == 1 && !allow_1) {
                        continue;
                    }
                    let d = color_diff(
                        mr_v - rgb[0] as f64,
                        mg_v - rgb[1] as f64,
                        mb_v - rgb[2] as f64,
                    )
                    .sqrt()
                        + palette_penalty_bias(mr_v, mg_v, mb_v, k);
                    if d < best_d {
                        best_d = d;
                        best_k = k;
                    }
                }
                k_sel = best_k;
            }
            k_sel
        };
        let mut emitted_dual = false;
        if up_cnt >= 8 && lo_cnt >= 8 {
            let ur = up_r / up_cnt as f64;
            let ug = up_g / up_cnt as f64;
            let ub = up_b / up_cnt as f64;
            let lr = lo_r / lo_cnt as f64;
            let lg = lo_g / lo_cnt as f64;
            let lb = lo_b / lo_cnt as f64;
            let lum_u = 0.299 * ur + 0.587 * ug + 0.114 * ub;
            let lum_l = 0.299 * lr + 0.587 * lg + 0.114 * lb;
            if lum_l >= lum_u + 10.0 {
                let up_k = pick_iris_k(ur, ug, ub);
                let lo_k = pick_iris_k(lr, lg, lb);
                if up_k != 17 {
                    let mut ir = legalize_1280(SHAPE_ELLIPSE, up_k, icx, icy, iris_w, iris_h, tilt_i);
                    ir.protected = true;
                    out.push(ir);
                    if lo_k != up_k && lo_k != 17 && iris_w >= 13.0 && iris_h >= 13.0 {
                        let mut ir_sub = legalize_1280(
                            SHAPE_ELLIPSE,
                            lo_k,
                            icx,
                            icy + iris_h * 0.14,
                            (iris_w * 0.78).clamp(MIN_SIZE, iris_w),
                            (iris_h * 0.58).clamp(MIN_SIZE, iris_h),
                            tilt_i,
                        );
                        ir_sub.protected = true;
                        out.push(ir_sub);
                    }
                    emitted_dual = true;
                }
            }
        }
        if !emitted_dual {
            let mut ir = legalize_1280(SHAPE_ELLIPSE, iris_k, icx, icy, iris_w, iris_h, tilt_i);
            ir.protected = true;
            out.push(ir);
        }
    }

    let min_pupil_emit = if from_authority { 8 } else { 14 };
    if pupil_pts.len() >= min_pupil_emit && iris_w >= 13.0 && iris_h >= 13.0 {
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
        let mut pup = legalize_1280(SHAPE_ELLIPSE, 19, pcx, pcy, pw, ph, tilt_i);
        pup.protected = true;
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
            g_step.protected = true;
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
                if let Some(mut g_occ) = best_occ {
                    let mut g_base = g_base_raw;
                    g_base.is_highlight = true;
                    g_base.protected = true;
                    g_occ.protected = true;
                    out.push(g_base);
                    out.push(g_occ);
                    eye_pairs.push((g_base, g_occ));
                }
            }
        }
    }

    (quality, out, eye_pairs)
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
    let pad = (0.5 * a.w.max(b.w).max(a.h).max(b.h) + 4.0).max(12.0);
    let x0 = (a.cx.min(b.cx) - pad).floor().max(0.0) as usize;
    let x1 = ((a.cx.max(b.cx) + pad).ceil() as usize).min(cw);
    let y0 = (a.cy.min(b.cy) - pad).floor().max(0.0) as usize;
    let y1 = ((a.cy.max(b.cy) + pad).ceil() as usize).min(ch);
    let mut gain = 0.0f64;
    let cu = PALETTE_RGB[under_k];
    let ca = PALETTE_RGB[a.k];
    let cb = PALETTE_RGB[b.k];
    let arad = (a.rot as f64).to_radians();
    let acs = arad.cos();
    let asn = arad.sin();
    let brad = (b.rot as f64).to_radians();
    let bcs = brad.cos();
    let bsn = brad.sin();
    for py in y0..y1 {
        let fy = py as f64 + 0.5;
        for px in x0..x1 {
            let fx = px as f64 + 0.5;
            let bdx = fx - b.cx;
            let bdy = fy - b.cy;
            let blx = bdx * bcs + bdy * bsn;
            let bly = -bdx * bsn + bdy * bcs;
            let in_b = (blx / (b.w * 0.5)).powi(2) + (bly / (b.h * 0.5)).powi(2) <= 1.0;

            let adx = fx - a.cx;
            let ady = fy - a.cy;
            let alx = adx * acs + ady * asn;
            let aly = -adx * asn + ady * acs;
            let in_a = (alx / (a.w * 0.5)).powi(2) + (aly / (a.h * 0.5)).powi(2) <= 1.0;
            if !in_a && !in_b {
                continue;
            }
            let o = (py * cw + px) * 4;
            let r = raw[o] as f64;
            let g = raw[o + 1] as f64;
            let bl = raw[o + 2] as f64;
            // 对照真实下层底色 (under_k 虹膜/肤色底) 评估组合覆盖前后净收益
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
    face_mark_pairs: Vec<(SmoothStep, SmoothStep)>,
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
            face_mark_pairs: Vec::new(),
            verified_eye_count: 0,
            verified_mouth_count: 0,
            face_box_1280: None,
            verified_eye_boxes: Vec::new(),
        };
    }
    let pairs = find_face_pairs_512(orig, st, draft);
    let mut best_face_box: Option<[f64; 4]> = None;
    let mut verified_steps: Vec<SmoothStep> = Vec::new();
    let mut face_mark_pairs: Vec<(SmoothStep, SmoothStep)> = Vec::new();
    let mut verified_eye_count = 0usize;
    let mut verified_mouth_count = 0usize;
    let mut verified_eye_boxes: Vec<[f64; 4]> = Vec::new();
    let mut detected_dark_band = false;
    let eye_tilt_deg = draft
        .and_then(|d| d.face.as_ref())
        .map(|f| f.eye_tilt_deg as f64)
        .unwrap_or(0.0);

    // 选择质量最高的一对对称眼睛
    let mut best_pair_score = 0u8;
    let mut best_pair_parts: Vec<SmoothStep> = Vec::new();
    let mut best_pair_carves: Vec<(SmoothStep, SmoothStep)> = Vec::new();
    let mut best_pair_eyes = 0usize;
    for pair in &pairs {
        // 双眼鼻梁横桥连续暗带检测（拦截五条悟眼罩跨越鼻梁与眼部的暗布条，加宽至 mid_y ± 14）
        let cw_u = CANVAS_W as usize;
        let ch_u = CANVAS_H as usize;
        let raw_o = orig.as_raw();
        let bx0 = ((pair.left.cx + pair.left.w * 0.4) * STRUCT_UNIT).clamp(0.0, cw_u as f64) as usize;
        let bx1 = ((pair.right.cx - pair.right.w * 0.4) * STRUCT_UNIT).clamp(0.0, cw_u as f64) as usize;
        let mid_y = 0.5 * (pair.left.cy + pair.right.cy) * STRUCT_UNIT;
        let by0 = (mid_y - 14.0).clamp(0.0, ch_u as f64) as usize;
        let by1 = (mid_y + 14.0).clamp(0.0, ch_u as f64) as usize;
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
                    if lum < 118.0 && chr < 36.0 {
                        br_dark += 1;
                    }
                }
            }
            if br_tot >= 40 && br_dark * 100 >= br_tot * 38 {
                detected_dark_band = true;
                continue;
            }
        }

        let (ql, parts_l, carves_l) = verify_and_build_eye_parts(
            orig,
            fg_mask_1280,
            pair.left.cx * STRUCT_UNIT,
            pair.left.cy * STRUCT_UNIT,
            pair.left.w * STRUCT_UNIT,
            pair.left.h * STRUCT_UNIT,
            eye_tilt_deg,
            pair.from_authority,
        );
        let (qr, parts_r, carves_r) = verify_and_build_eye_parts(
            orig,
            fg_mask_1280,
            pair.right.cx * STRUCT_UNIT,
            pair.right.cy * STRUCT_UNIT,
            pair.right.w * STRUCT_UNIT,
            pair.right.h * STRUCT_UNIT,
            eye_tilt_deg,
            pair.from_authority,
        );
        let total_q = ql + qr + if pair.from_authority { 4 } else { 0 };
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
            let mut merged_carves = Vec::new();
            let max_clen = carves_l.len().max(carves_r.len());
            for i in 0..max_clen {
                if let Some(&p) = carves_l.get(i) {
                    merged_carves.push(p);
                }
                if let Some(&p) = carves_r.get(i) {
                    merged_carves.push(p);
                }
            }
            best_pair_parts = merged;
            best_pair_carves = merged_carves;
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

    if best_pair_eyes > 0 && !detected_dark_band {
        let max_eye_budget = (budget / 6).clamp(4, 24);
        best_pair_parts.truncate(max_eye_budget);
        verified_steps.extend(best_pair_parts);
        face_mark_pairs.extend(best_pair_carves);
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

    // 实测提取嘴部微件（优先使用 draft.face.mouth_box 权威引导，否则在 1280×960 脸部下庭实测；采用 Paired Carve 月牙反切微笑唇弧）
    let auth_mouth_box = draft.and_then(|d| d.face.as_ref()).and_then(|f| f.mouth_box);
    if let Some([fx0, fy0, fx1, fy1]) = best_face_box {
        let cw = CANVAS_W as usize;
        let raw = orig.as_raw();
        let fw = (fx1 - fx0).max(40.0);
        let fh = (fy1 - fy0).max(40.0);

        let (bx_mid, mx0, mx1, my0, my1, has_auth_mouth) = if let Some([ax0, ay0, ax1, ay1]) = auth_mouth_box {
            let mxc = (ax0 + ax1) as f64 * 0.5;
            (
                mxc,
                (ax0.saturating_sub(16) as usize).min(cw),
                ((ax1 + 16) as usize).min(cw),
                (ay0.saturating_sub(14) as usize).min(CANVAS_H as usize),
                ((ay1 + 14) as usize).min(CANVAS_H as usize),
                true,
            )
        } else {
            let mxc = (fx0 + fx1) * 0.5;
            (
                mxc,
                (mxc - fw * 0.22).max(0.0) as usize,
                (mxc + fw * 0.22).min(CANVAS_W as f64) as usize,
                (fy0 + fh * 0.54).max(0.0) as usize,
                (fy0 + fh * 0.90).min(CANVAS_H as f64) as usize,
                false,
            )
        };
        let mut skin_k_votes = [0usize; NUM_PALETTE];
        let mut skin_lum_sum = 0.0f64;
        let mut skin_lum_cnt = 0usize;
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
                if is_warm_skin_rgb(r, g, b) {
                    skin_k_votes[nearest_palette_rgb(r, g, b)] += 1;
                    skin_lum_sum += 0.299 * r + 0.587 * g + 0.114 * b;
                    skin_lum_cnt += 1;
                }
            }
        }
        let local_skin_lum = if skin_lum_cnt > 0 {
            skin_lum_sum / skin_lum_cnt as f64
        } else {
            222.0
        };

        // 8-连通孤岛聚类提取微笑唇弧：自动剔除触及下颌/衣领边缘的粗黑描边连通域！
        let mw_box = mx1.saturating_sub(mx0);
        let mh_box = my1.saturating_sub(my0);
        let mut mouth_pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        if mw_box >= 8 && mh_box >= 6 {
            let mut m_mask = vec![false; mw_box * mh_box];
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
                    let is_lip_pink = (r >= 140.0 && r - g >= 34.0 && r - b >= 36.0)
                        || (r >= 140.0 && r - g >= 18.0 && lum + 12.0 < local_skin_lum);
                    let is_dark_line = lum < 118.0 || lum + 22.0 < local_skin_lum;
                    if is_dark_line || is_lip_pink {
                        m_mask[(py - my0) * mw_box + (px - mx0)] = true;
                    }
                }
            }
            let mut vis_m = vec![false; mw_box * mh_box];
            let mut q_m = Vec::with_capacity(128);
            let target_my = (my0 + my1) as f64 * 0.5;
            let mut best_comp: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
            let mut best_comp_score = f64::NEG_INFINITY;
            for sy in 0..mh_box {
                for sx in 0..mw_box {
                    let si = sy * mw_box + sx;
                    if !m_mask[si] || vis_m[si] {
                        continue;
                    }
                    vis_m[si] = true;
                    q_m.clear();
                    q_m.push((sx, sy));
                    let mut qh = 0usize;
                    let mut touch_bottom = false;
                    let mut touch_edge = false;
                    let (mut cx0, mut cx1, mut cy0, mut cy1) = (sx, sx, sy, sy);
                    let mut pts_loc = Vec::new();
                    while qh < q_m.len() {
                        let (ux, uy) = q_m[qh];
                        qh += 1;
                        if uy + 1 >= mh_box {
                            touch_bottom = true;
                        }
                        if ux == 0 || uy == 0 || ux + 1 >= mw_box || uy + 1 >= mh_box {
                            touch_edge = true;
                        }
                        cx0 = cx0.min(ux);
                        cx1 = cx1.max(ux);
                        cy0 = cy0.min(uy);
                        cy1 = cy1.max(uy);
                        let gx = mx0 + ux;
                        let gy = my0 + uy;
                        let o = (gy * cw + gx) * 4;
                        pts_loc.push((
                            gx as f64 + 0.5,
                            gy as f64 + 0.5,
                            raw[o] as f64,
                            raw[o + 1] as f64,
                            raw[o + 2] as f64,
                        ));
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let nx = ux as isize + dx;
                                let ny = uy as isize + dy;
                                if nx >= 0 && nx < mw_box as isize && ny >= 0 && ny < mh_box as isize {
                                    let ni = (ny as usize) * mw_box + (nx as usize);
                                    if m_mask[ni] && !vis_m[ni] {
                                        vis_m[ni] = true;
                                        q_m.push((nx as usize, ny as usize));
                                    }
                                }
                            }
                        }
                    }
                    let cw_loc = (cx1 - cx0 + 1) as f64;
                    let ch_loc = (cy1 - cy0 + 1) as f64;
                    let pink_loc = pts_loc
                        .iter()
                        .filter(|&&(_, _, r, g, b)| r >= 145.0 && r - g >= 24.0 && r - b >= 20.0)
                        .count();
                    let max_pts_loc = if pink_loc >= 14 || has_auth_mouth { 720 } else { 360 };
                    let max_ch_loc = if pink_loc >= 14 || has_auth_mouth { fh * 0.30 } else { fh * 0.22 };
                    // 仅保留孤悬于肤色内、未触及下颌描边边界的小唇弧/张口微笑岛
                    let bad_edge = touch_bottom
                        || (touch_edge && ((pts_loc.len() > 140 && pink_loc < 14) || ch_loc > 28.0));
                    if bad_edge
                        || pts_loc.len() < 6
                        || pts_loc.len() > max_pts_loc
                        || cw_loc < 6.0
                        || ch_loc > max_ch_loc
                    {
                        continue;
                    }
                    let mx_c = mx0 as f64 + (cx0 + cx1) as f64 * 0.5;
                    let my_c = my0 as f64 + (cy0 + cy1) as f64 * 0.5;
                    if !has_auth_mouth && (mx_c - bx_mid).abs() > fw * 0.18 {
                        continue;
                    }
                    let aspect_bonus = if cw_loc >= ch_loc * 1.4 { 1.4 } else { 0.8 };
                    let dist_pen = (mx_c - bx_mid).hypot(my_c - target_my) * 0.5;
                    let sc = (cw_loc * aspect_bonus) - dist_pen;
                    if sc > best_comp_score {
                        best_comp_score = sc;
                        best_comp = pts_loc;
                    }
                }
            }
            mouth_pts = best_comp;
        }
        let skin_cnt: usize = skin_k_votes.iter().sum();
        let min_mouth_pts = if has_auth_mouth { 6 } else { 10 };
        let min_skin_cnt = if has_auth_mouth { 35 } else { 60 };
        let min_mw = 6.0;
        if mouth_pts.len() >= min_mouth_pts && skin_cnt >= min_skin_cnt {
            let mut sx0 = f64::INFINITY;
            let mut sx1 = f64::NEG_INFINITY;
            let mut sy0 = f64::INFINITY;
            let mut sy1 = f64::NEG_INFINITY;
            let mut mr_s = 0.0;
            let mut mg_s = 0.0;
            let mut mb_s = 0.0;
            let mut mcx = 0.0;
            let mut mcy = 0.0;
            for &(x, y, r, g, b) in &mouth_pts {
                sx0 = sx0.min(x);
                sx1 = sx1.max(x);
                sy0 = sy0.min(y);
                sy1 = sy1.max(y);
                mcx += x;
                mcy += y;
                mr_s += r;
                mg_s += g;
                mb_s += b;
            }
            let mp_n = mouth_pts.len() as f64;
            mcx /= mp_n;
            mcy /= mp_n;
            let mw = sx1 - sx0;
            let mh = sy1 - sy0;
            if mw >= min_mw && mw <= fw * 0.44 && mh <= fh * 0.30 {
                verified_mouth_count = 1;
                if !detected_dark_band {
                    let mouth_k = nearest_palette_rgb(mr_s / mp_n, mg_s / mp_n, mb_s / mp_n);
                    let skin_k = skin_k_votes
                        .iter()
                        .enumerate()
                        .filter(|&(k, _)| k != mouth_k && k != 5)
                        .max_by_key(|a| a.1)
                        .map(|(k, _)| k)
                        .unwrap_or(17);
                    let m_rot = eye_tilt_deg.round() as i32;
                    let m_rad = (m_rot as f64).to_radians();
                    let m_nx = -m_rad.sin();
                    let m_ny = m_rad.cos();
                    let pink_pts: Vec<(f64, f64, f64, f64, f64)> = mouth_pts
                        .iter()
                        .copied()
                        .filter(|&(_, _, r, g, b)| r >= 150.0 && r - g >= 38.0 && r - b >= 34.0)
                        .collect();
                    let fill_ratio = mouth_pts.len() as f64 / (mw * mh).max(1.0);
                    let is_open_smile = mh >= 9.0
                        && fill_ratio >= 0.42
                        && pink_pts.len() * 3 >= mouth_pts.len()
                        && pink_pts.len() >= 18;
                    if is_open_smile {
                        let (mut px0, mut px1, mut py0, mut py1) =
                            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                        let (mut pcx, mut pcy, mut pr_s, mut pg_s, mut pb_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
                        for &(x, y, r, g, b) in &pink_pts {
                            px0 = px0.min(x);
                            px1 = px1.max(x);
                            py0 = py0.min(y);
                            py1 = py1.max(y);
                            pcx += x;
                            pcy += y;
                            pr_s += r;
                            pg_s += g;
                            pb_s += b;
                        }
                        let pn = pink_pts.len() as f64;
                        pcx /= pn;
                        pcy /= pn;
                        let pr_m = pr_s / pn;
                        let pg_m = pg_s / pn;
                        let pb_m = pb_s / pn;
                        let base_pink_k = if pr_m >= 180.0 && pg_m >= 90.0 && pg_m <= 165.0 {
                            0usize
                        } else {
                            let nk = nearest_palette_rgb(pr_m, pg_m, pb_m);
                            if matches!(nk, 18 | 5 | 17) { 0usize } else { nk }
                        };
                        let pw = (px1 - px0 + 1.0).clamp(12.0, 34.0);
                        let ph = (py1 - py0 + 1.0).clamp(10.0, 22.0);
                        let mut best_open_gain = 4.0f64;
                        let mut best_open_pair: Option<(SmoothStep, SmoothStep)> = None;
                        // 用上方肤色椭圆紧凑反切出干净半圆开口微笑唇上沿，m_base 留作樱粉/朱红同形混色槽
                        let cand_base = legalize_1280(
                            SHAPE_ELLIPSE,
                            base_pink_k,
                            pcx,
                            pcy,
                            pw,
                            ph,
                            m_rot,
                        );
                        for &frac in &[0.46f64, 0.54, 0.62] {
                            let off_up = (ph * frac).clamp(5.0, 10.0);
                            let cand_cut = legalize_1280(
                                SHAPE_ELLIPSE,
                                skin_k,
                                pcx - m_nx * off_up,
                                pcy - m_ny * off_up,
                                (pw * 1.06).max(MIN_SIZE),
                                (ph * 0.85).clamp(MIN_SIZE, 18.0),
                                m_rot,
                            );
                            let g = eval_pair_window_gain_1280(orig, skin_k, &cand_base, &cand_cut);
                            if g > best_open_gain {
                                best_open_gain = g;
                                best_open_pair = Some((cand_base, cand_cut));
                            }
                        }
                        if let Some((mut m_base, mut m_cut)) = best_open_pair {
                            m_base.protected = true;
                            m_cut.protected = true;
                            face_mark_pairs.push((m_base, m_cut));
                        } else {
                            let mut m_base = cand_base;
                            let mut m_cut = legalize_1280(
                                SHAPE_ELLIPSE,
                                skin_k,
                                pcx - m_nx * (ph * 0.54).clamp(5.0, 9.5),
                                pcy - m_ny * (ph * 0.54).clamp(5.0, 9.5),
                                (pw * 1.06).max(MIN_SIZE),
                                (ph * 0.85).clamp(MIN_SIZE, 18.0),
                                m_rot,
                            );
                            m_base.protected = true;
                            m_cut.protected = true;
                            face_mark_pairs.push((m_base, m_cut));
                        }
                    } else {
                        let arc_w = mw.clamp(14.0, 56.0);
                        let mut best_m_gain = 4.0f64;
                        let mut best_pair: Option<(SmoothStep, SmoothStep)> = None;
                        for &arc_h in &[10.0f64, 10.6, 11.4] {
                            let cand_base = legalize_1280(
                                SHAPE_ELLIPSE,
                                mouth_k,
                                mcx,
                                mcy,
                                arc_w,
                                arc_h,
                                m_rot,
                            );
                            for &mag in &[6.8f64, 7.8, 8.4, 9.0, 9.6] {
                                for &sgn in &[-1.0f64, 1.0] {
                                    let off = mag * sgn;
                                    let cand_cut = legalize_1280(
                                        SHAPE_ELLIPSE,
                                        skin_k,
                                        mcx + m_nx * off,
                                        mcy + m_ny * off,
                                        (arc_w * 0.94).max(MIN_SIZE),
                                        arc_h,
                                        m_rot,
                                    );
                                    let g = eval_pair_window_gain_1280(orig, skin_k, &cand_base, &cand_cut);
                                    if g > best_m_gain {
                                        best_m_gain = g;
                                        best_pair = Some((cand_base, cand_cut));
                                    }
                                }
                            }
                        }
                        if let Some((mut m_base, mut m_cut)) = best_pair {
                            m_base.protected = true;
                            m_cut.protected = true;
                            face_mark_pairs.push((m_base, m_cut));
                        }
                    }
                }
            }
        }
    }

    PortraitFeaturesResult {
        seeds: verified_steps,
        face_mark_pairs,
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
    ox: f64,
    oy: f64,
    has_keep_bg: bool,
    fg_centroid: (f64, f64),
    visible: Vec<bool>,
    orig_labels: Vec<u8>,
    pix_weights: Vec<f64>,
    loss: Vec<Vec<f64>>,
    base_loss: Vec<f64>,
    costs: Vec<Vec<f64>>,
    err: Vec<f64>,
    owner: Vec<i32>,
    current: Vec<f64>,
    ridge_indices: Vec<usize>,
    hair_skin_ridge_indices: Vec<usize>,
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
        let mut hair_skin_ridge_indices = Vec::new();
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
                // 发际边界检测：识别白发/发影与皮肤交界像素，强化 4 栗褐 / 11 藏蓝细发丝隔离
                if let Some(d) = draft {
                    let px = (gx as usize).min(CANVAS_W as usize - 1);
                    let py = (gy as usize).min(CANVAS_H as usize - 1);
                    let di = py * CANVAS_W as usize + px;
                    if let Some(reg) = d
                        .label_map
                        .get(di)
                        .and_then(|&rid| if rid >= 0 { d.regions.get(rid as usize) } else { None })
                    {
                        use zx_core::palette::ColorSlot;
                        let is_hair = matches!(reg.slot, ColorSlot::HairBase | ColorSlot::HairShadow);
                        let is_skin = matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow);
                        if is_hair || is_skin {
                            let mut adj_other = false;
                            for (dx, dy) in [(-4isize, 0), (4, 0), (0, -4), (0, 4)] {
                                let npx = (px as isize + dx).clamp(0, CANVAS_W as isize - 1) as usize;
                                let npy = (py as isize + dy).clamp(0, CANVAS_H as isize - 1) as usize;
                                let ndi = npy * CANVAS_W as usize + npx;
                                if let Some(nreg) = d
                                    .label_map
                                    .get(ndi)
                                    .and_then(|&rid| if rid >= 0 { d.regions.get(rid as usize) } else { None })
                                {
                                    if (is_hair && matches!(nreg.slot, ColorSlot::Skin | ColorSlot::SkinShadow))
                                        || (is_skin && matches!(nreg.slot, ColorSlot::HairBase | ColorSlot::HairShadow))
                                    {
                                        adj_other = true;
                                        break;
                                    }
                                }
                            }
                            if adj_other {
                                hair_skin_ridge_indices.push(i);
                                if !(is_ridge_px || loc_g > 28.0) {
                                    ridge_indices.push(i);
                                    let xl = if x > 0 { luma[i - 1] } else { luma[i] };
                                    let xr = if x + 1 < w { luma[i + 1] } else { luma[i] };
                                    let yu = if y > 0 { luma[i - w] } else { luma[i] };
                                    let yd = if y + 1 < h { luma[i + w] } else { luma[i] };
                                    let theta_n = (yd - yu).atan2(xr - xl);
                                    ridge_normals[i] = [theta_n.cos(), theta_n.sin()];
                                }
                            }
                        }
                    }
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
                let [r_raw, g_raw, b_raw] = [ro, go, bo];
                let raw_k_loc = nearest_palette_raw_rgb(r_raw, g_raw, b_raw);
                let mut loc_g_chk = 0.0f64;
                if matches!(raw_k_loc, 18 | 5) {
                    let gx_w = i % w;
                    let gy_w = i / w;
                    for (nx, ny) in [
                        (gx_w.saturating_sub(1), gy_w),
                        ((gx_w + 1).min(w - 1), gy_w),
                        (gx_w, gy_w.saturating_sub(1)),
                        (gx_w, (gy_w + 1).min(h - 1)),
                    ] {
                        let [nr, ng, nb] = orig_grid.rgb[ny * w + nx];
                        let gd = (((r_raw - nr).powi(2) + (g_raw - ng).powi(2) + (b_raw - nb).powi(2)) / 3.0).sqrt();
                        if gd > loc_g_chk {
                            loc_g_chk = gd;
                        }
                    }
                }
                let draft_k_loc = nearest_palette_raw_rgb(rd, gd, bd);
                let penalize_aa_speckle = loc_g_chk >= 16.0
                    && !is_warm_skin_rgb(r_raw, g_raw, b_raw)
                    && matches!(raw_k_loc, 18 | 5)
                    && !matches!(draft_k_loc, 18 | 5);
                let mut min_d = f64::INFINITY;
                let mut min_k = 0usize;
                let mut max_d = 0.0f64;
                let mut ds = [0.0f64; NUM_PALETTE];
                for k in 0..NUM_PALETTE {
                    let pal = PALETTE_RGB[k];
                    let mut bias = palette_penalty_bias(rh, gh, bh, k);
                    if penalize_aa_speckle && matches!(k, 18 | 5) {
                        bias += 48.0;
                    }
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

        let mut fg_cx_sum = 0.0f64;
        let mut fg_cy_sum = 0.0f64;
        let mut fg_cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                if orig_grid.visible[y * w + x] {
                    fg_cx_sum += (x as f64 + 0.5) * unit;
                    fg_cy_sum += (y as f64 + 0.5) * unit;
                    fg_cnt += 1;
                }
            }
        }
        let fg_centroid = if fg_cnt > 0 {
            (fg_cx_sum / fg_cnt as f64, fg_cy_sum / fg_cnt as f64)
        } else {
            (CANVAS_W as f64 * 0.5, CANVAS_H as f64 * 0.5)
        };

        Self {
            w,
            h,
            n,
            s,
            unit,
            ox: 0.0,
            oy: 0.0,
            has_keep_bg: bg_mode == BgMode::Keep,
            fg_centroid,
            visible: orig_grid.visible.clone(),
            orig_labels,
            pix_weights: weights,
            loss,
            base_loss,
            costs,
            err,
            owner,
            current,
            ridge_indices,
            hair_skin_ridge_indices,
            ridge_normals,
        }
    }

    /// 构建 1280×960 原生像素级局部面部/细节精雕画布（`unit = 1.0`, 原点 `(rx0, ry0)`）。
    #[allow(clippy::too_many_arguments)]
    fn build_roi(
        orig_1280: &RgbaImage,
        hybrid_1280: &RgbaImage,
        fg_mask_1280: &[u8],
        draft: Option<&CelDraft>,
        alpha_1280: &[f32],
        bg_mode: BgMode,
        bg_k: Option<usize>,
        roi: [usize; 4],
        face_box_1280: Option<[f64; 4]>,
        verified_eye_boxes: &[[f64; 4]],
        mouth_box_1280: Option<[f64; 4]>,
    ) -> Self {
        let [rx0, ry0, rx1, ry1] = roi;
        let w = rx1.saturating_sub(rx0).max(1);
        let h = ry1.saturating_sub(ry0).max(1);
        let n = w * h;
        let s = w + 1;
        let unit = 1.0f64;
        let ox = rx0 as f64;
        let oy = ry0 as f64;
        let cw = CANVAS_W as usize;

        let mut visible = vec![false; n];
        let mut orig_rgb = vec![[0.0f64; 3]; n];
        let mut hybrid_rgb = vec![[0.0f64; 3]; n];
        let mut draft_rgb = vec![[0.0f64; 3]; n];
        let mut alpha_loc = vec![0.0f64; n];
        let has_draft_rgba = draft.map_or(false, |d| {
            d.cel_preview_rgba.width() == CANVAS_W && d.cel_preview_rgba.height() == CANVAS_H
        });

        for y in 0..h {
            let fy = ry0 + y;
            for x in 0..w {
                let fx = rx0 + x;
                let i = y * w + x;
                let fi = fy * cw + fx;
                visible[i] = bg_mode == BgMode::Keep || fg_mask_1280[fi] >= 128;
                let p_o = orig_1280.get_pixel(fx as u32, fy as u32).0;
                orig_rgb[i] = [p_o[0] as f64, p_o[1] as f64, p_o[2] as f64];
                let p_h = hybrid_1280.get_pixel(fx as u32, fy as u32).0;
                hybrid_rgb[i] = [p_h[0] as f64, p_h[1] as f64, p_h[2] as f64];
                alpha_loc[i] = alpha_1280[fi] as f64;
                if has_draft_rgba {
                    if let Some(d) = draft {
                        let p_d = d.cel_preview_rgba.get_pixel(fx as u32, fy as u32).0;
                        draft_rgb[i] = [p_d[0] as f64, p_d[1] as f64, p_d[2] as f64];
                    }
                }
            }
        }

        let mut weights = vec![16.0f64; n];
        let mut ridge_indices = Vec::new();
        let mut hair_skin_ridge_indices = Vec::new();
        let mut luma = vec![0.0f64; n];
        for i in 0..n {
            let [r, g, b] = orig_rgb[i];
            luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
        let mut ridge_normals = vec![[0.0f64, 1.0f64]; n];

        for y in 0..h {
            let fy = ry0 + y;
            let gy = fy as f64 + 0.5;
            for x in 0..w {
                let fx = rx0 + x;
                let gx = fx as f64 + 0.5;
                let i = y * w + x;
                if !visible[i] {
                    weights[i] = 16.0;
                    continue;
                }
                let fi = fy * cw + fx;
                let [ro, go, bo] = orig_rgb[i];
                let mut loc_g = 0.0f64;
                for (nx, ny) in [
                    (x.saturating_sub(1), y),
                    ((x + 1).min(w - 1), y),
                    (x, y.saturating_sub(1)),
                    (x, (y + 1).min(h - 1)),
                ] {
                    let [nr, ng, nb] = orig_rgb[ny * w + nx];
                    let gd = (((ro - nr).powi(2) + (go - ng).powi(2) + (bo - nb).powi(2)) / 3.0).sqrt();
                    if gd > loc_g {
                        loc_g = gd;
                    }
                }

                let mut is_ridge_px = loc_g > 24.0;
                if let Some(d) = draft {
                    let tr_m = d.thin_ridge_mask.get(fi).copied().unwrap_or(0);
                    let la_m = d.lineart_mask.get(fi).copied().unwrap_or(0);
                    if tr_m > 110 || la_m > 110 {
                        is_ridge_px = true;
                    }
                }

                let in_eye = verified_eye_boxes
                    .iter()
                    .any(|&[ex0, ey0, ex1, ey1]| gx >= ex0 && gx <= ex1 && gy >= ey0 && gy <= ey1);
                let in_mouth = mouth_box_1280
                    .map_or(false, |[mx0, my0, mx1, my1]| gx >= mx0 && gx <= mx1 && gy >= my0 && gy <= my1);
                let in_face_pad = face_box_1280.map_or(true, |[fx0, fy0, fx1, fy1]| {
                    gx >= fx0 - 12.0 && gx <= fx1 + 12.0 && gy >= fy0 - 12.0 && gy <= fy1 + 16.0
                });

                // 解剖显著性分层赋权：双眼 150x / 嘴部 135x / 细眉双眼皮指缝发丝 90x / 肤色轮廓 42x
                let mut wt: f64 = if in_eye {
                    150.0
                } else if in_mouth {
                    135.0
                } else if is_ridge_px && in_face_pad {
                    90.0
                } else if in_face_pad {
                    42.0
                } else if is_ridge_px {
                    55.0
                } else {
                    18.0
                };
                if in_face_pad
                    && !in_eye
                    && !in_mouth
                    && ((x > 0 && !visible[i - 1])
                        || (x + 1 < w && !visible[i + 1])
                        || (y > 0 && !visible[i - w])
                        || (y + 1 < h && !visible[i + w]))
                {
                    wt = wt.max(48.0);
                }
                weights[i] = wt;

                if is_ridge_px {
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
                if let Some(d) = draft {
                    if let Some(reg) = d
                        .label_map
                        .get(fi)
                        .and_then(|&rid| if rid >= 0 { d.regions.get(rid as usize) } else { None })
                    {
                        use zx_core::palette::ColorSlot;
                        let is_hair = matches!(reg.slot, ColorSlot::HairBase | ColorSlot::HairShadow);
                        let is_skin = matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow);
                        if is_hair || is_skin {
                            let mut adj_other = false;
                            for (dx, dy) in [(-4isize, 0), (4, 0), (0, -4), (0, 4)] {
                                let npx = (fx as isize + dx).clamp(0, CANVAS_W as isize - 1) as usize;
                                let npy = (fy as isize + dy).clamp(0, CANVAS_H as isize - 1) as usize;
                                let ndi = npy * cw + npx;
                                if let Some(nreg) = d
                                    .label_map
                                    .get(ndi)
                                    .and_then(|&rid| if rid >= 0 { d.regions.get(rid as usize) } else { None })
                                {
                                    if (is_hair && matches!(nreg.slot, ColorSlot::Skin | ColorSlot::SkinShadow))
                                        || (is_skin && matches!(nreg.slot, ColorSlot::HairBase | ColorSlot::HairShadow))
                                    {
                                        adj_other = true;
                                        break;
                                    }
                                }
                            }
                            if adj_other {
                                hair_skin_ridge_indices.push(i);
                            }
                        }
                    }
                }
            }
        }

        let mut loss = vec![vec![0.0f64; n]; NUM_PALETTE];
        let mut base_loss = vec![0.0f64; n];
        let mut orig_labels = vec![EMPTY_COLOR as u8; n];

        for i in 0..n {
            let wt = weights[i];
            if !visible[i] {
                for k in 0..NUM_PALETTE {
                    loss[k][i] = TRANSPARENT_SPILL_PENALTY * wt;
                }
                base_loss[i] = 0.0;
            } else {
                let [ro, go, bo] = orig_rgb[i];
                let [rh, gh, bh] = hybrid_rgb[i];
                let (rd, gd, bd, alpha_d) = if has_draft_rgba {
                    let [dr, dgr, db] = draft_rgb[i];
                    (dr, dgr, db, alpha_loc[i])
                } else {
                    (ro, go, bo, 0.0)
                };
                let oma = 1.0 - alpha_d;
                let raw_k_loc = nearest_palette_raw_rgb(ro, go, bo);
                let mut loc_g_chk = 0.0f64;
                if matches!(raw_k_loc, 18 | 5) {
                    let gx_w = i % w;
                    let gy_w = i / w;
                    for (nx, ny) in [
                        (gx_w.saturating_sub(1), gy_w),
                        ((gx_w + 1).min(w - 1), gy_w),
                        (gx_w, gy_w.saturating_sub(1)),
                        (gx_w, (gy_w + 1).min(h - 1)),
                    ] {
                        let [nr, ng, nb] = orig_rgb[ny * w + nx];
                        let gd = (((ro - nr).powi(2) + (go - ng).powi(2) + (bo - nb).powi(2)) / 3.0).sqrt();
                        if gd > loc_g_chk {
                            loc_g_chk = gd;
                        }
                    }
                }
                let draft_k_loc = nearest_palette_raw_rgb(rd, gd, bd);
                let penalize_aa_speckle = loc_g_chk >= 16.0
                    && !is_warm_skin_rgb(ro, go, bo)
                    && matches!(raw_k_loc, 18 | 5)
                    && !matches!(draft_k_loc, 18 | 5);
                let mut min_d = f64::INFINITY;
                let mut min_k = 0usize;
                let mut max_d = 0.0f64;
                let mut ds = [0.0f64; NUM_PALETTE];
                for k in 0..NUM_PALETTE {
                    let pal = PALETTE_RGB[k];
                    let mut bias = palette_penalty_bias(rh, gh, bh, k);
                    if penalize_aa_speckle && matches!(k, 18 | 5) {
                        bias += 48.0;
                    }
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

        let mut fg_cx_sum = 0.0f64;
        let mut fg_cy_sum = 0.0f64;
        let mut fg_cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                if visible[y * w + x] {
                    fg_cx_sum += (x as f64 + 0.5) * unit + ox;
                    fg_cy_sum += (y as f64 + 0.5) * unit + oy;
                    fg_cnt += 1;
                }
            }
        }
        let fg_centroid = if fg_cnt > 0 {
            (fg_cx_sum / fg_cnt as f64, fg_cy_sum / fg_cnt as f64)
        } else {
            (ox + w as f64 * 0.5, oy + h as f64 * 0.5)
        };

        Self {
            w,
            h,
            n,
            s,
            unit,
            ox,
            oy,
            has_keep_bg: bg_mode == BgMode::Keep,
            fg_centroid,
            visible,
            orig_labels,
            pix_weights: weights,
            loss,
            base_loss,
            costs,
            err,
            owner,
            current,
            ridge_indices,
            hair_skin_ridge_indices,
            ridge_normals,
        }
    }

    #[inline]
    fn compute_canvas(&self, spans: &mut ScanSpans, step: &SmoothStep) {
        spans.compute_at(step, self.w, self.h, self.unit, self.ox, self.oy);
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

    /// 五官防覆写与防眼部竖条/灰杠切穿门控（不修改 $O(H)$ `eval_best_color` 扫描线）：
    /// 1. 当 `area >= 1200` 大块覆盖 `verified_eye_boxes`/`mouth_box` 内 `protected` 正确像素比例 `> 25%` 且未显著降低净误差；
    /// 2. 或当任意非高亮/非保护层（`area >= 120`，不论肤色还是灰影色）切入任一 `verified_eye_boxes` 中心 60% 核心区
    ///    并覆盖 `> 12%` 受保护虹膜/高光/眼白正确像素时，返回需要退避的最小 `protected` 层索引 `Some(first_prot_pos)`。
    fn check_face_overwrite_gate(
        &self,
        cand: &SmoothStep,
        steps: &[SmoothStep],
        verified_eye_boxes: &[[f64; 4]],
        mouth_box: Option<[f64; 4]>,
    ) -> Option<usize> {
        let area = cand.w * cand.h;
        if cand.full_bg || cand.is_highlight || cand.protected || cand.is_face_base || area < 120.0 {
            return None;
        }
        if verified_eye_boxes.is_empty() && mouth_box.is_none() {
            return None;
        }
        let rad = 0.5 * cand.w.hypot(cand.h) + 2.0;
        let cx0 = cand.cx - rad;
        let cy0 = cand.cy - rad;
        let cx1 = cand.cx + rad;
        let cy1 = cand.cy + rad;
        let intersects_box = |b: [f64; 4]| cx0 < b[2] && cx1 > b[0] && cy0 < b[3] && cy1 > b[1];
        let eye_core_box = |b: [f64; 4]| {
            let bw = b[2] - b[0];
            let bh = b[3] - b[1];
            [
                b[0] + bw * 0.20,
                b[1] + bh * 0.20,
                b[2] - bw * 0.20,
                b[3] - bh * 0.20,
            ]
        };
        let hits_eye = verified_eye_boxes.iter().any(|&b| intersects_box(b));
        let hits_eye_core = verified_eye_boxes
            .iter()
            .any(|&b| intersects_box(eye_core_box(b)));
        let hits_mouth = mouth_box.map_or(false, intersects_box);
        if area < 140.0 && !hits_eye_core && !hits_mouth {
            return None;
        }
        if !hits_eye && !hits_mouth {
            return None;
        }

        let mut spans = ScanSpans::new(self.h);
        self.compute_canvas(&mut spans, cand);
        let lk = &self.loss[cand.k];
        let mut roi_total = 0usize;
        let mut prot_correct_covered = 0usize;
        let mut core_total = 0usize;
        let mut core_prot_covered = 0usize;
        let mut roi_net_gain = 0.0f64;
        let mut roi_wt_sum = 0.0f64;
        let mut min_prot_idx = usize::MAX;

        spans.for_each_row(|y, l, r| {
            let gy = (y as f64 + 0.5) * self.unit + self.oy;
            let row = y * self.w;
            for x in l..r {
                let gx = (x as f64 + 0.5) * self.unit + self.ox;
                let in_eye = verified_eye_boxes
                    .iter()
                    .any(|&[x0, y0, x1, y1]| gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1);
                let in_core = verified_eye_boxes.iter().any(|&b| {
                    let [x0, y0, x1, y1] = eye_core_box(b);
                    gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1
                });
                let in_mouth = mouth_box
                    .map_or(false, |[x0, y0, x1, y1]| gx >= x0 && gx <= x1 && gy >= y0 && gy <= y1);
                if !in_eye && !in_mouth {
                    continue;
                }
                roi_total += 1;
                if in_core {
                    core_total += 1;
                }
                let i = row + x;
                let wt_i = self.pix_weights[i].max(1.0);
                roi_wt_sum += wt_i;
                let diff = self.err[i] - lk[i];
                roi_net_gain += diff;
                let ow = self.owner[i];
                if ow >= 0 && (ow as usize) < steps.len() {
                    let ow_u = ow as usize;
                    if steps[ow_u].protected {
                        min_prot_idx = min_prot_idx.min(ow_u);
                        if self.err[i] <= 12.0 * wt_i || diff < 0.0 {
                            prot_correct_covered += 1;
                            if in_core {
                                core_prot_covered += 1;
                            }
                        }
                    }
                }
            }
        });

        if min_prot_idx < steps.len()
            && ((hits_eye_core && core_prot_covered > 0)
                || (area >= 140.0
                    && roi_total > 0
                    && prot_correct_covered * 100 > roi_total * 12
                    && roi_net_gain <= roi_wt_sum * 10.0)
                || ((hits_eye_core || hits_mouth)
                    && (core_total > 0 || roi_total > 0)
                    && matches!(cand.k, 18 | 5))
                || (hits_mouth
                    && roi_total > 0
                    && prot_correct_covered * 100 > roi_total * 12
                    && roi_net_gain <= roi_wt_sum * 12.0))
        {
            Some(min_prot_idx)
        } else {
            None
        }
    }

    fn apply_top_step(&mut self, step: &SmoothStep, idx: i32, spans: &mut ScanSpans) {
        self.compute_canvas(spans, step);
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
        self.eval_under_best_pos_capped(step, num_steps, min_pos, spans)
    }

    fn eval_under_best_pos_capped(
        &self,
        step: &SmoothStep,
        max_pos: usize,
        min_pos: usize,
        spans: &mut ScanSpans,
    ) -> (usize, f64) {
        let cap = max_pos;
        self.compute_canvas(spans, step);
        let lk = &self.loss[step.k];
        let mut gains = vec![0.0f64; cap + 1];
        spans.for_each_row(|y, l, r| {
            let row = y * self.w;
            for x in l..r {
                let i = row + x;
                let ow = self.owner[i];
                let slot = (ow + 1).clamp(0, cap as i32) as usize;
                gains[slot] += self.err[i] - lk[i];
            }
        });
        let mut acc = 0.0f64;
        let mut best_pos = min_pos.min(cap);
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
            self.compute_canvas(sp, cand);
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
            self.compute_canvas(sp, cand);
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
        self.compute_canvas(spans, &best);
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
        self.compute_canvas(spans, step);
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
            self.compute_canvas(spans, st);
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

/// 精确旋转包围盒重叠判定：任何非全画布背景 (`area < 0.45 * canvas_area`) 的形状
/// 只要与 `face_box`、`verified_eye_boxes` 或 `mouth_box` 相交，即严禁使用 `SHAPE_RECT`。
#[inline]
fn step_overlaps_face_or_eyes(
    step: &SmoothStep,
    face_box: Option<[f64; 4]>,
    eye_boxes: &[[f64; 4]],
    mouth_box: Option<[f64; 4]>,
) -> bool {
    if step.full_bg || step.w * step.h >= 0.45 * (CANVAS_W as f64 * CANVAS_H as f64) {
        return false;
    }
    let rad = (step.rot as f64).to_radians();
    let cs = rad.cos().abs();
    let sn = rad.sin().abs();
    let hx = 0.5 * (cs * step.w + sn * step.h) + 2.0;
    let hy = 0.5 * (sn * step.w + cs * step.h) + 2.0;
    let sx0 = step.cx - hx;
    let sy0 = step.cy - hy;
    let sx1 = step.cx + hx;
    let sy1 = step.cy + hy;
    let hit = |b: [f64; 4]| sx0 < b[2] && sx1 > b[0] && sy0 < b[3] && sy1 > b[1];
    face_box.map_or(false, hit)
        || eye_boxes.iter().any(|&b| hit(b))
        || mouth_box.map_or(false, hit)
}

/// 从 `simplify_structure` 挖掘连通域 PCA 种子、3点 RANSAC 圆弧/凹弧反切 (`curves`/`anchors`)、
/// 局部暗点 (`marks=3`) 与 `Outline-Under-Fill` 闭合描边底框对。
fn extract_structure_seeds(
    st: &StructureInfo,
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
) -> (Vec<SmoothStep>, Vec<SmoothStep>, Vec<(SmoothStep, SmoothStep)>) {
    let w = st.w;
    let h = st.h;
    let n = w * h;
    let mut visited = vec![false; n];
    let mut seeds = Vec::with_capacity(256);
    let mut accents = Vec::with_capacity(24);
    let mut outline_pairs: Vec<(SmoothStep, SmoothStep)> = Vec::with_capacity(32);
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
                let rect_cand = legalize_1280(
                    SHAPE_RECT,
                    k,
                    mx * STRUCT_UNIT,
                    my * STRUCT_UNIT,
                    maj * STRUCT_UNIT,
                    min_ax * STRUCT_UNIT,
                    rot,
                );
                if !step_overlaps_face_or_eyes(
                    &rect_cand,
                    face_box_1280,
                    verified_eye_boxes,
                    mouth_box_1280,
                ) {
                    seeds.push(rect_cand);
                }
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

        // Outline-Under-Fill 底框先行：带强深色轮廓的闭环体，优先生成放大 14..18px 的 19 炭黑 / 4 栗褐底框 + 内填色块对
        if !is_accent_comp && q.len() >= 120 && border_pts.len() >= 16 && !matches!(k, 19 | 4) {
            let mut dark_border = 0usize;
            let mut vote_19 = 0usize;
            let mut vote_4 = 0usize;
            for &(_, _, nlbl) in &border_pts {
                if nlbl >= 0 && (nlbl as usize) < st.colors.len() {
                    let nc = st.colors[nlbl as usize];
                    let lum = 0.299 * nc[0] + 0.587 * nc[1] + 0.114 * nc[2];
                    if lum <= 84.0 {
                        dark_border += 1;
                        let nk = nearest_palette_rgb(nc[0], nc[1], nc[2]);
                        if nk == 4 {
                            vote_4 += 1;
                        } else {
                            vote_19 += 1;
                        }
                    }
                }
            }
            if dark_border * 100 >= border_pts.len() * 28 {
                let dark_k = if vote_4 > vote_19 { 4 } else { 19 };
                let mut o_base = legalize_1280(
                    SHAPE_ELLIPSE,
                    dark_k,
                    mx * STRUCT_UNIT,
                    my * STRUCT_UNIT,
                    maj * STRUCT_UNIT + 16.0,
                    min_ax * STRUCT_UNIT + 16.0,
                    rot,
                );
                o_base.is_outline_base = true;
                outline_pairs.push((o_base, ell));
            }
        }
    }

    (seeds, accents, outline_pairs)
}

fn refine_top_candidate(
    canvas: &SmoothCanvas,
    init: SmoothStep,
    mode: SolverMode,
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
    exact: bool,
    is_master: bool,
) -> (SmoothStep, f64, f64) {
    let mut spans = ScanSpans::new(canvas.h);
    let mut best = init;
    if best.shape_id == SHAPE_RECT
        && step_overlaps_face_or_eyes(&best, face_box_1280, verified_eye_boxes, mouth_box_1280)
    {
        best.shape_id = SHAPE_ELLIPSE;
    }

    // transparent 模式下若初始种子超限，先向前景质心收缩/平移拉回合法域，避免末尾突然清零触发早停
    canvas.compute_canvas(&mut spans, &best);
    if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(&spans, i32::MAX) {
        let (fcx, fcy) = canvas.fg_centroid;
        let mut pulled: Option<SmoothStep> = None;
        'pull_outer: for &scale in &[0.86, 0.72, 0.58, 0.44] {
            for &t in &[0.0, 0.22, 0.45, 0.70] {
                let mut cand = legalize_1280(
                    best.shape_id,
                    best.k,
                    best.cx + (fcx - best.cx) * t,
                    best.cy + (fcy - best.cy) * t,
                    (best.w * scale).max(MIN_SIZE),
                    (best.h * scale).max(MIN_SIZE),
                    best.rot,
                );
                cand.is_highlight = init.is_highlight;
                cand.protected = init.protected;
                cand.is_outline_base = init.is_outline_base;
                cand.is_face_base = init.is_face_base;
                if cand.shape_id == SHAPE_RECT
                    && step_overlaps_face_or_eyes(
                        &cand,
                        face_box_1280,
                        verified_eye_boxes,
                        mouth_box_1280,
                    )
                {
                    cand.shape_id = SHAPE_ELLIPSE;
                }
                canvas.compute_canvas(&mut spans, &cand);
                if !canvas.exceeds_transparent_spill(&spans, i32::MAX) {
                    pulled = Some(cand);
                    break 'pull_outer;
                }
            }
        }
        match pulled {
            Some(p) => {
                best = p;
                canvas.compute_canvas(&mut spans, &best);
            }
            None => {
                return (best, f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
        }
    }

    let keep_fixed_k = init.is_highlight || init.is_face_base;
    let (mut best_k, mut best_raw) = if keep_fixed_k {
        (init.k, canvas.eval_color(&spans, init.k))
    } else {
        canvas.eval_best_color(&spans)
    };
    best.k = best_k;
    best.is_highlight = init.is_highlight;
    best.protected = init.protected;
    best.is_outline_base = init.is_outline_base;
    best.is_face_base = init.is_face_base;
    let mut best_score = best_raw * shape_mode_bias(best.shape_id, mode);

    let step_sizes: &[f64] = if exact {
        &[10.0, 4.0, 2.0, 1.0]
    } else if is_master {
        &[24.0, 12.0, 6.0, 3.0, 1.0]
    } else {
        &[36.0, 16.0, 7.0, 3.0, 1.0]
    };

    for &d in step_sizes {
        let mut improved = true;
        let mut iters = 0usize;
        while improved && iters < 10 {
            improved = false;
            iters += 1;
            let base_deltas: [(f64, f64, f64, f64); 12] = [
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
            ];
            let coupled_deltas: [(f64, f64, f64, f64); 2] = [
                (0.0, 0.0, d, -d),
                (0.0, 0.0, -d, d),
            ];
            let iter_deltas = base_deltas
                .iter()
                .chain(if is_master && !exact {
                    coupled_deltas.iter()
                } else {
                    [].iter()
                });
            for &(dcx, dcy, dw, dh) in iter_deltas {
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
                cand.protected = init.protected;
                cand.is_outline_base = init.is_outline_base;
                cand.is_face_base = init.is_face_base;
                if cand.shape_id == SHAPE_RECT
                    && step_overlaps_face_or_eyes(
                        &cand,
                        face_box_1280,
                        verified_eye_boxes,
                        mouth_box_1280,
                    )
                {
                    continue;
                }
                canvas.compute_canvas(&mut spans, &cand);
                if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(&spans, i32::MAX) {
                    continue;
                }
                let (ck, raw) = if keep_fixed_k {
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

    let rot_steps: &[i32] = if exact {
        &[12, 5, 2, 1]
    } else if is_master {
        &[30, 12, 5, 2, 1]
    } else {
        &[24, 9, 3, 1]
    };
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
            cand.protected = init.protected;
            cand.is_outline_base = init.is_outline_base;
            cand.is_face_base = init.is_face_base;
            if cand.shape_id == SHAPE_RECT
                && step_overlaps_face_or_eyes(
                    &cand,
                    face_box_1280,
                    verified_eye_boxes,
                    mouth_box_1280,
                )
            {
                continue;
            }
            canvas.compute_canvas(&mut spans, &cand);
            if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(&spans, i32::MAX) {
                continue;
            }
            let (ck, raw) = if keep_fixed_k {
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

    // 尝试同位置切换简洁凸几何基元（面部与眼眶区域严禁 SHAPE_RECT）
    let hits_face = step_overlaps_face_or_eyes(
        &best,
        face_box_1280,
        verified_eye_boxes,
        mouth_box_1280,
    );
    let alt_shapes = if mode == SolverMode::FineCarve {
        if hits_face {
            &[
                SHAPE_ELLIPSE,
                SHAPE_TRIANGLE,
                SHAPE_TRAPEZOID,
                SHAPE_PARALLELOGRAM,
                SHAPE_HEXAGON,
            ][..]
        } else {
            &[
                SHAPE_ELLIPSE,
                SHAPE_RECT,
                SHAPE_TRIANGLE,
                SHAPE_TRAPEZOID,
                SHAPE_PARALLELOGRAM,
                SHAPE_HEXAGON,
            ][..]
        }
    } else if hits_face {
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
        cand.protected = init.protected;
        cand.is_outline_base = init.is_outline_base;
        cand.is_face_base = init.is_face_base;
        if cand.shape_id == SHAPE_RECT
            && step_overlaps_face_or_eyes(
                &cand,
                face_box_1280,
                verified_eye_boxes,
                mouth_box_1280,
            )
        {
            continue;
        }
        canvas.compute_canvas(&mut spans, &cand);
        if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(&spans, i32::MAX) {
            continue;
        }
        let (ck, raw) = if keep_fixed_k {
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
    best.protected = init.protected;
    best.is_outline_base = init.is_outline_base;
    best.is_face_base = init.is_face_base;
    canvas.compute_canvas(&mut spans, &best);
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
    canvas.compute_canvas(&mut sp_a, &init_a);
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
        canvas.compute_canvas(sa, ca);
        canvas.compute_canvas(sb, cb);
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
        canvas.compute_canvas(sa, ca);
        canvas.compute_canvas(sb, cb);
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
        if e <= 16.0 * canvas.pix_weights[i].max(1.0) || canvas.orig_labels[i] >= NUM_PALETTE as u8 {
            continue;
        }
        let cx = ((i % canvas.w) as f64 + 0.5) * canvas.unit + canvas.ox;
        let cy = ((i / canvas.w) as f64 + 0.5) * canvas.unit + canvas.oy;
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
            let cx = ((idx % canvas.w) as f64 + 0.5) * canvas.unit + canvas.ox;
            let cy = ((idx / canvas.w) as f64 + 0.5) * canvas.unit + canvas.oy;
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
            let cx = ((idx % canvas.w) as f64 + 0.5) * canvas.unit + canvas.ox;
            let cy = ((idx / canvas.w) as f64 + 0.5) * canvas.unit + canvas.oy;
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

    let mut pairs = Vec::with_capacity(selected.len() * 2 + 8);
    // 发际边界优先强化 4 栗褐 / 11 藏蓝 Paired Carve 细发丝，彻底隔离白发与白肌
    if !canvas.hair_skin_ridge_indices.is_empty() {
        let mut hs_high: Vec<(f64, usize)> = canvas
            .hair_skin_ridge_indices
            .iter()
            .filter_map(|&idx| {
                let e = canvas.err[idx];
                if e > 12.0 * canvas.pix_weights[idx].max(1.0) {
                    Some((e, idx))
                } else {
                    None
                }
            })
            .collect();
        hs_high.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut hs_picked: Vec<(f64, f64)> = Vec::new();
        for (_, idx) in hs_high.into_iter().take(24) {
            let cx = ((idx % canvas.w) as f64 + 0.5) * canvas.unit + canvas.ox;
            let cy = ((idx / canvas.w) as f64 + 0.5) * canvas.unit + canvas.oy;
            if hs_picked.iter().any(|&(px, py)| (px - cx).hypot(py - cy) < 12.0) {
                continue;
            }
            hs_picked.push((cx, cy));
            let [nx, ny] = canvas.ridge_normals[idx];
            let rot_tang = (ny.atan2(nx).to_degrees() + 90.0).round() as i32;
            let k_sep = if canvas.loss[4][idx] <= canvas.loss[11][idx] { 4 } else { 11 };
            for &sgn in &[1.0f64, -1.0f64] {
                let sx = ((cx - canvas.ox + 7.5 * sgn * nx) / canvas.unit).round() as isize;
                let sy = ((cy - canvas.oy + 7.5 * sgn * ny) / canvas.unit).round() as isize;
                if sx < 0 || sx >= canvas.w as isize || sy < 0 || sy >= canvas.h as isize {
                    continue;
                }
                let ni = (sy as usize) * canvas.w + (sx as usize);
                if !canvas.visible[ni] {
                    continue;
                }
                let k_cover = canvas.orig_labels[ni] as usize;
                if k_cover >= NUM_PALETTE || k_cover == k_sep {
                    continue;
                }
                let a = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_sep,
                    cx + 2.0 * sgn * nx,
                    cy + 2.0 * sgn * ny,
                    32.0,
                    MIN_SIZE,
                    rot_tang,
                );
                let b = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_cover,
                    cx + 6.5 * sgn * nx,
                    cy + 6.5 * sgn * ny,
                    36.0,
                    12.0,
                    rot_tang,
                );
                pairs.push((a, b));
            }
            if hs_picked.len() >= 3 {
                break;
            }
        }
    }

    for (cx, cy, idx) in selected {
        let k_ridge = canvas.orig_labels[idx] as usize;
        let [nx, ny] = canvas.ridge_normals[idx];
        let rot_tang = (ny.atan2(nx).to_degrees() + 90.0).round() as i32;
        for &sgn in &[1.0f64, -1.0f64] {
            let sx = ((cx - canvas.ox + 8.0 * sgn * nx) / canvas.unit).round() as isize;
            let sy = ((cy - canvas.oy + 8.0 * sgn * ny) / canvas.unit).round() as isize;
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
                    cx + 3.6 * sgn * nx,
                    cy + 3.6 * sgn * ny,
                    len,
                    MIN_SIZE,
                    rot_tang,
                );
                let b = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_cover,
                    cx + 5.2 * sgn * nx,
                    cy + 5.2 * sgn * ny,
                    len + 2.0,
                    MIN_SIZE,
                    rot_tang,
                );
                pairs.push((a, b));
                let a2 = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_ridge,
                    cx + 2.5 * sgn * nx,
                    cy + 2.5 * sgn * ny,
                    len,
                    MIN_SIZE,
                    rot_tang,
                );
                let b2 = legalize_1280(
                    SHAPE_ELLIPSE,
                    k_cover,
                    cx + 6.5 * sgn * nx,
                    cy + 6.5 * sgn * ny,
                    len + 4.0,
                    12.0,
                    rot_tang,
                );
                pairs.push((a2, b2));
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
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
    step_num: usize,
    rng: &mut Lcg32,
    mode: SolverMode,
    pool_size: usize,
) -> Vec<SmoothStep> {
    let mut pool = Vec::with_capacity(pool_size + 64);
    let clean_step = |mut st: SmoothStep| -> SmoothStep {
        if st.shape_id == SHAPE_RECT
            && step_overlaps_face_or_eyes(&st, face_box_1280, verified_eye_boxes, mouth_box_1280)
        {
            st.shape_id = SHAPE_ELLIPSE;
        }
        st
    };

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
        let gx = ((base.cx - canvas.ox) / canvas.unit).clamp(0.0, (canvas.w - 1) as f64) as usize;
        let gy = ((base.cy - canvas.oy) / canvas.unit).clamp(0.0, (canvas.h - 1) as f64) as usize;
        if canvas.err[gy * canvas.w + gx] > 6.0 * canvas.pix_weights[gy * canvas.w + gx].max(1.0)
            || rng.next_f64() < 0.35
        {
            pool.push(clean_step(base));
        }
    }

    // 脸底打好后 (step >= 6) 注入无特权实测五官/高光/腮红候选种子（严格凭全局画布净增益竞争！）
    if step_num >= 6 {
        for &fs in face_seeds {
            pool.push(clean_step(fs));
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
        let cx = (gx as f64 + 0.5) * canvas.unit + canvas.ox;
        let cy = (gy as f64 + 0.5) * canvas.unit + canvas.oy;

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
            let bcx = ((x0 + x1) as f64 * 0.5 + 0.5) * canvas.unit + canvas.ox;
            let bcy = ((y0 + y1) as f64 * 0.5 + 0.5) * canvas.unit + canvas.oy;
            let r_sid = rng.next_f64();
            let sid = if r_sid < 0.85 {
                SHAPE_ELLIPSE
            } else if r_sid < 0.93 {
                SHAPE_TRAPEZOID
            } else {
                SHAPE_PARALLELOGRAM
            };
            pool.push(clean_step(legalize_1280(sid, lbl as usize, bcx, bcy, bw, bh, 0)));
        } else if !in_face && roll < 0.30 && canvas.err[idx] > 14.0 {
            // 四角星凹切 / 交叉瘦椭圆探针：针对正交四臂延伸而对角凹陷的高对比星芒，注入交叉瘦椭圆、45°菱芯与对角凹切椭圆
            let lbl = canvas.orig_labels[idx];
            let probe = |dx: isize, dy: isize| -> Option<u8> {
                let nx = gx as isize + dx;
                let ny = gy as isize + dy;
                if nx >= 0 && nx < canvas.w as isize && ny >= 0 && ny < canvas.h as isize {
                    Some(canvas.orig_labels[(ny as usize) * canvas.w + (nx as usize)])
                } else {
                    None
                }
            };
            let arm = (10.0 / canvas.unit).round().max(4.0) as isize;
            let diag = (6.5 / canvas.unit).round().max(3.0) as isize;
            let arm_hits = [(arm, 0), (-arm, 0), (0, arm), (0, -arm)]
                .iter()
                .filter(|&&(dx, dy)| probe(dx, dy) == Some(lbl))
                .count();
            let diag_diff = [(diag, diag), (-diag, diag), (diag, -diag), (-diag, -diag)]
                .iter()
                .filter(|&&(dx, dy)| probe(dx, dy).map_or(false, |dl| dl != lbl))
                .count();
            if arm_hits >= 2 && diag_diff >= 3 {
                let span_l = (26.0 + rng.next_f64() * 34.0).clamp(18.0, 74.0);
                let arm_t = (10.2 + rng.next_f64() * 5.0).clamp(MIN_SIZE, 16.0);
                pool.push(clean_step(legalize_1280(SHAPE_ELLIPSE, lbl as usize, cx, cy, span_l, arm_t, 0)));
                pool.push(clean_step(legalize_1280(SHAPE_ELLIPSE, lbl as usize, cx, cy, arm_t, span_l, 0)));
                let core_sz = (span_l * 0.42).max(MIN_SIZE);
                pool.push(clean_step(legalize_1280(SHAPE_RECT, lbl as usize, cx, cy, core_sz, core_sz, 45)));
                let d_off = (span_l * 0.34).max(7.5);
                let cut_sz = (span_l * 0.48).max(12.0);
                for &(sx, sy) in &[(-1.0f64, -1.0f64), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    pool.push(clean_step(legalize_1280(
                        SHAPE_ELLIPSE,
                        0,
                        cx + sx * d_off,
                        cy + sy * d_off,
                        cut_sz,
                        cut_sz,
                        45,
                    )));
                }
            } else {
                let s1 = (12.0 + rng.next_f64().powf(1.5) * 44.0).max(MIN_SIZE);
                let s2 = (10.0 + rng.next_f64() * 14.0).max(MIN_SIZE);
                pool.push(clean_step(legalize_1280(SHAPE_ELLIPSE, lbl as usize, cx, cy, s1, s2, (rng.next_usize(4) * 45) as i32)));
            }
        } else if roll < 0.48 && gx_d.hypot(gy_d) > 1.5 {
            // 沿标签轮廓 / 残差梯度切线方向的窄椭圆、10.2px 平行四边形斜发丝与锐尖三角
            let tangent_deg = (90.0 + gy_d.atan2(gx_d).to_degrees()).round() as i32;
            let r_edge = rng.next_f64();
            if r_edge < 0.72 {
                let len = 14.0 + rng.next_f64().powi(2) * prog_spread.clamp(40.0, 220.0);
                let thick = 10.0 + rng.next_f64().powi(2) * 32.0;
                pool.push(clean_step(legalize_1280(
                    SHAPE_ELLIPSE,
                    0,
                    cx,
                    cy,
                    len,
                    thick,
                    tangent_deg,
                )));
            } else if r_edge < 0.88 {
                // 10.2px SHAPE_PARALLELOGRAM 斜向锐发丝与阴影斜线
                let len = 26.0 + rng.next_f64().powi(2) * prog_spread.clamp(48.0, 145.0);
                pool.push(clean_step(legalize_1280(
                    SHAPE_PARALLELOGRAM,
                    0,
                    cx,
                    cy,
                    len,
                    10.2,
                    tangent_deg,
                )));
            } else {
                // 旋转窄三角尖刺（发尖 / 锯齿裂边）
                let len = 24.0 + rng.next_f64().powi(2) * prog_spread.clamp(36.0, 110.0);
                let thick = 10.2 + rng.next_f64() * 14.0;
                pool.push(clean_step(legalize_1280(
                    SHAPE_TRIANGLE,
                    0,
                    cx,
                    cy,
                    thick,
                    len,
                    tangent_deg,
                )));
            }
        } else if roll < 0.74 {
            // 渐进 spread 尺度的平滑基元探索（面部/眼眶禁用 SHAPE_RECT）
            let mut sid = shapes_pool[rng.next_usize(shapes_pool.len())];
            if in_face && sid == SHAPE_RECT {
                sid = SHAPE_ELLIPSE;
            }
            let s1 = (10.0 + rng.next_f64().powf(1.6) * prog_spread).max(MIN_SIZE);
            let s2 = (10.0 + rng.next_f64().powf(1.6) * (prog_spread * 0.85)).max(MIN_SIZE);
            let rot = rng.next_usize(360) as i32;
            pool.push(clean_step(legalize_1280(sid, 0, cx, cy, s1, s2, rot)));
        } else {
            // 多尺度广域基元（保证中后期暴露的新大色块/衣领/天空仍可被及时捕获）
            let mut sid = shapes_pool[rng.next_usize(shapes_pool.len())];
            if in_face && sid == SHAPE_RECT {
                sid = SHAPE_ELLIPSE;
            }
            let scale_span = ((canvas.w as f64 * canvas.unit) / CANVAS_W as f64).clamp(0.18, 1.0);
            let s1 = 10.0 + rng.next_f64().powf(2.2) * (440.0 * scale_span);
            let s2 = 10.0 + rng.next_f64().powf(2.2) * (360.0 * scale_span);
            let rot = if rng.next_f64() < 0.25 {
                ((rng.next_usize(8) * 45) as i32).rem_euclid(360)
            } else {
                rng.next_usize(360) as i32
            };
            pool.push(clean_step(legalize_1280(sid, 0, cx, cy, s1, s2, rot)));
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
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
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
        let bcx = mx * canvas.unit + canvas.ox;
        let bcy = my * canvas.unit + canvas.oy;
        let probe_rect = legalize_1280(
            SHAPE_RECT,
            best_k,
            bcx,
            bcy,
            maj * canvas.unit,
            min_ax * canvas.unit,
            rot,
        );
        let in_face = step_overlaps_face_or_eyes(
            &probe_rect,
            face_box_1280,
            verified_eye_boxes,
            mouth_box_1280,
        );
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
        canvas.compute_canvas(&mut spans, &refined);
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
#[allow(clippy::too_many_arguments)]
fn tidy_contours(
    orig_grid: &WorkingImage,
    canvas: &SmoothCanvas,
    steps: &mut Vec<SmoothStep>,
    passes: usize,
    has_locked_bg: bool,
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
) {
    let start_idx = if has_locked_bg { 1 } else { 0 };
    tidy_contours_range(
        orig_grid,
        canvas,
        steps,
        passes,
        start_idx,
        face_box_1280,
        verified_eye_boxes,
        mouth_box_1280,
    );
}

#[allow(clippy::too_many_arguments)]
fn tidy_contours_range(
    orig_grid: &WorkingImage,
    canvas: &SmoothCanvas,
    steps: &mut Vec<SmoothStep>,
    passes: usize,
    start_idx: usize,
    face_box_1280: Option<[f64; 4]>,
    verified_eye_boxes: &[[f64; 4]],
    mouth_box_1280: Option<[f64; 4]>,
) {
    if steps.len() <= start_idx.max(1) || passes == 0 {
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

    let inv_u = 1.0 / canvas.unit;
    let update_cached = |st: &SmoothStep, sp: &mut ScanSpans, bb: &mut [usize; 4]| {
        canvas.compute_canvas(sp, st);
        if st.full_bg {
            *bb = [0, 0, w, h];
        } else {
            let rad_px = (0.5 * st.w.hypot(st.h) * inv_u).ceil() as usize + 2;
            let cx_g = ((st.cx - canvas.ox) * inv_u).floor().clamp(0.0, w as f64) as usize;
            *bb = [
                cx_g.saturating_sub(rad_px),
                sp.lo,
                (cx_g + rad_px).min(w),
                sp.hi,
            ];
        }
    };

    // 预计算每层静态跨度与局部 bbox，后续仅增量更新发生变更的图层
    let mut cached_spans: Vec<ScanSpans> = vec![ScanSpans::new(h); steps.len()];
    let mut cached_bbox: Vec<[usize; 4]> = vec![[0, 0, 0, 0]; steps.len()];
    for (k_idx, st) in steps.iter().enumerate() {
        update_cached(st, &mut cached_spans[k_idx], &mut cached_bbox[k_idx]);
    }

    for _pass in 0..passes {
        front.fill(-1);
        let mut drop_flags = vec![false; steps.len()];
        let mut any_changed = false;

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
            if cur.protected || cur.is_outline_base {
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
                canvas.compute_canvas(&mut spans, cand);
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
            if best.shape_id == SHAPE_RECT
                && step_overlaps_face_or_eyes(
                    &best,
                    face_box_1280,
                    verified_eye_boxes,
                    mouth_box_1280,
                )
            {
                best.shape_id = SHAPE_ELLIPSE;
            }
            let mut best_sc = eval_mrf(&best);

            // 禁止非保护层在 tidy_contours 扩边时新增吞噬下方 protected 五官/高光/嘴层像素
            let mut prot_below_pts: Vec<usize> = Vec::new();
            let mut base_prot_hits = 0usize;
            if !cur.is_face_base {
                let mut prot_seen = vec![false; (pad_x1 - pad_x0) * (pad_y1 - pad_y0)];
                let pw_loc = pad_x1 - pad_x0;
                for p_idx in 0..j {
                    let ps = &steps[p_idx];
                    if !ps.protected || ps.is_outline_base || ps.is_face_base {
                        continue;
                    }
                    let [px0, py0, px1, py1] = cached_bbox[p_idx];
                    if px1 <= pad_x0 || px0 >= pad_x1 || py1 <= pad_y0 || py0 >= pad_y1 {
                        continue;
                    }
                    cached_spans[p_idx].for_each_row(|y, l, r| {
                        if y < pad_y0 || y >= pad_y1 {
                            return;
                        }
                        let cl = l.max(pad_x0);
                        let cr = r.min(pad_x1);
                        if cr > cl {
                            let row = y * w;
                            let prow = (y - pad_y0) * pw_loc;
                            for x in cl..cr {
                                let gi = row + x;
                                if front[gi] < 0 {
                                    let li = prow + (x - pad_x0);
                                    if !prot_seen[li] {
                                        prot_seen[li] = true;
                                        prot_below_pts.push(gi);
                                    }
                                }
                            }
                        }
                    });
                }
                if !prot_below_pts.is_empty() {
                    let mut sp_base = ScanSpans::new(h);
                    canvas.compute_canvas(&mut sp_base, &best);
                    for &gi in &prot_below_pts {
                        let gx = (gi % w) as i32;
                        let gy = gi / w;
                        let inside = if !sp_base.is_multi {
                            gy >= sp_base.lo && gy < sp_base.hi && gx >= sp_base.l[gy] && gx < sp_base.r[gy]
                        } else {
                            sp_base.multi.iter().any(|&(ry, rl, rr)| ry == gy && gx >= rl && gx < rr)
                        };
                        if inside {
                            base_prot_hits += 1;
                        }
                    }
                }
            }

            let cur_valid_cand = |cand: &SmoothStep| -> bool {
                if cand.shape_id == SHAPE_RECT
                    && step_overlaps_face_or_eyes(
                        cand,
                        face_box_1280,
                        verified_eye_boxes,
                        mouth_box_1280,
                    )
                {
                    return false;
                }
                if !canvas.has_keep_bg || !prot_below_pts.is_empty() {
                    let mut sp_chk = ScanSpans::new(h);
                    canvas.compute_canvas(&mut sp_chk, cand);
                    if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(&sp_chk, i32::MAX) {
                        return false;
                    }
                    if !prot_below_pts.is_empty() {
                        let mut hits = 0usize;
                        for &gi in &prot_below_pts {
                            let gx = (gi % w) as i32;
                            let gy = gi / w;
                            let inside = if !sp_chk.is_multi {
                                gy >= sp_chk.lo && gy < sp_chk.hi && gx >= sp_chk.l[gy] && gx < sp_chk.r[gy]
                            } else {
                                sp_chk.multi.iter().any(|&(ry, rl, rr)| ry == gy && gx >= rl && gx < rr)
                            };
                            if inside {
                                hits += 1;
                                if hits > base_prot_hits {
                                    return false;
                                }
                            }
                        }
                    }
                }
                true
            };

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
                    cand.protected = cur.protected;
                    cand.is_outline_base = cur.is_outline_base;
                    cand.is_face_base = cur.is_face_base;
                    if !cur_valid_cand(&cand) {
                        continue;
                    }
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
                    cand.protected = cur.protected;
                    cand.is_outline_base = cur.is_outline_base;
                    cand.is_face_base = cur.is_face_base;
                    if !cur_valid_cand(&cand) {
                        continue;
                    }
                    let sc = eval_mrf(&cand);
                    if sc > best_sc + 1e-3 {
                        best_sc = sc;
                        best = cand;
                    }
                }
            }

            // 曲率连贯微调：窄弧沿切向滑动与宽高协同光滑，及小方块转光滑椭圆测试
            if matches!(best.shape_id, SHAPE_ELLIPSE | SHAPE_PARALLELOGRAM)
                || best.w.max(best.h) >= best.w.min(best.h) * 2.0
            {
                let rad_t = (best.rot as f64).to_radians();
                let (tx, ty) = if best.w >= best.h {
                    (rad_t.cos(), rad_t.sin())
                } else {
                    (-rad_t.sin(), rad_t.cos())
                };
                for &(dcx, dcy, dw, dh) in &[
                    (tx * 2.0, ty * 2.0, 0.0, 0.0),
                    (-tx * 2.0, -ty * 2.0, 0.0, 0.0),
                    (0.0, 0.0, 2.0, -1.0),
                    (0.0, 0.0, -2.0, 1.0),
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
                    cand.protected = cur.protected;
                    cand.is_outline_base = cur.is_outline_base;
                    cand.is_face_base = cur.is_face_base;
                    if !cur_valid_cand(&cand) {
                        continue;
                    }
                    let sc = eval_mrf(&cand);
                    if sc > best_sc + 1e-3 {
                        best_sc = sc;
                        best = cand;
                    }
                }
            } else if best.shape_id == SHAPE_RECT && best.w * best.h <= 1200.0 {
                let mut cand = legalize_1280(
                    SHAPE_ELLIPSE,
                    best.k,
                    best.cx,
                    best.cy,
                    best.w,
                    best.h,
                    best.rot,
                );
                cand.is_highlight = cur.is_highlight;
                cand.protected = cur.protected;
                cand.is_outline_base = cur.is_outline_base;
                cand.is_face_base = cur.is_face_base;
                if cur_valid_cand(&cand) {
                    let sc = eval_mrf(&cand);
                    if sc > best_sc + 1e-2 {
                        best_sc = sc;
                        best = cand;
                    }
                }
            }

            // 仅剔除完全无效/负收益的死层与孤立毛刺砖块，绝不误删真实细节发丝/条纹/高亮或独立 FaceBase
            canvas.compute_canvas(&mut spans, &best);
            let mut pure_data_gain = 0.0f64;
            let mut wt_sum = 0.0f64;
            let mut wt_cnt = 0usize;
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
                        wt_sum += canvas.pix_weights[i];
                        wt_cnt += 1;
                    }
                }
            });
            let mean_wt = if wt_cnt > 0 {
                (wt_sum / wt_cnt as f64).max(1.0)
            } else {
                1.0
            };
            let norm_gain = pure_data_gain / mean_wt;
            let norm_sc = best_sc / mean_wt;

            let is_isolated_burr = !cur.is_highlight
                && !cur.is_face_base
                && !cur.protected
                && ((best.w * best.h <= 420.0 && norm_gain <= 18.0)
                    || (best.shape_id == SHAPE_RECT
                        && best.w.max(best.h) <= 28.0
                        && norm_sc <= 6.0
                        && norm_gain <= 28.0));

            if !cur.is_face_base && !cur.protected && (norm_gain <= 4.0 || is_isolated_burr) && steps.len() > 2 {
                drop_flags[j] = true;
                any_changed = true;
            } else {
                best.is_highlight = cur.is_highlight;
                best.protected = cur.protected;
                best.is_outline_base = cur.is_outline_base;
                best.is_face_base = cur.is_face_base;
                let changed = (best.cx - cur.cx).abs() > 1e-4
                    || (best.cy - cur.cy).abs() > 1e-4
                    || (best.w - cur.w).abs() > 1e-4
                    || (best.h - cur.h).abs() > 1e-4
                    || best.rot != cur.rot
                    || best.k != cur.k
                    || best.shape_id != cur.shape_id;
                if changed {
                    any_changed = true;
                    steps[j] = best;
                    update_cached(&best, &mut cached_spans[j], &mut cached_bbox[j]);
                }
                let fk = best.k as i16;
                cached_spans[j].for_each_row(|y, l, r| {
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
            let mut next_spans = Vec::with_capacity(steps.len());
            let mut next_bbox = Vec::with_capacity(steps.len());
            for (i, ((st, sp), bb)) in steps
                .iter()
                .zip(cached_spans.into_iter())
                .zip(cached_bbox.into_iter())
                .enumerate()
            {
                if !drop_flags[i] {
                    next_steps.push(*st);
                    next_spans.push(sp);
                    next_bbox.push(bb);
                }
            }
            if !next_steps.is_empty() {
                *steps = next_steps;
                cached_spans = next_spans;
                cached_bbox = next_bbox;
            } else {
                break;
            }
        }
        if !any_changed {
            break;
        }
    }
}

/// 为白发/浅桃白肌角色显式提取覆盖额头+双颊+下巴的独立光滑 `FaceBase` 椭圆基底，
/// 确保人脸不与大白发椭圆或白底粘连，供 `fit_tones_color_stack` 与软腮红准确承载。
fn extract_face_base_seed(
    orig_1280: &RgbaImage,
    fg_mask_1280: &[u8],
    draft: Option<&CelDraft>,
    face_box_1280: Option<[f64; 4]>,
) -> Option<SmoothStep> {
    let [fx0, fy0, fx1, fy1] = face_box_1280?;
    let cw = CANVAS_W as usize;
    let ch = CANVAS_H as usize;
    let fw = (fx1 - fx0).max(20.0);
    let fh = (fy1 - fy0).max(20.0);
    let x0 = (fx0 - fw * 0.10).floor().clamp(0.0, cw as f64) as usize;
    let x1 = (fx1 + fw * 0.10).ceil().clamp(0.0, cw as f64) as usize;
    let y0 = (fy0 - fh * 0.16).floor().clamp(0.0, ch as f64) as usize;
    let y1 = (fy1 + fh * 0.10).ceil().clamp(0.0, ch as f64) as usize;
    if x1 <= x0 + 16 || y1 <= y0 + 16 {
        return None;
    }

    let raw = orig_1280.as_raw();
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut syy = 0.0f64;
    let mut sxy = 0.0f64;
    let mut sr = 0.0f64;
    let mut sg = 0.0f64;
    let mut sb = 0.0f64;
    let mut cnt = 0usize;

    for py in (y0..y1).step_by(2) {
        for px in (x0..x1).step_by(2) {
            let idx = py * cw + px;
            if fg_mask_1280[idx] < 128 {
                continue;
            }
            let mut is_skin_px = false;
            if let Some(d) = draft {
                if let Some(reg) = d
                    .label_map
                    .get(idx)
                    .and_then(|&rid| if rid >= 0 { d.regions.get(rid as usize) } else { None })
                {
                    if matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
                        is_skin_px = true;
                    }
                }
            }
            let o = idx * 4;
            let r = raw[o] as f64;
            let g = raw[o + 1] as f64;
            let b = raw[o + 2] as f64;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            // 原图暖肤/浅桃肤补充判断（包含额头、眉间、双颊与下巴，屏蔽暗发丝/瞳孔）
            let orig_skin = lum >= 165.0 && r >= g - 2.0 && r - b >= 4.0 && (r - g) <= 68.0;
            if (is_skin_px && lum >= 145.0) || orig_skin {
                let x = px as f64 + 0.5;
                let y = py as f64 + 0.5;
                sx += x;
                sy += y;
                sxx += x * x;
                syy += y * y;
                sxy += x * y;
                sr += r;
                sg += g;
                sb += b;
                cnt += 1;
            }
        }
    }
    if cnt < 220 {
        return None;
    }

    let nf = cnt as f64;
    let mx = sx / nf;
    let my = sy / nf;
    let cxx = sxx / nf - mx * mx;
    let cyy = syy / nf - my * my;
    let cxy = sxy / nf - mx * my;
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let spread = (cxx - cyy).hypot(2.0 * cxy);
    let maj = (8.4 * (cxx + cyy + spread)).max(1600.0).sqrt().clamp(48.0, fw * 1.24);
    let min_ax = (8.4 * (cxx + cyy - spread).max(900.0)).sqrt().clamp(44.0, fh * 1.24);
    let rot = (theta.to_degrees().round() as i32).rem_euclid(360);
    let mr = sr / nf;
    let mg = sg / nf;
    let mb = sb / nf;
    let mean_lum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
    // 对高明度浅桃白肌角色默认首选 17 象牙白作为纯净 FaceBase，便于后期同形混色叠出 17 + 0(18..32)
    let k = if mean_lum >= 202.0 && (mr - mb) <= 44.0 {
        17
    } else {
        nearest_palette_rgb(mr, mg, mb)
    };
    let mut fb = legalize_1280(SHAPE_ELLIPSE, k, mx, my, maj, min_ax, rot);
    fb.is_face_base = true;
    Some(fb)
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
    let mouth_box_1280 = draft
        .and_then(|d| d.face.as_ref())
        .and_then(|f| f.mouth_box)
        .map(|[x0, y0, x1, y1]| [x0 as f64, y0 as f64, x1 as f64, y1 as f64]);

    let (hybrid_1280, alpha_1280) = build_hybrid_1280(orig_1280, draft, &verified_eye_boxes);
    let st = simplify_structure(&hybrid_1280, &fg_mask_1280, cfg.bg_mode);
    let (mut struct_seeds, accents_on_top, outline_pairs) =
        extract_structure_seeds(&st, face_box_1280, &verified_eye_boxes, mouth_box_1280);
    struct_seeds.sort_by(|a, b| (b.w * b.h).total_cmp(&(a.w * a.h)));
    let face_base_seed = extract_face_base_seed(orig_1280, &fg_mask_1280, draft, face_box_1280);
    let is_master = cfg.preset == QualityPreset::Master;

    // 3. 选择拟合网格分辨率（Lean/Artisan: 512×384 算力冻结, Master: 768×576 拉升）
    let (gw, gh) = match cfg.preset {
        QualityPreset::Master if max_layers >= 40 => (768usize, 576usize),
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
            outline_indices: Vec::new(),
            face_base_indices: Vec::new(),
            verified_eye_count: 0,
            verified_mouth_count: 0,
            verified_eye_boxes: Vec::new(),
        };
    }

    // 五官/高光在 Master+face 时留给 1280×960 原生面部精雕通道 (`solve_face_roi_1280`)；否则走全局通道
    let use_face_roi_1280 = is_master && max_layers >= 160 && face_box_1280.is_some();
    let roi_face_budget = if use_face_roi_1280 {
        (max_layers / 6).clamp(52, 68)
    } else {
        0usize
    };
    let main_budget = max_layers.saturating_sub(roi_face_budget);
    let ridge_reserve = if cfg.preset == QualityPreset::Master
        && main_budget >= 120
        && canvas.ridge_indices.len() >= 20
    {
        24usize
    } else if cfg.preset == QualityPreset::Artisan
        && main_budget >= 120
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
        QualityPreset::Master => 1600,
    };
    let top_k_refine = match cfg.preset {
        QualityPreset::Lean => 2,
        QualityPreset::Artisan => 4,
        QualityPreset::Master => 24,
    };
    let pair_stride = match cfg.preset {
        QualityPreset::Lean => 4,
        QualityPreset::Artisan => 3,
        QualityPreset::Master => 1,
    };

    let mut rng = Lcg32::new(cfg.seed);
    let mut zero_gain_streak = 0usize;
    let mut no_progress_streak = 0usize;
    let mut sweep1_done = false;
    let mut sweep2_done = false;
    let mut face_parts_done = use_face_roi_1280;
    let mut face_marks_done = use_face_roi_1280;
    let mut outline_pairs_done = false;
    let mut face_base_done = false;

    let max_ridge_rounds = if cfg.preset == QualityPreset::Master { 24usize } else { 8usize };

    // 实测通过 verify_and_build_eye_parts 的底层眼部结构（睫毛/眼白/虹膜/瞳孔）写入；高光延后至 apply_face_marks 最顶层落盘
    let apply_face_parts = |canvas: &mut SmoothCanvas, steps: &mut Vec<SmoothStep>, spans: &mut ScanSpans, cap: usize| {
        if verified_face_parts.is_empty() || verified_eye_count == 0 {
            return;
        }
        for &fp in &verified_face_parts {
            if fp.is_highlight {
                continue;
            }
            if steps.len() >= cap {
                break;
            }
            let mut st_fp = fp;
            st_fp.protected = true;
            canvas.compute_canvas(spans, &st_fp);
            if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(spans, i32::MAX) {
                continue;
            }
            canvas.apply_top_step(&st_fp, steps.len() as i32, spans);
            steps.push(st_fp);
        }
    };

    let apply_face_marks = |canvas: &mut SmoothCanvas, steps: &mut Vec<SmoothStep>, spans: &mut ScanSpans, cap: usize| {
        // 先铺睫毛/嘴弧反切对，最后铺高光反切对与眼珠白高光（保证白高光永居最顶层）
        for pass_hi in [false, true] {
            for &(fa, fb) in &pf_res.face_mark_pairs {
                if fa.is_highlight != pass_hi {
                    continue;
                }
                if steps.len() + 2 > cap {
                    break;
                }
                let is_mouth_pair = !fa.is_highlight && point_in_box(fa.cx, fa.cy, mouth_box_1280);
                let opt = optimize_explicit_pair_occlude(canvas, fa, fb, cfg.solver_mode)
                    .filter(|x| x.2 > 0.2)
                    .or_else(|| {
                        if is_mouth_pair {
                            Some((fa, fb, 1.0))
                        } else {
                            None
                        }
                    });
                if let Some((mut pa, mut pb, _pg)) = opt {
                    let mut sa_sp = ScanSpans::new(canvas.h);
                    canvas.compute_canvas(&mut sa_sp, &pa);
                    let mut sb_sp = ScanSpans::new(canvas.h);
                    canvas.compute_canvas(&mut sb_sp, &pb);
                    if !canvas.has_keep_bg
                        && (canvas.exceeds_transparent_spill(&sa_sp, i32::MAX)
                            || canvas.exceeds_transparent_spill(&sb_sp, i32::MAX))
                    {
                        continue;
                    }
                    pa.protected = true;
                    pa.is_highlight = fa.is_highlight;
                    pb.protected = true;
                    pb.is_highlight = fb.is_highlight;
                    canvas.apply_top_step(&pa, steps.len() as i32, spans);
                    steps.push(pa);
                    canvas.apply_top_step(&pb, steps.len() as i32, spans);
                    steps.push(pb);
                }
            }
            if pass_hi && verified_eye_count > 0 {
                for &fp in &verified_face_parts {
                    if !fp.is_highlight || steps.len() >= cap {
                        continue;
                    }
                    let mut st_fp = fp;
                    st_fp.protected = true;
                    st_fp.is_highlight = true;
                    canvas.compute_canvas(spans, &st_fp);
                    if !canvas.has_keep_bg && canvas.exceeds_transparent_spill(spans, i32::MAX) {
                        continue;
                    }
                    canvas.apply_top_step(&st_fp, steps.len() as i32, spans);
                    steps.push(st_fp);
                }
            }
        }
    };

    for phase in 0..2 {
        if phase == 1 {
            if !face_parts_done {
                face_parts_done = true;
                apply_face_parts(&mut canvas, &mut steps, &mut spans, main_budget);
            }
            if !face_marks_done {
                face_marks_done = true;
                apply_face_marks(&mut canvas, &mut steps, &mut spans, main_budget);
            }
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
                    &verified_eye_boxes,
                    mouth_box_1280,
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
                        let mut sa_sp = ScanSpans::new(canvas.h);
                        canvas.compute_canvas(&mut sa_sp, &pa);
                        let mut sb_sp = ScanSpans::new(canvas.h);
                        canvas.compute_canvas(&mut sb_sp, &pb);
                        if canvas.exceeds_transparent_spill(&sa_sp, i32::MAX)
                            || canvas.exceeds_transparent_spill(&sb_sp, i32::MAX)
                        {
                            break;
                        }
                        if canvas
                            .check_face_overwrite_gate(&pa, &steps, &verified_eye_boxes, mouth_box_1280)
                            .is_some()
                            || canvas
                                .check_face_overwrite_gate(&pb, &steps, &verified_eye_boxes, mouth_box_1280)
                                .is_some()
                        {
                            continue;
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
            no_progress_streak = 0;
        }
    while steps.len() < loop_cap {
        let loop_start_len = steps.len();
        let total_err: f64 = canvas.err.iter().sum();
        if total_err <= 80.0 {
            break;
        }

        // 在预算 ~36% 写入严格原图门控的眼睛结构，~42% 写入五官 Paired Carve 微件 (弯弧睫毛 / 微笑唇弧 / 亚 10px 高光)
        let progress_frac = steps.len() as f64 / main_budget.max(1) as f64;
        if !face_parts_done && progress_frac >= 0.36 && loop_cap.saturating_sub(steps.len()) >= 4 {
            face_parts_done = true;
            apply_face_parts(&mut canvas, &mut steps, &mut spans, loop_cap);
        }
        if !face_marks_done && progress_frac >= 0.42 && loop_cap.saturating_sub(steps.len()) >= 2 {
            face_marks_done = true;
            apply_face_marks(&mut canvas, &mut steps, &mut spans, loop_cap);
        }

        // 在预算 ~55% 与 ~82% 执行非破坏性大块完整度清扫（严格走 under/refine_under）
        if !sweep1_done && progress_frac >= 0.55 && loop_cap.saturating_sub(steps.len()) >= 3 {
            sweep1_done = true;
            let rem_b = loop_cap - steps.len();
            let added = macro_completeness_under_sweep(
                &mut canvas,
                &mut steps,
                rem_b,
                cfg.solver_mode,
                face_box_1280,
                &verified_eye_boxes,
                mouth_box_1280,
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
                &verified_eye_boxes,
                mouth_box_1280,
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
                    canvas.compute_canvas(&mut sp, &cand);
                    let (bk, raw) = canvas.eval_best_color(&sp);
                    let mut c = cand;
                    c.k = bk;
                    (raw * shape_mode_bias(c.shape_id, cfg.solver_mode), c)
                })
                .collect();
            scored_init.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, cand0) in scored_init.iter().take(6) {
                let (refined0, raw0, _) = refine_top_candidate(
                    &canvas,
                    *cand0,
                    cfg.solver_mode,
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
                    true,
                    is_master,
                );
                if raw0 > 120.0 {
                    canvas.apply_top_step(&refined0, steps.len() as i32, &mut spans);
                    steps.push(refined0);
                    break;
                }
            }
            if steps.len() > bg_k.is_some() as usize {
                continue;
            }
        }

        // 白发与浅桃白肌角色独立光滑 FaceBase 椭圆基底（铺在 HairBase 之上、五官与刘海发丝之下）
        if !face_base_done
            && steps.len() >= (bg_k.is_some() as usize) + 2
            && steps.len() < loop_cap
        {
            if let Some(fb_seed) = face_base_seed {
                face_base_done = true;
                let (mut fb_ref, fb_raw, _) = refine_top_candidate(
                    &canvas,
                    fb_seed,
                    cfg.solver_mode,
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
                    true,
                    is_master,
                );
                fb_ref.shape_id = SHAPE_ELLIPSE;
                fb_ref.is_face_base = true;
                if fb_raw > 40.0
                    && canvas
                        .check_face_overwrite_gate(
                            &fb_ref,
                            &steps,
                            &verified_eye_boxes,
                            mouth_box_1280,
                        )
                        .is_none()
                {
                    canvas.apply_top_step(&fb_ref, steps.len() as i32, &mut spans);
                    steps.push(fb_ref);
                    continue;
                }
            }
        }

        // Outline-Under-Fill 底框先行：在早中期尝试带深色外轮廓的闭环底框+内填色块对
        if !outline_pairs_done
            && steps.len() >= (bg_k.is_some() as usize) + 1
            && steps.len() <= 16
            && !outline_pairs.is_empty()
            && loop_cap.saturating_sub(steps.len()) >= 4
        {
            outline_pairs_done = true;
            let ouf_res: Vec<(SmoothStep, SmoothStep, f64)> = outline_pairs
                .par_iter()
                .take(8)
                .filter_map(|&(oa, ob)| {
                    let (mut pa, mut pb, pg) =
                        optimize_explicit_pair_occlude(&canvas, oa, ob, cfg.solver_mode)?;
                    if pg <= 180.0 {
                        return None;
                    }
                    let mut sa_sp = ScanSpans::new(canvas.h);
                    canvas.compute_canvas(&mut sa_sp, &pa);
                    let mut sb_sp = ScanSpans::new(canvas.h);
                    canvas.compute_canvas(&mut sb_sp, &pb);
                    if canvas.exceeds_transparent_spill(&sa_sp, i32::MAX)
                        || canvas.exceeds_transparent_spill(&sb_sp, i32::MAX)
                    {
                        return None;
                    }
                    pa.is_outline_base = true;
                    pb.is_outline_base = false;
                    Some((pa, pb, pg))
                })
                .collect();
            for (pa, pb, _) in ouf_res.into_iter().take(3) {
                if steps.len() + 2 > loop_cap {
                    break;
                }
                if canvas
                    .check_face_overwrite_gate(&pa, &steps, &verified_eye_boxes, mouth_box_1280)
                    .is_some()
                    || canvas
                        .check_face_overwrite_gate(&pb, &steps, &verified_eye_boxes, mouth_box_1280)
                        .is_some()
                {
                    continue;
                }
                canvas.apply_top_step(&pa, steps.len() as i32, &mut spans);
                steps.push(pa);
                canvas.apply_top_step(&pb, steps.len() as i32, &mut spans);
                steps.push(pb);
            }
        }

        let step_num = steps.len();
        let face_seeds_slice: &[SmoothStep] = if face_parts_done { &[] } else { &verified_face_parts };
        let pool = generate_candidate_pool(
            &canvas,
            &struct_seeds,
            face_seeds_slice,
            face_box_1280,
            &verified_eye_boxes,
            mouth_box_1280,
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
                canvas.compute_canvas(&mut sp, &cand);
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

        // 真实 `under(pool)` 探测：限制探测候选数上限 <= 24 个最紧邻候选，避免 Master 档扫描爆炸
        let min_u_pos = if bg_k.is_some() { 1 } else { 0 };
        let under_win_opt: Option<(usize, SmoothStep, f64, f64)> = if steps.len() >= 2 {
            let mut unshrunk_cands: Vec<SmoothStep> =
                scored.iter().take(top_k_refine.min(12)).map(|x| x.2).collect();
            if !struct_seeds.is_empty() && unshrunk_cands.len() < 24 {
                let slen = struct_seeds.len();
                let rot_off = (step_num * 5) % slen;
                let rem_u = 24 - unshrunk_cands.len();
                let take_s = top_k_refine.min(slen).min(rem_u);
                for idx_s in 0..take_s {
                    if unshrunk_cands.len() >= 24 {
                        break;
                    }
                    let mut sc = struct_seeds[(rot_off + idx_s) % slen];
                    let gx = ((sc.cx - canvas.ox) / canvas.unit).clamp(0.0, (gw - 1) as f64) as usize;
                    let gy = ((sc.cy - canvas.oy) / canvas.unit).clamp(0.0, (gh - 1) as f64) as usize;
                    let lbl = canvas.orig_labels[gy * gw + gx] as usize;
                    unshrunk_cands.push(sc);
                    if lbl < NUM_PALETTE && lbl != sc.k && unshrunk_cands.len() < 24 {
                        sc.k = lbl;
                        unshrunk_cands.push(sc);
                    }
                }
            }
            unshrunk_cands.truncate(24);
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

        // Top-K 并行多起点精修：transparent 模式下顺延补足非溢出候选，绝不让前排 2 个溢边候选触发连环清零早停
        let top_cands: Vec<SmoothStep> = if canvas.has_keep_bg {
            scored.iter().take(top_k_refine).map(|x| x.2).collect()
        } else {
            let mut picked = Vec::with_capacity(top_k_refine);
            let mut backup = Vec::with_capacity(top_k_refine);
            let scan_lim = scored.len().min(top_k_refine.max(48));
            let mut sp_chk = ScanSpans::new(gh);
            for &(_, raw, cand) in scored.iter().take(scan_lim) {
                if raw <= 0.0 {
                    break;
                }
                canvas.compute_canvas(&mut sp_chk, &cand);
                if !canvas.exceeds_transparent_spill(&sp_chk, i32::MAX) {
                    picked.push(cand);
                    if picked.len() >= top_k_refine {
                        break;
                    }
                } else if backup.len() < top_k_refine {
                    backup.push(cand);
                }
            }
            if picked.len() < top_k_refine {
                for b in backup {
                    picked.push(b);
                    if picked.len() >= top_k_refine {
                        break;
                    }
                }
            }
            picked
        };
        let refined_list: Vec<(SmoothStep, f64, f64)> = top_cands
            .par_iter()
            .map(|&cand| {
                refine_top_candidate(
                    &canvas,
                    cand,
                    cfg.solver_mode,
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
                    false,
                    is_master,
                )
            })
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

        // 五官防覆写门控辅助闭包：若大块覆盖 protected 五官且未显著降噪，尝试转为 insert_under 置于五官下方或切换无冲突次优候选
        let commit_with_face_guard = |cand: SmoothStep,
                                      canvas: &mut SmoothCanvas,
                                      steps: &mut Vec<SmoothStep>,
                                      spans: &mut ScanSpans|
         -> bool {
            if let Some(prot_pos) =
                canvas.check_face_overwrite_gate(&cand, steps, &verified_eye_boxes, mouth_box_1280)
            {
                if prot_pos > min_u_pos {
                    let (u_pos, ug) =
                        canvas.eval_under_best_pos_capped(&cand, prot_pos, min_u_pos, spans);
                    if u_pos >= min_u_pos && u_pos <= prot_pos && ug > 20.0 {
                        let (us, u_raw, _) = canvas.refine_under(cand, u_pos, cfg.solver_mode, spans);
                        if u_raw > 20.0 {
                            canvas.insert_under(&us, u_pos, spans);
                            steps.insert(u_pos, us);
                            return true;
                        }
                    }
                }
                return false;
            }
            canvas.apply_top_step(&cand, steps.len() as i32, spans);
            steps.push(cand);
            true
        };

        if let Some((u_pos, u_step, _, _)) = chosen_under.filter(|&(up, us, _, _)| {
            canvas
                .check_face_overwrite_gate(&us, &steps, &verified_eye_boxes, mouth_box_1280)
                .map_or(true, |prot_pos| up <= prot_pos)
        }) {
            canvas.insert_under(&u_step, u_pos, &mut spans);
            steps.insert(u_pos, u_step);
        } else if loop_cap - steps.len() >= 2
            && steps.len() >= 4
            && (steps.len() % pair_stride == 0)
        {
            // 并行化 Top-4 候选上的 `optimize_pair_occlude` 双层遮挡反切（防 Master 热点阻塞）
            let pair_seeds: Vec<SmoothStep> = refined_list.iter().take(4).map(|x| x.0).collect();
            let best_pair = pair_seeds
                .par_iter()
                .filter_map(|&ca| optimize_pair_occlude(&canvas, ca, cfg.solver_mode))
                .max_by(|a, b| a.2.total_cmp(&b.2));

            let pair_ok = best_pair.filter(|(pa, pb, pg)| {
                if *pg <= best_raw * 1.25 {
                    return false;
                }
                let mut sp_a = ScanSpans::new(gh);
                canvas.compute_canvas(&mut sp_a, pa);
                let mut sp_b = ScanSpans::new(gh);
                canvas.compute_canvas(&mut sp_b, pb);
                !canvas.exceeds_transparent_spill(&sp_a, i32::MAX)
                    && !canvas.exceeds_transparent_spill(&sp_b, i32::MAX)
                    && canvas
                        .check_face_overwrite_gate(pa, &steps, &verified_eye_boxes, mouth_box_1280)
                        .is_none()
                    && canvas
                        .check_face_overwrite_gate(pb, &steps, &verified_eye_boxes, mouth_box_1280)
                        .is_none()
            });

            if let Some((pa, pb, _pair_g)) = pair_ok {
                canvas.apply_top_step(&pa, steps.len() as i32, &mut spans);
                steps.push(pa);
                canvas.apply_top_step(&pb, steps.len() as i32, &mut spans);
                steps.push(pb);
            } else if !commit_with_face_guard(best_step, &mut canvas, &mut steps, &mut spans) {
                let mut fallback_sorted = refined_list.clone();
                fallback_sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
                for &(alt_s, alt_raw, _) in fallback_sorted.iter().skip(1) {
                    if alt_raw <= 14.0 {
                        break;
                    }
                    if commit_with_face_guard(alt_s, &mut canvas, &mut steps, &mut spans) {
                        break;
                    }
                }
            }
        } else if !commit_with_face_guard(best_step, &mut canvas, &mut steps, &mut spans) {
            let mut fallback_sorted = refined_list.clone();
            fallback_sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
            for &(alt_s, alt_raw, _) in fallback_sorted.iter().skip(1) {
                if alt_raw <= 14.0 {
                    break;
                }
                if commit_with_face_guard(alt_s, &mut canvas, &mut steps, &mut spans) {
                    break;
                }
            }
        }

        if steps.len() == loop_start_len {
            no_progress_streak += 1;
            if no_progress_streak >= 6 {
                break;
            }
        } else {
            no_progress_streak = 0;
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
        canvas.compute_canvas(&mut spans, &acc);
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
            QualityPreset::Master => 8,
        };
        tidy_contours(
            &hybrid_grid,
            &canvas,
            &mut steps,
            passes,
            bg_k.is_some(),
            face_box_1280,
            &verified_eye_boxes,
            mouth_box_1280,
        );

        // 若 tidy_contours 清理掉冗余层后仍有充足空余预算且残差未收敛，在 Artisan/Master 下执行回填精修 + 精修抛光
        if cfg.preset != QualityPreset::Lean && steps.len() + 4 <= main_budget {
            canvas.rebuild_from_steps(&steps, bg_k, &mut spans);
            let rem_refill = main_budget.saturating_sub(steps.len());
            let _ = macro_completeness_under_sweep(
                &mut canvas,
                &mut steps,
                rem_refill,
                cfg.solver_mode,
                face_box_1280,
                &verified_eye_boxes,
                mouth_box_1280,
            );
            let mut refill_streak = 0usize;
            let mut refill_iters = 0usize;
            let max_refill_iters = main_budget.saturating_sub(steps.len()) * 3 + 8;
            while steps.len() < main_budget && refill_iters < max_refill_iters {
                refill_iters += 1;
                let total_err: f64 = canvas.err.iter().sum();
                if total_err <= 80.0 {
                    break;
                }
                let r_pool = generate_candidate_pool(
                    &canvas,
                    &struct_seeds,
                    &[],
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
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
                        canvas.compute_canvas(&mut sp, &cand);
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
                let r_top_n = top_k_refine / 2 + 1;
                let r_top: Vec<SmoothStep> = if canvas.has_keep_bg {
                    r_scored.into_iter().take(r_top_n).map(|x| x.1).collect()
                } else {
                    let mut picked = Vec::with_capacity(r_top_n);
                    let mut backup = Vec::with_capacity(r_top_n);
                    let mut sp_chk = ScanSpans::new(gh);
                    for (sc, cand) in r_scored.into_iter().take(r_top_n.max(24)) {
                        if sc <= 0.0 {
                            break;
                        }
                        canvas.compute_canvas(&mut sp_chk, &cand);
                        if !canvas.exceeds_transparent_spill(&sp_chk, i32::MAX) {
                            picked.push(cand);
                            if picked.len() >= r_top_n {
                                break;
                            }
                        } else if backup.len() < r_top_n {
                            backup.push(cand);
                        }
                    }
                    if picked.len() < r_top_n {
                        for b in backup {
                            picked.push(b);
                            if picked.len() >= r_top_n {
                                break;
                            }
                        }
                    }
                    picked
                };
                let r_best = r_top
                    .par_iter()
                    .map(|&cand| {
                        refine_top_candidate(
                            &canvas,
                            cand,
                            cfg.solver_mode,
                            face_box_1280,
                            &verified_eye_boxes,
                            mouth_box_1280,
                            false,
                            is_master,
                        )
                    })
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
                    if let Some(prot_pos) = canvas.check_face_overwrite_gate(
                        &rs,
                        &steps,
                        &verified_eye_boxes,
                        mouth_box_1280,
                    ) {
                        let mut inserted = false;
                        if prot_pos > (bg_k.is_some() as usize) {
                            let (u_pos, ug) = canvas.eval_under_best_pos_capped(
                                &rs,
                                prot_pos,
                                bg_k.is_some() as usize,
                                &mut spans,
                            );
                            if u_pos >= (bg_k.is_some() as usize) && u_pos <= prot_pos && ug > 20.0 {
                                let (us, ug_raw, _) =
                                    canvas.refine_under(rs, u_pos, cfg.solver_mode, &mut spans);
                                if ug_raw > 20.0 {
                                    canvas.insert_under(&us, u_pos, &mut spans);
                                    steps.insert(u_pos, us);
                                    inserted = true;
                                }
                            }
                        }
                        if !inserted {
                            refill_streak += 1;
                            if refill_streak >= 3 {
                                break;
                            }
                        }
                        continue;
                    }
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
            let refill_tidy_passes = if cfg.preset == QualityPreset::Master { 2 } else { 1 };
            tidy_contours(
                &hybrid_grid,
                &canvas,
                &mut steps,
                refill_tidy_passes,
                bg_k.is_some(),
                face_box_1280,
                &verified_eye_boxes,
                mouth_box_1280,
            );
        }
    }

    // 6.5 Master 档 1280×960 原生像素级局部面部/五官/指缝/细眉精雕通道 (`solve_face_roi_1280`)
    if use_face_roi_1280 && steps.len() < max_layers {
        if let Some([fx0, fy0, fx1, fy1]) = face_box_1280 {
            let fw = (fx1 - fx0).max(20.0);
            let fh = (fy1 - fy0).max(20.0);
            let pad_x = (fw * 0.38).max(32.0);
            let pad_yt = (fh * 0.32).max(28.0);
            let pad_yb = (fh * 0.36).max(32.0);
            let rx0 = (fx0 - pad_x).floor().max(0.0) as usize;
            let ry0 = (fy0 - pad_yt).floor().max(0.0) as usize;
            let rx1 = ((fx1 + pad_x).ceil() as usize).min(CANVAS_W as usize).max(rx0 + 16);
            let ry1 = ((fy1 + pad_yb).ceil() as usize).min(CANVAS_H as usize).max(ry0 + 16);

            let mut roi_canvas = SmoothCanvas::build_roi(
                orig_1280,
                &hybrid_1280,
                &fg_mask_1280,
                draft,
                &alpha_1280,
                cfg.bg_mode,
                bg_k,
                [rx0, ry0, rx1, ry1],
                face_box_1280,
                &verified_eye_boxes,
                mouth_box_1280,
            );
            let roi_w = roi_canvas.w;
            let roi_h = roi_canvas.h;
            let mut roi_spans = ScanSpans::new(roi_h);
            roi_canvas.rebuild_from_steps(&steps, bg_k, &mut roi_spans);
            let mut global_len = steps.len();

            // 在 1280×960 原生局部分辨率上先行精准写入实测双层蓝瞳+高光+弯弧睫毛+微笑嘴
            apply_face_parts(&mut roi_canvas, &mut steps, &mut roi_spans, max_layers);
            apply_face_marks(&mut roi_canvas, &mut steps, &mut roi_spans, max_layers);

            let rem_after_marks = max_layers.saturating_sub(steps.len());
            let roi_ridge_reserve = if roi_canvas.ridge_indices.len() >= 16 {
                (rem_after_marks / 3).min(8)
            } else {
                0
            };
            let roi_loop_cap = max_layers.saturating_sub(roi_ridge_reserve);
            let min_u_pos = if bg_k.is_some() { 1 } else { 0 };
            let mut roi_zero_streak = 0usize;
            let mut roi_noprog_streak = 0usize;

            while steps.len() < roi_loop_cap {
                let start_len = steps.len();
                let total_err: f64 = roi_canvas.err.iter().sum();
                if total_err <= 800.0 {
                    break;
                }
                let roi_pool = generate_candidate_pool(
                    &roi_canvas,
                    &[],
                    &[],
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
                    steps.len(),
                    &mut rng,
                    cfg.solver_mode,
                    900,
                );
                if roi_pool.is_empty() {
                    break;
                }
                let mut roi_scored: Vec<(f64, f64, SmoothStep)> = roi_pool
                    .par_iter()
                    .map(|&cand| {
                        let mut sp = ScanSpans::new(roi_h);
                        roi_canvas.compute_canvas(&mut sp, &cand);
                        let (bk, raw) = if cand.is_highlight {
                            (cand.k, roi_canvas.eval_color(&sp, cand.k))
                        } else {
                            roi_canvas.eval_best_color(&sp)
                        };
                        let mut c = cand;
                        c.k = bk;
                        (raw * shape_mode_bias(c.shape_id, cfg.solver_mode), raw, c)
                    })
                    .collect();
                roi_scored.sort_by(|a, b| b.0.total_cmp(&a.0));

                let roi_under_opt: Option<(usize, SmoothStep, f64, f64)> = if steps.len() >= 2 {
                    let u_cands: Vec<SmoothStep> = roi_scored.iter().take(12).map(|x| x.2).collect();
                    let u_evals: Vec<(usize, SmoothStep, f64)> = u_cands
                        .par_iter()
                        .filter_map(|&cand| {
                            let mut sp = ScanSpans::new(roi_h);
                            let (pos, ug) =
                                roi_canvas.eval_under_best_pos(&cand, steps.len(), min_u_pos, &mut sp);
                            let bias = shape_mode_bias(cand.shape_id, cfg.solver_mode);
                            if pos >= min_u_pos && pos < steps.len() && ug * bias > 220.0 {
                                Some((pos, cand, ug * bias))
                            } else {
                                None
                            }
                        })
                        .collect();
                    u_evals
                        .into_iter()
                        .max_by(|a, b| a.2.total_cmp(&b.2))
                        .map(|(u_pos, cand, _)| {
                            let mut sp = ScanSpans::new(roi_h);
                            let (us, raw_g, w_g) =
                                roi_canvas.refine_under(cand, u_pos, cfg.solver_mode, &mut sp);
                            (u_pos, us, raw_g, w_g)
                        })
                } else {
                    None
                };

                let top_n = 16usize;
                let roi_top: Vec<SmoothStep> = if roi_canvas.has_keep_bg {
                    roi_scored.iter().take(top_n).map(|x| x.2).collect()
                } else {
                    let mut picked = Vec::with_capacity(top_n);
                    let mut backup = Vec::with_capacity(top_n);
                    let mut sp_chk = ScanSpans::new(roi_h);
                    for &(_, raw, cand) in roi_scored.iter().take(36) {
                        if raw <= 0.0 {
                            break;
                        }
                        roi_canvas.compute_canvas(&mut sp_chk, &cand);
                        if !roi_canvas.exceeds_transparent_spill(&sp_chk, i32::MAX) {
                            picked.push(cand);
                            if picked.len() >= top_n {
                                break;
                            }
                        } else if backup.len() < top_n {
                            backup.push(cand);
                        }
                    }
                    if picked.len() < top_n {
                        for b in backup {
                            picked.push(b);
                            if picked.len() >= top_n {
                                break;
                            }
                        }
                    }
                    picked
                };
                let roi_refined: Vec<(SmoothStep, f64, f64)> = roi_top
                    .par_iter()
                    .map(|&cand| {
                        refine_top_candidate(
                            &roi_canvas,
                            cand,
                            cfg.solver_mode,
                            face_box_1280,
                            &verified_eye_boxes,
                            mouth_box_1280,
                            true,
                            true,
                        )
                    })
                    .collect();
                let (best_step, best_raw, best_weighted) =
                    match roi_refined.iter().copied().max_by(|a, b| a.2.total_cmp(&b.2)) {
                        Some(v) => v,
                        None => break,
                    };
                let chosen_under = roi_under_opt.filter(|&(_, _, u_raw, u_w)| {
                    u_raw > 220.0 && u_w > best_weighted * 0.94
                });
                let best_overall = chosen_under.map(|x| x.2.max(best_raw)).unwrap_or(best_raw);
                if best_overall <= 80.0 {
                    roi_zero_streak += 1;
                    if roi_zero_streak >= 3 {
                        break;
                    }
                    continue;
                }
                roi_zero_streak = 0;

                if let Some((u_pos, u_step, _, _)) = chosen_under.filter(|&(up, us, _, _)| {
                    roi_canvas
                        .check_face_overwrite_gate(&us, &steps, &verified_eye_boxes, mouth_box_1280)
                        .map_or(true, |prot_pos| up <= prot_pos)
                }) {
                    roi_canvas.insert_under(&u_step, u_pos, &mut roi_spans);
                    steps.insert(u_pos, u_step);
                    if u_pos < global_len {
                        global_len += 1;
                    }
                } else if roi_loop_cap.saturating_sub(steps.len()) >= 2 {
                    let pair_seeds: Vec<SmoothStep> =
                        roi_refined.iter().take(4).map(|x| x.0).collect();
                    let best_pair = pair_seeds
                        .par_iter()
                        .filter_map(|&ca| optimize_pair_occlude(&roi_canvas, ca, cfg.solver_mode))
                        .max_by(|a, b| a.2.total_cmp(&b.2));
                    let mut paired_ok = false;
                    if let Some((pa, pb, pg)) =
                        best_pair.filter(|x| x.2 > best_weighted * 1.04 && x.2 > 220.0)
                    {
                        let mut sa = ScanSpans::new(roi_h);
                        let mut sb = ScanSpans::new(roi_h);
                        roi_canvas.compute_canvas(&mut sa, &pa);
                        roi_canvas.compute_canvas(&mut sb, &pb);
                        let spill = !roi_canvas.has_keep_bg
                            && (roi_canvas.exceeds_transparent_spill(&sa, i32::MAX)
                                || roi_canvas.exceeds_transparent_spill(&sb, i32::MAX));
                        let ovw = roi_canvas
                            .check_face_overwrite_gate(
                                &pa,
                                &steps,
                                &verified_eye_boxes,
                                mouth_box_1280,
                            )
                            .is_some()
                            || roi_canvas
                                .check_face_overwrite_gate(
                                    &pb,
                                    &steps,
                                    &verified_eye_boxes,
                                    mouth_box_1280,
                                )
                                .is_some();
                        if !spill && !ovw && pg > 0.0 {
                            roi_canvas.apply_top_step(&pa, steps.len() as i32, &mut roi_spans);
                            steps.push(pa);
                            roi_canvas.apply_top_step(&pb, steps.len() as i32, &mut roi_spans);
                            steps.push(pb);
                            paired_ok = true;
                        }
                    }
                    if !paired_ok {
                        let mut committed = false;
                        for (cand, _, _) in &roi_refined {
                            if roi_canvas
                                .check_face_overwrite_gate(
                                    cand,
                                    &steps,
                                    &verified_eye_boxes,
                                    mouth_box_1280,
                                )
                                .is_none()
                            {
                                roi_canvas.apply_top_step(cand, steps.len() as i32, &mut roi_spans);
                                steps.push(*cand);
                                committed = true;
                                break;
                            }
                        }
                        if !committed {
                            if let Some(prot_pos) = roi_canvas.check_face_overwrite_gate(
                                &best_step,
                                &steps,
                                &verified_eye_boxes,
                                mouth_box_1280,
                            ) {
                                if prot_pos > min_u_pos {
                                    let (u_pos, ug) = roi_canvas.eval_under_best_pos_capped(
                                        &best_step,
                                        prot_pos,
                                        min_u_pos,
                                        &mut roi_spans,
                                    );
                                    if u_pos >= min_u_pos && u_pos <= prot_pos && ug > 220.0 {
                                        let (us, u_raw, _) = roi_canvas.refine_under(
                                            best_step,
                                            u_pos,
                                            cfg.solver_mode,
                                            &mut roi_spans,
                                        );
                                        if u_raw > 220.0 {
                                            roi_canvas.insert_under(&us, u_pos, &mut roi_spans);
                                            steps.insert(u_pos, us);
                                            if u_pos < global_len {
                                                global_len += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if roi_canvas
                    .check_face_overwrite_gate(
                        &best_step,
                        &steps,
                        &verified_eye_boxes,
                        mouth_box_1280,
                    )
                    .is_none()
                {
                    roi_canvas.apply_top_step(&best_step, steps.len() as i32, &mut roi_spans);
                    steps.push(best_step);
                }

                if steps.len() == start_len {
                    roi_noprog_streak += 1;
                    if roi_noprog_streak >= 4 {
                        break;
                    }
                } else {
                    roi_noprog_streak = 0;
                }
            }

            // 1280×960 细眉/双眼皮/手指暗缝/发丝 Paired Carve 补充雕刻
            if roi_ridge_reserve > 0 && steps.len() + 2 <= max_layers {
                let mut r_rounds = 0usize;
                while r_rounds < 8 && steps.len() + 2 <= max_layers {
                    r_rounds += 1;
                    let r_seeds = generate_ridge_pair_seeds(
                        &roi_canvas,
                        &mut rng,
                        10,
                        &[14.0, 22.0, 32.0],
                        face_box_1280,
                        &verified_eye_boxes,
                        mouth_box_1280,
                    );
                    if r_seeds.is_empty() {
                        break;
                    }
                    let best_r = r_seeds
                        .par_iter()
                        .filter_map(|&(sa, sb)| {
                            optimize_explicit_pair_occlude(&roi_canvas, sa, sb, cfg.solver_mode)
                        })
                        .max_by(|a, b| a.2.total_cmp(&b.2));
                    if let Some((pa, pb, _)) = best_r.filter(|x| x.2 > 40.0) {
                        let mut sa_sp = ScanSpans::new(roi_h);
                        let mut sb_sp = ScanSpans::new(roi_h);
                        roi_canvas.compute_canvas(&mut sa_sp, &pa);
                        roi_canvas.compute_canvas(&mut sb_sp, &pb);
                        let spill = !roi_canvas.has_keep_bg
                            && (roi_canvas.exceeds_transparent_spill(&sa_sp, i32::MAX)
                                || roi_canvas.exceeds_transparent_spill(&sb_sp, i32::MAX));
                        let ovw = roi_canvas
                            .check_face_overwrite_gate(
                                &pa,
                                &steps,
                                &verified_eye_boxes,
                                mouth_box_1280,
                            )
                            .is_some()
                            || roi_canvas
                                .check_face_overwrite_gate(
                                    &pb,
                                    &steps,
                                    &verified_eye_boxes,
                                    mouth_box_1280,
                                )
                                .is_some();
                        if spill || ovw {
                            continue;
                        }
                        roi_canvas.apply_top_step(&pa, steps.len() as i32, &mut roi_spans);
                        steps.push(pa);
                        roi_canvas.apply_top_step(&pb, steps.len() as i32, &mut roi_spans);
                        steps.push(pb);
                    } else {
                        break;
                    }
                }
            }

            // 1280×960 局部 MRF 光滑精修（仅精修本阶段新增层，保护 global_len 之前层与全部 protected 五官微件）
            if cfg.allow_polish && steps.len() > global_len + 1 {
                let mut roi_rgba_u8 = vec![0u8; roi_w * roi_h * 4];
                let mut roi_rgb = vec![[0.0f64; 3]; roi_w * roi_h];
                let mut roi_vis = vec![false; roi_w * roi_h];
                let cw = CANVAS_W as usize;
                for y in 0..roi_h {
                    let fy = ry0 + y;
                    for x in 0..roi_w {
                        let fx = rx0 + x;
                        let i = y * roi_w + x;
                        let p = hybrid_1280.get_pixel(fx as u32, fy as u32).0;
                        let o = i * 4;
                        roi_rgba_u8[o] = p[0];
                        roi_rgba_u8[o + 1] = p[1];
                        roi_rgba_u8[o + 2] = p[2];
                        roi_rgba_u8[o + 3] = p[3];
                        roi_rgb[i] = [p[0] as f64, p[1] as f64, p[2] as f64];
                        roi_vis[i] = cfg.bg_mode == BgMode::Keep || fg_mask_1280[fy * cw + fx] >= 128;
                    }
                }
                let roi_hybrid_grid = WorkingImage {
                    w: roi_w,
                    h: roi_h,
                    unit: 1.0,
                    rgb: roi_rgb,
                    rgba_u8: roi_rgba_u8,
                    visible: roi_vis,
                };
                tidy_contours_range(
                    &roi_hybrid_grid,
                    &roi_canvas,
                    &mut steps,
                    4,
                    global_len,
                    face_box_1280,
                    &verified_eye_boxes,
                    mouth_box_1280,
                );
            }
        }
    }

    // 7. 终极硬预算护栏 + 仅记录实测五官/高光、Outline-Under-Fill 底框与独立 FaceBase 索引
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

    let mut protected_indices = Vec::new();
    let mut highlight_indices = Vec::new();
    let mut outline_indices = Vec::new();
    let mut face_base_indices = Vec::new();
    let mut stickers = Vec::with_capacity(steps.len());
    let has_verified_face = verified_eye_count > 0 || verified_mouth_count > 0;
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
        if has_verified_face && s.protected && !s.is_outline_base {
            protected_indices.push(idx);
        }
        if s.is_outline_base {
            outline_indices.push(idx);
        }
        if s.is_face_base {
            face_base_indices.push(idx);
        }
        stickers.push(s.to_sticker());
    }

    SmoothEngineOutput {
        stickers,
        protected_indices,
        highlight_indices,
        outline_indices,
        face_base_indices,
        verified_eye_count,
        verified_mouth_count,
        verified_eye_boxes,
    }
}

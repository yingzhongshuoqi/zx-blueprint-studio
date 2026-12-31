//! 透明通道直通 + 纯 Rust 四边背景聚类漫水抠图 + 封闭纯背景空腔自动镂空 + ONNX DirectML 抠图融合。

use image::{imageops::FilterType, Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use zx_core::palette::{CANVAS_H, CANVAS_W};

/// 搜索本机 `models/` 目录（`ZX_MODELS_DIR`、当前目录、上级目录与可执行文件目录）。
fn candidate_models_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("ZX_MODELS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [
            cwd.join("models"),
            cwd.parent().map(|p| p.join("models")).unwrap_or_default(),
            cwd.parent().and_then(|p| p.parent()).map(|p| p.join("models")).unwrap_or_default(),
        ] {
            if !cand.as_os_str().is_empty() && cand.is_dir() && !dirs.contains(&cand) {
                dirs.push(cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(mut cur) = exe.parent() {
            for _ in 0..4 {
                let m = cur.join("models");
                if m.is_dir() && !dirs.contains(&m) {
                    dirs.push(m);
                }
                match cur.parent() {
                    Some(p) => cur = p,
                    None => break,
                }
            }
        }
    }
    dirs
}

/// 自动探测本机已下载的高精度 ONNX 抠图模型（优先 BiRefNet > ISNet-Anime > RMBG > U2NetP，自动跳过 0 字节残缺文件）。
pub fn find_default_matting_model() -> Option<PathBuf> {
    for dir in candidate_models_dirs() {
        let hub = zx_ai::model_hub::ModelHub::new(&dir);
        if let Some(p) = hub.active_matting_model() {
            if std::fs::metadata(&p).map(|m| m.len() > 100_000).unwrap_or(false) {
                return Some(p);
            }
        }
        for name in [
            "birefnet_general.onnx",
            "birefnet.onnx",
            "isnet_anime.onnx",
            "isnet-anime.onnx",
            "rmbg-1.4.onnx",
            "rmbg_1_4.onnx",
            "u2netp_light.onnx",
        ] {
            let p = dir.join(name);
            if std::fs::metadata(&p).map(|m| m.len() > 100_000).unwrap_or(false) {
                return Some(p);
            }
        }
    }
    None
}

/// 自动探测本机已下载的 HRNet 动漫五官定位 ONNX 模型。
pub fn find_default_landmarks_model() -> Option<PathBuf> {
    for dir in candidate_models_dirs() {
        let hub = zx_ai::model_hub::ModelHub::new(&dir);
        if let Some(p) = hub.active_landmarks_model() {
            if std::fs::metadata(&p).map(|m| m.len() > 100_000).unwrap_or(false) {
                return Some(p);
            }
        }
        for name in ["hrnet_anime_face.onnx", "hrnet.onnx"] {
            let p = dir.join(name);
            if std::fs::metadata(&p).map(|m| m.len() > 100_000).unwrap_or(false) {
                return Some(p);
            }
        }
    }
    None
}

/// 背景处理模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BgMode {
    Transparent,
    Solid,
    Keep,
}

impl Default for BgMode {
    fn default() -> Self {
        Self::Transparent
    }
}

/// 1280×960 画布构图排版方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutMode {
    Left,
    Center,
    Fit,
    Fill,
}

impl Default for LayoutMode {
    fn default() -> Self {
        Self::Left
    }
}

/// 画布构图与抠图配置。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeConfig {
    #[serde(default)]
    pub bg_mode: BgMode,
    #[serde(default)]
    pub layout: LayoutMode,
    /// 右侧主页 3D 角色立绘留白比例（默认 `0.25`，范围 `0.0..=0.45`）
    #[serde(default = "default_right_margin")]
    pub right_margin: f64,
    /// 用户微调缩放倍率（默认 `1.0`）
    #[serde(default = "default_scale_mul")]
    pub scale_mul: f64,
    /// 用户微调画布水平偏移（像素）
    #[serde(default)]
    pub offset_x: f64,
    /// 用户微调画布垂直偏移（像素）
    #[serde(default)]
    pub offset_y: f64,
    /// 用户微调画布旋转角度（度）
    #[serde(default)]
    pub rotation_deg: f64,
    /// 可选模板安全构图窗 `[x0, y0, x1, y1]`（用于拍立得/月洞窗/杂志框/分镜框等截断救星模板）
    #[serde(default)]
    pub safe_box: Option<[f64; 4]>,
}

fn default_right_margin() -> f64 {
    0.25
}
fn default_scale_mul() -> f64 {
    1.0
}

impl Default for ComposeConfig {
    fn default() -> Self {
        Self {
            bg_mode: BgMode::Transparent,
            layout: LayoutMode::Left,
            right_margin: 0.25,
            scale_mul: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            rotation_deg: 0.0,
            safe_box: None,
        }
    }
}

/// 抠图与 1280×960 构图结果。
#[derive(Debug, Clone)]
pub struct MattingResult {
    pub canvas_rgba: RgbaImage,
    pub fg_mask: Vec<u8>,
    pub bg_rgb: [u8; 3],
    pub fg_bbox: [u32; 4],
    pub method: String,
}

/// 检测原图是否自带有效透明通道。
pub fn has_meaningful_alpha(img: &RgbaImage) -> bool {
    let raw = img.as_raw();
    let total = (img.width() as usize) * (img.height() as usize);
    if total == 0 {
        return false;
    }
    let mut trans = 0usize;
    let mut opaque = 0usize;
    for px in raw.chunks_exact(4) {
        if px[3] < 245 {
            trans += 1;
        }
        if px[3] > 20 {
            opaque += 1;
        }
    }
    let trans_ratio = (trans as f64) / (total as f64);
    let opaque_ratio = (opaque as f64) / (total as f64);
    trans_ratio >= 0.008 && opaque_ratio >= 0.01
}

/// 稳健估计图像四边主背景色，返回 `(bg_rgb, uniform_ratio, inlier_std)`。
fn estimate_border_bg_color(img: &RgbaImage) -> ([f32; 3], f32, f32) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let bw = (w.min(h) / 80).clamp(2, 6);
    let mut samples: Vec<[f32; 3]> = Vec::with_capacity((w * 2 + h * 2) * bw * 2);

    let push_px = |x: usize, y: usize, repeat: usize, out: &mut Vec<[f32; 3]>| {
        let p = img.get_pixel(x as u32, y as u32).0;
        let rgb = [p[0] as f32, p[1] as f32, p[2] as f32];
        for _ in 0..repeat {
            out.push(rgb);
        }
    };

    for y in 0..bw.min(h) {
        for x in 0..w {
            push_px(x, y, 2, &mut samples);
        }
    }
    for y in h.saturating_sub(bw)..h {
        for x in 0..w {
            push_px(x, y, 1, &mut samples);
        }
    }
    for y in 0..h {
        for x in 0..bw.min(w) {
            push_px(x, y, 1, &mut samples);
        }
        for x in w.saturating_sub(bw)..w {
            push_px(x, y, 2, &mut samples);
        }
    }

    if samples.is_empty() {
        return ([255.0, 255.0, 255.0], 1.0, 0.0);
    }

    let mut hist: HashMap<u32, usize> = HashMap::new();
    for s in &samples {
        let k = (((s[0] as u32) >> 3) << 10) | (((s[1] as u32) >> 3) << 5) | ((s[2] as u32) >> 3);
        *hist.entry(k).or_insert(0) += 1;
    }
    let (&peak_k, _) = hist.iter().max_by_key(|&(_, c)| c).unwrap();
    let peak = [
        (((peak_k >> 10) & 31) * 8 + 4) as f32,
        (((peak_k >> 5) & 31) * 8 + 4) as f32,
        ((peak_k & 31) * 8 + 4) as f32,
    ];

    let mut inliers: Vec<[f32; 3]> = samples
        .iter()
        .copied()
        .filter(|s| {
            let d2 = (s[0] - peak[0]).powi(2) + (s[1] - peak[1]).powi(2) + (s[2] - peak[2]).powi(2);
            d2 <= 28.0 * 28.0
        })
        .collect();

    if inliers.len() < 10 {
        inliers = samples.clone();
    }

    let mut rs: Vec<f32> = inliers.iter().map(|s| s[0]).collect();
    let mut gs: Vec<f32> = inliers.iter().map(|s| s[1]).collect();
    let mut bs: Vec<f32> = inliers.iter().map(|s| s[2]).collect();
    rs.sort_by(|a, b| a.total_cmp(b));
    gs.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    let mid = inliers.len() / 2;
    let bg_rgb = [rs[mid], gs[mid], bs[mid]];

    let refined: Vec<[f32; 3]> = samples
        .iter()
        .copied()
        .filter(|s| {
            let d2 = (s[0] - bg_rgb[0]).powi(2)
                + (s[1] - bg_rgb[1]).powi(2)
                + (s[2] - bg_rgb[2]).powi(2);
            d2 <= 28.0 * 28.0
        })
        .collect();

    let uniform_ratio = (refined.len() as f32) / (samples.len().max(1) as f32);
    let inlier_std = if refined.is_empty() {
        25.0
    } else {
        let mut var = 0.0f64;
        for s in &refined {
            var += ((s[0] - bg_rgb[0]) as f64).powi(2)
                + ((s[1] - bg_rgb[1]) as f64).powi(2)
                + ((s[2] - bg_rgb[2]) as f64).powi(2);
        }
        (var / (3.0 * refined.len() as f64)).sqrt() as f32
    };

    (bg_rgb, uniform_ratio, inlier_std)
}

/// 4-连通分量标记（仅对 `mask[i] == true` 像素标记，返回 `(labels, comp_count)`）。
fn connected_components_4(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32) {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut next_label = 0u32;
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(4096);

    for i in 0..n {
        if !mask[i] || labels[i] != 0 {
            continue;
        }
        next_label += 1;
        labels[i] = next_label;
        queue.push_back(i);
        while let Some(curr) = queue.pop_front() {
            let x = curr % w;
            let y = curr / w;
            if x > 0 {
                let nb = curr - 1;
                if mask[nb] && labels[nb] == 0 {
                    labels[nb] = next_label;
                    queue.push_back(nb);
                }
            }
            if x + 1 < w {
                let nb = curr + 1;
                if mask[nb] && labels[nb] == 0 {
                    labels[nb] = next_label;
                    queue.push_back(nb);
                }
            }
            if y > 0 {
                let nb = curr - w;
                if mask[nb] && labels[nb] == 0 {
                    labels[nb] = next_label;
                    queue.push_back(nb);
                }
            }
            if y + 1 < h {
                let nb = curr + w;
                if mask[nb] && labels[nb] == 0 {
                    labels[nb] = next_label;
                    queue.push_back(nb);
                }
            }
        }
    }
    (labels, next_label)
}

/// 简易二值腐蚀（椭圆半径 2，用于检测封闭空腔核心纯度）。
fn erode_mask_r2(src: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut dst = vec![false; w * h];
    for y in 2..h.saturating_sub(2) {
        for x in 2..w.saturating_sub(2) {
            let mut ok = true;
            'outer: for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    if dx * dx + dy * dy > 5 {
                        continue;
                    }
                    let nx = (x as i32 + dx) as usize;
                    let ny = (y as i32 + dy) as usize;
                    if !src[ny * w + nx] {
                        ok = false;
                        break 'outer;
                    }
                }
            }
            dst[y * w + x] = ok;
        }
    }
    dst
}

/// 纯 Rust 智能四边背景聚类漫水抠图 + 封闭纯背景空腔自动镂空（100% 保护白发与眼白）。
fn segment_pure_rust(img: &RgbaImage, bg_mode: BgMode) -> (Vec<u8>, [u8; 3], String) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;

    let (bg_f, uniform_ratio, inlier_std) = estimate_border_bg_color(img);
    let bg_u8 = [
        bg_f[0].round().clamp(0.0, 255.0) as u8,
        bg_f[1].round().clamp(0.0, 255.0) as u8,
        bg_f[2].round().clamp(0.0, 255.0) as u8,
    ];

    if bg_mode == BgMode::Keep {
        return (vec![255u8; n], bg_u8, "keep_full".to_string());
    }

    let raw = img.as_raw();
    let is_near_white = bg_f[0].min(bg_f[1]).min(bg_f[2]) >= 238.0;
    let is_near_black = bg_f[0].max(bg_f[1]).max(bg_f[2]) <= 22.0;

    if uniform_ratio >= 0.42 {
        let mut cand_bg = vec![false; n];
        let mut d_inf = vec![0.0f32; n];

        let (tol_euclid, tol_inf) = if is_near_white {
            // 纯白底插画严防啃噬白发与折纸白面：仅将极纯白 (d_inf <= 6.5) 且无冷灰/暗线隔断视为背景候选
            ((inlier_std * 2.2 + 7.5).clamp(8.0, 11.5), 6.5f32)
        } else if is_near_black {
            ((inlier_std * 2.5 + 11.0).clamp(12.0, 18.0), 12.0f32)
        } else {
            ((inlier_std * 3.2 + 16.0).clamp(18.0, 36.0), 999.0f32)
        };
        let tol_e2 = tol_euclid * tol_euclid;

        cand_bg
            .par_iter_mut()
            .zip(d_inf.par_iter_mut())
            .enumerate()
            .for_each(|(i, (cb, di))| {
                let o = i * 4;
                let r = raw[o] as f32;
                let g = raw[o + 1] as f32;
                let b = raw[o + 2] as f32;
                let dr = r - bg_f[0];
                let dg = g - bg_f[1];
                let db = b - bg_f[2];
                let dist2 = dr * dr + dg * dg + db * db;
                let linf = dr.abs().max(dg.abs()).max(db.abs());
                *di = linf;
                // 白底折纸保护：冷灰/冰蓝折面 (b - r >= 4 且亮度 < 251) 严禁纳入背景候选
                let is_cool_origami_facet = is_near_white
                    && (b - r) >= 4.0
                    && (0.299 * r + 0.587 * g + 0.114 * b) < 251.0;
                *cb = !is_cool_origami_facet && dist2 <= tol_e2 && linf <= tol_inf;
            });

        let (labels, label_cnt) = connected_components_4(&cand_bg, w, h);
        let mut border_touch_px = vec![0usize; (label_cnt + 1) as usize];
        let mut label_area = vec![0usize; (label_cnt + 1) as usize];
        let mut touches_corner = vec![false; (label_cnt + 1) as usize];
        for &l in &labels {
            if l > 0 {
                label_area[l as usize] += 1;
            }
        }
        for x in 0..w {
            let t = labels[x] as usize;
            if t > 0 { border_touch_px[t] += 1; }
            let b = labels[(h - 1) * w + x] as usize;
            if b > 0 { border_touch_px[b] += 1; }
        }
        for y in 0..h {
            let l = labels[y * w] as usize;
            if l > 0 { border_touch_px[l] += 1; }
            let r = labels[y * w + (w - 1)] as usize;
            if r > 0 { border_touch_px[r] += 1; }
        }
        for &(cx, cy) in &[(0usize, 0usize), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
            let l = labels[cy * w + cx] as usize;
            if l > 0 {
                touches_corner[l] = true;
            }
        }

        // 保护触边狭长白发尾/白衣袖不被漫水误抠：纯白底上仅当连通域面积或贴边长度达标、
        // 或占据真实图像四角时才视作外部背景；夹在两条暗描边间触边的狭长白发尾保留为前景！
        let perim_total = 2 * (w + h);
        let mut border_labels: HashSet<u32> = HashSet::new();
        for l in 1..=(label_cnt as usize) {
            if border_touch_px[l] == 0 {
                continue;
            }
            if !is_near_white
                || label_area[l] * 100 >= n * 2
                || border_touch_px[l] * 100 >= perim_total * 6
                || border_touch_px[l] >= 28
                || (touches_corner[l] && border_touch_px[l] >= 12)
            {
                border_labels.insert(l as u32);
            }
        }

        let mut bg_core: Vec<bool> = labels
            .par_iter()
            .map(|&l| l > 0 && border_labels.contains(&l))
            .collect();

        // 封闭纯背景空腔自动镂空（手臂/腰间/发环/呆毛围成的纯白空洞）
        if inlier_std <= 6.5 {
            let eps1 = (inlier_std * 1.5 + 1.0).clamp(1.5, 4.0);
            let eps2 = (inlier_std * 2.2 + 2.0).clamp(2.5, 6.0);
            let interior_cand: Vec<bool> = cand_bg
                .iter()
                .zip(bg_core.iter())
                .map(|(&c, &b)| c && !b)
                .collect();
            let (in_lbl, in_cnt) = connected_components_4(&interior_cand, w, h);
            if in_cnt > 0 {
                let min_hole_area = ((n as f64) * 0.00045).round().max(240.0) as usize;
                let max_hole_area = ((n as f64) * 0.25).round() as usize;

                let mut areas = vec![0usize; (in_cnt + 1) as usize];
                let mut bboxes = vec![[w, h, 0usize, 0usize]; (in_cnt + 1) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let l = in_lbl[y * w + x] as usize;
                        if l == 0 {
                            continue;
                        }
                        areas[l] += 1;
                        let bb = &mut bboxes[l];
                        if x < bb[0] { bb[0] = x; }
                        if y < bb[1] { bb[1] = y; }
                        if x + 1 > bb[2] { bb[2] = x + 1; }
                        if y + 1 > bb[3] { bb[3] = y + 1; }
                    }
                }

                for l in 1..=(in_cnt as usize) {
                    let area = areas[l];
                    if area < min_hole_area || area > max_hole_area {
                        continue;
                    }
                    let [x0, y0, x1, y1] = bboxes[l];
                    let bw = x1 - x0;
                    let bh = y1 - y0;
                    let mut sub_mask = vec![false; bw * bh];
                    let mut sr = 0.0f64;
                    let mut sg = 0.0f64;
                    let mut sb = 0.0f64;
                    let mut p1_cnt = 0usize;
                    let mut p2_cnt = 0usize;

                    for sy in 0..bh {
                        for sx in 0..bw {
                            let gi = (y0 + sy) * w + (x0 + sx);
                            if in_lbl[gi] as usize == l {
                                sub_mask[sy * bw + sx] = true;
                                let o = gi * 4;
                                sr += raw[o] as f64;
                                sg += raw[o + 1] as f64;
                                sb += raw[o + 2] as f64;
                                if d_inf[gi] <= eps1 {
                                    p1_cnt += 1;
                                }
                                if d_inf[gi] <= eps2 {
                                    p2_cnt += 1;
                                }
                            }
                        }
                    }

                    let af = area as f64;
                    let mean_r = (sr / af) as f32;
                    let mean_g = (sg / af) as f32;
                    let mean_b = (sb / af) as f32;
                    let dr = mean_r - bg_f[0];
                    let dg = mean_g - bg_f[1];
                    let db = mean_b - bg_f[2];
                    let mean_dist = (dr * dr + dg * dg + db * db).sqrt();
                    let chroma_bias = dr.max(dg).max(db) - dr.min(dg).min(db);
                    let max_chroma_bias = if is_near_white
                        && mean_r >= 250.0
                        && mean_g >= 250.0
                        && mean_b >= 250.0
                    {
                        3.2
                    } else {
                        1.35
                    };
                    if mean_dist > eps2.max(3.6) || chroma_bias > max_chroma_bias {
                        continue;
                    }

                    // 计算空腔内部亮度方差（纯白背景空腔内部方差极小，而白发/折纸有渐变纹理）
                    let mean_lum = 0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b;
                    let mut lum_var_sum = 0.0f64;
                    for sy in 0..bh {
                        for sx in 0..bw {
                            if sub_mask[sy * bw + sx] {
                                let o = ((y0 + sy) * w + (x0 + sx)) * 4;
                                let lum = 0.299 * raw[o] as f32
                                    + 0.587 * raw[o + 1] as f32
                                    + 0.114 * raw[o + 2] as f32;
                                let d = (lum - mean_lum) as f64;
                                lum_var_sum += d * d;
                            }
                        }
                    }
                    let lum_var = (lum_var_sum / af) as f32;

                    let pure1 = (p1_cnt as f32) / (area as f32);
                    let pure2 = (p2_cnt as f32) / (area as f32);

                    let eroded = erode_mask_r2(&sub_mask, bw, bh);
                    let mut core_total = 0usize;
                    let mut core_p1 = 0usize;
                    let mut core_p2 = 0usize;
                    for sy in 0..bh {
                        for sx in 0..bw {
                            if eroded[sy * bw + sx] {
                                core_total += 1;
                                let gi = (y0 + sy) * w + (x0 + sx);
                                if d_inf[gi] <= eps1 {
                                    core_p1 += 1;
                                }
                                if d_inf[gi] <= eps2 {
                                    core_p2 += 1;
                                }
                            }
                        }
                    }
                    let (cp1, cp2) = if core_total >= 40 {
                        ((core_p1 as f32) / (core_total as f32), (core_p2 as f32) / (core_total as f32))
                    } else {
                        (pure1, pure2)
                    };

                    // 关键防误抠护栏：检查空腔外沿 3px 围墙像素的对比度！
                    // 真正的背景封闭空腔（手臂/腰间/发环）被高对比深色轮廓/服饰严密包围；
                    // 赛璐璐纯白头发/白衣高光则会大面积紧贴浅蓝/浅灰柔和阴影（pastel），绝不误抠白发！
                    let mut rim_total = 0usize;
                    let mut rim_high_contrast = 0usize;
                    let mut rim_pastel = 0usize;
                    let rx0 = x0.saturating_sub(3);
                    let ry0 = y0.saturating_sub(3);
                    let rx1 = (x1 + 3).min(w);
                    let ry1 = (y1 + 3).min(h);
                    for gy in ry0..ry1 {
                        for gx in rx0..rx1 {
                            let gi = gy * w + gx;
                            if in_lbl[gi] as usize == l || cand_bg[gi] {
                                continue;
                            }
                            // 仅采样距离该连通域 <= 3px 的紧邻边界墙
                            let mut touches = false;
                            'nbr: for dy in -3i32..=3 {
                                let ny = gy as i32 + dy;
                                if ny < y0 as i32 || ny >= y1 as i32 { continue; }
                                for dx in -3i32..=3 {
                                    let nx = gx as i32 + dx;
                                    if nx < x0 as i32 || nx >= x1 as i32 { continue; }
                                    if in_lbl[ny as usize * w + nx as usize] as usize == l {
                                        touches = true;
                                        break 'nbr;
                                    }
                                }
                            }
                            if !touches {
                                continue;
                            }
                            rim_total += 1;
                            let o = gi * 4;
                            let dr_r = raw[o] as f32 - bg_f[0];
                            let dg_r = raw[o + 1] as f32 - bg_f[1];
                            let db_r = raw[o + 2] as f32 - bg_f[2];
                            let dist_r = (dr_r * dr_r + dg_r * dg_r + db_r * db_r).sqrt();
                            if dist_r >= 115.0 {
                                rim_high_contrast += 1;
                            } else if dist_r < 76.0 {
                                rim_pastel += 1;
                            }
                        }
                    }

                    // 同时检验外沿 4..7px 处的“厚暗墙”比例：
                    // 真正服饰/手臂空腔（含折纸风右发+胸肩+抬臂空腔与赛璐璐臂间空腔）一侧紧贴实心暗衣袖/手套，
                    // 而赛璐璐纯白头发外沿 2px 线稿之外立刻回到白色背景/浅蓝发影，绝不误抠纯白头发！
                    let mut thick_total = 0usize;
                    let mut thick_dark = 0usize;
                    let tx0 = x0.saturating_sub(7);
                    let ty0 = y0.saturating_sub(7);
                    let tx1 = (x1 + 7).min(w);
                    let ty1 = (y1 + 7).min(h);
                    for gy in (ty0..ty1).step_by(2) {
                        for gx in (tx0..tx1).step_by(2) {
                            let gi = gy * w + gx;
                            if in_lbl[gi] as usize == l {
                                continue;
                            }
                            let mut near_comp = false;
                            'tcheck: for dy in [-6i32, -4, 0, 4, 6] {
                                let ny = gy as i32 + dy;
                                if ny < y0 as i32 || ny >= y1 as i32 { continue; }
                                for dx in [-6i32, -4, 0, 4, 6] {
                                    let nx = gx as i32 + dx;
                                    if nx < x0 as i32 || nx >= x1 as i32 { continue; }
                                    if in_lbl[ny as usize * w + nx as usize] as usize == l {
                                        near_comp = true;
                                        break 'tcheck;
                                    }
                                }
                            }
                            if !near_comp {
                                continue;
                            }
                            thick_total += 1;
                            let o = gi * 4;
                            let dr_t = raw[o] as f32 - bg_f[0];
                            let dg_t = raw[o + 1] as f32 - bg_f[1];
                            let db_t = raw[o + 2] as f32 - bg_f[2];
                            if dr_t * dr_t + dg_t * dg_t + db_t * db_t >= 135.0 * 135.0 {
                                thick_dark += 1;
                            }
                        }
                    }

                    let hc_ratio = rim_high_contrast as f32 / rim_total.max(1) as f32;
                    let pastel_ratio = rim_pastel as f32 / rim_total.max(1) as f32;
                    let thick_dark_ratio = thick_dark as f32 / thick_total.max(1) as f32;
                    // 对被高对比暗描边/深色前景块围合 (>=45%)、内部亮度方差极小且均值 RGB >= 250 的纯白封闭空腔放行镂空；
                    // 否则若外沿存在大量浅蓝/冷灰柔和阴影 (pastel_ratio > 0.38)，保留为白发/折纸切面！
                    let is_pure_white_flat_cavity = is_near_white
                        && mean_r >= 250.0
                        && mean_g >= 250.0
                        && mean_b >= 250.0
                        && (mean_b - mean_r).abs() <= 3.2
                        && lum_var <= 6.5;
                    let surrounded_by_wall = rim_total >= 20
                        && ((is_pure_white_flat_cavity
                            && cp1 >= 0.70
                            && (hc_ratio >= 0.36
                                || (hc_ratio >= 0.24 && thick_dark_ratio >= 0.18)))
                            || (pastel_ratio <= 0.38
                                && ((hc_ratio >= 0.48 && pastel_ratio <= 0.36)
                                    || (cp1 >= 0.80
                                        && mean_dist <= 2.4
                                        && hc_ratio >= 0.24
                                        && thick_dark_ratio >= 0.18))));

                    if surrounded_by_wall
                        && (is_pure_white_flat_cavity
                            || (pure1 >= 0.36 && pure2 >= 0.55)
                            || (cp1 >= 0.65 && cp2 >= 0.80))
                    {
                        for sy in 0..bh {
                            for sx in 0..bw {
                                if sub_mask[sy * bw + sx] {
                                    bg_core[(y0 + sy) * w + (x0 + sx)] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 清理极微小孤立前景噪点 + 剥离远离主体的散落背景装饰（如浅蓝底上的孤立星星/圆点/菱形，同时保留紧贴主体的呆毛与双人角色！）
        let fg_bool: Vec<bool> = bg_core.iter().map(|&b| !b).collect();
        let (fg_lbl, fg_cnt) = connected_components_4(&fg_bool, w, h);
        let mut fg_mask = vec![0u8; n];
        if fg_cnt > 0 {
            let mut areas = vec![0usize; (fg_cnt + 1) as usize];
            let mut vivid_ornament_px = vec![0usize; (fg_cnt + 1) as usize];
            for (i, &l) in fg_lbl.iter().enumerate() {
                if l > 0 {
                    let lu = l as usize;
                    areas[lu] += 1;
                    let o = i * 4;
                    let dr = raw[o] as f32 - bg_f[0];
                    let dg = raw[o + 1] as f32 - bg_f[1];
                    let db = raw[o + 2] as f32 - bg_f[2];
                    if dr * dr + dg * dg + db * db >= 40.0 * 40.0 {
                        vivid_ornament_px[lu] += 1;
                    }
                }
            }
            let mut main_l = 0usize;
            let mut main_area = 0usize;
            for l in 1..=(fg_cnt as usize) {
                if areas[l] > main_area {
                    main_area = areas[l];
                    main_l = l;
                }
            }
            // 计算距主连通域 <= 16px 的邻近保护区（保护紧邻主体的发丝/呆毛/配饰，同时保留高对比独立装饰如粉白爱心）
            let mut near_main = vec![false; (fg_cnt + 1) as usize];
            if main_l > 0 && bg_mode == BgMode::Transparent && fg_cnt > 1 {
                near_main[main_l] = true;
                let max_d = ((w.min(h) as f32) * 0.018).round().clamp(12.0, 22.0) as u16;
                let mut dist = vec![u16::MAX; n];
                let mut dq: VecDeque<usize> = VecDeque::with_capacity(main_area / 4 + 256);
                for i in 0..n {
                    if fg_lbl[i] as usize == main_l {
                        dist[i] = 0;
                        let x = i % w;
                        let y = i / w;
                        let is_bd = (x > 0 && fg_lbl[i - 1] as usize != main_l)
                            || (x + 1 < w && fg_lbl[i + 1] as usize != main_l)
                            || (y > 0 && fg_lbl[i - w] as usize != main_l)
                            || (y + 1 < h && fg_lbl[i + w] as usize != main_l);
                        if is_bd {
                            dq.push_back(i);
                        }
                    }
                }
                while let Some(cur) = dq.pop_front() {
                    let cd = dist[cur];
                    if cd >= max_d {
                        continue;
                    }
                    let nd = cd + 1;
                    let x = cur % w;
                    let y = cur / w;
                    for nb in [
                        if x > 0 { Some(cur - 1) } else { None },
                        if x + 1 < w { Some(cur + 1) } else { None },
                        if y > 0 { Some(cur - w) } else { None },
                        if y + 1 < h { Some(cur + w) } else { None },
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if dist[nb] > nd {
                            dist[nb] = nd;
                            let nl = fg_lbl[nb] as usize;
                            if nl > 0 {
                                near_main[nl] = true;
                            }
                            dq.push_back(nb);
                        }
                    }
                }
            } else {
                near_main.fill(true);
            }

            let min_fg = ((n as f64) * 0.00015).round().max(32.0) as usize;
            let min_ornament = ((n as f64) * 0.0004).round().max(96.0) as usize;
            for i in 0..n {
                let l = fg_lbl[i] as usize;
                if l > 0 && areas[l] >= min_fg {
                    let is_high_contrast_ornament = areas[l] >= min_ornament
                        && vivid_ornament_px[l] * 100 >= areas[l] * 35;
                    if l == main_l
                        || near_main[l]
                        || areas[l] * 100 >= main_area * 6
                        || is_high_contrast_ornament
                    {
                        fg_mask[i] = 255;
                    }
                }
            }
        }
        let fg_pixels = fg_mask.iter().filter(|&&v| v > 0).count();
        if (fg_pixels as f64) / (n.max(1) as f64) >= 0.02 {
            return (fg_mask, bg_u8, "rust_floodfill_cavity".to_string());
        }
    }

    // 复杂非纯色背景回退：边缘色距 + 中心先验保守前景提取（Transparent 模式）或全图保留（Solid）
    if bg_mode == BgMode::Solid {
        return (vec![255u8; n], bg_u8, "complex_solid_full".to_string());
    }

    let mut mask = vec![255u8; n];
    // 对明显贴边且极接近主背景色的外围做安全漫水去除
    let mut border_bg = vec![false; n];
    for i in 0..n {
        let o = i * 4;
        let dr = raw[o] as f32 - bg_f[0];
        let dg = raw[o + 1] as f32 - bg_f[1];
        let db = raw[o + 2] as f32 - bg_f[2];
        if dr * dr + dg * dg + db * db <= 24.0 * 24.0 {
            border_bg[i] = true;
        }
    }
    let (lbl, _) = connected_components_4(&border_bg, w, h);
    let mut bset = HashSet::new();
    for x in 0..w {
        if lbl[x] > 0 { bset.insert(lbl[x]); }
        if lbl[(h - 1) * w + x] > 0 { bset.insert(lbl[(h - 1) * w + x]); }
    }
    for y in 0..h {
        if lbl[y * w] > 0 { bset.insert(lbl[y * w]); }
        if lbl[y * w + w - 1] > 0 { bset.insert(lbl[y * w + w - 1]); }
    }
    for i in 0..n {
        if lbl[i] > 0 && bset.contains(&lbl[i]) {
            mask[i] = 0;
        }
    }
    (mask, bg_u8, "rust_border_fallback".to_string())
}

/// 检测并抠除**平滑渐变纯色/低饱和棚拍灰底**（如猫耳白发图的平滑渐变灰底），
/// 返回 `Some((fg_mask, bg_field_rgb, bg_median_rgb))`。
/// - 对左右/上下边条拟合逐行平滑背景色场 `bg_field(x, y)`，容忍人物贴底边遮挡；
/// - 4 连通自适应漫水在遇到高亮白发/粉色模切边/粉白爱心时立即精准止步；
/// - 自动保留主体相连大爱心与同色系浮空粉白双层爱心，同时保持零灰边！
fn segment_gradient_studio_bg(img: &RgbaImage) -> Option<(Vec<u8>, Vec<[f32; 3]>, [u8; 3])> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    if w < 64 || h < 64 {
        return None;
    }
    let raw = img.as_raw();
    let bw = (w.min(h) / 90).clamp(3, 8);

    // 1. 采样左右与顶部边缘带，检查是否属于低饱和/平滑渐变背景（而非纯色或杂乱照片）
    let mut left_row = vec![[0.0f32; 3]; h];
    let mut right_row = vec![[0.0f32; 3]; h];
    let mut left_ok = vec![false; h];
    let mut right_ok = vec![false; h];
    let mut sats = Vec::with_capacity(h * 2 + w);
    let mut lums = Vec::with_capacity(h * 2 + w);

    let px_rgb = |x: usize, y: usize| -> [f32; 3] {
        let o = (y * w + x) * 4;
        [raw[o] as f32, raw[o + 1] as f32, raw[o + 2] as f32]
    };

    // 用左上、右上两角作为背景饱和度与色调基准
    let mut corner_sats = Vec::new();
    for y in 0..bw.min(h) {
        for x in 0..bw.min(w) {
            let p1 = px_rgb(x, y);
            let p2 = px_rgb(w - 1 - x, y);
            corner_sats.push(p1[0].max(p1[1]).max(p1[2]) - p1[0].min(p1[1]).min(p1[2]));
            corner_sats.push(p2[0].max(p2[1]).max(p2[2]) - p2[0].min(p2[1]).min(p2[2]));
        }
    }
    corner_sats.sort_by(|a, b| a.total_cmp(b));
    let corner_sat_med = corner_sats[corner_sats.len() / 2];
    if corner_sat_med > 28.0 {
        return None;
    }

    for y in 0..h {
        let mut lr = 0.0f32;
        let mut lg = 0.0f32;
        let mut lb = 0.0f32;
        let mut lcnt = 0usize;
        for x in 0..bw {
            let p = px_rgb(x, y);
            let sat = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if sat <= corner_sat_med + 22.0 && p[0].max(p[1]).max(p[2]) < 228.0 {
                lr += p[0]; lg += p[1]; lb += p[2];
                lcnt += 1;
            }
        }
        if lcnt * 2 >= bw {
            let c = [lr / lcnt as f32, lg / lcnt as f32, lb / lcnt as f32];
            left_row[y] = c;
            left_ok[y] = true;
            sats.push(c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]));
            lums.push(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);
        }

        let mut rr = 0.0f32;
        let mut rg = 0.0f32;
        let mut rb = 0.0f32;
        let mut rcnt = 0usize;
        for x in (w - bw)..w {
            let p = px_rgb(x, y);
            let sat = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if sat <= corner_sat_med + 22.0 && p[0].max(p[1]).max(p[2]) < 228.0 {
                rr += p[0]; rg += p[1]; rb += p[2];
                rcnt += 1;
            }
        }
        if rcnt * 2 >= bw {
            let c = [rr / rcnt as f32, rg / rcnt as f32, rb / rcnt as f32];
            right_row[y] = c;
            right_ok[y] = true;
            sats.push(c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]));
            lums.push(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);
        }
    }

    let ok_rows_l = left_ok.iter().filter(|&&b| b).count();
    let ok_rows_r = right_ok.iter().filter(|&&b| b).count();
    if ok_rows_l * 100 < h * 55 || ok_rows_r * 100 < h * 55 || sats.len() < 40 {
        return None;
    }

    // 校验是否为“平滑渐变”（行间跳变极小）且整体确有亮度渐变跨度
    let mut grads = Vec::with_capacity(h * 2);
    for y in 1..h {
        if left_ok[y] && left_ok[y - 1] {
            let d = (left_row[y][0] - left_row[y - 1][0]).abs()
                + (left_row[y][1] - left_row[y - 1][1]).abs()
                + (left_row[y][2] - left_row[y - 1][2]).abs();
            grads.push(d / 3.0);
        }
        if right_ok[y] && right_ok[y - 1] {
            let d = (right_row[y][0] - right_row[y - 1][0]).abs()
                + (right_row[y][1] - right_row[y - 1][1]).abs()
                + (right_row[y][2] - right_row[y - 1][2]).abs();
            grads.push(d / 3.0);
        }
    }
    grads.sort_by(|a, b| a.total_cmp(b));
    let med_grad = grads.get(grads.len() / 2).copied().unwrap_or(99.0);
    sats.sort_by(|a, b| a.total_cmp(b));
    lums.sort_by(|a, b| a.total_cmp(b));
    let sat_p90 = sats[(sats.len() * 9) / 10];
    let lum_span = lums[(lums.len() * 95) / 100] - lums[(lums.len() * 5) / 100];
    if med_grad > 3.5 || sat_p90 > 26.0 || lum_span < 12.0 {
        return None;
    }

    // 2. 填补左右边界可能被前景贴边遮挡的行，并平滑生成 2D 渐变背景参考场 bg_field(x, y)
    let fill_col = |vals: &mut [[f32; 3]], ok: &[bool]| {
        let mut last: Option<[f32; 3]> = None;
        for y in 0..h {
            if ok[y] {
                last = Some(vals[y]);
            } else if let Some(v) = last {
                vals[y] = v;
            }
        }
        let mut next: Option<[f32; 3]> = None;
        for y in (0..h).rev() {
            if ok[y] {
                next = Some(vals[y]);
            } else if let Some(v) = next {
                if last.is_none() {
                    vals[y] = v;
                } else {
                    vals[y] = [
                        0.5 * (vals[y][0] + v[0]),
                        0.5 * (vals[y][1] + v[1]),
                        0.5 * (vals[y][2] + v[2]),
                    ];
                }
            }
        }
    };
    fill_col(&mut left_row, &left_ok);
    fill_col(&mut right_row, &right_ok);

    // 盒式平滑左右轮廓（半径 8px），消除 JPEG 压缩条纹
    let smooth_col = |src: &[[f32; 3]]| -> Vec<[f32; 3]> {
        let mut dst = vec![[0.0f32; 3]; h];
        for y in 0..h {
            let y0 = y.saturating_sub(8);
            let y1 = (y + 8).min(h - 1);
            let mut s = [0.0f32; 3];
            let cnt = (y1 - y0 + 1) as f32;
            for yy in y0..=y1 {
                s[0] += src[yy][0];
                s[1] += src[yy][1];
                s[2] += src[yy][2];
            }
            dst[y] = [s[0] / cnt, s[1] / cnt, s[2] / cnt];
        }
        dst
    };
    let l_sm = smooth_col(&left_row);
    let r_sm = smooth_col(&right_row);

    let mut bg_field = vec![[0.0f32; 3]; n];
    let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
    bg_field.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let lc = l_sm[y];
        let rc = r_sm[y];
        for x in 0..w {
            let t = x as f32 * inv_w;
            row[x] = [
                lc[0] * (1.0 - t) + rc[0] * t,
                lc[1] * (1.0 - t) + rc[1] * t,
                lc[2] * (1.0 - t) + rc[2] * t,
            ];
        }
    });

    // 3. 边缘 4-连通自适应漫水（严格对比 2D 渐变背景场 + 低饱和约束 + 局部梯度防穿墙！）
    let max_sat = (sat_p90 + 16.0).clamp(24.0, 42.0);
    let tol_field2 = 34.0f32 * 34.0;
    let tol_step2 = 16.0f32 * 16.0;

    let mut is_bg = vec![false; n];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(w * 2 + h * 2);

    let try_seed = |idx: usize, is_bg: &mut [bool], dq: &mut VecDeque<usize>| {
        if is_bg[idx] {
            return;
        }
        let o = idx * 4;
        let r = raw[o] as f32;
        let g = raw[o + 1] as f32;
        let b = raw[o + 2] as f32;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        let bf = bg_field[idx];
        let d2 = (r - bf[0]).powi(2) + (g - bf[1]).powi(2) + (b - bf[2]).powi(2);
        if sat <= max_sat && d2 <= tol_field2 && r.max(g).max(b) < 224.0 {
            is_bg[idx] = true;
            dq.push_back(idx);
        }
    };

    for x in 0..w {
        try_seed(x, &mut is_bg, &mut dq);
        try_seed((h - 1) * w + x, &mut is_bg, &mut dq);
    }
    for y in 0..h {
        try_seed(y * w, &mut is_bg, &mut dq);
        try_seed(y * w + (w - 1), &mut is_bg, &mut dq);
    }

    while let Some(cur) = dq.pop_front() {
        let co = cur * 4;
        let cr = raw[co] as f32;
        let cg = raw[co + 1] as f32;
        let cb = raw[co + 2] as f32;
        let x = cur % w;
        let y = cur / w;
        for nb in [
            if x > 0 { Some(cur - 1) } else { None },
            if x + 1 < w { Some(cur + 1) } else { None },
            if y > 0 { Some(cur - w) } else { None },
            if y + 1 < h { Some(cur + w) } else { None },
        ]
        .into_iter()
        .flatten()
        {
            if is_bg[nb] {
                continue;
            }
            let no = nb * 4;
            let nr = raw[no] as f32;
            let ng = raw[no + 1] as f32;
            let nb_c = raw[no + 2] as f32;
            let sat = nr.max(ng).max(nb_c) - nr.min(ng).min(nb_c);
            if sat > max_sat || nr.max(ng).max(nb_c) >= 224.0 {
                continue;
            }
            let bf = bg_field[nb];
            let d_field2 = (nr - bf[0]).powi(2) + (ng - bf[1]).powi(2) + (nb_c - bf[2]).powi(2);
            if d_field2 > tol_field2 {
                continue;
            }
            let d_step2 = (nr - cr).powi(2) + (ng - cg).powi(2) + (nb_c - cb).powi(2);
            if d_step2 <= tol_step2 || d_field2 <= 18.0 * 18.0 {
                is_bg[nb] = true;
                dq.push_back(nb);
            }
        }
    }

    // 4. 清理微噪点，同时保留主体 + 浮空高对比图形装饰（如猫耳图左上/右上 2 颗小粉白双层爱心！）
    let fg_bool: Vec<bool> = is_bg.iter().map(|&b| !b).collect();
    let (fg_lbl, fg_cnt) = connected_components_4(&fg_bool, w, h);
    if fg_cnt == 0 {
        return None;
    }
    let mut areas = vec![0usize; (fg_cnt + 1) as usize];
    let mut vivid_px = vec![0usize; (fg_cnt + 1) as usize];
    for i in 0..n {
        let l = fg_lbl[i] as usize;
        if l == 0 { continue; }
        areas[l] += 1;
        let o = i * 4;
        let r = raw[o] as f32;
        let g = raw[o + 1] as f32;
        let b = raw[o + 2] as f32;
        let bf = bg_field[i];
        let d2 = (r - bf[0]).powi(2) + (g - bf[1]).powi(2) + (b - bf[2]).powi(2);
        if d2 >= 44.0 * 44.0 {
            vivid_px[l] += 1;
        }
    }
    let mut main_l = 0usize;
    let mut main_area = 0usize;
    for l in 1..=(fg_cnt as usize) {
        if areas[l] > main_area {
            main_area = areas[l];
            main_l = l;
        }
    }
    let min_ornament = ((n as f64) * 0.0004).round().max(96.0) as usize;
    let mut fg_mask = vec![0u8; n];
    for i in 0..n {
        let l = fg_lbl[i] as usize;
        if l == 0 { continue; }
        let keep_comp = l == main_l
            || (areas[l] >= min_ornament && vivid_px[l] * 100 >= areas[l] * 38);
        if keep_comp {
            fg_mask[i] = 255;
        }
    }

    // 5. 针对 2D 渐变背景做 1~2px 外沿防灰边净化
    let orig_m = fg_mask.clone();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if orig_m[idx] < 128 { continue; }
            if orig_m[idx - 1] < 128 || orig_m[idx + 1] < 128 || orig_m[idx - w] < 128 || orig_m[idx + w] < 128 {
                let o = idx * 4;
                let r = raw[o] as f32;
                let g = raw[o + 1] as f32;
                let b = raw[o + 2] as f32;
                let sat = r.max(g).max(b) - r.min(g).min(b);
                let bf = bg_field[idx];
                let d2 = (r - bf[0]).powi(2) + (g - bf[1]).powi(2) + (b - bf[2]).powi(2);
                if sat <= max_sat + 6.0 && d2 <= 38.0 * 38.0 {
                    fg_mask[idx] = 0;
                }
            }
        }
    }

    let fg_cnt_px = fg_mask.iter().filter(|&&v| v > 0).count();
    let fg_frac = fg_cnt_px as f64 / n.max(1) as f64;
    if !(0.06..=0.92).contains(&fg_frac) {
        return None;
    }

    let mid_c = l_sm[h / 2];
    let bg_med = [
        mid_c[0].round().clamp(0.0, 255.0) as u8,
        mid_c[1].round().clamp(0.0, 255.0) as u8,
        mid_c[2].round().clamp(0.0, 255.0) as u8,
    ];
    Some((fg_mask, bg_field, bg_med))
}

/// 清理前景外沿 1px 抗锯齿背景渗色白边/黑边。
fn decontaminate_fg_edges(img: &mut RgbaImage, fg_mask: &mut [u8], bg_rgb: [u8; 3]) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    if w < 5 || h < 5 {
        return;
    }

    let bg_f = [bg_rgb[0] as f32, bg_rgb[1] as f32, bg_rgb[2] as f32];
    let is_near_white = bg_f[0].min(bg_f[1]).min(bg_f[2]) >= 238.0;
    // 纯白底严禁啃噬 1px 冰白折纸边或白发边缘
    let fringe_tol2 = if is_near_white { 5.5f32 * 5.5 } else { 34.0f32 * 34.0 };

    let orig_mask = fg_mask.to_vec();
    let mut rim1 = vec![false; n];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if orig_mask[idx] < 128 {
                continue;
            }
            if orig_mask[idx - 1] < 128
                || orig_mask[idx + 1] < 128
                || orig_mask[idx - w] < 128
                || orig_mask[idx + w] < 128
            {
                rim1[idx] = true;
            }
        }
    }

    let raw = img.as_mut();
    for i in 0..n {
        if !rim1[i] {
            continue;
        }
        let o = i * 4;
        let r = raw[o] as f32;
        let g = raw[o + 1] as f32;
        let b = raw[o + 2] as f32;
        if is_near_white && (b - r) >= 3.0 {
            continue;
        }
        let dr = r - bg_f[0];
        let dg = g - bg_f[1];
        let db = b - bg_f[2];
        if dr * dr + dg * dg + db * db < fringe_tol2 {
            fg_mask[i] = 0;
        }
    }
}

/// 执行完整抠图（自动优先原生 Alpha / 渐变灰底自适应抠图 + 已下载 DirectML ONNX 模型融合 / 纯 Rust 四边漫水+空腔镂空）并构图至 `1280×960`。
pub fn extract_foreground_and_compose(
    img: &RgbaImage,
    cfg: &ComposeConfig,
    onnx_matting_model: Option<&Path>,
) -> MattingResult {
    let src_w = img.width();
    let src_h = img.height();

    // 自动探测本机已下载的 ONNX 抠图模型（当调用方未显式传入且图像达到真实立绘分辨率时自动启用 DirectML GPU）
    let auto_model: Option<PathBuf> = if onnx_matting_model.is_none()
        && cfg.bg_mode != BgMode::Keep
        && src_w.min(src_h) >= 400
    {
        find_default_matting_model()
    } else {
        None
    };
    let effective_model = onnx_matting_model.or(auto_model.as_deref());

    let (mut src_img, mut src_mask, bg_rgb, method) = if cfg.bg_mode == BgMode::Keep {
        let mut clean = img.clone();
        // 清理贴紧画布外框 0..32px 的高梯度暗细条与均匀拼接灰柱伪影（清除 0ebf15fc / whale 边缘黑/灰竖线，不影响真实背景）
        if src_w >= 48 && src_h >= 48 {
            let lum_at = |im: &RgbaImage, x: u32, y: u32| -> f32 {
                let p = im.get_pixel(x, y).0;
                0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
            };
            let rgb_diff = |im: &RgbaImage, x1: u32, y1: u32, x2: u32, y2: u32| -> f32 {
                let p1 = im.get_pixel(x1, y1).0;
                let p2 = im.get_pixel(x2, y2).0;
                let dr = p1[0] as f32 - p2[0] as f32;
                let dg = p1[1] as f32 - p2[1] as f32;
                let db = p1[2] as f32 - p2[2] as f32;
                (dr * dr + dg * dg + db * db).sqrt()
            };
            let max_scan_x = 32u32.min(src_w / 6);
            let max_scan_y = 32u32.min(src_h / 6);

            // 探测左/右外框 0..32px 均匀低方差拼接灰柱并外推清理（严格要求 is_uniform_strip + 稳定参考列，禁止误伤深底前景）
            for from_left in [true, false] {
                let samples = (src_h / 6).max(20);
                let mut col_std = vec![255.0f32; (max_scan_x + 1) as usize];
                let mut col_sat = vec![255.0f32; (max_scan_x + 1) as usize];
                let mut col_lum = vec![0.0f32; (max_scan_x + 1) as usize];
                let mut col_mean_rgb = vec![[0.0f32; 3]; (max_scan_x + 1) as usize];
                for d in 0..=max_scan_x {
                    let cx = if from_left { d } else { src_w - 1 - d };
                    let mut lums = Vec::with_capacity(samples as usize);
                    let mut sat_sum = 0.0f32;
                    let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                    for s in 0..samples {
                        let y = (s * src_h / samples).min(src_h - 1);
                        let p = clean.get_pixel(cx, y).0;
                        let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                        let sat = (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) as f32;
                        lums.push(lum);
                        sat_sum += sat;
                        sr += p[0] as f32;
                        sg += p[1] as f32;
                        sb += p[2] as f32;
                    }
                    let cnt = lums.len().max(1) as f32;
                    let mean_l = lums.iter().sum::<f32>() / cnt;
                    let var_l = lums.iter().map(|&v| (v - mean_l) * (v - mean_l)).sum::<f32>() / cnt;
                    col_std[d as usize] = var_l.sqrt();
                    col_sat[d as usize] = sat_sum / cnt;
                    col_lum[d as usize] = mean_l;
                    col_mean_rgb[d as usize] = [sr / cnt, sg / cnt, sb / cnt];
                }

                let mut best_k = 0u32;
                for k in 1..=max_scan_x {
                    let ref_x = if from_left {
                        (k + 2).min(src_w - 1)
                    } else {
                        src_w.saturating_sub(1 + k + 2)
                    };
                    let ref_inner_x = if from_left {
                        (ref_x + 3).min(src_w - 1)
                    } else {
                        ref_x.saturating_sub(3)
                    };
                    let edge_x = if from_left { 0 } else { src_w - 1 };
                    let inner_edge_x = if from_left { k - 1 } else { src_w - k };

                    let mut ref_lums = Vec::with_capacity(samples as usize);
                    let mut seam_diff_hits = 0usize;
                    let mut seam_inner_hits = 0usize;
                    let mut ref_stable_hits = 0usize;
                    for s in 0..samples {
                        let y = (s * src_h / samples).min(src_h - 1);
                        ref_lums.push(lum_at(&clean, ref_x, y));
                        if rgb_diff(&clean, edge_x, y, ref_x, y) >= 18.0 {
                            seam_diff_hits += 1;
                        }
                        if rgb_diff(&clean, inner_edge_x, y, ref_x, y) >= 18.0 {
                            seam_inner_hits += 1;
                        }
                        if rgb_diff(&clean, ref_x, y, ref_inner_x, y) <= 24.0 {
                            ref_stable_hits += 1;
                        }
                    }
                    let ref_mean_l = ref_lums.iter().sum::<f32>() / ref_lums.len().max(1) as f32;
                    let ref_std = (ref_lums
                        .iter()
                        .map(|&v| (v - ref_mean_l) * (v - ref_mean_l))
                        .sum::<f32>()
                        / ref_lums.len().max(1) as f32)
                        .sqrt();
                    let strip_consistent = (0..k as usize).all(|d| {
                        let dr = col_mean_rgb[d][0] - col_mean_rgb[0][0];
                        let dg = col_mean_rgb[d][1] - col_mean_rgb[0][1];
                        let db = col_mean_rgb[d][2] - col_mean_rgb[0][2];
                        col_std[d] <= 12.0
                            && (col_sat[d] <= 32.0 || col_lum[d] < 135.0)
                            && (dr * dr + dg * dg + db * db).sqrt() <= 16.0
                    });
                    let is_uniform_strip = strip_consistent
                        && ref_std <= 18.0
                        && ref_stable_hits * 100 >= samples as usize * 80
                        && seam_diff_hits * 100 >= samples as usize * 55
                        && seam_inner_hits * 100 >= samples as usize * 50;
                    if is_uniform_strip {
                        best_k = k;
                    }
                }
                if best_k > 0 {
                    let ref_x = if from_left {
                        (best_k + 2).min(src_w - 1)
                    } else {
                        src_w.saturating_sub(1 + best_k + 2)
                    };
                    let fill_end = (best_k + 1).min(max_scan_x + 1);
                    for y in 0..src_h {
                        let ref_px = *clean.get_pixel(ref_x, y);
                        for d in 0..=fill_end {
                            let ex = if from_left { d } else { src_w - 1 - d };
                            let p = clean.get_pixel(ex, y).0;
                            let le = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                            let sat = (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) as f32;
                            let diff = rgb_diff(&clean, ex, y, ref_x, y);
                            if diff >= 14.0 && (sat <= 36.0 || le < 135.0) {
                                clean.put_pixel(ex, y, ref_px);
                            }
                        }
                    }
                }
            }

            // 探测上/下外框 0..32px 均匀低方差拼接灰条并外推清理（严格要求 is_uniform_strip + 稳定参考行）
            for from_top in [true, false] {
                let samples = (src_w / 6).max(20);
                let mut row_std = vec![255.0f32; (max_scan_y + 1) as usize];
                let mut row_sat = vec![255.0f32; (max_scan_y + 1) as usize];
                let mut row_lum = vec![0.0f32; (max_scan_y + 1) as usize];
                let mut row_mean_rgb = vec![[0.0f32; 3]; (max_scan_y + 1) as usize];
                for d in 0..=max_scan_y {
                    let cy = if from_top { d } else { src_h - 1 - d };
                    let mut lums = Vec::with_capacity(samples as usize);
                    let mut sat_sum = 0.0f32;
                    let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                    for s in 0..samples {
                        let x = (s * src_w / samples).min(src_w - 1);
                        let p = clean.get_pixel(x, cy).0;
                        let lum = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                        let sat = (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) as f32;
                        lums.push(lum);
                        sat_sum += sat;
                        sr += p[0] as f32;
                        sg += p[1] as f32;
                        sb += p[2] as f32;
                    }
                    let cnt = lums.len().max(1) as f32;
                    let mean_l = lums.iter().sum::<f32>() / cnt;
                    let var_l = lums.iter().map(|&v| (v - mean_l) * (v - mean_l)).sum::<f32>() / cnt;
                    row_std[d as usize] = var_l.sqrt();
                    row_sat[d as usize] = sat_sum / cnt;
                    row_lum[d as usize] = mean_l;
                    row_mean_rgb[d as usize] = [sr / cnt, sg / cnt, sb / cnt];
                }

                let mut best_k = 0u32;
                for k in 1..=max_scan_y {
                    let ref_y = if from_top {
                        (k + 2).min(src_h - 1)
                    } else {
                        src_h.saturating_sub(1 + k + 2)
                    };
                    let ref_inner_y = if from_top {
                        (ref_y + 3).min(src_h - 1)
                    } else {
                        ref_y.saturating_sub(3)
                    };
                    let edge_y = if from_top { 0 } else { src_h - 1 };
                    let inner_edge_y = if from_top { k - 1 } else { src_h - k };

                    let mut ref_lums = Vec::with_capacity(samples as usize);
                    let mut seam_diff_hits = 0usize;
                    let mut seam_inner_hits = 0usize;
                    let mut ref_stable_hits = 0usize;
                    for s in 0..samples {
                        let x = (s * src_w / samples).min(src_w - 1);
                        ref_lums.push(lum_at(&clean, x, ref_y));
                        if rgb_diff(&clean, x, edge_y, x, ref_y) >= 18.0 {
                            seam_diff_hits += 1;
                        }
                        if rgb_diff(&clean, x, inner_edge_y, x, ref_y) >= 18.0 {
                            seam_inner_hits += 1;
                        }
                        if rgb_diff(&clean, x, ref_y, x, ref_inner_y) <= 24.0 {
                            ref_stable_hits += 1;
                        }
                    }
                    let ref_mean_l = ref_lums.iter().sum::<f32>() / ref_lums.len().max(1) as f32;
                    let ref_std = (ref_lums
                        .iter()
                        .map(|&v| (v - ref_mean_l) * (v - ref_mean_l))
                        .sum::<f32>()
                        / ref_lums.len().max(1) as f32)
                        .sqrt();
                    let strip_consistent = (0..k as usize).all(|d| {
                        let dr = row_mean_rgb[d][0] - row_mean_rgb[0][0];
                        let dg = row_mean_rgb[d][1] - row_mean_rgb[0][1];
                        let db = row_mean_rgb[d][2] - row_mean_rgb[0][2];
                        row_std[d] <= 12.0
                            && (row_sat[d] <= 32.0 || row_lum[d] < 135.0)
                            && (dr * dr + dg * dg + db * db).sqrt() <= 16.0
                    });
                    let is_uniform_strip = strip_consistent
                        && ref_std <= 18.0
                        && ref_stable_hits * 100 >= samples as usize * 80
                        && seam_diff_hits * 100 >= samples as usize * 55
                        && seam_inner_hits * 100 >= samples as usize * 50;
                    if is_uniform_strip {
                        best_k = k;
                    }
                }
                if best_k > 0 {
                    let ref_y = if from_top {
                        (best_k + 2).min(src_h - 1)
                    } else {
                        src_h.saturating_sub(1 + best_k + 2)
                    };
                    let fill_end = (best_k + 1).min(max_scan_y + 1);
                    for x in 0..src_w {
                        let ref_px = *clean.get_pixel(x, ref_y);
                        for d in 0..=fill_end {
                            let ey = if from_top { d } else { src_h - 1 - d };
                            let p = clean.get_pixel(x, ey).0;
                            let le = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                            let sat = (p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2])) as f32;
                            let diff = rgb_diff(&clean, x, ey, x, ref_y);
                            if diff >= 14.0 && (sat <= 36.0 || le < 135.0) {
                                clean.put_pixel(x, ey, ref_px);
                            }
                        }
                    }
                }
            }
        }
        let (_, bg_u8, m) = segment_pure_rust(&clean, BgMode::Keep);
        (clean, vec![255u8; (src_w * src_h) as usize], bg_u8, m)
    } else if has_meaningful_alpha(img) {
        let m: Vec<u8> = img.as_raw().chunks_exact(4).map(|p| p[3]).collect();
        (img.clone(), m, [238, 247, 242], "source_alpha".to_string())
    } else {
        let (bg_f, uniform_ratio, inlier_std) = estimate_border_bg_color(img);
        let bg_u8_est = [
            bg_f[0].round().clamp(0.0, 255.0) as u8,
            bg_f[1].round().clamp(0.0, 255.0) as u8,
            bg_f[2].round().clamp(0.0, 255.0) as u8,
        ];
        // 纯色均一底（如纯白底赛璐璐、纯浅蓝底 Q 版、单测纯白空腔图）：纯 Rust 像素级漫水+封闭空腔镂空零失真
        let is_clean_solid_bg = uniform_ratio >= 0.52 && inlier_std <= 7.0;
        let grad_res = if !is_clean_solid_bg {
            segment_gradient_studio_bg(img)
        } else {
            None
        };

        // 若存在 ONNX 模型且（用户显式指定 OR 非纯色均一底），优先在 DirectML GPU 上运行推理！
        let try_onnx = effective_model.is_some()
            && (onnx_matting_model.is_some() || !is_clean_solid_bg);

        let onnx_res: Option<Vec<u8>> = if try_onnx {
            effective_model.and_then(|model_path| {
                match zx_ai::directml::run_matting_onnx(img, model_path) {
                    Ok(gray) if gray.width() == src_w && gray.height() == src_h => {
                        let m: Vec<u8> = gray
                            .as_raw()
                            .iter()
                            .map(|&v| if v >= 128 { 255 } else { 0 })
                            .collect();
                        let fg_cnt = m.iter().filter(|&&v| v > 0).count();
                        let frac = fg_cnt as f64 / (src_w as f64 * src_h as f64).max(1.0);
                        if (0.02..=0.97).contains(&frac) {
                            Some(m)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            })
        } else {
            None
        };

        match (onnx_res, grad_res) {
            (Some(mut om), Some((gm, _bg_field, g_bg_rgb))) => {
                // DirectML ONNX 精抠主体 + 渐变灰底高对比装饰融合（保留猫耳图背后 4 颗粉白双层爱心！）
                let n = (src_w * src_h) as usize;
                for i in 0..n {
                    if gm[i] >= 128 {
                        om[i] = 255;
                    }
                }
                (img.clone(), om, g_bg_rgb, "onnx_directml+gradient_studio".to_string())
            }
            (Some(om), None) => {
                (img.clone(), om, bg_u8_est, "onnx_directml_matting".to_string())
            }
            (None, Some((gm, _bg_field, g_bg_rgb))) => {
                (img.clone(), gm, g_bg_rgb, "rust_gradient_studio".to_string())
            }
            (None, None) => {
                let (m, bg_u8, meth) = segment_pure_rust(img, cfg.bg_mode);
                (img.clone(), m, bg_u8, meth)
            }
        }
    };

    if cfg.bg_mode == BgMode::Transparent
        && method != "source_alpha"
        && method != "rust_gradient_studio"
        && method != "onnx_directml+gradient_studio"
    {
        decontaminate_fg_edges(&mut src_img, &mut src_mask, bg_rgb);
    }

    // 计算前景紧密包围盒
    let (mut bx0, mut by0, mut bx1, mut by1) = (src_w, src_h, 0u32, 0u32);
    for y in 0..src_h {
        for x in 0..src_w {
            if src_mask[(y * src_w + x) as usize] > 24 {
                if x < bx0 { bx0 = x; }
                if y < by0 { by0 = y; }
                if x + 1 > bx1 { bx1 = x + 1; }
                if y + 1 > by1 { by1 = y + 1; }
            }
        }
    }
    if bx1 <= bx0 || by1 <= by0 {
        bx0 = 0;
        by0 = 0;
        bx1 = src_w;
        by1 = src_h;
    }

    // 准备带 Alpha 的裁切前景图以便一次高质量缩放与旋转
    let (crop_x0, crop_y0, crop_w, crop_h) = match cfg.layout {
        LayoutMode::Fill | LayoutMode::Fit if cfg.bg_mode == BgMode::Keep => (0, 0, src_w, src_h),
        LayoutMode::Fit => (0, 0, src_w, src_h),
        LayoutMode::Fill => (0, 0, src_w, src_h),
        LayoutMode::Left | LayoutMode::Center => (bx0, by0, bx1 - bx0, by1 - by0),
    };

    let mut cropped = RgbaImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            let sx = crop_x0 + x;
            let sy = crop_y0 + y;
            let p = src_img.get_pixel(sx, sy).0;
            let a = src_mask[(sy * src_w + sx) as usize];
            cropped.put_pixel(x, y, Rgba([p[0], p[1], p[2], a]));
        }
    }

    let rm = cfg.right_margin.clamp(0.0, 0.45);
    let avail_w = (CANVAS_W as f64 * (1.0 - rm)).max(360.0);
    let touches_bottom = by1 >= src_h.saturating_sub(((src_h as f64) * 0.015).round().max(4.0) as u32);
    let touches_left = bx0 <= ((src_w as f64) * 0.015).round().max(4.0) as u32;

    let (base_scale, base_cx, base_cy) = if let Some([sx0, sy0, sx1, sy1]) = cfg.safe_box {
        // 截断救星画框模板（拍立得 / 月洞窗 / 折扇 / 杂志框 / 分镜框）：
        // 严格将前景缩放定位在安全窗区内；半身底边贴齐窗底，四周留安全内边距，绝不穿框越界！
        let pad_x = 6.0;
        let pad_top = 6.0;
        let pad_bot = if touches_bottom { 0.0 } else { 6.0 };
        let bw = ((sx1 - sx0) - 2.0 * pad_x).max(48.0);
        let bh = ((sy1 - sy0) - pad_top - pad_bot).max(48.0);
        let s = (bw / crop_w as f64).min(bh / crop_h as f64);
        let nw = crop_w as f64 * s;
        let nh = crop_h as f64 * s;
        let cx = sx0 + (sx1 - sx0) * 0.5;
        let cy = if touches_bottom {
            sy1 - nh * 0.5
        } else {
            sy0 + pad_top + (bh - nh) * 0.5 + nh * 0.5
        };
        let _ = nw;
        (s, cx, cy)
    } else {
        match cfg.layout {
            LayoutMode::Fill => {
                let s = (CANVAS_W as f64 / crop_w as f64).max(CANVAS_H as f64 / crop_h as f64);
                (s, CANVAS_W as f64 * 0.5, CANVAS_H as f64 * 0.5)
            }
            LayoutMode::Fit => {
                let pad = 12.0;
                let s = ((avail_w - 2.0 * pad) / crop_w as f64)
                    .min((CANVAS_H as f64 - 2.0 * pad) / crop_h as f64);
                (s, avail_w * 0.5, CANVAS_H as f64 * 0.5)
            }
            LayoutMode::Left | LayoutMode::Center => {
                let pad_top = 14.0;
                let pad_bottom = if touches_bottom { 0.0 } else { 14.0 };
                let pad_left = if touches_left { 4.0 } else { 16.0 };
                let pad_right = 12.0;
                let box_w = (avail_w - pad_left - pad_right).max(64.0);
                let box_h = (CANVAS_H as f64 - pad_top - pad_bottom).max(64.0);
                let s = (box_w / crop_w as f64).min(box_h / crop_h as f64);
                let nw = crop_w as f64 * s;
                let nh = crop_h as f64 * s;
                let x0 = if cfg.layout == LayoutMode::Left {
                    pad_left + 0.28 * (box_w - nw).max(0.0)
                } else {
                    (avail_w - nw) * 0.5
                };
                let y0 = if touches_bottom {
                    CANVAS_H as f64 - nh
                } else {
                    pad_top + (box_h - nh) * 0.5
                };
                (s, x0 + nw * 0.5, y0 + nh * 0.5)
            }
        }
    };

    let final_scale = (base_scale * cfg.scale_mul.clamp(0.25, 3.0)).max(0.05);
    let final_cx = base_cx + cfg.offset_x;
    let final_cy = base_cy + cfg.offset_y;

    let mut canvas = RgbaImage::from_pixel(
        CANVAS_W,
        CANVAS_H,
        Rgba([bg_rgb[0], bg_rgb[1], bg_rgb[2], if cfg.bg_mode == BgMode::Keep { 255 } else { 0 }]),
    );
    let mut fg_mask = vec![
        if cfg.bg_mode == BgMode::Keep { 255u8 } else { 0u8 };
        (CANVAS_W * CANVAS_H) as usize
    ];

    if cfg.rotation_deg.abs() < 0.05 {
        let nw = ((crop_w as f64 * final_scale).round() as u32).max(1);
        let nh = ((crop_h as f64 * final_scale).round() as u32).max(1);
        let resized = image::imageops::resize(&cropped, nw, nh, FilterType::Lanczos3);
        let x0 = (final_cx - nw as f64 * 0.5).round() as i32;
        let y0 = (final_cy - nh as f64 * 0.5).round() as i32;
        for dy in 0..nh as i32 {
            let cy = y0 + dy;
            if cy < 0 || cy >= CANVAS_H as i32 {
                continue;
            }
            for dx in 0..nw as i32 {
                let cx = x0 + dx;
                if cx < 0 || cx >= CANVAS_W as i32 {
                    continue;
                }
                let p = resized.get_pixel(dx as u32, dy as u32).0;
                let a = if cfg.bg_mode == BgMode::Keep {
                    255
                } else if p[3] >= 128 {
                    255
                } else {
                    0
                };
                canvas.put_pixel(cx as u32, cy as u32, Rgba([p[0], p[1], p[2], a]));
                fg_mask[(cy as usize) * (CANVAS_W as usize) + (cx as usize)] = a;
            }
        }
    } else {
        // 带旋转的双线性反投影构图
        let rad = cfg.rotation_deg.to_radians();
        let cos_r = rad.cos();
        let sin_r = rad.sin();
        let inv_s = 1.0 / final_scale;
        let half_cw = crop_w as f64 * 0.5;
        let half_ch = crop_h as f64 * 0.5;
        let raw_c = cropped.as_raw();

        let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..CANVAS_H)
            .into_par_iter()
            .map(|y| {
                let mut row_rgba = vec![0u8; (CANVAS_W * 4) as usize];
                let mut row_m = vec![0u8; CANVAS_W as usize];
                for x in 0..CANVAS_W {
                    let dx = (x as f64 + 0.5) - final_cx;
                    let dy = (y as f64 + 0.5) - final_cy;
                    let sx = (dx * cos_r + dy * sin_r) * inv_s + half_cw - 0.5;
                    let sy = (-dx * sin_r + dy * cos_r) * inv_s + half_ch - 0.5;
                    let o = (x * 4) as usize;
                    if sx >= 0.0 && sy >= 0.0 && sx < (crop_w - 1) as f64 && sy < (crop_h - 1) as f64 {
                        let ix = sx.floor() as usize;
                        let iy = sy.floor() as usize;
                        let fx = (sx - ix as f64) as f32;
                        let fy = (sy - iy as f64) as f32;
                        let sample = |xx: usize, yy: usize| -> [f32; 4] {
                            let p = (yy * crop_w as usize + xx) * 4;
                            [
                                raw_c[p] as f32,
                                raw_c[p + 1] as f32,
                                raw_c[p + 2] as f32,
                                raw_c[p + 3] as f32,
                            ]
                        };
                        let p00 = sample(ix, iy);
                        let p10 = sample(ix + 1, iy);
                        let p01 = sample(ix, iy + 1);
                        let p11 = sample(ix + 1, iy + 1);
                        let mut v = [0.0f32; 4];
                        for c in 0..4 {
                            let top = p00[c] * (1.0 - fx) + p10[c] * fx;
                            let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
                            v[c] = top * (1.0 - fy) + bot * fy;
                        }
                        let a = if cfg.bg_mode == BgMode::Keep {
                            255
                        } else if v[3] >= 128.0 {
                            255
                        } else {
                            0
                        };
                        row_rgba[o] = v[0].round().clamp(0.0, 255.0) as u8;
                        row_rgba[o + 1] = v[1].round().clamp(0.0, 255.0) as u8;
                        row_rgba[o + 2] = v[2].round().clamp(0.0, 255.0) as u8;
                        row_rgba[o + 3] = a;
                        row_m[x as usize] = a;
                    } else {
                        row_rgba[o] = bg_rgb[0];
                        row_rgba[o + 1] = bg_rgb[1];
                        row_rgba[o + 2] = bg_rgb[2];
                        row_rgba[o + 3] = if cfg.bg_mode == BgMode::Keep { 255 } else { 0 };
                    }
                }
                (row_rgba, row_m)
            })
            .collect();

        let dst_raw = canvas.as_mut();
        for (y, (rr, rm_row)) in rows.into_iter().enumerate() {
            let off_rgba = y * (CANVAS_W as usize) * 4;
            dst_raw[off_rgba..off_rgba + rr.len()].copy_from_slice(&rr);
            let off_m = y * (CANVAS_W as usize);
            fg_mask[off_m..off_m + rm_row.len()].copy_from_slice(&rm_row);
        }
    }

    // 若存在模板安全窗，硬裁切 fg_mask 与 canvas Alpha，确保主体绝不穿出画框！
    if let Some([sx0, sy0, sx1, sy1]) = cfg.safe_box {
        let bx0 = sx0.round().clamp(0.0, CANVAS_W as f64) as u32;
        let by0 = sy0.round().clamp(0.0, CANVAS_H as f64) as u32;
        let bx1 = sx1.round().clamp(0.0, CANVAS_W as f64) as u32;
        let by1 = sy1.round().clamp(0.0, CANVAS_H as f64) as u32;
        for y in 0..CANVAS_H {
            for x in 0..CANVAS_W {
                if x < bx0 || x >= bx1 || y < by0 || y >= by1 {
                    fg_mask[(y * CANVAS_W + x) as usize] = 0;
                    canvas.put_pixel(x, y, Rgba([bg_rgb[0], bg_rgb[1], bg_rgb[2], 0]));
                }
            }
        }
    }

    // 计算最终画布上的前景包围盒
    let (mut fx0, mut fy0, mut fx1, mut fy1) = (CANVAS_W, CANVAS_H, 0u32, 0u32);
    for y in 0..CANVAS_H {
        for x in 0..CANVAS_W {
            if fg_mask[(y * CANVAS_W + x) as usize] > 16 {
                if x < fx0 { fx0 = x; }
                if y < fy0 { fy0 = y; }
                if x + 1 > fx1 { fx1 = x + 1; }
                if y + 1 > fy1 { fy1 = y + 1; }
            }
        }
    }
    if fx1 <= fx0 || fy1 <= fy0 {
        fx0 = 0;
        fy0 = 0;
        fx1 = CANVAS_W;
        fy1 = CANVAS_H;
    }

    MattingResult {
        canvas_rgba: canvas,
        fg_mask,
        bg_rgb,
        fg_bbox: [fx0, fy0, fx1, fy1],
        method,
    }
}

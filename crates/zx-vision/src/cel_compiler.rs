//! Stage 1 画师赛璐璐色稿编译（`CelDraft`）：
//! - 高分辨率纯线稿掩码提取（`lineart_mask`，保留 1.5~4px 清晰二次元/折纸轮廓与发束细线）
//! - CIELAB 空间 3 轮 Rolling Guidance 保边双边平涂（拉平同语义面微弱渐变，锁死清晰暗线边缘）
//! - 激进规范色板收拢（Canonical Color Consolidation，带权 CIELAB 凝聚聚类将全图收拢至 6~10 组极净和谐配方）
//! - 严格禁用画面中不存在的灰/土黄/草绿“跨边泥色”
//! - 保留语义色槽标签（0 秒全局换色）与 `soft_gradient` 柔和渐变选项。

use crate::depth_planner::{detect_face_features, FaceFeatures};
use crate::matting::{extract_foreground_and_compose, BgMode, ComposeConfig};
use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use zx_core::palette::{
    blend_rgb_over, find_nearest_palette_idx, paster_id_to_index, perceptual_dist_sq, ColorSlot,
    CANVAS_H, CANVAS_W, PALETTE_IDS, PALETTE_NAMES, PALETTE_RGB,
};
use zx_core::templates::{TemplateConfig, TemplateKind};

/// 线稿冷暖风格。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineartStyle {
    Auto,
    Black,
    Crimson,
    Navy,
    None,
}

impl Default for LineartStyle {
    fn default() -> Self {
        Self::Auto
    }
}

/// 求解器架构模式：
/// - `SmoothVector`（默认推荐）：光滑矢量叠层，按连通纯色块中轴最大内切平滑覆盖 + 同形放大统一粗描边 + 达标即停零废层！
/// - `FineCarve`：精细几何雕刻，适合复杂折纸/多面体/写实图的高密细节精雕。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverMode {
    SmoothVector,
    FineCarve,
}

impl Default for SolverMode {
    fn default() -> Self {
        Self::SmoothVector
    }
}

/// Stage 1 色稿编译选项（保持严格向后兼容）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftOptions {
    #[serde(default)]
    pub compose: ComposeConfig,
    #[serde(default)]
    pub lineart_style: LineartStyle,
    /// 求解模式（默认 `SmoothVector` 光滑矢量叠层，启用形态学圆润平滑与极净色面收敛）
    #[serde(default)]
    pub solver_mode: SolverMode,
    /// 白言言肤色罩色配方中樱粉透明度（默认 `28`，范围 `0..=45`）
    #[serde(default = "default_skin_pink_alpha")]
    pub skin_pink_alpha: i32,
    /// 柔和渐变开关（仅在语义色块内部生成低频宽幅光影，绝不跨边溢出）
    #[serde(default)]
    pub soft_gradient: bool,
    #[serde(default = "default_template_kind")]
    pub template_kind: TemplateKind,
    #[serde(default)]
    pub template_cfg: TemplateConfig,
    #[serde(default)]
    pub onnx_matting_model: Option<PathBuf>,
    #[serde(default)]
    pub onnx_landmarks_model: Option<PathBuf>,
}

fn default_skin_pink_alpha() -> i32 {
    28
}
fn default_template_kind() -> TemplateKind {
    TemplateKind::Transparent
}

impl Default for DraftOptions {
    fn default() -> Self {
        Self {
            compose: ComposeConfig::default(),
            lineart_style: LineartStyle::Auto,
            solver_mode: SolverMode::SmoothVector,
            skin_pink_alpha: 28,
            soft_gradient: false,
            template_kind: TemplateKind::Transparent,
            template_cfg: TemplateConfig::default(),
            onnx_matting_model: None,
            onnx_landmarks_model: None,
        }
    }
}

/// 离散画师调色配方（单色或纯净共享双层叠色）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorRecipe {
    pub id: String,
    pub name: String,
    pub base_idx: usize,
    pub glaze_idx: Option<usize>,
    pub glaze_alpha: i32,
    pub rgb: [u8; 3],
    pub is_shared_skin_glaze: bool,
}

/// 色槽摘要（供前端 0 秒语义一键换色面板直接渲染）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorSlotSummary {
    pub slot: ColorSlot,
    pub name: String,
    pub paster_id: i32,
    pub rgb: [u8; 3],
    pub pixel_count: usize,
}

/// 单个连通赛璐璐色块区域。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CelRegion {
    pub id: usize,
    pub recipe_idx: usize,
    pub slot: ColorSlot,
    pub area: usize,
    pub bbox: [u32; 4],
    pub avg_rgb: [u8; 3],
    pub is_lineart: bool,
    pub is_skin_glaze_member: bool,
    pub is_soft_gradient: bool,
}

/// Stage 1 编译产物：极净统一规范色稿 `CelDraft`。
#[derive(Debug, Clone)]
pub struct CelDraft {
    pub canvas_rgba: RgbaImage,
    pub cel_preview_rgba: RgbaImage,
    pub fg_mask: Vec<u8>,
    pub fg_bbox: [u32; 4],
    pub bg_rgb: [u8; 3],
    pub matting_method: String,
    pub label_map: Vec<i32>,
    pub regions: Vec<CelRegion>,
    pub recipes: Vec<ColorRecipe>,
    pub lineart_paster_id: i32,
    pub lineart_style: LineartStyle,
    pub skin_glaze_paster_id: i32,
    pub skin_glaze_alpha: i32,
    pub soft_gradient: bool,
    pub face: Option<FaceFeatures>,
    pub color_slots: Vec<ColorSlotSummary>,
    pub thin_ridge_mask: Vec<u8>,
    pub smooth_zone_mask: Vec<u8>,
    /// 高分辨率纯线稿掩码（来自原图暗脊与轮廓线，不受平涂模糊破坏）
    pub lineart_mask: Vec<u8>,
    pub bg_mode: BgMode,
}

/// 快速 sRGB -> CIELAB 转换。
#[inline]
pub fn rgb_to_lab(rgb: [u8; 3]) -> [f32; 3] {
    let lin = |c: u8| -> f32 {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = lin(rgb[0]);
    let g = lin(rgb[1]);
    let b = lin(rgb[2]);
    let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    let z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
fn lab_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// 形态学黑帽（closing - orig）提取高分辨率 1.5~4px 清晰线稿 `lineart_mask`、细暗脊与平滑面保护图。
fn build_lineart_ridge_and_smooth_masks(
    img: &RgbaImage,
    fg_mask: &[u8],
    face: Option<&FaceFeatures>,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let n = w * h;
    let raw = img.as_raw();

    let gray: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let o = i * 4;
            0.299 * raw[o] as f32 + 0.587 * raw[o + 1] as f32 + 0.114 * raw[o + 2] as f32
        })
        .collect();

    // 可分离形态学闭运算（半径 4）精准提取 1.5~4.5px 二次元描边、微笑线、睫毛、发丝分割线
    let rad = 4i32;
    let mut dil_h = vec![0.0f32; n];
    dil_h.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let mut m = 0.0f32;
            let x0 = (x as i32 - rad).max(0) as usize;
            let x1 = (x as i32 + rad).min(w as i32 - 1) as usize;
            for xx in x0..=x1 {
                let v = gray[base + xx];
                if v > m { m = v; }
            }
            row[x] = m;
        }
    });
    let mut dil = vec![0.0f32; n];
    dil.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = (y as i32 - rad).max(0) as usize;
        let y1 = (y as i32 + rad).min(h as i32 - 1) as usize;
        for x in 0..w {
            let mut m = 0.0f32;
            for yy in y0..=y1 {
                let v = dil_h[yy * w + x];
                if v > m { m = v; }
            }
            row[x] = m;
        }
    });
    let mut ero_h = vec![255.0f32; n];
    ero_h.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let base = y * w;
        for x in 0..w {
            let mut m = 255.0f32;
            let x0 = (x as i32 - rad).max(0) as usize;
            let x1 = (x as i32 + rad).min(w as i32 - 1) as usize;
            for xx in x0..=x1 {
                let v = dil[base + xx];
                if v < m { m = v; }
            }
            row[x] = m;
        }
    });

    let mut lineart_mask = vec![0u8; n];
    let mut thin_ridge = vec![0u8; n];
    let mut smooth_zone = vec![0u8; n];
    let fbox = face.map(|f| f.face_box);

    lineart_mask
        .par_chunks_mut(w)
        .zip(thin_ridge.par_chunks_mut(w))
        .zip(smooth_zone.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((la_row, tr_row), sm_row))| {
            let y0 = (y as i32 - rad).max(0) as usize;
            let y1 = (y as i32 + rad).min(h as i32 - 1) as usize;
            for x in 0..w {
                let idx = y * w + x;
                if fg_mask[idx] < 128 {
                    continue;
                }
                let mut closed = 255.0f32;
                for yy in y0..=y1 {
                    let v = ero_h[yy * w + x];
                    if v < closed { closed = v; }
                }
                let bh = (closed - gray[idx]).max(0.0);

                let gx = if x > 0 && x + 1 < w {
                    (gray[idx + 1] - gray[idx - 1]).abs()
                } else {
                    0.0
                };
                let gy = if y > 0 && y + 1 < h {
                    (gray[idx + w] - gray[idx - w]).abs()
                } else {
                    0.0
                };
                let grad = (gx * gx + gy * gy).sqrt();

                let in_face = fbox
                    .map(|[fx0, fy0, fx1, fy1]| {
                        (x as u32) >= fx0 && (x as u32) < fx1 && (y as u32) >= fy0 && (y as u32) < fy1
                    })
                    .unwrap_or(false);
                let in_mouth_inner = face
                    .and_then(|f| f.mouth_box)
                    .map(|[mx0, my0, mx1, my1]| {
                        let mcx = 0.5 * (mx0 + mx1) as f32;
                        let mcy = 0.5 * (my0 + my1) as f32;
                        let rx = (0.40 * (mx1 - mx0) as f32).max(6.0);
                        let ry = (0.38 * (my1 - my0) as f32).max(6.0);
                        let dx = (x as f32 - mcx) / rx;
                        let dy = (y as f32 - mcy) / ry;
                        dx * dx + dy * dy <= 1.0
                    })
                    .unwrap_or(false);

                // 高分辨率线稿掩码：捕捉清晰 1.5~4.5px 暗色外轮廓 + 中等冷蓝色内发丝分割线 + 嘴部 2px 暖棕微笑弧线！
                let is_dark_ridge = (bh >= 22.0 && gray[idx] < 155.0)
                    || (bh >= 30.0 && gray[idx] < 184.0 && !in_face)
                    || (in_mouth_inner && bh >= 11.0 && gray[idx] < 218.0);
                let is_outer_dark_rim = gray[idx] < 92.0
                    && ((x > 0 && fg_mask[idx - 1] < 128)
                        || (x + 1 < w && fg_mask[idx + 1] < 128)
                        || (y > 0 && fg_mask[idx - w] < 128)
                        || (y + 1 < h && fg_mask[idx + w] < 128));
                if is_dark_ridge || is_outer_dark_rim {
                    let strength = if is_outer_dark_rim {
                        240.0
                    } else {
                        ((bh - 16.0) / 52.0 * 255.0).clamp(110.0, 255.0)
                    };
                    la_row[x] = strength.round() as u8;
                }

                let ridge_norm = if in_face {
                    ((bh - 3.5) / 26.0).clamp(0.0, 1.0)
                } else {
                    ((bh - 8.0) / 56.0).clamp(0.0, 1.0)
                };
                if ridge_norm >= 0.14 {
                    tr_row[x] = (ridge_norm * 255.0).round() as u8;
                }

                if in_face {
                    sm_row[x] = 255;
                } else if grad < 22.0 && ridge_norm < 0.18 {
                    sm_row[x] = 160;
                }
            }
        });

    (lineart_mask, thin_ridge, smooth_zone)
}

/// 判定像素/簇是否为纯正皇家蓝/钴蓝/藏青（绝不可被 CIELAB a* 误拉成亮紫/玫红！）。
#[inline]
fn is_royal_blue_rgb(rgb: [u8; 3]) -> bool {
    let r = rgb[0] as i32;
    let g = rgb[1] as i32;
    let b = rgb[2] as i32;
    b >= r + 36 && b >= g + 20 && r <= g + 16 && (r + g + b) < 420
}

/// 判定像素/簇是否为紫罗兰/玫红饰色（与皇家蓝严格隔离不合并）。
#[inline]
fn is_violet_magenta_rgb(rgb: [u8; 3]) -> bool {
    let r = rgb[0] as i32;
    let g = rgb[1] as i32;
    let b = rgb[2] as i32;
    r >= g + 18 && b >= g + 12 && r + 32 >= b
}

/// CIELAB 空间 3 轮 Rolling Guidance 保边双边平涂（彻底拉平同色面微弱渐变与噪点，同时锁死清晰暗线与嘴部 2px 微笑线！）。
fn rolling_guidance_flat_lab(
    img: &RgbaImage,
    fg_mask: &[u8],
    lineart_mask: &[u8],
    thin_ridge_mask: &[u8],
    face: Option<&FaceFeatures>,
) -> Vec<[u8; 3]> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    let raw = img.as_raw();

    let orig_rgb: Vec<[u8; 3]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let o = i * 4;
            [raw[o], raw[o + 1], raw[o + 2]]
        })
        .collect();

    const OFFSETS_R2: [(i32, i32, f32); 13] = [
        (0, 0, 1.0),
        (-1, 0, 0.90), (1, 0, 0.90), (0, -1, 0.90), (0, 1, 0.90),
        (-1, -1, 0.80), (1, -1, 0.80), (-1, 1, 0.80), (1, 1, 0.80),
        (-2, 0, 0.65), (2, 0, 0.65), (0, -2, 0.65), (0, 2, 0.65),
    ];
    const OFFSETS_R4: [(i32, i32, f32); 17] = [
        (0, 0, 1.0),
        (-1, 0, 0.92), (1, 0, 0.92), (0, -1, 0.92), (0, 1, 0.92),
        (-2, -2, 0.78), (2, -2, 0.78), (-2, 2, 0.78), (2, 2, 0.78),
        (-3, 0, 0.70), (3, 0, 0.70), (0, -3, 0.70), (0, 3, 0.70),
        (-4, 0, 0.52), (4, 0, 0.52), (0, -4, 0.52), (0, 4, 0.52),
    ];

    let mut guide_rgb = orig_rgb.clone();
    let mbox = face.and_then(|f| f.mouth_box);
    let in_mouth_protected = |x: usize, y: usize, idx: usize| -> bool {
        if let Some([mx0, my0, mx1, my1]) = mbox {
            if (x as u32) >= mx0 && (x as u32) < mx1 && (y as u32) >= my0 && (y as u32) < my1 {
                return thin_ridge_mask[idx] >= 28 || lineart_mask[idx] >= 90;
            }
        }
        false
    };

    // 3 轮递进保边平涂（sigma_r: 13.5 -> 17.5 -> 21.0；线稿与嘴部 2px 微笑线充当硬边界栅栏绝不被擦平！）
    for (round, &sigma_r) in [13.5f32, 17.5, 21.0].iter().enumerate() {
        let guide_labs: Vec<[f32; 3]> = guide_rgb.par_iter().map(|&c| rgb_to_lab(c)).collect();
        let inv_2sr2 = 1.0f32 / (2.0 * sigma_r * sigma_r);
        let offsets: &[(i32, i32, f32)] = if round == 0 { &OFFSETS_R2 } else { &OFFSETS_R4 };

        let next_rgb: Vec<[u8; 3]> = (0..h)
            .into_par_iter()
            .flat_map_iter(|y| {
                let mut row = Vec::with_capacity(w);
                for x in 0..w {
                    let idx = y * w + x;
                    if fg_mask[idx] < 16 || lineart_mask[idx] >= 120 || in_mouth_protected(x, y, idx) {
                        row.push(orig_rgb[idx]);
                        continue;
                    }
                    let c_lab = guide_labs[idx];
                    let mut sw = 0.0f32;
                    let mut sr = 0.0f32;
                    let mut sg = 0.0f32;
                    let mut sb = 0.0f32;
                    for &(dx, dy, ws) in offsets {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let ni = ny * w + nx;
                        if fg_mask[ni] < 16 || lineart_mask[ni] >= 120 || in_mouth_protected(nx, ny, ni) {
                            continue;
                        }
                        let d2 = lab_dist_sq(c_lab, guide_labs[ni]);
                        let wr = (-d2 * inv_2sr2).exp();
                        let wt = ws * wr;
                        let src = guide_rgb[ni];
                        sw += wt;
                        sr += wt * src[0] as f32;
                        sg += wt * src[1] as f32;
                        sb += wt * src[2] as f32;
                    }
                    if sw > 1e-5 {
                        row.push([
                            (sr / sw).round().clamp(0.0, 255.0) as u8,
                            (sg / sw).round().clamp(0.0, 255.0) as u8,
                            (sb / sw).round().clamp(0.0, 255.0) as u8,
                        ]);
                    } else {
                        row.push(guide_rgb[idx]);
                    }
                }
                row
            })
            .collect();
        guide_rgb = next_rgb;
    }

    guide_rgb
}

/// 白言言式冷暖线稿自动判定。
fn determine_lineart_paster_id(
    style: LineartStyle,
    orig_img: &RgbaImage,
    fg_mask: &[u8],
    lineart_mask: &[u8],
) -> i32 {
    match style {
        LineartStyle::Black => return 364343,
        LineartStyle::Crimson => return 364328,
        LineartStyle::Navy => return 364335,
        LineartStyle::None => return 364343,
        LineartStyle::Auto => {}
    }

    let raw = orig_img.as_raw();
    let mut warm_score = 0.0f64;
    let mut fg_cnt = 0usize;
    let mut dark_blue_bias = 0.0f64;
    let mut dark_red_bias = 0.0f64;
    let mut dark_cnt = 0usize;

    for i in (0..fg_mask.len()).step_by(2) {
        if fg_mask[i] < 128 {
            continue;
        }
        let o = i * 4;
        let r = raw[o] as f64;
        let g = raw[o + 1] as f64;
        let b = raw[o + 2] as f64;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        fg_cnt += 1;
        warm_score += (r - b) / 255.0;
        if lineart_mask[i] >= 110 || lum < 100.0 {
            dark_cnt += 1;
            dark_blue_bias += (b - r) / 255.0;
            dark_red_bias += (r - b) / 255.0;
        }
    }

    if dark_cnt > 40 {
        let avg_db = dark_blue_bias / dark_cnt as f64;
        let avg_dr = dark_red_bias / dark_cnt as f64;
        if avg_db > 0.07 {
            return 364335; // 藏蓝赛璐璐冷线稿
        }
        if avg_dr > 0.05 {
            return 364328; // 暖深红/栗褐线稿
        }
    }
    let avg_warm = if fg_cnt > 0 { warm_score / fg_cnt as f64 } else { 0.0 };
    if avg_warm > 0.07 {
        364328
    } else {
        364343
    }
}

/// 激进规范色板收拢（Canonical Color Consolidation）：
/// 将全图前景通过带权 CIELAB 凝聚聚类强力收拢为 **6~10 组极净和谐的规范配方**，
/// 彻底消灭杂色块、跨边灰泥色与多档深浅混乱补丁！
fn build_canonical_recipes(
    flat_rgb: &[[u8; 3]],
    fg_mask: &[u8],
    lineart_mask: &[u8],
    face: Option<&FaceFeatures>,
    lineart_idx: usize,
    skin_pink_alpha: i32,
    color_unify: f32,
) -> (Vec<ColorRecipe>, usize, usize, Option<usize>) {
    let w = CANVAS_W as usize;
    let fbox = face.map(|f| f.face_box);

    // 1. 统计前景真实 20 色分布，过滤画面中不存在的“跨边泥色与幻影绿色”
    //    （烟灰 18 / 古金 14 / 灰绿 5 / 嫩绿 6 / 翠青 7 / 草绿 8 / 墨绿 9 必须真实占比 >= 5.5% 才放行！）
    let mut pal_cnt = [0usize; 20];
    let mut true_magenta_cnt = 0usize;
    let mut fg_total = 0usize;
    for (i, &rgb) in flat_rgb.iter().enumerate().step_by(4) {
        if fg_mask[i] < 128 || lineart_mask[i] >= 120 {
            continue;
        }
        fg_total += 1;
        pal_cnt[find_nearest_palette_idx(rgb)] += 1;
        let r = rgb[0] as i32;
        let g = rgb[1] as i32;
        let b = rgb[2] as i32;
        if r >= 145 && b >= 125 && (r - g) >= 48 && (b - g) >= 24 {
            true_magenta_cnt += 1;
        }
    }
    let allowed_single = |k: usize| -> bool {
        // 过滤画面中不存在的“跨边泥色、幻影绿与误吸玫红”：
        // 玫红(1)必须存在真实冷紫红/品红像素 >= 2.5%（杜绝暖樱粉/褐影误吸出突兀玫红条！）；其余保护色须 >= 5.5%！
        if k == 1 {
            return (true_magenta_cnt as f64 / fg_total.max(1) as f64) >= 0.025;
        }
        let is_guarded = matches!(k, 5 | 6 | 7 | 8 | 9 | 14 | 18);
        if !is_guarded {
            return true;
        }
        (pal_cnt[k] as f64 / fg_total.max(1) as f64) >= 0.055
    };

    // 2. 构建基础规范配方槽位：
    //    slot 0: 统一线稿色（100% 不透明）
    //    slot 1: 唯一规范肤色（象牙白 364341 + 共享樱粉/暖米罩层）
    let mut recipes: Vec<ColorRecipe> = Vec::with_capacity(12);
    let lineart_recipe_idx = 0usize;
    recipes.push(ColorRecipe {
        id: format!("canon_lineart_{}", PALETTE_IDS[lineart_idx]),
        name: format!("统一线稿（{}）", PALETTE_NAMES[lineart_idx]),
        base_idx: lineart_idx,
        glaze_idx: None,
        glaze_alpha: 100,
        rgb: PALETTE_RGB[lineart_idx],
        is_shared_skin_glaze: false,
    });

    // 自动根据脸部真实平均肤色确定唯一 1 组肤色配方（绝不分裂成 5 种杂肤色！）
    let mut skin_sr = 0u64;
    let mut skin_sg = 0u64;
    let mut skin_sb = 0u64;
    let mut skin_cnt = 0u64;
    if let Some([fx0, fy0, fx1, fy1]) = fbox {
        for y in (fy0..fy1).step_by(2) {
            for x in (fx0..fx1).step_by(2) {
                let idx = (y as usize) * w + (x as usize);
                if fg_mask[idx] < 128 || lineart_mask[idx] >= 120 {
                    continue;
                }
                let rgb = flat_rgb[idx];
                let r = rgb[0] as f32;
                let g = rgb[1] as f32;
                let b = rgb[2] as f32;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                let sat = r.max(g).max(b) - r.min(g).min(b);
                if lum >= 195.0 && r >= b + 3.0 && sat <= 56.0 {
                    skin_sr += rgb[0] as u64;
                    skin_sg += rgb[1] as u64;
                    skin_sb += rgb[2] as u64;
                    skin_cnt += 1;
                }
            }
        }
    }

    let pa_user = skin_pink_alpha.clamp(0, 45);
    let (skin_glaze_c2, skin_glaze_a) = if skin_cnt >= 40 && pa_user == 28 {
        let mr = (skin_sr / skin_cnt) as u8;
        let mg = (skin_sg / skin_cnt) as u8;
        let mb = (skin_sb / skin_cnt) as u8;
        let mrgb = [mr, mg, mb];
        let best_for = |c2: usize| -> (i32, f32) {
            let mut ba = 24;
            let mut bd = f32::MAX;
            for a in (8..=38).step_by(2) {
                let mix = blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[c2], a);
                let d = perceptual_dist_sq(mrgb, mix);
                if d < bd {
                    bd = d;
                    ba = a;
                }
            }
            (ba, bd)
        };
        let (ap, dp) = best_for(0);  // 樱粉
        let (ac, dc) = best_for(12); // 米黄
        if dc + 22.0 < dp {
            (12usize, ac)
        } else {
            (0usize, ap)
        }
    } else if pa_user >= 4 {
        (0usize, pa_user)
    } else {
        (0usize, 0)
    };

    let skin_recipe_idx = recipes.len();
    if skin_glaze_a >= 4 {
        let eff = blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[skin_glaze_c2], skin_glaze_a);
        recipes.push(ColorRecipe {
            id: "canon_skin_glaze".to_string(),
            name: format!("统一肤色（象牙白+{}%{}）", skin_glaze_a, PALETTE_NAMES[skin_glaze_c2]),
            base_idx: 17,
            glaze_idx: Some(skin_glaze_c2),
            glaze_alpha: skin_glaze_a,
            rgb: eff,
            is_shared_skin_glaze: true,
        });
    } else {
        recipes.push(ColorRecipe {
            id: "canon_skin_ivory".to_string(),
            name: "统一象牙肤色".to_string(),
            base_idx: 17,
            glaze_idx: None,
            glaze_alpha: 100,
            rgb: PALETTE_RGB[17],
            is_shared_skin_glaze: false,
        });
    }

    // 始终保留纯净象牙白（白发/眼白/高光主干，100% 不透明！）
    let ivory_recipe_idx = recipes.len();
    recipes.push(ColorRecipe {
        id: "canon_ivory_white".to_string(),
        name: "纯净象牙白".to_string(),
        base_idx: 17,
        glaze_idx: None,
        glaze_alpha: 100,
        rgb: PALETTE_RGB[17],
        is_shared_skin_glaze: false,
    });

    // 3. 对非线稿、非脸颊肤色前景做带权 CIELAB 凝聚聚类（ΔE 合并阈值 16..26）→ 提取 ≤7 个极净规范色簇！
    let mut bins: HashMap<u32, (f64, f64, f64, f64)> = HashMap::new();
    for (i, &rgb) in flat_rgb.iter().enumerate().step_by(2) {
        if fg_mask[i] < 128 || lineart_mask[i] >= 120 {
            continue;
        }
        let x = (i % w) as u32;
        let y = (i / w) as u32;
        // 跳过纯白（已归入纯净象牙白）与脸部净肤色（已归入唯一肤色）
        let r = rgb[0] as f32;
        let g = rgb[1] as f32;
        let b = rgb[2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        if lum >= 232.0 && sat <= 18.0 {
            continue;
        }
        if let Some([fx0, fy0, fx1, fy1]) = fbox {
            if x >= fx0 && x < fx1 && y >= fy0 && y < fy1 && lum >= 195.0 && r >= b + 3.0 && sat <= 56.0 {
                continue;
            }
        }
        let k = (((rgb[0] as u32) >> 3) << 10) | (((rgb[1] as u32) >> 3) << 5) | ((rgb[2] as u32) >> 3);
        let e = bins.entry(k).or_insert((0.0, 0.0, 0.0, 0.0));
        e.0 += 1.0;
        e.1 += rgb[0] as f64;
        e.2 += rgb[1] as f64;
        e.3 += rgb[2] as f64;
    }

    #[derive(Clone)]
    struct Cluster {
        w: f64,
        rgb: [f64; 3],
        lab: [f32; 3],
    }

    let mut clusters: Vec<Cluster> = bins
        .into_values()
        .filter(|e| e.0 >= 18.0)
        .map(|(wt, sr, sg, sb)| {
            let rgb_u8 = [
                (sr / wt).round().clamp(0.0, 255.0) as u8,
                (sg / wt).round().clamp(0.0, 255.0) as u8,
                (sb / wt).round().clamp(0.0, 255.0) as u8,
            ];
            Cluster {
                w: wt,
                rgb: [sr / wt, sg / wt, sb / wt],
                lab: rgb_to_lab(rgb_u8),
            }
        })
        .collect();
    clusters.sort_by(|a, b| b.w.total_cmp(&a.w));
    clusters.truncate(96);

    // 带权凝聚合并：ΔE 阈值随 color_unify 调节（默认 0.75 → ΔE ≈ 23.5）
    let is_vivid_yellow_rgb = |c: [u8; 3]| -> bool {
        let r = c[0] as i32;
        let g = c[1] as i32;
        let b = c[2] as i32;
        r >= 175 && g >= 135 && b <= 125 && (r - b) >= 55 && (g - b) >= 35
    };
    let is_vivid_red_rgb = |c: [u8; 3]| -> bool {
        let r = c[0] as i32;
        let g = c[1] as i32;
        let b = c[2] as i32;
        r >= 140 && (r - g) >= 54 && (r - b) >= 50 && g <= 130 && b <= 130
    };
    let merge_de = 13.0 + 14.0 * color_unify.clamp(0.0, 1.0);
    let merge_de2 = merge_de * merge_de;
    let max_extra_clusters = 9usize;

    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_pair = None;
        let mut best_d2 = f32::MAX;
        let mut best_eff_d2 = f32::MAX;
        for i in 0..clusters.len() {
            let ri_u8 = [
                clusters[i].rgb[0].round().clamp(0.0, 255.0) as u8,
                clusters[i].rgb[1].round().clamp(0.0, 255.0) as u8,
                clusters[i].rgb[2].round().clamp(0.0, 255.0) as u8,
            ];
            let i_blue = is_royal_blue_rgb(ri_u8);
            let i_vio = is_violet_magenta_rgb(ri_u8);
            let i_yel = is_vivid_yellow_rgb(ri_u8);
            let i_red = is_vivid_red_rgb(ri_u8);
            for j in (i + 1)..clusters.len() {
                let rj_u8 = [
                    clusters[j].rgb[0].round().clamp(0.0, 255.0) as u8,
                    clusters[j].rgb[1].round().clamp(0.0, 255.0) as u8,
                    clusters[j].rgb[2].round().clamp(0.0, 255.0) as u8,
                ];
                let j_blue = is_royal_blue_rgb(rj_u8);
                let j_vio = is_violet_magenta_rgb(rj_u8);
                let j_yel = is_vivid_yellow_rgb(rj_u8);
                let j_red = is_vivid_red_rgb(rj_u8);
                // 皇家蓝/钴蓝礼帽严禁与紫罗兰/玫红饰条合并；明黄/金冠与鲜红虹膜严禁与其他色簇合并！
                if (i_blue && j_vio) || (i_vio && j_blue) || (i_yel != j_yel) || (i_red != j_red) {
                    continue;
                }
                let d2 = lab_dist_sq(clusters[i].lab, clusters[j].lab);
                // 同为皇家蓝或同为深色衣面（L* < 48）强力统一为一块丝绒纯色！
                let both_blue_dark = i_blue && j_blue;
                let both_dark = clusters[i].lab[0] < 48.0 && clusters[j].lab[0] < 48.0;
                let eff_d2 = if both_blue_dark {
                    d2 * 0.35
                } else if both_dark {
                    d2 * 0.55
                } else {
                    d2
                };
                if eff_d2 < best_eff_d2 {
                    best_eff_d2 = eff_d2;
                    best_d2 = d2;
                    best_pair = Some((i, j));
                }
            }
        }
        let should_merge = best_eff_d2 <= merge_de2 || clusters.len() > max_extra_clusters;
        let _ = best_d2;
        let Some((i, j)) = best_pair else {
            break;
        };
        if !should_merge {
            break;
        }
        let wa = clusters[i].w;
        let wb = clusters[j].w;
        let wt = wa + wb;
        let nr = (clusters[i].rgb[0] * wa + clusters[j].rgb[0] * wb) / wt;
        let ng = (clusters[i].rgb[1] * wa + clusters[j].rgb[1] * wb) / wt;
        let nb = (clusters[i].rgb[2] * wa + clusters[j].rgb[2] * wb) / wt;
        let n_u8 = [
            nr.round().clamp(0.0, 255.0) as u8,
            ng.round().clamp(0.0, 255.0) as u8,
            nb.round().clamp(0.0, 255.0) as u8,
        ];
        clusters[i] = Cluster {
            w: wt,
            rgb: [nr, ng, nb],
            lab: rgb_to_lab(n_u8),
        };
        clusters.remove(j);
    }

    clusters.sort_by(|a, b| b.w.total_cmp(&a.w));

    // 将每个凝聚色簇映射到「最纯净的单色」或「唯一精选双层共享配方」（严禁跨边泥色！）
    let mix_alphas = [18, 24, 30, 38, 48, 60, 74];
    for cl in clusters {
        let target_u8 = [
            cl.rgb[0].round().clamp(0.0, 255.0) as u8,
            cl.rgb[1].round().clamp(0.0, 255.0) as u8,
            cl.rgb[2].round().clamp(0.0, 255.0) as u8,
        ];
        let target_lab = rgb_to_lab(target_u8);

        // 皇家蓝/钴蓝（如礼帽、蓝衣）：强制锁定纯净 100% 不透明藏蓝（364335），严禁映射成亮紫红/玫红！
        if is_royal_blue_rgb(target_u8) && target_lab[0] < 58.0 {
            if !recipes.iter().any(|r| r.glaze_idx.is_none() && r.base_idx == 11) {
                recipes.push(ColorRecipe {
                    id: format!("canon_single_{}", PALETTE_IDS[11]),
                    name: format!("纯净{}", PALETTE_NAMES[11]),
                    base_idx: 11,
                    glaze_idx: None,
                    glaze_alpha: 100,
                    rgb: PALETTE_RGB[11],
                    is_shared_skin_glaze: false,
                });
            }
            continue;
        }
        // 明黄/金饰（如皇冠、金袖口、金星星）：强制锁定纯净 100% 不透明明黄（364337）或橙黄（364339），严禁被樱粉吞并！
        if is_vivid_yellow_rgb(target_u8) {
            let y_idx = if (target_u8[0] as i32 - target_u8[1] as i32) > 58 { 15usize } else { 13usize };
            if !recipes.iter().any(|r| r.glaze_idx.is_none() && r.base_idx == y_idx) {
                recipes.push(ColorRecipe {
                    id: format!("canon_single_{}", PALETTE_IDS[y_idx]),
                    name: format!("纯净{}", PALETTE_NAMES[y_idx]),
                    base_idx: y_idx,
                    glaze_idx: None,
                    glaze_alpha: 100,
                    rgb: PALETTE_RGB[y_idx],
                    is_shared_skin_glaze: false,
                });
            }
            continue;
        }
        // 鲜红/绯红（如猫耳图宝石红瞳）：强制锁定纯净朱红（364326）或绯红（364327），绝不被樱粉或栗褐吞并！
        if is_vivid_red_rgb(target_u8) {
            let r_idx = if target_u8[0] >= 200 { 2usize } else { 3usize };
            if !recipes.iter().any(|r| r.glaze_idx.is_none() && r.base_idx == r_idx) {
                recipes.push(ColorRecipe {
                    id: format!("canon_single_{}", PALETTE_IDS[r_idx]),
                    name: format!("纯净{}", PALETTE_NAMES[r_idx]),
                    base_idx: r_idx,
                    glaze_idx: None,
                    glaze_alpha: 100,
                    rgb: PALETTE_RGB[r_idx],
                    is_shared_skin_glaze: false,
                });
            }
            continue;
        }
        // 柔和樱粉（如猫耳图背后粉白爱心、粉模切边、猫耳内粉）：强制锁定 100% 不透明纯净樱粉(354530)，绝不拆成杂乱双层混色！
        if target_u8[0] >= 208
            && (target_u8[0] as i32 - target_u8[1] as i32) >= 24
            && (target_u8[0] as i32 - target_u8[2] as i32) >= 20
            && target_u8[1] >= 135
            && target_u8[2] >= 135
        {
            if !recipes.iter().any(|r| r.glaze_idx.is_none() && r.base_idx == 0) {
                recipes.push(ColorRecipe {
                    id: format!("canon_single_{}", PALETTE_IDS[0]),
                    name: format!("纯净{}", PALETTE_NAMES[0]),
                    base_idx: 0,
                    glaze_idx: None,
                    glaze_alpha: 100,
                    rgb: PALETTE_RGB[0],
                    is_shared_skin_glaze: false,
                });
            }
            continue;
        }

        // 若已经极接近已有规范配方，直接并入不新增冗余色
        if recipes
            .iter()
            .any(|r| lab_dist_sq(rgb_to_lab(r.rgb), target_lab) < 110.0)
        {
            continue;
        }

        // 1) 最优合法单色
        let mut best_s_idx = 11usize;
        let mut best_s_d2 = f32::MAX;
        for k in 0..20 {
            if !allowed_single(k) {
                continue;
            }
            let d2 = lab_dist_sq(rgb_to_lab(PALETTE_RGB[k]), target_lab);
            if d2 < best_s_d2 {
                best_s_d2 = d2;
                best_s_idx = k;
            }
        }

        // 2) 最优洁净双层混色：
        //    - 高亮冷发影（L* >= 62 且偏冷蓝 b* <= -2）：优先「象牙白 364341 + 藏蓝 364335@18..38%」纯净冰蓝发影，严防荧光薄荷绿偏色！
        //    - 鲜艳纯色（明黄/朱红/橙黄等，单色误差 best_s_d2 < 210）：直接用 1 层 100% 不透明纯色，绝不画蛇添足叠半透明！
        //    - 深色主衣帽（L* < 45）：强偏好 1 层 100% 不透明纯色（仅在真紫/品红等巨大色差 ΔE > 15.5 时才启用 2 层）！
        let is_cool_hair_shadow = target_lab[0] >= 62.0 && target_lab[2] <= -2.0 && target_lab[1] <= 8.0;
        let is_dark_region = target_lab[0] < 45.0;
        let is_vivid_single = !is_cool_hair_shadow && best_s_d2 < 210.0;
        let mut best_m: Option<(usize, usize, i32, [u8; 3], f32)> = None;
        if best_s_d2 > 125.0 && !is_vivid_single {
            if is_cool_hair_shadow {
                for &a2 in &[16i32, 22, 28, 36] {
                    let mix = blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[11], a2);
                    let d2 = lab_dist_sq(rgb_to_lab(mix), target_lab);
                    if best_m.map(|m| d2 < m.4).unwrap_or(true) {
                        best_m = Some((17, 11, a2, mix, d2));
                    }
                }
            } else {
                for c1 in 0..20 {
                    if !allowed_single(c1) {
                        continue;
                    }
                    for c2 in 0..20 {
                        if c1 == c2 || !allowed_single(c2) {
                            continue;
                        }
                        // 避免用荧光碧青(10)或嫩樱粉(0)强行去混非青非粉的深色衣帽
                        if is_dark_region && (c2 == 10 || c2 == 0) {
                            continue;
                        }
                        for &a2 in &mix_alphas {
                            let mix = blend_rgb_over(PALETTE_RGB[c1], PALETTE_RGB[c2], a2);
                            let d2 = lab_dist_sq(rgb_to_lab(mix), target_lab);
                            if best_m.map(|m| d2 < m.4).unwrap_or(true) {
                                best_m = Some((c1, c2, a2, mix, d2));
                            }
                        }
                    }
                }
            }
        }

        let mix_gain_req = if is_cool_hair_shadow {
            60.0
        } else if is_dark_region {
            240.0
        } else {
            115.0
        };
        if let Some((c1, c2, a2, mix, md2)) = best_m {
            if md2 + mix_gain_req < best_s_d2
                && !recipes
                    .iter()
                    .any(|r| lab_dist_sq(rgb_to_lab(r.rgb), rgb_to_lab(mix)) < 105.0)
            {
                recipes.push(ColorRecipe {
                    id: format!("canon_mix_{}_{}_{}", PALETTE_IDS[c1], PALETTE_IDS[c2], a2),
                    name: format!("统一{}+{}%{}", PALETTE_NAMES[c1], a2, PALETTE_NAMES[c2]),
                    base_idx: c1,
                    glaze_idx: Some(c2),
                    glaze_alpha: a2,
                    rgb: mix,
                    is_shared_skin_glaze: false,
                });
                continue;
            }
        }

        if !recipes.iter().any(|r| r.glaze_idx.is_none() && r.base_idx == best_s_idx) {
            recipes.push(ColorRecipe {
                id: format!("canon_single_{}", PALETTE_IDS[best_s_idx]),
                name: format!("纯净{}", PALETTE_NAMES[best_s_idx]),
                base_idx: best_s_idx,
                glaze_idx: None,
                glaze_alpha: 100,
                rgb: PALETTE_RGB[best_s_idx],
                is_shared_skin_glaze: false,
            });
        }
    }

    let _ = ivory_recipe_idx;
    let glaze_opt = if skin_glaze_a >= 4 {
        Some(skin_glaze_c2)
    } else {
        None
    };
    (recipes, lineart_recipe_idx, skin_recipe_idx, glaze_opt)
}

/// 依据位置、色相亮度与脸部锚点为赛璐璐区域自动打上语义色槽标签。
fn classify_region_slot(
    avg_rgb: [u8; 3],
    bbox: [u32; 4],
    is_lineart: bool,
    is_skin_glaze: bool,
    face: Option<&FaceFeatures>,
    fg_bbox: [u32; 4],
) -> ColorSlot {
    if is_lineart {
        return ColorSlot::Lineart;
    }
    let r = avg_rgb[0] as f32;
    let g = avg_rgb[1] as f32;
    let b = avg_rgb[2] as f32;
    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
    let sat = r.max(g).max(b) - r.min(g).min(b);

    let rcx = 0.5 * (bbox[0] + bbox[2]) as f32;
    let rcy = 0.5 * (bbox[1] + bbox[3]) as f32;

    if is_skin_glaze {
        return ColorSlot::Skin;
    }

    if let Some(f) = face {
        let bw = bbox[2].saturating_sub(bbox[0]);
        let bh = bbox[3].saturating_sub(bbox[1]);
        for eb in [f.left_eye, f.right_eye].into_iter().flatten() {
            let ew = eb[2].saturating_sub(eb[0]).max(1);
            let eh = eb[3].saturating_sub(eb[1]).max(1);
            // 仅当区域本身紧致落于单眼框内（绝不把跨脸大白发 226k px、整张脸肤色或外描边框误判为 Eyes！）
            if rcx >= eb[0] as f32
                && rcx <= eb[2] as f32
                && rcy >= eb[1] as f32
                && rcy <= eb[3] as f32
                && bw <= (ew as f32 * 1.15) as u32
                && bh <= (eh as f32 * 1.15) as u32
            {
                return ColorSlot::Eyes;
            }
        }
        let [fx0, fy0, fx1, fy1] = f.face_box;
        let in_face = rcx >= fx0 as f32 && rcx <= fx1 as f32 && rcy >= fy0 as f32 && rcy <= fy1 as f32;
        if in_face && lum >= 165.0 && r >= b + 3.0 && sat <= 85.0 {
            return if lum < 215.0 { ColorSlot::SkinShadow } else { ColorSlot::Skin };
        }
    }

    let fg_h = (fg_bbox[3].saturating_sub(fg_bbox[1])).max(1) as f32;
    let rel_y = (rcy - fg_bbox[1] as f32) / fg_h;

    if lum >= 224.0 && sat <= 26.0 {
        return ColorSlot::HairBase;
    }
    if b > r + 8.0 && lum >= 145.0 && lum < 228.0 && sat <= 92.0 {
        return ColorSlot::HairShadow;
    }
    if (r > 180.0 && g > 140.0 && b < 110.0) || (r > 145.0 && b > 135.0 && g < 145.0) {
        return ColorSlot::OutfitAccent;
    }
    if rel_y < 0.42 && lum >= 140.0 && sat < 60.0 {
        return ColorSlot::HairBase;
    }
    ColorSlot::OutfitMain
}

/// 编译 Stage 1 极净画师赛璐璐规范色稿（可自定义 `color_unify` ∈ `0.0..=1.0`，默认 `0.75`）。
pub fn compile_cel_draft_with_unify(
    img: &RgbaImage,
    opts: &DraftOptions,
    color_unify: f32,
) -> CelDraft {
    let mut compose_cfg = opts.compose.clone();
    if compose_cfg.safe_box.is_none()
        && matches!(
            opts.template_kind,
            TemplateKind::Polaroid
                | TemplateKind::ComicPanels
                | TemplateKind::ChineseRoundWindow
                | TemplateKind::FoldingFan
                | TemplateKind::MagazineFrame
        )
    {
        let tpl = zx_core::templates::build_template(opts.template_kind, &opts.template_cfg);
        compose_cfg.safe_box = Some(tpl.safe_subject_box);
    }

    let matting = extract_foreground_and_compose(
        img,
        &compose_cfg,
        opts.onnx_matting_model.as_deref(),
    );
    let w = CANVAS_W as usize;
    let h = CANVAS_H as usize;
    let n = w * h;

    // 1. 人脸与五官锚点探测
    let face = detect_face_features(
        &matting.canvas_rgba,
        &matting.fg_mask,
        matting.fg_bbox,
        opts.onnx_landmarks_model.as_deref(),
    );

    // 2. 先从原始高清图提取锐利纯线稿掩码 lineart_mask + 细暗脊 + 平滑面保护图
    let (lineart_mask, thin_ridge_mask, smooth_zone_mask) =
        build_lineart_ridge_and_smooth_masks(&matting.canvas_rgba, &matting.fg_mask, face.as_ref());

    // 3. CIELAB 3 轮 Rolling Guidance 保边双边平涂（拉平渐变、锁死暗线边缘与嘴部 2px 微笑线）
    let flat_rgb = rolling_guidance_flat_lab(
        &matting.canvas_rgba,
        &matting.fg_mask,
        &lineart_mask,
        &thin_ridge_mask,
        face.as_ref(),
    );

    // 4. 冷暖线稿自动判定
    let lineart_pid =
        determine_lineart_paster_id(opts.lineart_style, &matting.canvas_rgba, &matting.fg_mask, &lineart_mask);
    let lineart_idx = paster_id_to_index(lineart_pid).unwrap_or(19);

    // 5. 激进规范色板收拢（SmoothVector 模式下收拢更极致干净，彻底根绝杂色碎片！）
    let eff_unify = if opts.solver_mode == SolverMode::SmoothVector {
        color_unify.max(0.80)
    } else {
        color_unify
    };
    let (recipes, lineart_rec_idx, skin_rec_idx, skin_glaze_c2) = build_canonical_recipes(
        &flat_rgb,
        &matting.fg_mask,
        &lineart_mask,
        face.as_ref(),
        lineart_idx,
        opts.skin_pink_alpha,
        eff_unify,
    );
    // 6. 逐像素映射至唯一规范配方：
    //    - 细暗线稿（lineart_mask >= 120）归入 lineart_rec_idx；
    //    - 与线稿同色但非细线的大块实面（如藏蓝外套/礼帽/手套/大眼珠）归入独立的实色配方，
    //      彻底防止细发丝描边把头发、帽子和外套粘连成一个巨型空心环！
    let mut recipes = recipes;
    let solid_lineart_rec_idx = if let Some(pos) = recipes
        .iter()
        .enumerate()
        .position(|(ri, r)| ri != lineart_rec_idx && r.glaze_idx.is_none() && r.base_idx == lineart_idx)
    {
        pos
    } else {
        let idx = recipes.len();
        recipes.push(ColorRecipe {
            id: format!("canon_solid_{}", PALETTE_IDS[lineart_idx]),
            name: format!("纯净{}（实面）", PALETTE_NAMES[lineart_idx]),
            base_idx: lineart_idx,
            glaze_idx: None,
            glaze_alpha: 100,
            rgb: PALETTE_RGB[lineart_idx],
            is_shared_skin_glaze: false,
        });
        idx
    };
    let recipe_labs: Vec<[f32; 3]> = recipes.iter().map(|r| rgb_to_lab(r.rgb)).collect();
    let fbox = face.as_ref().map(|f| f.face_box);

    let navy_rec_idx = recipes
        .iter()
        .enumerate()
        .position(|(ri, r)| ri != lineart_rec_idx && r.glaze_idx.is_none() && r.base_idx == 11)
        .unwrap_or(solid_lineart_rec_idx);
    let yellow_rec_idx = recipes
        .iter()
        .enumerate()
        .position(|(ri, r)| ri != lineart_rec_idx && r.glaze_idx.is_none() && (r.base_idx == 13 || r.base_idx == 15));
    let red_rec_idx = recipes
        .iter()
        .enumerate()
        .position(|(ri, r)| ri != lineart_rec_idx && r.glaze_idx.is_none() && (r.base_idx == 2 || r.base_idx == 3));
    let pink_rec_idx = recipes
        .iter()
        .enumerate()
        .position(|(ri, r)| ri != lineart_rec_idx && r.glaze_idx.is_none() && r.base_idx == 0);
    let mbox = face.as_ref().and_then(|f| f.mouth_box);
    // 脸+脖颈+锁骨扩展区：让整张脸和脖颈亮肤 100% 统一归入唯一 skin_rec_idx（白言言铁律）！
    let face_neck_box = fbox.map(|[fx0, fy0, fx1, fy1]| {
        let fw = fx1.saturating_sub(fx0);
        let fh = fy1.saturating_sub(fy0);
        [
            fx0.saturating_sub(fw / 8),
            fy0,
            (fx1 + fw / 8).min(CANVAS_W),
            (fy1 + (fh * 85) / 100).min(CANVAS_H),
        ]
    });
    let pixel_recipe: Vec<i32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if matting.fg_mask[i] < 128 {
                return -1;
            }
            let x = (i % w) as u32;
            let y = (i / w) as u32;
            if opts.lineart_style != LineartStyle::None && lineart_mask[i] >= 120 {
                return lineart_rec_idx as i32;
            }
            // 嘴部中心微笑微线显式保留在线稿/嘴线配方中，防止被平涂或肤色规则抹平！
            if let Some([mx0, my0, mx1, my1]) = mbox {
                if x >= mx0 && x < mx1 && y >= my0 && y < my1 {
                    let mcx = 0.5 * (mx0 + mx1) as f32;
                    let mcy = 0.5 * (my0 + my1) as f32;
                    let rx = (0.40 * (mx1 - mx0) as f32).max(6.0);
                    let ry = (0.38 * (my1 - my0) as f32).max(6.0);
                    let dx = (x as f32 - mcx) / rx;
                    let dy = (y as f32 - mcy) / ry;
                    if dx * dx + dy * dy <= 1.0 && (thin_ridge_mask[i] >= 36 || lineart_mask[i] >= 95) {
                        return lineart_rec_idx as i32;
                    }
                }
            }
            let rgb = flat_rgb[i];
            let lab = rgb_to_lab(rgb);

            // 皇家蓝/钴蓝像素（如蓝帽、深蓝外套）强制锁定纯净藏蓝实面，严禁误吸亮紫红或粘连细线稿！
            if is_royal_blue_rgb(rgb) {
                return navy_rec_idx as i32;
            }
            // 明黄金饰像素（如皇冠、金袖口锯齿、黄五角星）锁定纯净明黄实面，绝不误吸樱粉！
            if let Some(yri) = yellow_rec_idx {
                let rr = rgb[0] as i32;
                let gg = rgb[1] as i32;
                let bb = rgb[2] as i32;
                if rr >= 175 && gg >= 135 && bb <= 125 && (rr - bb) >= 55 && (gg - bb) >= 35 {
                    return yri as i32;
                }
            }
            // 鲜红宝石瞳像素锁定纯净朱红/绯红，绝不与栗褐或樱粉混淆！
            if let Some(rri) = red_rec_idx {
                let rr = rgb[0] as i32;
                let gg = rgb[1] as i32;
                let bb = rgb[2] as i32;
                if rr >= 140 && (rr - gg) >= 54 && (rr - bb) >= 50 && gg <= 130 && bb <= 130 {
                    return rri as i32;
                }
            }

            // 脸部与脖颈净肤色强制收拢至唯一 1 组肤色配方；下巴脖颈粉影锁定纯净樱粉！
            if let Some([nx0, ny0, nx1, ny1]) = face_neck_box {
                if x >= nx0 && x < nx1 && y >= ny0 && y < ny1 {
                    let r = rgb[0] as f32;
                    let g = rgb[1] as f32;
                    let b = rgb[2] as f32;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    let in_face_core = fbox
                        .map(|[fx0, fy0, fx1, fy1]| x >= fx0 && x < fx1 && y >= fy0 && y < fy1)
                        .unwrap_or(false);
                    // 下巴脖颈明显粉影（如猫耳图脖影）：干净映射到纯净樱粉，不破坏脸颊奶油肤色
                    if !in_face_core && r >= 205.0 && (r - g) >= 26.0 && (r - b) >= 20.0 && lum >= 165.0 && lum <= 228.0 {
                        if let Some(pri) = pink_rec_idx {
                            return pri as i32;
                        }
                    }
                    if lum >= 198.0 && r >= b + 2.0 && (r - g) < 28.0 && sat <= 56.0 && thin_ridge_mask[i] < 32 {
                        return skin_rec_idx as i32;
                    }
                }
            }

            let mut best_r = solid_lineart_rec_idx;
            let mut best_d = f32::MAX;
            for (ri, &rlab) in recipe_labs.iter().enumerate() {
                // 非线稿像素绝不归入 lineart_rec_idx，彻底与细描边拓扑解耦！
                if ri == lineart_rec_idx {
                    continue;
                }
                // 脸+脖颈以外区域避免误吸肤色共享配方
                if ri == skin_rec_idx && recipes[ri].is_shared_skin_glaze {
                    let in_fn = face_neck_box
                        .map(|[nx0, ny0, nx1, ny1]| x >= nx0 && x < nx1 && y >= ny0 && y < ny1)
                        .unwrap_or(false);
                    if !in_fn {
                        continue;
                    }
                }
                let d = lab_dist_sq(lab, rlab);
                if d < best_d {
                    best_d = d;
                    best_r = ri;
                }
            }
            best_r as i32
        })
        .collect();

    // 6.5 SmoothVector 形态学圆润平滑（2 轮 5×5 众数滤除 1~3px 锯齿毛刺，严守线稿与眼/嘴细节！）
    let pixel_recipe: Vec<i32> = if opts.solver_mode == SolverMode::SmoothVector {
        let mut cur = pixel_recipe;
        let eye_boxes: Vec<[u32; 4]> = face
            .as_ref()
            .map(|f| [f.left_eye, f.right_eye].into_iter().flatten().collect())
            .unwrap_or_default();
        let n_rec = recipes.len().max(1);
        for _pass in 0..2 {
            let next: Vec<i32> = (0..h)
                .into_par_iter()
                .flat_map_iter(|y| {
                    let mut row = Vec::with_capacity(w);
                    let mut counts = vec![0u16; n_rec];
                    for x in 0..w {
                        let idx = y * w + x;
                        let r0 = cur[idx];
                        if r0 < 0 || r0 as usize == lineart_rec_idx || lineart_mask[idx] >= 115 {
                            row.push(r0);
                            continue;
                        }
                        // 保护金冠锯齿、金袖口折线、明黄五角星尖角不被 5x5 众数磨圆！
                        if yellow_rec_idx == Some(r0 as usize) {
                            row.push(r0);
                            continue;
                        }
                        let xu = x as u32;
                        let yu = y as u32;
                        let in_detail = eye_boxes
                            .iter()
                            .any(|&[x0, y0, x1, y1]| xu >= x0 && xu < x1 && yu >= y0 && yu < y1)
                            || mbox
                                .map(|[x0, y0, x1, y1]| xu >= x0 && xu < x1 && yu >= y0 && yu < y1)
                                .unwrap_or(false);
                        if in_detail {
                            row.push(r0);
                            continue;
                        }
                        counts.fill(0);
                        let mut valid = 0u16;
                        let y0 = y.saturating_sub(2);
                        let y1 = (y + 2).min(h - 1);
                        let x0 = x.saturating_sub(2);
                        let x1 = (x + 2).min(w - 1);
                        for yy in y0..=y1 {
                            let ro = yy * w;
                            for xx in x0..=x1 {
                                let v = cur[ro + xx];
                                if v >= 0 && (v as usize) < n_rec && (v as usize) != lineart_rec_idx {
                                    counts[v as usize] += 1;
                                    valid += 1;
                                }
                            }
                        }
                        let mut best_v = r0 as usize;
                        let mut best_c = counts[best_v];
                        for (ri, &c) in counts.iter().enumerate() {
                            if c > best_c {
                                best_c = c;
                                best_v = ri;
                            }
                        }
                        if valid >= 9 && best_c * 2 >= valid + 2 {
                            row.push(best_v as i32);
                        } else {
                            row.push(r0);
                        }
                    }
                    row
                })
                .collect();
            cur = next;
        }
        cur
    } else {
        pixel_recipe
    };

    // 7. 连通域切分 + 小碎斑吸收（`< 36 px²` 非线稿碎斑并入主邻域）
    let mut label_map = vec![-1i32; n];
    let mut comp_recipe: Vec<usize> = Vec::new();
    let mut comp_area: Vec<usize> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(4096);

    for i in 0..n {
        let r = pixel_recipe[i];
        if r < 0 || label_map[i] >= 0 {
            continue;
        }
        let cid = comp_recipe.len() as i32;
        comp_recipe.push(r as usize);
        let mut area = 0usize;
        label_map[i] = cid;
        queue.push_back(i);
        while let Some(curr) = queue.pop_front() {
            area += 1;
            let x = curr % w;
            let y = curr / w;
            if x > 0 && pixel_recipe[curr - 1] == r && label_map[curr - 1] < 0 {
                label_map[curr - 1] = cid;
                queue.push_back(curr - 1);
            }
            if x + 1 < w && pixel_recipe[curr + 1] == r && label_map[curr + 1] < 0 {
                label_map[curr + 1] = cid;
                queue.push_back(curr + 1);
            }
            if y > 0 && pixel_recipe[curr - w] == r && label_map[curr - w] < 0 {
                label_map[curr - w] = cid;
                queue.push_back(curr - w);
            }
            if y + 1 < h && pixel_recipe[curr + w] == r && label_map[curr + w] < 0 {
                label_map[curr + w] = cid;
                queue.push_back(curr + w);
            }
        }
        comp_area.push(area);
    }

    let num_raw = comp_recipe.len();
    let mut parent: Vec<usize> = (0..num_raw).collect();
    let find_root = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };

    let mut small_neighbors: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let c = label_map[idx];
            if c < 0 {
                continue;
            }
            let cu = c as usize;
            let min_keep = if comp_recipe[cu] == lineart_rec_idx { 18 } else { 36 };
            if comp_area[cu] >= min_keep {
                continue;
            }
            for nb_opt in [
                if x > 0 { Some(idx - 1) } else { None },
                if x + 1 < w { Some(idx + 1) } else { None },
                if y > 0 { Some(idx - w) } else { None },
                if y + 1 < h { Some(idx + w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                let nc = label_map[nb_opt];
                if nc >= 0 && nc != c && comp_area[nc as usize] >= 36 {
                    *small_neighbors
                        .entry(cu)
                        .or_default()
                        .entry(nc as usize)
                        .or_insert(0) += 1;
                }
            }
        }
    }

    for (small_c, nb_map) in small_neighbors {
        if let Some((&best_nb, _)) = nb_map.iter().max_by_key(|&(_, cnt)| cnt) {
            let r_nb = find_root(&mut parent, best_nb);
            parent[small_c] = r_nb;
        }
    }

    let mut remap: HashMap<usize, i32> = HashMap::new();
    let mut final_recipe: Vec<usize> = Vec::new();
    for l in &mut label_map {
        if *l < 0 {
            continue;
        }
        let root = find_root(&mut parent, *l as usize);
        if comp_area[root] < 16 {
            *l = -1;
            continue;
        }
        let new_id = *remap.entry(root).or_insert_with(|| {
            let id = final_recipe.len() as i32;
            final_recipe.push(comp_recipe[root]);
            id
        });
        *l = new_id;
    }

    let n_regions = final_recipe.len();
    let mut areas = vec![0usize; n_regions];
    let mut la_counts = vec![0usize; n_regions];
    let mut bboxes = vec![[CANVAS_W, CANVAS_H, 0u32, 0u32]; n_regions];
    let mut rgb_sums = vec![[0u64; 3]; n_regions];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let rid = label_map[idx];
            if rid < 0 {
                continue;
            }
            let r = rid as usize;
            areas[r] += 1;
            if lineart_mask[idx] >= 110 {
                la_counts[r] += 1;
            }
            let bb = &mut bboxes[r];
            let xu = x as u32;
            let yu = y as u32;
            if xu < bb[0] { bb[0] = xu; }
            if yu < bb[1] { bb[1] = yu; }
            if xu + 1 > bb[2] { bb[2] = xu + 1; }
            if yu + 1 > bb[3] { bb[3] = yu + 1; }
            let c_rgb = recipes[final_recipe[r]].rgb;
            rgb_sums[r][0] += c_rgb[0] as u64;
            rgb_sums[r][1] += c_rgb[1] as u64;
            rgb_sums[r][2] += c_rgb[2] as u64;
        }
    }

    let mut regions: Vec<CelRegion> = Vec::with_capacity(n_regions);
    let mut slot_stats: HashMap<ColorSlot, (usize, [u64; 3], i32)> = HashMap::new();

    for r in 0..n_regions {
        let area = areas[r].max(1);
        let avg_rgb = [
            (rgb_sums[r][0] / area as u64) as u8,
            (rgb_sums[r][1] / area as u64) as u8,
            (rgb_sums[r][2] / area as u64) as u8,
        ];
        let rec_idx = final_recipe[r];
        let rec = &recipes[rec_idx];
        let bb = bboxes[r];
        // 严禁把与线稿同色的大块深色衣帽/大眼珠误判为线稿：仅当区域绝大多数像素确属细暗线稿脊（>=55%）且非超大实面时才标记 is_lineart！
        let is_lineart = opts.lineart_style != LineartStyle::None
            && rec_idx == lineart_rec_idx
            && la_counts[r] * 100 >= area * 55
            && area < 28_000;

        let slot = classify_region_slot(
            avg_rgb,
            bb,
            is_lineart,
            rec.is_shared_skin_glaze,
            face.as_ref(),
            matting.fg_bbox,
        );

        let pid = PALETTE_IDS[rec.base_idx];
        let e = slot_stats.entry(slot.clone()).or_insert((0, [0; 3], pid));
        if area > e.0 / 3 || e.0 == 0 {
            e.2 = pid;
        }
        e.0 += area;
        e.1[0] += avg_rgb[0] as u64 * area as u64;
        e.1[1] += avg_rgb[1] as u64 * area as u64;
        e.1[2] += avg_rgb[2] as u64 * area as u64;

        regions.push(CelRegion {
            id: r,
            recipe_idx: rec_idx,
            slot,
            area,
            bbox: bb,
            avg_rgb,
            is_lineart,
            is_skin_glaze_member: rec.is_shared_skin_glaze,
            is_soft_gradient: false,
        });
    }

    // 若为保留背景海报模式，找出最大贴边背景块的规范色，将其同步用于画布留白区（彻底消除 16:9→4:3 上下横杠色差！）
    let mut final_bg_rgb = matting.bg_rgb;
    if opts.compose.bg_mode == BgMode::Keep {
        let mut best_bg_area = 0usize;
        for reg in &regions {
            let touches = (reg.bbox[0] <= matting.fg_bbox[0] + 3) as u8
                + (reg.bbox[1] <= matting.fg_bbox[1] + 3) as u8
                + (reg.bbox[2] + 3 >= matting.fg_bbox[2]) as u8
                + (reg.bbox[3] + 3 >= matting.fg_bbox[3]) as u8;
            if !reg.is_lineart && touches >= 2 && reg.area > best_bg_area && reg.area >= 120_000 {
                best_bg_area = reg.area;
                final_bg_rgb = recipes[reg.recipe_idx].rgb;
            }
        }
    }

    // 生成极净统一规范赛璐璐预审图 cel_preview_rgba
    let mut cel_preview_buf = vec![0u8; n * 4];
    cel_preview_buf
        .par_chunks_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                let idx = y * w + x;
                let o = x * 4;
                let rid = label_map[idx];
                if rid >= 0 {
                    let rec = &recipes[regions[rid as usize].recipe_idx];
                    row[o] = rec.rgb[0];
                    row[o + 1] = rec.rgb[1];
                    row[o + 2] = rec.rgb[2];
                    row[o + 3] = 255;
                } else {
                    row[o] = final_bg_rgb[0];
                    row[o + 1] = final_bg_rgb[1];
                    row[o + 2] = final_bg_rgb[2];
                    row[o + 3] = if opts.compose.bg_mode == BgMode::Keep { 255 } else { 0 };
                }
            }
        });
    let cel_preview_rgba = RgbaImage::from_raw(CANVAS_W, CANVAS_H, cel_preview_buf)
        .expect("valid cel preview buffer");

    let mut color_slots: Vec<ColorSlotSummary> = slot_stats
        .into_iter()
        .map(|(slot, (cnt, sums, pid))| {
            let c = cnt.max(1) as u64;
            let avg = [(sums[0] / c) as u8, (sums[1] / c) as u8, (sums[2] / c) as u8];
            let pid_final = if pid > 0 {
                pid
            } else {
                PALETTE_IDS[find_nearest_palette_idx(avg)]
            };
            ColorSlotSummary {
                name: slot.display_name(),
                slot,
                paster_id: pid_final,
                rgb: avg,
                pixel_count: cnt,
            }
        })
        .collect();
    color_slots.sort_by(|a, b| b.pixel_count.cmp(&a.pixel_count));

    let skin_glaze_pid = skin_glaze_c2
        .map(|ci| PALETTE_IDS[ci])
        .unwrap_or(354530);
    let skin_glaze_alpha = recipes[skin_rec_idx]
        .glaze_idx
        .map(|_| recipes[skin_rec_idx].glaze_alpha)
        .unwrap_or(0);

    CelDraft {
        canvas_rgba: matting.canvas_rgba,
        cel_preview_rgba,
        fg_mask: matting.fg_mask,
        fg_bbox: matting.fg_bbox,
        bg_rgb: final_bg_rgb,
        matting_method: matting.method,
        label_map,
        regions,
        recipes,
        lineart_paster_id: lineart_pid,
        lineart_style: opts.lineart_style,
        skin_glaze_paster_id: skin_glaze_pid,
        skin_glaze_alpha,
        soft_gradient: opts.soft_gradient,
        face,
        color_slots,
        thin_ridge_mask,
        smooth_zone_mask,
        lineart_mask,
        bg_mode: opts.compose.bg_mode,
    }
}

/// 默认调用入口（`color_unify = 0.75`，默认极净统一规范色板收拢）。
pub fn compile_cel_draft(img: &RgbaImage, opts: &DraftOptions) -> CelDraft {
    compile_cel_draft_with_unify(img, opts, 0.75)
}

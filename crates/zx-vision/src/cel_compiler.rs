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
/// - `SmoothVector`（实色平滑遮挡·默认）：注重轮廓整洁与高层效比，平滑区域鼓励饱满圆润或整洁斜边构型。
/// - `FineCarve`（实色精细雕刻）：降低最小区域阈值、提升锐利三角形与细线反切配额，专攻折纸低多边形与高密度细节插画。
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
    /// 求解模式（默认 `SmoothVector` 实色平滑遮挡）
    #[serde(default)]
    pub solver_mode: SolverMode,
    /// 可控肤色罩层透明度（默认 `0` 严格 100% 纯实色全图；显式传入 `1..=45` 时启用可控肤罩分支）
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
    0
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
            skin_pink_alpha: 0,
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
    #[serde(default)]
    pub angularity: f32,
    #[serde(default)]
    pub is_bg_band: bool,
    #[serde(default)]
    pub is_boundary: bool,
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

impl CelDraft {
    /// 判断指定区域 rid 在原图中是否属于边界过渡/抗锯齿未完全归并窄带
    pub fn is_boundary_region(&self, rid: usize) -> bool {
        self.regions.get(rid).map_or(false, |r| r.is_boundary)
    }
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

/// 通用保色相 CIELAB 调色盘距离评分（彻底根除 5 灰绿错色光环，落实冷白/冰蓝/银灰四阶分色铁律）。
#[inline]
fn palette_match_score(
    target_lab: [f32; 3],
    target_rgb: [u8; 3],
    cand_lab: [f32; 3],
    cand_idx: usize,
    has_white: bool,
    lineart_idx: usize,
    delta_l_hair: f32,
) -> f32 {
    let dl = target_lab[0] - cand_lab[0];
    let da = target_lab[1] - cand_lab[1];
    let db = target_lab[2] - cand_lab[2];
    let target_c = target_lab[1].hypot(target_lab[2]);
    let cand_c = cand_lab[1].hypot(cand_lab[2]);

    let (wl, wc) = if target_c >= 14.0 {
        (0.65f32, 1.40f32)
    } else if target_lab[2] <= -5.5 {
        (0.50f32, 1.50f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let mut score = wl * dl * dl + wc * (da * da + db * db);

    let r_i = target_rgb[0] as i32;
    let g_i = target_rgb[1] as i32;
    let b_i = target_rgb[2] as i32;
    let is_really_green = g_i >= b_i + 2 && target_lab[1] <= -4.0;
    let is_neutral_metal_gray = target_c >= 4.5
        && target_c <= 10.5
        && target_lab[1] <= -2.0
        && (r_i - g_i).abs() <= 12
        && (g_i - b_i).abs() <= 10
        && target_lab[0] >= 45.0
        && target_lab[0] < 84.5;
    let is_cool_white_ice_zone = !is_neutral_metal_gray
        && b_i >= g_i - 2
        && target_lab[0] >= 82.0
        && target_c <= 22.0;

    // 1. 彻底根除 5 灰绿 (364329) 错色光环：
    //    B >= G - 2 && L* >= 82.0 && C* <= 22.0 时严禁映射为 5 灰绿（中性冷金属灰除外）；
    //    当检测到白发 (has_white) 且非真正偏绿时，严禁发影滑入 5 灰绿，优先交由 11 藏蓝 / 10 碧青 / 18 烟灰承接；
    //    仅真正偏绿 (G >= B + 2 && a* <= -4.0) 或中性冷金属灰 (L* ∈ [45, 84.5), C* <= 10.5) 才允许 5 灰绿。
    if cand_idx == 5 {
        if is_cool_white_ice_zone || (has_white && !is_really_green) {
            score += 10_000.0;
        } else if !is_really_green && !is_neutral_metal_gray {
            score += 1_800.0;
        }
    }

    // 2. 冷白 / 冰蓝发影 / 银灰四阶精确分色铁律：
    let keep_ivory =
        target_lab[0] >= 87.0 || (target_lab[0] >= 86.0 && (delta_l_hair < 10.0 || target_c < 12.0));
    if b_i >= g_i - 2 && target_c <= 28.0 {
        if keep_ivory {
            // (a) 极浅白 / 发际高光 / 极浅粉彩天蓝背景 -> 17 象牙白，禁止染成霓虹 10 碧青
            if cand_idx == 10 {
                score += 600.0;
            }
        } else if (target_lab[0] >= 74.0 && target_lab[0] < 87.0)
            || (target_lab[0] >= 82.0 && delta_l_hair >= 8.0)
        {
            if target_lab[2] <= -8.0 && target_c >= 12.0 {
                // (b) 中亮冰蓝发影 -> 精确归入 10 碧青，重罚 17 象牙白与 18 烟灰，保留冷调发影层次
                if has_white && cand_idx == 17 {
                    score += 1_200.0;
                } else if cand_idx == 18 {
                    score += 1_800.0;
                } else if cand_lab[2] > 2.0 {
                    score += 800.0;
                }
            } else if has_white && b_i >= g_i + 1 && target_lab[2] <= -4.5 {
                // 白发中灰蓝冷影 -> 首选 10 碧青 / 11 藏蓝，严禁漂白回 17 象牙白
                if cand_idx == 17 {
                    score += 1_200.0;
                } else if cand_lab[2] > 2.0 {
                    score += 700.0;
                }
            } else if target_c < 12.0 {
                // 低饱和冷灰发影 -> 18 烟灰；中性冷金属灰 (L* < 84.5) 禁止漂白成 17 象牙白
                if (has_white || is_neutral_metal_gray) && target_lab[0] < 86.0 && cand_idx == 17 {
                    score += 900.0;
                }
                if !is_neutral_metal_gray && cand_c > target_c + 12.0 {
                    let dc = cand_c - target_c;
                    score += dc * dc * 1.8;
                }
            }
        } else if target_lab[0] < 74.0 && target_lab[2] <= -10.0 && cand_lab[2] > 2.0 {
            // (c) 较深冷阴影 -> 11 藏蓝 / 10 碧青
            score += 600.0;
        }
    }

    let is_pale_pastel_light = keep_ivory;
    // 3. 显色像素（C* >= 11.5）避免被无彩色吞并（极浅粉彩亮色允许归入 17 象牙白）
    if target_c >= 11.5 && cand_c < 5.0 && !(is_pale_pastel_light && cand_idx == 17) {
        score += 650.0;
    }
    // 3.5 中明度低彩度冷灰（如 whale 金属盆）：抑制高彩度 10 碧青 (cand_c=35) 的彩度失配，同时豁免中性冷金属灰映射 5 灰绿
    if target_c < 12.5
        && target_lab[0] < 84.0
        && cand_c > target_c + 12.0
        && !(is_neutral_metal_gray && cand_idx == 5)
    {
        let dc = cand_c - target_c;
        score += dc * dc * 1.8;
    }
    // 3.8 紫色系像素（a* >= 12, b* <= -10，如 gojo 能量紫弧）：禁止跨向冷青/藏蓝、暖棕或浅粉，稳定映射至 1 玫红
    if target_lab[1] >= 12.0
        && target_lab[2] <= -10.0
        && target_lab[0] <= 68.0
        && cand_idx != 1
        && (cand_lab[1] < 0.0 || cand_lab[2] > 2.0 || cand_lab[0] > 72.0)
    {
        score += 1800.0;
    }
    // 4. 中深灰褶皱（L* ∈ [22, 65], C* < 10）与纯炭黑线稿(19)分层，避免眼罩/暗褶皱全糊成炭黑
    if cand_idx == 19 && (22.0..=65.0).contains(&target_lab[0]) && target_c < 10.0 {
        score += 1_500.0;
    }
    // 5. 纯中性灰（C* < 6）禁止误吸向高饱和红棕/绿（如栗褐/灰绿）
    if target_c < 6.0 && cand_c >= 12.0 && !(is_neutral_metal_gray && cand_idx == 5) {
        score += 450.0;
    }
    let _ = lineart_idx;
    score
}

/// 形态学黑帽（closing - orig）提取高分辨率 1.5~4px 清晰线稿 `lineart_mask`、细暗脊与平滑面保护图。
fn build_lineart_ridge_and_smooth_masks(
    img: &RgbaImage,
    fg_mask: &[u8],
    face: Option<&FaceFeatures>,
    bg_mode: BgMode,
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

    // Keep 模式下识别纯白/纯色信箱留白拼接列/行，防止将画面裁切接缝误判为黑竖线！
    let mut near_letterbox_x = vec![false; w];
    let mut near_letterbox_y = vec![false; h];
    if bg_mode == BgMode::Keep {
        let mut is_uniform_col = vec![false; w];
        for x in 0..w {
            let ref_g = gray[(h / 2) * w + x];
            let mut same = 0usize;
            for y in (0..h).step_by(4) {
                if (gray[y * w + x] - ref_g).abs() <= 4.0 {
                    same += 1;
                }
            }
            if same * 100 >= (h / 4) * 90 {
                is_uniform_col[x] = true;
            }
        }
        for x in 0..w {
            if (x >= 2 && is_uniform_col[x - 2] && !is_uniform_col[x])
                || (x >= 1 && is_uniform_col[x - 1])
                || (x + 1 < w && is_uniform_col[x + 1])
                || (x + 2 < w && is_uniform_col[x + 2] && !is_uniform_col[x])
            {
                // 仅标记从均匀列跳变到非均匀内容列的接缝 +/- 2px
                if (x >= 1 && is_uniform_col[x - 1])
                    || (x + 1 < w && is_uniform_col[x + 1])
                    || (x >= 2 && is_uniform_col[x - 2])
                    || (x + 2 < w && is_uniform_col[x + 2])
                {
                    if !(x >= 6 && x + 6 < w && !is_uniform_col[x - 3] && !is_uniform_col[x + 3]) {
                        near_letterbox_x[x] = true;
                    }
                }
            }
        }
        let mut is_uniform_row = vec![false; h];
        for y in 0..h {
            let ref_g = gray[y * w + (w / 2)];
            let mut same = 0usize;
            for x in (0..w).step_by(4) {
                if (gray[y * w + x] - ref_g).abs() <= 4.0 {
                    same += 1;
                }
            }
            if same * 100 >= (w / 4) * 90 {
                is_uniform_row[y] = true;
            }
        }
        for y in 0..h {
            if !(y >= 6 && y + 6 < h && !is_uniform_row[y - 3] && !is_uniform_row[y + 3])
                && ((y >= 1 && is_uniform_row[y - 1])
                    || (y + 1 < h && is_uniform_row[y + 1])
                    || (y >= 2 && is_uniform_row[y - 2])
                    || (y + 2 < h && is_uniform_row[y + 2]))
            {
                near_letterbox_y[y] = true;
            }
        }
    }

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

                let o = idx * 4;
                let r_px = raw[o] as f32;
                let g_px = raw[o + 1] as f32;
                let b_px = raw[o + 2] as f32;
                // 暖红彩度豁免护栏：粉色腮红 //、红润唇色与红瞳绝不进入 lineart_mask；
                // 但允许嘴部 1.5px 细暗暖棕微笑弧线 (bh >= 5.5 && gray < 224) 进入唇线！
                let is_thin_mouth_smile =
                    in_mouth_inner && bh >= 5.5 && gray[idx] < 224.0 && (r_px >= b_px - 4.0 || gray[idx] < 190.0);
                let is_warm_pink_red = r_px > 165.0
                    && (r_px - b_px) >= 14.0
                    && (r_px - g_px) >= 8.0
                    && !(is_thin_mouth_smile && r_px <= 220.0);
                if is_warm_pink_red {
                    if in_face {
                        sm_row[x] = 255;
                    }
                    continue;
                }

                // 高分辨率线稿掩码：捕捉清晰 1.5~4.5px 暗色外轮廓 + 中等冷蓝色内发丝分割线 + 嘴部 1.5px 微笑弧线
                let is_dark_ridge = (bh >= 22.0 && gray[idx] < 155.0)
                    || (bh >= 30.0 && gray[idx] < 184.0 && !in_face)
                    || is_thin_mouth_smile;
                let on_canvas_edge = x < 5 || x + 5 >= w || y < 5 || y + 5 >= h;
                let on_keep_seam = bg_mode == BgMode::Keep && (near_letterbox_x[x] || near_letterbox_y[y]);
                let is_outer_dark_rim = bg_mode != BgMode::Keep
                    && !on_canvas_edge
                    && gray[idx] < 92.0
                    && ((x > 0 && fg_mask[idx - 1] < 128)
                        || (x + 1 < w && fg_mask[idx + 1] < 128)
                        || (y > 0 && fg_mask[idx - w] < 128)
                        || (y + 1 < h && fg_mask[idx + w] < 128));
                if (is_dark_ridge && !(bg_mode == BgMode::Keep && (on_canvas_edge || on_keep_seam)))
                    || is_outer_dark_rim
                {
                    let strength = if is_outer_dark_rim {
                        240.0
                    } else if is_thin_mouth_smile {
                        ((bh - 3.5) / 36.0 * 255.0).clamp(145.0, 255.0)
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
                if ridge_norm >= 0.14 && !(bg_mode == BgMode::Keep && (on_canvas_edge || on_keep_seam)) {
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

/// 计算单个区域的轮廓直线度与角点锐度 `angularity ∈ [0.0, 1.0]`
///（基于 4-连通裂缝轮廓追踪 + 消锯齿重采样 + 闭合 Douglas-Peucker 长直边与锐角占比）。
fn compute_region_angularity(
    label_map: &[i32],
    rid: i32,
    bbox: [u32; 4],
    area: usize,
) -> f32 {
    let bw = bbox[2].saturating_sub(bbox[0]) as usize;
    let bh = bbox[3].saturating_sub(bbox[1]) as usize;
    if area < 24 || bw < 4 || bh < 4 {
        return 0.5;
    }

    let gw = bw + 2;
    let gh = bh + 2;
    let mut grid = vec![false; gw * gh];
    let x0 = bbox[0] as usize;
    let y0 = bbox[1] as usize;
    for sy in 0..bh {
        let g_row = (y0 + sy) * (CANVAS_W as usize) + x0;
        let dst_row = (sy + 1) * gw + 1;
        for sx in 0..bw {
            if label_map[g_row + sx] == rid {
                grid[dst_row + sx] = true;
            }
        }
    }

    // 裂缝格点尺寸 (gw+1) x (gh+1)，每个格点存储 4 个方向出边是否已访问
    let vw = gw + 1;
    let vh = gh + 1;
    let mut visited = vec![0u8; vw * vh];

    let is_inside = |cx: i32, cy: i32| -> bool {
        if cx < 0 || cy < 0 || cx >= gw as i32 || cy >= gh as i32 {
            return false;
        }
        grid[(cy as usize) * gw + (cx as usize)]
    };

    // 方向 dir: 0=(+1,0), 1=(0,+1), 2=(-1,0), 3=(0,-1)
    // 该有向裂缝以右侧单元格为内部、左侧单元格为外部
    let has_crack = |vx: usize, vy: usize, dir: u8| -> bool {
        let x = vx as i32;
        let y = vy as i32;
        match dir {
            0 => x < gw as i32 && is_inside(x, y) && !is_inside(x, y - 1),
            1 => y < gh as i32 && is_inside(x - 1, y) && !is_inside(x, y),
            2 => x > 0 && is_inside(x - 1, y - 1) && !is_inside(x - 1, y),
            _ => y > 0 && is_inside(x, y - 1) && !is_inside(x - 1, y - 1),
        }
    };

    let mut best_loop: Vec<[f32; 2]> = Vec::new();
    let max_steps = 4 * gw * gh + 16;

    for vy in 0..vh {
        for vx in 0..vw {
            for start_dir in 0u8..4 {
                if (visited[vy * vw + vx] & (1 << start_dir)) != 0 || !has_crack(vx, vy, start_dir) {
                    continue;
                }
                let mut cur_x = vx;
                let mut cur_y = vy;
                let mut dir = start_dir;
                let mut pts: Vec<[f32; 2]> = Vec::with_capacity(128);

                for _ in 0..max_steps {
                    let v_idx = cur_y * vw + cur_x;
                    if (visited[v_idx] & (1 << dir)) != 0 {
                        break;
                    }
                    visited[v_idx] |= 1 << dir;
                    pts.push([cur_x as f32, cur_y as f32]);
                    match dir {
                        0 => cur_x += 1,
                        1 => cur_y += 1,
                        2 => cur_x -= 1,
                        _ => cur_y -= 1,
                    }
                    // 优先右转以保持内部始终在右侧，其次直行、左转、掉头
                    let mut next_dir = dir;
                    for cand in [(dir + 1) & 3, dir, (dir + 3) & 3, (dir + 2) & 3] {
                        if has_crack(cur_x, cur_y, cand) {
                            next_dir = cand;
                            break;
                        }
                    }
                    dir = next_dir;
                    if cur_x == vx && cur_y == vy && dir == start_dir {
                        break;
                    }
                }
                if pts.len() > best_loop.len() {
                    best_loop = pts;
                }
            }
        }
    }

    if best_loop.len() < 12 {
        return 0.5;
    }

    let raw_perim = best_loop.len() as f32;
    let step = ((raw_perim / 72.0).clamp(2.5, 6.0)).round() as usize;
    let mut sampled: Vec<[f32; 2]> = best_loop.into_iter().step_by(step.max(1)).collect();
    if sampled.len() < 6 {
        return 0.5;
    }

    // 1 轮轻度 3-tap 环形平滑消除栅格化斜边 1px 阶梯抖动
    let m = sampled.len();
    let mut smooth = vec![[0.0f32; 2]; m];
    for i in 0..m {
        let p = sampled[(i + m - 1) % m];
        let c = sampled[i];
        let n = sampled[(i + 1) % m];
        smooth[i] = [
            0.2 * p[0] + 0.6 * c[0] + 0.2 * n[0],
            0.2 * p[1] + 0.6 * c[1] + 0.2 * n[1],
        ];
    }
    sampled = smooth;

    let mut perim = 0.0f32;
    for i in 0..m {
        let a = sampled[i];
        let b = sampled[(i + 1) % m];
        perim += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    if perim < 16.0 {
        return 0.5;
    }

    // 寻找距起点最远的对跖点拆开闭合环进行 Douglas-Peucker
    let mut opp_idx = 1usize;
    let mut max_d2 = -1.0f32;
    for (i, p) in sampled.iter().enumerate().skip(1) {
        let d2 = (p[0] - sampled[0][0]).powi(2) + (p[1] - sampled[0][1]).powi(2);
        if d2 > max_d2 {
            max_d2 = d2;
            opp_idx = i;
        }
    }

    fn pt_seg_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-6 {
            return (p[0] - a[0]).hypot(p[1] - a[1]);
        }
        let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0);
        let px = a[0] + t * dx;
        let py = a[1] + t * dy;
        (p[0] - px).hypot(p[1] - py)
    }

    fn dp_open(pts: &[[f32; 2]], eps: f32, out: &mut Vec<[f32; 2]>) {
        if pts.len() <= 2 {
            if let Some(&first) = pts.first() {
                out.push(first);
            }
            return;
        }
        let a = pts[0];
        let b = pts[pts.len() - 1];
        let mut best_i = 0usize;
        let mut best_d = -1.0f32;
        for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
            let d = pt_seg_dist(p, a, b);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        if best_d > eps && best_i > 0 {
            dp_open(&pts[..=best_i], eps, out);
            dp_open(&pts[best_i..], eps, out);
        } else {
            out.push(a);
        }
    }

    fn dp_open_idx(pts: &[[f32; 2]], i0: usize, i1: usize, eps: f32, out: &mut Vec<usize>) {
        if i1 <= i0 + 1 {
            out.push(i0);
            return;
        }
        let a = pts[i0];
        let b = pts[i1];
        let mut best_i = i0;
        let mut best_d = -1.0f32;
        for i in (i0 + 1)..i1 {
            let d = pt_seg_dist(pts[i], a, b);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        if best_d > eps && best_i > i0 {
            dp_open_idx(pts, i0, best_i, eps, out);
            dp_open_idx(pts, best_i, i1, eps, out);
        } else {
            out.push(i0);
        }
    }

    // 1) 粗弦弓高比（sagitta / chord）判别：区分真实连续弯曲弧线与直边折纸多边形
    let eps_coarse = (0.045 * perim).clamp(4.0, 14.0);
    let ring_pts = sampled[..=opp_idx].to_vec();
    let mut coarse_idx: Vec<usize> = Vec::new();
    dp_open_idx(&ring_pts, 0, ring_pts.len() - 1, eps_coarse, &mut coarse_idx);
    coarse_idx.push(ring_pts.len() - 1);

    let mut ring_pts2: Vec<[f32; 2]> = sampled[opp_idx..].to_vec();
    ring_pts2.push(sampled[0]);
    let mut coarse_idx2: Vec<usize> = Vec::new();
    dp_open_idx(&ring_pts2, 0, ring_pts2.len() - 1, eps_coarse, &mut coarse_idx2);
    coarse_idx2.push(ring_pts2.len() - 1);

    let mut coarse_perim = 0.0f32;
    let mut bowed_len = 0.0f32;
    for (pts_slice, idxs) in [(&ring_pts[..], &coarse_idx[..]), (&ring_pts2[..], &coarse_idx2[..])] {
        for win in idxs.windows(2) {
            let ia = win[0];
            let ib = win[1];
            let a = pts_slice[ia];
            let b = pts_slice[ib];
            let chord = (b[0] - a[0]).hypot(b[1] - a[1]);
            coarse_perim += chord;
            if chord >= 10.0 && ib > ia + 1 {
                let mut max_sag = 0.0f32;
                for t in (ia + 1)..ib {
                    let s = pt_seg_dist(pts_slice[t], a, b);
                    if s > max_sag {
                        max_sag = s;
                    }
                }
                if max_sag >= 1.8 && (max_sag / chord) >= 0.045 {
                    bowed_len += chord;
                }
            }
        }
    }
    let bow_curve_frac = (bowed_len / coarse_perim.max(1.0)).clamp(0.0, 1.0);

    // 2) 沿等距采样环按周长比例步长测量切线曲率连续性（尺度无关地精确区分光滑弯曲 vs 平直多边形边）
    let step = (m / 18).clamp(2, (m / 4).max(2));
    let mut flat_cnt = 0usize;
    let mut smooth_curve_cnt = 0usize;
    for i in 0..m {
        let prev = sampled[(i + m - step) % m];
        let curr = sampled[i];
        let next = sampled[(i + step) % m];
        let v1x = curr[0] - prev[0];
        let v1y = curr[1] - prev[1];
        let v2x = next[0] - curr[0];
        let v2y = next[1] - curr[1];
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 > 1e-4 && l2 > 1e-4 {
            let cos_t = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            let turn = cos_t.acos();
            if turn < 0.065 {
                flat_cnt += 1;
            } else if turn <= 0.72 {
                smooth_curve_cnt += 1;
            }
        }
    }
    let flat_frac = flat_cnt as f32 / m as f32;
    let smooth_curve_frac = smooth_curve_cnt as f32 / m as f32;

    let eps = (0.009 * perim).clamp(1.8, 5.2);
    let mut half2: Vec<[f32; 2]> = sampled[opp_idx..].to_vec();
    half2.push(sampled[0]);

    let mut poly: Vec<[f32; 2]> = Vec::new();
    dp_open(&sampled[..=opp_idx], eps, &mut poly);
    dp_open(&half2, eps, &mut poly);

    // 清理拆分点等共线冗余顶点
    let mut changed = true;
    while changed && poly.len() > 3 {
        changed = false;
        let k = poly.len();
        for i in 0..k {
            let prev = poly[(i + k - 1) % k];
            let curr = poly[i];
            let next = poly[(i + 1) % k];
            let d = pt_seg_dist(curr, prev, next);
            let v1x = curr[0] - prev[0];
            let v1y = curr[1] - prev[1];
            let v2x = next[0] - curr[0];
            let v2y = next[1] - curr[1];
            let l1 = v1x.hypot(v1y);
            let l2 = v2x.hypot(v2y);
            if l1 > 1e-4 && l2 > 1e-4 {
                let cos_t = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                let turn = cos_t.acos();
                if d <= eps * 0.85 && turn < 0.38 {
                    poly.remove(i);
                    changed = true;
                    break;
                }
            }
        }
    }

    let k = poly.len();
    if k < 3 {
        return 0.25;
    }

    let mut poly_perim = 0.0f32;
    let mut long_edge_len = 0.0f32;
    let min_long_edge = (0.125 * perim).max(8.0);
    let mut sharp_turn_sum = 0.0f32;

    for i in 0..k {
        let prev = poly[(i + k - 1) % k];
        let curr = poly[i];
        let next = poly[(i + 1) % k];
        let e_len = (next[0] - curr[0]).hypot(next[1] - curr[1]);
        poly_perim += e_len;
        if e_len >= min_long_edge {
            long_edge_len += e_len;
        }
        let v1x = curr[0] - prev[0];
        let v1y = curr[1] - prev[1];
        let v2x = next[0] - curr[0];
        let v2y = next[1] - curr[1];
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 > 1e-4 && l2 > 1e-4 {
            let cos_t = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            let turn = cos_t.acos();
            // 仅计入显著锐利转角 (>= 42°)，圆弧多边形小转角不计入
            if turn >= 0.733 {
                sharp_turn_sum += turn;
            }
        }
    }

    let long_edge_score = (long_edge_len / poly_perim.max(1.0)).clamp(0.0, 1.0);
    let corner_score = (sharp_turn_sum / (2.0 * std::f32::consts::PI)).clamp(0.0, 1.0);
    let raw_ang = (0.52 * corner_score + 0.48 * long_edge_score).clamp(0.0, 1.0);

    // 连续弯曲月牙弧、发梢弧、猫耳、凹角爱心、圆形：仅在光滑弯曲占比充足且无大段长直边时降低 angularity，禁止误伤折纸直边
    if smooth_curve_frac >= 0.45
        && long_edge_score < 0.50
        && (bow_curve_frac >= 0.35 || flat_frac < 0.62)
    {
        return (raw_ang * 0.42).clamp(0.06, 0.32);
    }
    raw_ang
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
                    let c_chroma = c_lab[1].hypot(c_lab[2]);
                    let c_is_dark_fold = (22.0..=65.0).contains(&c_lab[0]) && c_chroma < 10.0;
                    let c_is_charcoal = c_lab[0] < 20.0 && c_chroma < 10.0;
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
                        let n_lab = guide_labs[ni];
                        let n_chroma = n_lab[1].hypot(n_lab[2]);
                        let n_is_dark_fold = (22.0..=65.0).contains(&n_lab[0]) && n_chroma < 10.0;
                        let n_is_charcoal = n_lab[0] < 20.0 && n_chroma < 10.0;
                        if (c_is_dark_fold && n_is_charcoal) || (c_is_charcoal && n_is_dark_fold) {
                            continue;
                        }
                        let d2 = lab_dist_sq(c_lab, n_lab);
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

/// 通用 CIELAB 凝聚聚类与公式化 20 色纯实色映射（仅当显式传入 `skin_pink_alpha > 0` 时保留可控肤罩分支）：
/// - 返回 `(recipes, lineart_recipe_idx, skin_recipe_idx, skin_shadow_recipe_idx, ivory_recipe_idx, skin_glaze_c2, has_white_hair, skin_lum_mean)`；
/// - 严格分离 `Skin` / `SkinShadow` 与 `HairBase`（象牙白）槽位，防止浅暖肤色与白发坍缩成惨薄荷白！
fn build_canonical_recipes(
    flat_rgb: &[[u8; 3]],
    fg_mask: &[u8],
    lineart_mask: &[u8],
    face: Option<&FaceFeatures>,
    lineart_idx: usize,
    skin_pink_alpha: i32,
    color_unify: f32,
) -> (Vec<ColorRecipe>, usize, usize, usize, usize, Option<usize>, bool, f32, f32) {
    let w = CANVAS_W as usize;
    let fbox = face.map(|f| f.face_box);

    // 1. 基础规范配方槽位：
    //    slot 0: 统一线稿色（100% 纯实色）
    let mut recipes: Vec<ColorRecipe> = Vec::with_capacity(18);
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

    // 2. 采样脸部肤色与脸侧阴影均值，同时探测主体是否存在亮白头发/白色贴纸外描边
    let mut skin_sr = 0u64;
    let mut skin_sg = 0u64;
    let mut skin_sb = 0u64;
    let mut skin_cnt = 0u64;
    let mut skin_shadow_sr = 0u64;
    let mut skin_shadow_sg = 0u64;
    let mut skin_shadow_sb = 0u64;
    let mut skin_shadow_cnt = 0u64;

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
                if lum >= 200.0 && r >= b + 2.0 && sat <= 60.0 {
                    skin_sr += rgb[0] as u64;
                    skin_sg += rgb[1] as u64;
                    skin_sb += rgb[2] as u64;
                    skin_cnt += 1;
                } else if lum >= 158.0 && lum < 200.0 && r >= b + 3.0 && sat <= 88.0 {
                    skin_shadow_sr += rgb[0] as u64;
                    skin_shadow_sg += rgb[1] as u64;
                    skin_shadow_sb += rgb[2] as u64;
                    skin_shadow_cnt += 1;
                }
            }
        }
    }

    let mut white_hair_px = 0usize;
    let mut white_hair_l_sum = 0.0f64;
    for (i, &rgb) in flat_rgb.iter().enumerate().step_by(4) {
        if fg_mask[i] < 128 || lineart_mask[i] >= 120 {
            continue;
        }
        let x = (i % w) as u32;
        let y = (i / w) as u32;
        let in_face = fbox
            .map(|[fx0, fy0, fx1, fy1]| x >= fx0 && x < fx1 && y >= fy0 && y < fy1)
            .unwrap_or(false);
        if in_face {
            continue;
        }
        let r = rgb[0] as f32;
        let g = rgb[1] as f32;
        let b = rgb[2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        if lum >= 224.0 && sat <= 26.0 {
            white_hair_px += 1;
            white_hair_l_sum += rgb_to_lab(rgb)[0] as f64;
        }
    }
    let has_white_hair = white_hair_px >= 40;
    let white_hair_l_mean = if white_hair_px > 0 {
        (white_hair_l_sum / white_hair_px as f64) as f32
    } else {
        0.0
    };
    let skin_lum_mean = if skin_cnt >= 16 {
        let mr = (skin_sr / skin_cnt) as f32;
        let mg = (skin_sg / skin_cnt) as f32;
        let mb = (skin_sb / skin_cnt) as f32;
        0.299 * mr + 0.587 * mg + 0.114 * mb
    } else {
        228.0
    };

    let pa_user = skin_pink_alpha.clamp(0, 45);
    let (skin_glaze_c2, skin_glaze_a) = if pa_user >= 4 {
        if skin_cnt >= 40 {
            let mrgb = [
                (skin_sr / skin_cnt) as u8,
                (skin_sg / skin_cnt) as u8,
                (skin_sb / skin_cnt) as u8,
            ];
            let d_pink = perceptual_dist_sq(
                mrgb,
                blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[0], pa_user),
            );
            let d_cream = perceptual_dist_sq(
                mrgb,
                blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[12], pa_user),
            );
            if d_cream + 22.0 < d_pink {
                (12usize, pa_user)
            } else {
                (0usize, pa_user)
            }
        } else {
            (0usize, pa_user)
        }
    } else {
        (0usize, 0)
    };

    // 肤色槽：按面色温与亮度锚定真实肤色（白皙肌锚定 17 象牙白，并与独立白发槽通过 recipe_idx 严格隔离）
    let skin_recipe_idx = recipes.len();
    if skin_glaze_a >= 4 {
        let eff = blend_rgb_over(PALETTE_RGB[17], PALETTE_RGB[skin_glaze_c2], skin_glaze_a);
        recipes.push(ColorRecipe {
            id: "canon_skin_glaze".to_string(),
            name: format!(
                "可控肤色（象牙白+{}%{}）",
                skin_glaze_a, PALETTE_NAMES[skin_glaze_c2]
            ),
            base_idx: 17,
            glaze_idx: Some(skin_glaze_c2),
            glaze_alpha: skin_glaze_a,
            rgb: eff,
            is_shared_skin_glaze: true,
        });
    } else {
        let skin_base_idx = if skin_cnt >= 16 {
            let mrgb = [
                (skin_sr / skin_cnt) as u8,
                (skin_sg / skin_cnt) as u8,
                (skin_sb / skin_cnt) as u8,
            ];
            let warm_bias = mrgb[0] as i32 - mrgb[2] as i32;
            let green_bias = mrgb[1] as i32 - mrgb[2] as i32;
            let rosy_bias = mrgb[0] as i32 - mrgb[1] as i32;

            // 高亮低黄绿白皙肌（覆盖 0ebf15fc, 21ad9f66, 4cb56b46 浅桃白肌）一律优先锚定 17 象牙白 (364341)，
            // 彻底消除柠檬蜡黄脸（禁止落入 12 米黄）；
            // 仅显著偏黄暗小麦肌选用 12 米黄 (364336)，显著偏红肌选用 0 樱粉 (354530)。
            if skin_lum_mean >= 216.0
                && green_bias <= 18
                && !(warm_bias > 34 && skin_lum_mean < 222.0)
            {
                17usize
            } else if rosy_bias >= 20 && green_bias <= 18 {
                0usize
            } else if green_bias > 18
                || (warm_bias > 34 && skin_lum_mean < 222.0)
                || skin_lum_mean < 216.0
            {
                12usize
            } else {
                17usize
            }
        } else {
            17usize
        };
        recipes.push(ColorRecipe {
            id: format!("canon_skin_solid_{}", PALETTE_IDS[skin_base_idx]),
            name: format!("纯实色肤面（{}）", PALETTE_NAMES[skin_base_idx]),
            base_idx: skin_base_idx,
            glaze_idx: None,
            glaze_alpha: 100,
            rgb: PALETTE_RGB[skin_base_idx],
            is_shared_skin_glaze: false,
        });
    }

    // 脸侧阴影纯实色分面（严禁 5 灰绿；按面色温择优 0 樱粉 / 4 栗褐 / 12 米黄，绝不与白发坍缩）
    let skin_shadow_recipe_idx = recipes.len();
    let shadow_base_idx = if recipes[skin_recipe_idx].base_idx == 12 {
        0usize
    } else if recipes[skin_recipe_idx].base_idx == 0 {
        12usize
    } else if skin_shadow_cnt >= 12 {
        let srgb = [
            (skin_shadow_sr / skin_shadow_cnt) as u8,
            (skin_shadow_sg / skin_shadow_cnt) as u8,
            (skin_shadow_sb / skin_shadow_cnt) as u8,
        ];
        let s_green = srgb[1] as i32 - srgb[2] as i32;
        let s_warm = srgb[0] as i32 - srgb[2] as i32;
        let slab = rgb_to_lab(srgb);
        let d_pink = lab_dist_sq(slab, rgb_to_lab(PALETTE_RGB[0]));
        let d_cream = lab_dist_sq(slab, rgb_to_lab(PALETTE_RGB[12]));
        if (s_green > 18 || s_warm > 34) && d_cream + 80.0 < d_pink {
            12usize
        } else {
            0usize
        }
    } else {
        0usize
    };
    recipes.push(ColorRecipe {
        id: format!("canon_skin_shadow_{}", PALETTE_IDS[shadow_base_idx]),
        name: format!("纯实色肤影（{}）", PALETTE_NAMES[shadow_base_idx]),
        base_idx: shadow_base_idx,
        glaze_idx: None,
        glaze_alpha: 100,
        rgb: PALETTE_RGB[shadow_base_idx],
        is_shared_skin_glaze: false,
    });

    // 独立白发/高光象牙白槽位（永不与 skin_recipe_idx 共用同一 recipe_idx！）
    let ivory_recipe_idx = recipes.len();
    recipes.push(ColorRecipe {
        id: "canon_ivory_white".to_string(),
        name: "纯净象牙白（发/高光）".to_string(),
        base_idx: 17,
        glaze_idx: None,
        glaze_alpha: 100,
        rgb: PALETTE_RGB[17],
        is_shared_skin_glaze: false,
    });

    // 3. 对非线稿、非脸颊肤色前景做高保真 CIELAB 凝聚聚类（merge_de 7.5..=13.5，色相保护门槛 C* >= 8.0）
    let mut bins: HashMap<u32, (f64, f64, f64, f64)> = HashMap::new();
    let mut fg_sampled = 0usize;
    let mut vivid_green_cnt = 0usize;
    for (i, &rgb) in flat_rgb.iter().enumerate().step_by(2) {
        if fg_mask[i] < 128 || lineart_mask[i] >= 120 {
            continue;
        }
        fg_sampled += 1;
        let x = (i % w) as u32;
        let y = (i / w) as u32;
        let r = rgb[0] as f32;
        let g = rgb[1] as f32;
        let b = rgb[2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        if g >= r + 14.0 && g >= b + 14.0 && g >= 70.0 && sat >= 24.0 {
            vivid_green_cnt += 1;
        }
        if lum >= 232.0 && sat <= 18.0 {
            continue;
        }
        if let Some([fx0, fy0, fx1, fy1]) = fbox {
            if x >= fx0 && x < fx1 && y >= fy0 && y < fy1 && lum >= 195.0 && r >= b + 2.5 && sat <= 56.0 {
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
        .filter(|e| e.0 >= 3.0)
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
    clusters.truncate(160);

    let merge_de = 7.5 + 6.0 * color_unify.clamp(0.0, 1.0);
    let merge_de2 = merge_de * merge_de;
    let max_extra_clusters = 18usize;

    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_pair = None;
        let mut best_eff_d2 = f32::MAX;
        for i in 0..clusters.len() {
            let li = clusters[i].lab;
            let ci = li[1].hypot(li[2]);
            for j in (i + 1)..clusters.len() {
                let lj = clusters[j].lab;
                let cj = lj[1].hypot(lj[2]);
                // 通用 CIELAB 色相隔离：门槛下放至 C* >= 8.0，护住浅天蓝/冰蓝/紫弧线/腮红不被吞并；
                // 并严防高彩度小色簇（如紫弧线）在超限强制合并时被无彩色暗灰吞并，或冰蓝发影与碧青瞳孔混并
                if ci >= 8.0 && cj >= 8.0 {
                    let cos_hue = ((li[1] * lj[1] + li[2] * lj[2]) / (ci * cj)).clamp(-1.0, 1.0);
                    if cos_hue < 0.78 {
                        continue;
                    }
                    let i_ice = li[0] >= 75.0 && li[1] >= -10.0 && li[2] <= -8.0 && ci <= 25.0;
                    let j_ice = lj[0] >= 75.0 && lj[1] >= -10.0 && lj[2] <= -8.0 && cj <= 25.0;
                    let i_teal = li[1] <= -15.0 && ci >= 18.0;
                    let j_teal = lj[1] <= -15.0 && cj >= 18.0;
                    if (i_ice && j_teal) || (j_ice && i_teal) {
                        continue;
                    }
                }
                // 保护 L* ∈ [22, 65], C* < 10 中性深灰褶皱（如 gojo 眼罩）不与 L* < 20 纯炭黑合并
                let i_dark_fold = (22.0..=65.0).contains(&li[0]) && ci < 10.0;
                let j_dark_fold = (22.0..=65.0).contains(&lj[0]) && cj < 10.0;
                let i_charcoal = li[0] < 20.0 && ci < 10.0;
                let j_charcoal = lj[0] < 20.0 && cj < 10.0;
                if (i_dark_fold && j_charcoal) || (j_dark_fold && i_charcoal) {
                    continue;
                }
                // 保护冰蓝发影簇不被白发高光或低饱和灰合并
                let i_ice_shadow = li[0] >= 74.0 && li[0] <= 88.0 && li[2] <= -8.0 && ci >= 12.0;
                let j_ice_shadow = lj[0] >= 74.0 && lj[0] <= 88.0 && lj[2] <= -8.0 && cj >= 12.0;
                if (i_ice_shadow && lj[0] >= 92.0) || (j_ice_shadow && li[0] >= 92.0) {
                    continue;
                }
                let d2 = lab_dist_sq(li, lj);
                if ((ci >= 14.0 && cj < 7.0) || (cj >= 14.0 && ci < 7.0)) && d2 > 64.0 {
                    continue;
                }
                if d2 < best_eff_d2 {
                    best_eff_d2 = d2;
                    best_pair = Some((i, j));
                }
            }
        }
        let should_merge = best_eff_d2 <= merge_de2 || clusters.len() > max_extra_clusters;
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
    let _ = (fg_sampled, vivid_green_cnt);

    // 将每个凝聚色簇映射到保色相 CIELAB 最优官方 20 色 100% 纯实色
    let pal_labs: [[f32; 3]; 20] = std::array::from_fn(|k| rgb_to_lab(PALETTE_RGB[k]));
    for cl in clusters {
        let target_u8 = [
            cl.rgb[0].round().clamp(0.0, 255.0) as u8,
            cl.rgb[1].round().clamp(0.0, 255.0) as u8,
            cl.rgb[2].round().clamp(0.0, 255.0) as u8,
        ];
        let target_lab = rgb_to_lab(target_u8);
        let delta_l_hair = if has_white_hair {
            (white_hair_l_mean - target_lab[0]).max(0.0)
        } else {
            0.0
        };
        let mut best_s_idx = 0usize;
        let mut best_s_d2 = f32::MAX;
        for (k, &plab) in pal_labs.iter().enumerate() {
            let d2 = palette_match_score(
                target_lab,
                target_u8,
                plab,
                k,
                has_white_hair,
                lineart_idx,
                delta_l_hair,
            );
            if d2 < best_s_d2 {
                best_s_d2 = d2;
                best_s_idx = k;
            }
        }

        // 不占用皮肤专属槽与线稿专用槽（允许非皮肤/非线稿实面拥有独立的 100% 纯实色配方）
        let already_exists = recipes.iter().enumerate().any(|(ri, r)| {
            ri != lineart_recipe_idx
                && ri != skin_recipe_idx
                && ri != skin_shadow_recipe_idx
                && r.glaze_idx.is_none()
                && r.base_idx == best_s_idx
        });
        if !already_exists {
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

    let glaze_opt = if skin_glaze_a >= 4 {
        Some(skin_glaze_c2)
    } else {
        None
    };
    (
        recipes,
        lineart_recipe_idx,
        skin_recipe_idx,
        skin_shadow_recipe_idx,
        ivory_recipe_idx,
        glaze_opt,
        has_white_hair,
        skin_lum_mean,
        white_hair_l_mean,
    )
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
    let (mut lineart_mask, mut thin_ridge_mask, smooth_zone_mask) = build_lineart_ridge_and_smooth_masks(
        &matting.canvas_rgba,
        &matting.fg_mask,
        face.as_ref(),
        opts.compose.bg_mode,
    );

    // Keep 模式下全画布扫描清理背景大连通域内部漂浮的孤立小字符级水平文本水印（不限上下边缘带）
    if opts.compose.bg_mode == BgMode::Keep {
        let raw_bg_px = matting.canvas_rgba.as_raw();
        let mut vis_wm = vec![false; n];
        let mut q_wm: VecDeque<usize> = VecDeque::with_capacity(256);
        let mut is_small_glyph = vec![false; n];
        struct WmGlyph {
            pts: Vec<usize>,
            bx0: usize,
            by0: usize,
            bx1: usize,
            by1: usize,
            cx: isize,
            cy: isize,
        }
        let mut wm_cands: Vec<WmGlyph> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let start = y * w + x;
                if lineart_mask[start] < 110 || vis_wm[start] {
                    continue;
                }
                if let Some([fx0, fy0, fx1, fy1]) = face.as_ref().map(|f| f.face_box) {
                    if (x as u32) + 12 >= fx0
                        && (x as u32) <= fx1 + 12
                        && (y as u32) + 12 >= fy0
                        && (y as u32) <= fy1 + 12
                    {
                        continue;
                    }
                }
                vis_wm[start] = true;
                q_wm.push_back(start);
                let mut comp_pts = Vec::with_capacity(64);
                let mut hits_face = false;
                let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
                while let Some(c) = q_wm.pop_front() {
                    comp_pts.push(c);
                    let cx = c % w;
                    let cy = c / w;
                    if cx < bx0 { bx0 = cx; }
                    if cy < by0 { by0 = cy; }
                    if cx + 1 > bx1 { bx1 = cx + 1; }
                    if cy + 1 > by1 { by1 = cy + 1; }
                    if let Some([fx0, fy0, fx1, fy1]) = face.as_ref().map(|f| f.face_box) {
                        if (cx as u32) + 12 >= fx0
                            && (cx as u32) <= fx1 + 12
                            && (cy as u32) + 12 >= fy0
                            && (cy as u32) <= fy1 + 12
                        {
                            hits_face = true;
                        }
                    }
                    for nb in [
                        if cx > 0 { Some(c - 1) } else { None },
                        if cx + 1 < w { Some(c + 1) } else { None },
                        if cy > 0 { Some(c - w) } else { None },
                        if cy + 1 < h { Some(c + w) } else { None },
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if lineart_mask[nb] >= 110 && !vis_wm[nb] {
                            vis_wm[nb] = true;
                            q_wm.push_back(nb);
                        }
                    }
                }
                let bw_wm = bx1.saturating_sub(bx0);
                let bh_wm = by1.saturating_sub(by0);
                if !hits_face && comp_pts.len() < 1_900 && bw_wm <= 84 && bh_wm <= 60 {
                    for &p in &comp_pts {
                        is_small_glyph[p] = true;
                    }
                    wm_cands.push(WmGlyph {
                        pts: comp_pts,
                        bx0,
                        by0,
                        bx1,
                        by1,
                        cx: ((bx0 + bx1) / 2) as isize,
                        cy: ((by0 + by1) / 2) as isize,
                    });
                }
            }
        }
        let mut isolated_bg_flags = vec![false; wm_cands.len()];
        for (gi, g) in wm_cands.iter().enumerate() {
            let rx0 = g.bx0.saturating_sub(3);
            let ry0 = g.by0.saturating_sub(3);
            let rx1 = (g.bx1 + 3).min(w);
            let ry1 = (g.by1 + 3).min(h);
            let mut env_cnt = 0usize;
            let mut env_non_line = 0usize;
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            for yy in ry0..ry1 {
                for xx in rx0..rx1 {
                    let idx = yy * w + xx;
                    if is_small_glyph[idx] {
                        continue;
                    }
                    env_cnt += 1;
                    if lineart_mask[idx] < 80 {
                        env_non_line += 1;
                        let o = idx * 4;
                        sr += raw_bg_px[o] as u64;
                        sg += raw_bg_px[o + 1] as u64;
                        sb += raw_bg_px[o + 2] as u64;
                    }
                }
            }
            if env_cnt < 12 || env_non_line * 100 < env_cnt * 85 {
                continue;
            }
            let mr = (sr / env_non_line as u64) as i32;
            let mg = (sg / env_non_line as u64) as i32;
            let mb = (sb / env_non_line as u64) as i32;
            let mut uniform_cnt = 0usize;
            for yy in ry0..ry1 {
                for xx in rx0..rx1 {
                    let idx = yy * w + xx;
                    if is_small_glyph[idx] || lineart_mask[idx] >= 80 {
                        continue;
                    }
                    let o = idx * 4;
                    let d = (raw_bg_px[o] as i32 - mr).abs()
                        + (raw_bg_px[o + 1] as i32 - mg).abs()
                        + (raw_bg_px[o + 2] as i32 - mb).abs();
                    if d <= 54 {
                        uniform_cnt += 1;
                    }
                }
            }
            if uniform_cnt * 100 >= env_cnt * 80 {
                isolated_bg_flags[gi] = true;
            }
        }
        for (gi, g) in wm_cands.iter().enumerate() {
            if !isolated_bg_flags[gi] {
                continue;
            }
            let in_corner_band = (g.cy < (h * 18 / 100) as isize || g.cy >= (h * 82 / 100) as isize)
                && (g.cx < (w * 40 / 100) as isize || g.cx >= (w * 60 / 100) as isize);
            let row_siblings = wm_cands
                .iter()
                .enumerate()
                .filter(|&(gj, other)| {
                    gj != gi
                        && isolated_bg_flags[gj]
                        && (other.cy - g.cy).abs() <= 20
                        && (other.cx - g.cx).abs() <= 180
                })
                .count();
            if in_corner_band || row_siblings >= 2 {
                for &p in &g.pts {
                    lineart_mask[p] = 0;
                    thin_ridge_mask[p] = 0;
                }
            }
        }
    }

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

    // 5. 通用 CIELAB 规范色板收拢（取消 SmoothVector 下强推至 >= 0.78 的激进合并）
    let (
        recipes,
        lineart_rec_idx,
        skin_rec_idx,
        skin_shadow_rec_idx,
        ivory_rec_idx,
        skin_glaze_c2,
        has_white_hair,
        skin_lum_mean,
        white_hair_l_mean,
    ) = build_canonical_recipes(
        &flat_rgb,
        &matting.fg_mask,
        &lineart_mask,
        face.as_ref(),
        lineart_idx,
        opts.skin_pink_alpha,
        color_unify,
    );
    let skin_shadow_lum_thresh = (skin_lum_mean - 16.0).clamp(172.0, 218.0);
    // 6. 逐像素映射至唯一规范配方：
    //    - 细暗线稿（lineart_mask >= 120）归入 lineart_rec_idx；
    //    - 与线稿同色但非细线的大块实面归入独立的实色配方，防止拓扑粘连；
    //    - 严格隔离 Skin / SkinShadow 与 HairBase（象牙白），永不合并进同一区域！
    let mut recipes = recipes;
    let solid_lineart_rec_idx = if let Some(pos) = recipes.iter().enumerate().position(|(ri, r)| {
        ri != lineart_rec_idx
            && ri != skin_rec_idx
            && ri != skin_shadow_rec_idx
            && r.glaze_idx.is_none()
            && r.base_idx == lineart_idx
    }) {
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
    let mbox = face.as_ref().and_then(|f| f.mouth_box);
    let skin_has_non_skin_alt = recipes.iter().enumerate().any(|(rj, r)| {
        rj != lineart_rec_idx
            && rj != skin_rec_idx
            && rj != skin_shadow_rec_idx
            && !r.is_shared_skin_glaze
            && r.base_idx == recipes[skin_rec_idx].base_idx
    });

    let mut pixel_recipe: Vec<i32> = (0..n)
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
            // 嘴部中心微笑微线显式保留在线稿/嘴线配方中
            if let Some([mx0, my0, mx1, my1]) = mbox {
                if x >= mx0 && x < mx1 && y >= my0 && y < my1 {
                    let mcx = 0.5 * (mx0 + mx1) as f32;
                    let mcy = 0.5 * (my0 + my1) as f32;
                    let rx = (0.40 * (mx1 - mx0) as f32).max(6.0);
                    let ry = (0.38 * (my1 - my0) as f32).max(6.0);
                    let dx = (x as f32 - mcx) / rx;
                    let dy = (y as f32 - mcy) / ry;
                    if dx * dx + dy * dy <= 1.0 && (thin_ridge_mask[i] >= 18 || lineart_mask[i] >= 90) {
                        return lineart_rec_idx as i32;
                    }
                }
            }
            let rgb = flat_rgb[i];
            let lab = rgb_to_lab(rgb);
            let r = rgb[0] as f32;
            let g = rgb[1] as f32;
            let b = rgb[2] as f32;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            let sat = r.max(g).max(b) - r.min(g).min(b);

            // 严格围绕 face_box 与颈部连通区收紧皮肤色槽：
            // - 垂落冷白头发保持在 ivory_rec_idx；
            // - 仅脸框与颈肩走廊内低饱和暖白/粉肤色归入 skin_rec_idx / skin_shadow_rec_idx，
            //   严禁将背景或大面积服饰暖色误标为 Skin！
            let is_cool_white_hair = lum >= 230.0 && b >= r - 1.5 && sat <= 18.0;
            let in_face_core = fbox
                .map(|[fx0, fy0, fx1, fy1]| x >= fx0 && x < fx1 && y >= fy0 && y < fy1)
                .unwrap_or(false);
            let in_neck_corridor = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let fw = fx1.saturating_sub(fx0);
                    let fh = fy1.saturating_sub(fy0);
                    x >= fx0 + fw / 10
                        && x < fx1.saturating_sub(fw / 10)
                        && y >= fy1
                        && y < (fy1 + (fh * 72) / 100).min(CANVAS_H)
                })
                .unwrap_or(false);
            let in_face_neck = in_face_core || in_neck_corridor;
            let in_eye_box = face
                .as_ref()
                .map(|f| {
                    [f.left_eye, f.right_eye]
                        .into_iter()
                        .flatten()
                        .any(|[ex0, ey0, ex1, ey1]| x >= ex0 && x < ex1 && y >= ey0 && y < ey1)
                })
                .unwrap_or(false);
            // 眼白必须是真正的冷/中性纯白，绝不误吞闭眼周围的暖浅桃肤色 (r > b + 2.0)
            let is_eye_sclera = in_eye_box
                && lum >= 232.0
                && sat <= 12.0
                && b >= r - 1.5
                && (r - g).abs() <= 8.0;
            // 在 eye_box 内仅排除眼白与深瞳孔/暗线，允许外扩边缘的正常暖肤像素保留归属 skin_rec_idx，
            // 彻底消除 eye_box 矩形边界上的人工“眼镜框”错色接缝！
            let eye_allows_skin = !in_eye_box
                || (!is_eye_sclera
                    && lum >= skin_shadow_lum_thresh.max(175.0)
                    && (r - g) < 22.0);
            if !is_cool_white_hair
                && !is_eye_sclera
                && thin_ridge_mask[i] < 32
                && in_face_neck
                && eye_allows_skin
                && ((lum >= 175.0 && r >= b + 2.5 && sat <= 68.0 && (r - g) < 28.0)
                    || (!in_eye_box
                        && in_face_core
                        && lum >= 140.0
                        && lum < skin_shadow_lum_thresh
                        && r >= b
                        && sat <= 72.0
                        && (r - g) < 32.0))
            {
                if !in_eye_box
                    && ((!in_face_core && r >= 200.0 && (r - g) >= 20.0 && lum <= 228.0)
                        || lum < skin_shadow_lum_thresh
                        || (r - g) >= 22.0)
                {
                    return skin_shadow_rec_idx as i32;
                }
                return skin_rec_idx as i32;
            }
            if in_face_neck && (is_cool_white_hair || is_eye_sclera) && thin_ridge_mask[i] < 32 {
                return ivory_rec_idx as i32;
            }

            let in_expanded_face_neck = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let fw = fx1.saturating_sub(fx0);
                    let fh = fy1.saturating_sub(fy0);
                    let in_exp_face = x >= fx0.saturating_sub(16)
                        && x < (fx1 + 16).min(CANVAS_W)
                        && y >= fy0.saturating_sub(16)
                        && y < (fy1 + 16).min(CANVAS_H);
                    let in_neck = x >= fx0 + fw / 10
                        && x < fx1.saturating_sub(fw / 10)
                        && y >= fy1
                        && y < (fy1 + (fh * 72) / 100).min(CANVAS_H);
                    in_exp_face || in_neck
                })
                .unwrap_or(false);
            let is_saturated_green = (g - r) >= 16.0 && (g - b) >= 14.0 && g >= 75.0;
            let mut best_r = solid_lineart_rec_idx;
            let mut best_d = f32::MAX;
            for (ri, &rlab) in recipe_labs.iter().enumerate() {
                // 非线稿像素绝不归入 lineart_rec_idx；Skin/SkinShadow 专属槽不外溢到无关背景或衣物
                if ri == lineart_rec_idx || ri == skin_shadow_rec_idx {
                    continue;
                }
                if ri == skin_rec_idx
                    && (is_cool_white_hair
                        || !in_face_neck
                        || skin_has_non_skin_alt
                        || recipes[ri].is_shared_skin_glaze)
                {
                    continue;
                }
                // 扩展人脸包络与颈部走廊内彻底禁绝 5 灰绿 (364329) 脏块（仅真正高饱和绿发/绿饰除外）
                if in_expanded_face_neck && !is_saturated_green && recipes[ri].base_idx == 5 {
                    continue;
                }
                let is_keep_border_bg = opts.compose.bg_mode == BgMode::Keep
                    && (x <= matting.fg_bbox[0] + 16
                        || x + 16 >= matting.fg_bbox[2]
                        || y <= matting.fg_bbox[1] + 16
                        || y + 16 >= matting.fg_bbox[3]);
                let delta_l_hair = if has_white_hair && !is_keep_border_bg {
                    (white_hair_l_mean - lab[0]).max(0.0)
                } else {
                    0.0
                };
                let d = palette_match_score(
                    lab,
                    rgb,
                    rlab,
                    recipes[ri].base_idx,
                    has_white_hair,
                    lineart_idx,
                    delta_l_hair,
                );
                if d < best_d {
                    best_d = d;
                    best_r = ri;
                }
            }
            best_r as i32
        })
        .collect();

    // 6.2 浅肤色 vs 白发交界防护：当皮肤与白发邻接且同落入象牙白（或存在暗脊/低反差边）时，
    //     放宽交界线检测至原图灰度梯度 grad >= 14 或色相阶跃 |r-b|_skin - |r-b|_hair >= 6，
    //     稳定写入 1.5..2px 连续闭合 lineart_mask 分界线，严防两者坍缩成一片！
    let raw_rgba = matting.canvas_rgba.as_raw();
    let is_skin_r = |r: i32| r == skin_rec_idx as i32 || r == skin_shadow_rec_idx as i32;
    let is_hair_white_r = |r: i32| -> bool {
        if r < 0 {
            return false;
        }
        let ru = r as usize;
        ru == ivory_rec_idx
            || (ru != skin_rec_idx
                && ru != skin_shadow_rec_idx
                && ru != lineart_rec_idx
                && recipes[ru].base_idx == 17)
    };
    let same_ivory_base = recipes[skin_rec_idx].base_idx == recipes[ivory_rec_idx].base_idx;
    let in_any_eye_box = |p_idx: usize| -> bool {
        let px = (p_idx % w) as u32;
        let py = (p_idx / w) as u32;
        face.as_ref()
            .map(|f| {
                [f.left_eye, f.right_eye]
                    .into_iter()
                    .flatten()
                    .any(|[ex0, ey0, ex1, ey1]| px >= ex0 && px < ex1 && py >= ey0 && py < ey1)
            })
            .unwrap_or(false)
    };
    let mut boundary_line_hits: Vec<usize> = Vec::new();
    let px_gray = |p_idx: usize| -> f32 {
        let o = p_idx * 4;
        0.299 * raw_rgba[o] as f32 + 0.587 * raw_rgba[o + 1] as f32 + 0.114 * raw_rgba[o + 2] as f32
    };
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            let r0 = pixel_recipe[idx];
            if !is_skin_r(r0) || in_any_eye_box(idx) {
                continue;
            }
            let o0 = idx * 4;
            let rb_skin = raw_rgba[o0] as i32 - raw_rgba[o0 + 2] as i32;
            let grad0 = (px_gray(idx + 1) - px_gray(idx - 1)).abs()
                .hypot((px_gray(idx + w) - px_gray(idx - w)).abs());
            for nb in [idx - 1, idx + 1, idx - w, idx + w] {
                let rn = pixel_recipe[nb];
                if !is_hair_white_r(rn) || in_any_eye_box(nb) {
                    continue;
                }
                let on = nb * 4;
                let nr_f = raw_rgba[on] as f32;
                let ng_f = raw_rgba[on + 1] as f32;
                let nb_f = raw_rgba[on + 2] as f32;
                let n_lum = 0.299 * nr_f + 0.587 * ng_f + 0.114 * nb_f;
                let n_sat = nr_f.max(ng_f).max(nb_f) - nr_f.min(ng_f).min(nb_f);
                // 仅当非皮肤侧像素真实属于冷白发丝时才写入发肤分界线稿，严禁沿着 face_box/neck_corridor 人工矩形边画框！
                let nb_is_real_cool_white_hair =
                    n_lum >= 224.0 && nb_f >= nr_f - 2.0 && n_sat <= 20.0;
                if !nb_is_real_cool_white_hair {
                    continue;
                }
                let rb_hair = raw_rgba[on] as i32 - raw_rgba[on + 2] as i32;
                let hue_step = (rb_skin - rb_hair).abs();
                let grad_n = if nb % w > 0 && nb % w + 1 < w && nb / w > 0 && nb / w + 1 < h {
                    (px_gray(nb + 1) - px_gray(nb - 1)).abs()
                        .hypot((px_gray(nb + w) - px_gray(nb - w)).abs())
                } else {
                    0.0
                };
                let relaxed_hit = same_ivory_base
                    && (grad0 >= 14.0 || grad_n >= 14.0 || hue_step >= 10);
                if relaxed_hit
                    || thin_ridge_mask[idx] >= 18
                    || thin_ridge_mask[nb] >= 18
                    || lineart_mask[idx] >= 40
                    || lineart_mask[nb] >= 40
                {
                    let l0 = raw_rgba[o0] as u32 + raw_rgba[o0 + 1] as u32 + raw_rgba[o0 + 2] as u32;
                    let ln = raw_rgba[on] as u32 + raw_rgba[on + 1] as u32 + raw_rgba[on + 2] as u32;
                    let darker = if l0 <= ln { idx } else { nb };
                    boundary_line_hits.push(darker);
                    if relaxed_hit {
                        // 写入 1.5..2px 连续分割线，保证不因 4-连通对角断点失效
                        let lighter = if l0 <= ln { nb } else { idx };
                        if (l0 as i32 - ln as i32).abs() <= 45 {
                            boundary_line_hits.push(lighter);
                        }
                    }
                }
            }
        }
    }
    for idx in boundary_line_hits {
        lineart_mask[idx] = lineart_mask[idx].max(168);
        if opts.lineart_style != LineartStyle::None {
            pixel_recipe[idx] = lineart_rec_idx as i32;
        }
    }

    // 6.3a 连通域前“边界双色线性解混 (Edge Unmixing)”：
    //      在确定主体大区后、切分连通域前，对面积 < 60 px 的边界过渡像素（或 5灰绿/18烟灰/0樱粉 1..3px 夹心带），
    //      在 5×5 邻域内检测两大主导内部区域色 C_A, C_B，若原像素 RGB 到线段 C_A C_B 垂直距离 < 22，
    //      直接吸附至较近端点 A 或 B（或暗线稿 lineart_rec_idx），从根源消除抗锯齿异色光环！
    let mut pre_comp_id = vec![-1i32; n];
    let mut pre_comp_area: Vec<usize> = Vec::new();
    {
        let mut q_pre: VecDeque<usize> = VecDeque::with_capacity(1024);
        for i in 0..n {
            let r = pixel_recipe[i];
            if r < 0 || pre_comp_id[i] >= 0 {
                continue;
            }
            let cid = pre_comp_area.len() as i32;
            let mut area = 0usize;
            pre_comp_id[i] = cid;
            q_pre.push_back(i);
            while let Some(c) = q_pre.pop_front() {
                area += 1;
                let cx = c % w;
                let cy = c / w;
                if cx > 0 && pixel_recipe[c - 1] == r && pre_comp_id[c - 1] < 0 {
                    pre_comp_id[c - 1] = cid;
                    q_pre.push_back(c - 1);
                }
                if cx + 1 < w && pixel_recipe[c + 1] == r && pre_comp_id[c + 1] < 0 {
                    pre_comp_id[c + 1] = cid;
                    q_pre.push_back(c + 1);
                }
                if cy > 0 && pixel_recipe[c - w] == r && pre_comp_id[c - w] < 0 {
                    pre_comp_id[c - w] = cid;
                    q_pre.push_back(c - w);
                }
                if cy + 1 < h && pixel_recipe[c + w] == r && pre_comp_id[c + w] < 0 {
                    pre_comp_id[c + w] = cid;
                    q_pre.push_back(c + w);
                }
            }
            pre_comp_area.push(area);
        }
    }

    let unmix_updates: Vec<(usize, i32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut out = Vec::new();
            if y < 2 || y + 2 >= h {
                return out;
            }
            for x in 2..w.saturating_sub(2) {
                let idx = y * w + x;
                let r0 = pixel_recipe[idx];
                if r0 < 0 || lineart_mask[idx] >= 120 {
                    continue;
                }
                let r0u = r0 as usize;
                let b0 = recipes[r0u].base_idx;
                let cid0 = pre_comp_id[idx];
                let comp_sz = if cid0 >= 0 { pre_comp_area[cid0 as usize] } else { 0 };
                let in_face_box = fbox
                    .map(|[fx0, fy0, fx1, fy1]| {
                        (x as u32) >= fx0 && (x as u32) < fx1 && (y as u32) >= fy0 && (y as u32) < fy1
                    })
                    .unwrap_or(false);
                let po_check = idx * 4;
                if in_face_box && (raw_rgba[po_check] as i32 - raw_rgba[po_check + 2] as i32) >= 10 {
                    continue;
                }
                let is_sandwich_color = matches!(b0, 5 | 18) && r0u != lineart_rec_idx;
                if comp_sz >= 24 && !is_sandwich_color {
                    continue;
                }

                // 若为大块纯实色内部（9×9 同配方 > 24）则跳过；保护 1..3px 夹心过渡带与 <24px 边界像素
                if comp_sz >= 24 {
                    let mut same_9x9 = 0usize;
                    let y9_0 = y.saturating_sub(4);
                    let y9_1 = (y + 4).min(h - 1);
                    let x9_0 = x.saturating_sub(4);
                    let x9_1 = (x + 4).min(w - 1);
                    for yy in y9_0..=y9_1 {
                        let row_o = yy * w;
                        for xx in x9_0..=x9_1 {
                            if pixel_recipe[row_o + xx] == r0 {
                                same_9x9 += 1;
                            }
                        }
                    }
                    if same_9x9 > 24 {
                        continue;
                    }
                }

                // 统计 5×5 邻域内的两大主导内部区域色 C_A, C_B
                let mut nbs: [(i32, f32, f32, f32, usize); 8] = [(-1, 0.0, 0.0, 0.0, 0); 8];
                let mut nb_len = 0usize;
                for yy in (y - 2)..=(y + 2) {
                    let row_o = yy * w;
                    for xx in (x - 2)..=(x + 2) {
                        let ni = row_o + xx;
                        let nr = pixel_recipe[ni];
                        if nr < 0 || nr == r0 {
                            continue;
                        }
                        let ncid = pre_comp_id[ni];
                        let narea = if ncid >= 0 { pre_comp_area[ncid as usize] } else { 0 };
                        if narea < 60 && nr as usize != lineart_rec_idx {
                            continue;
                        }
                        let no = ni * 4;
                        let rr = raw_rgba[no] as f32;
                        let gg = raw_rgba[no + 1] as f32;
                        let bb = raw_rgba[no + 2] as f32;
                        if let Some(slot) = nbs[..nb_len].iter_mut().find(|c| c.0 == nr) {
                            slot.1 += rr;
                            slot.2 += gg;
                            slot.3 += bb;
                            slot.4 += 1;
                        } else if nb_len < nbs.len() {
                            nbs[nb_len] = (nr, rr, gg, bb, 1);
                            nb_len += 1;
                        }
                    }
                }
                if nb_len < 2 {
                    continue;
                }
                nbs[..nb_len].sort_by(|a, b| b.4.cmp(&a.4));
                let (rec_a, sra, sga, sba, ca) = nbs[0];
                let (rec_b, srb, sgb, sbb, cb) = nbs[1];
                if ca < 2 || cb < 2 {
                    continue;
                }
                let ca_rgb = [sra / ca as f32, sga / ca as f32, sba / ca as f32];
                let cb_rgb = [srb / cb as f32, sgb / cb as f32, sbb / cb as f32];
                let ab = [cb_rgb[0] - ca_rgb[0], cb_rgb[1] - ca_rgb[1], cb_rgb[2] - ca_rgb[2]];
                let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                if l2 < 25.0 {
                    continue;
                }
                let po = idx * 4;
                let p_rgb = [raw_rgba[po] as f32, raw_rgba[po + 1] as f32, raw_rgba[po + 2] as f32];
                let ap = [p_rgb[0] - ca_rgb[0], p_rgb[1] - ca_rgb[1], p_rgb[2] - ca_rgb[2]];
                let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2).clamp(0.0, 1.0);
                let proj = [
                    ca_rgb[0] + t * ab[0],
                    ca_rgb[1] + t * ab[1],
                    ca_rgb[2] + t * ab[2],
                ];
                let d_perp = ((p_rgb[0] - proj[0]).powi(2)
                    + (p_rgb[1] - proj[1]).powi(2)
                    + (p_rgb[2] - proj[2]).powi(2))
                .sqrt();
                if d_perp < 22.0 {
                    let chosen = if t < 0.5 { rec_a } else { rec_b };
                    let target_r = if chosen as usize == solid_lineart_rec_idx
                        && (lineart_mask[idx] >= 50 || thin_ridge_mask[idx] >= 24)
                    {
                        lineart_rec_idx as i32
                    } else {
                        chosen
                    };
                    out.push((idx, target_r));
                }
            }
            out
        })
        .collect();

    for (idx, nr) in unmix_updates {
        pixel_recipe[idx] = nr;
    }

    // 6.3b 抗锯齿边界去灰投影 (Edge De-fringing)：
    //     在高对比异色交界处宽度 <= 2px、被误量化为 5(灰绿) 或 18(烟灰) 的抗锯齿过渡像素
    //     （局部 9×9 邻域不存在大面积纯灰绿/烟灰实色块时），投影到邻域主簇（亮区或暗线），彻底消除脏灰边！
    let defringe_updates: Vec<(usize, i32)> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let mut out = Vec::new();
            if y < 2 || y + 2 >= h {
                return out;
            }
            for x in 2..w.saturating_sub(2) {
                let idx = y * w + x;
                let r0 = pixel_recipe[idx];
                if r0 < 0 || lineart_mask[idx] >= 120 {
                    continue;
                }
                let r0u = r0 as usize;
                let b0 = recipes[r0u].base_idx;
                if (b0 != 5 && b0 != 18) || r0u == lineart_rec_idx {
                    continue;
                }

                // 检查 9×9 邻域是否真实存在大面积同配方纯实色块
                let mut same_9x9 = 0usize;
                let y9_0 = y.saturating_sub(4);
                let y9_1 = (y + 4).min(h - 1);
                let x9_0 = x.saturating_sub(4);
                let x9_1 = (x + 4).min(w - 1);
                for yy in y9_0..=y9_1 {
                    let row_o = yy * w;
                    for xx in x9_0..=x9_1 {
                        if pixel_recipe[row_o + xx] == r0 {
                            same_9x9 += 1;
                        }
                    }
                }
                if same_9x9 > 24 {
                    continue;
                }

                // 统计 5×5 邻域非灰绿/非烟灰主簇及局部亮度跨度
                let mut same_5x5 = 0usize;
                let mut min_lum = 255.0f32;
                let mut max_lum = 0.0f32;
                let mut cand_counts: [(i32, usize); 8] = [(-1, 0); 8];
                let mut cand_len = 0usize;

                for yy in (y - 2)..=(y + 2) {
                    let row_o = yy * w;
                    for xx in (x - 2)..=(x + 2) {
                        let ni = row_o + xx;
                        let nr = pixel_recipe[ni];
                        if nr == r0 {
                            same_5x5 += 1;
                        }
                        let no = ni * 4;
                        let lum = 0.299 * raw_rgba[no] as f32
                            + 0.587 * raw_rgba[no + 1] as f32
                            + 0.114 * raw_rgba[no + 2] as f32;
                        if lum < min_lum { min_lum = lum; }
                        if lum > max_lum { max_lum = lum; }

                        if nr >= 0 && nr != r0 {
                            let nb_base = recipes[nr as usize].base_idx;
                            if nb_base != 5 && nb_base != 18 {
                                let w_near = if yy.abs_diff(y) <= 1 && xx.abs_diff(x) <= 1 {
                                    3
                                } else {
                                    1
                                };
                                if let Some(slot) = cand_counts[..cand_len].iter_mut().find(|c| c.0 == nr) {
                                    slot.1 += w_near;
                                } else if cand_len < cand_counts.len() {
                                    cand_counts[cand_len] = (nr, w_near);
                                    cand_len += 1;
                                }
                            }
                        }
                    }
                }

                // 仅在真正高对比异色交界（两侧存在 >= 2 种不同非灰主簇且 max_lum - min_lum >= 45）执行去灰投影，
                // 不误伤仅邻接白发的 5(灰绿) 冰蓝发影或单色内的 18(烟灰) 暗褶皱
                if cand_len < 2 || cand_counts[1].1 < 3 || max_lum - min_lum < 45.0 {
                    continue;
                }
                let _ = same_5x5;

                let orig_px = [raw_rgba[idx * 4], raw_rgba[idx * 4 + 1], raw_rgba[idx * 4 + 2]];
                let orig_lab = rgb_to_lab(orig_px);
                let orig_c = orig_lab[1].hypot(orig_lab[2]);
                if b0 == 18 && (22.0..=65.0).contains(&orig_lab[0]) && orig_c < 10.0 && max_lum < 145.0 {
                    continue;
                }
                let mut best_nr = -1i32;
                let mut best_score = f32::NEG_INFINITY;
                for &(nr, cnt) in &cand_counts[..cand_len] {
                    let rlab = recipe_labs[nr as usize];
                    let score = (cnt as f32) * 320.0 - lab_dist_sq(orig_lab, rlab);
                    if score > best_score {
                        best_score = score;
                        best_nr = nr;
                    }
                }
                if best_nr >= 0 {
                    out.push((idx, best_nr));
                }
            }
            out
        })
        .collect();

    for (idx, nr) in defringe_updates {
        pixel_recipe[idx] = nr;
    }

    // 6.5 仅吸收 < 12 px² 且非 lineart_mask 的孤立单像素噪点，彻底撤销破坏折纸尖角与细线的 5×5 众数滤波！
    let mut isolated_fixes: Vec<(usize, i32)> = Vec::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            let r0 = pixel_recipe[idx];
            if r0 < 0
                || r0 as usize == lineart_rec_idx
                || lineart_mask[idx] >= 90
                || thin_ridge_mask[idx] >= 36
            {
                continue;
            }
            let nbs = [
                pixel_recipe[idx - 1],
                pixel_recipe[idx + 1],
                pixel_recipe[idx - w],
                pixel_recipe[idx + w],
            ];
            let same_cnt = nbs.iter().filter(|&&v| v == r0).count();
            if same_cnt == 0 {
                // 孤立单像素噪点：吸收进同语义组最常见有效邻居（严守皮肤 vs 白发隔离！）
                let r0_is_skin = is_skin_r(r0);
                let mut best_nb = r0;
                let mut best_c = 0usize;
                for &nv in &nbs {
                    if nv < 0 || nv as usize == lineart_rec_idx {
                        continue;
                    }
                    if r0_is_skin != is_skin_r(nv) && (is_hair_white_r(nv) || is_hair_white_r(r0)) {
                        continue;
                    }
                    let c = nbs.iter().filter(|&&x| x == nv).count();
                    if c > best_c {
                        best_c = c;
                        best_nb = nv;
                    }
                }
                if best_nb != r0 {
                    isolated_fixes.push((idx, best_nb));
                }
            }
        }
    }
    for (idx, nv) in isolated_fixes {
        pixel_recipe[idx] = nv;
    }

    // 6.6 Keep 模式下吸收背景大连通域内部灰白小字符水印簇（防止水印在 quantized 阶段形成一排烟灰方块）
    if opts.compose.bg_mode == BgMode::Keep {
        let mut vis_qw = vec![false; n];
        let mut q_qw: VecDeque<usize> = VecDeque::with_capacity(256);
        let mut is_small_achrom = vec![false; n];
        struct QwGlyph {
            pts: Vec<usize>,
            bx0: usize,
            by0: usize,
            bx1: usize,
            by1: usize,
            cx: isize,
            cy: isize,
        }
        let mut qw_cands: Vec<QwGlyph> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let start = y * w + x;
                let r0 = pixel_recipe[start];
                if r0 < 0 || vis_qw[start] {
                    continue;
                }
                if let Some([fx0, fy0, fx1, fy1]) = fbox {
                    if (x as u32) + 12 >= fx0
                        && (x as u32) <= fx1 + 12
                        && (y as u32) + 12 >= fy0
                        && (y as u32) <= fy1 + 12
                    {
                        continue;
                    }
                }
                vis_qw[start] = true;
                q_qw.push_back(start);
                let mut pts = Vec::with_capacity(64);
                let mut hits_face = false;
                let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
                let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
                while let Some(c) = q_qw.pop_front() {
                    pts.push(c);
                    let o = c * 4;
                    sr += raw_rgba[o] as u64;
                    sg += raw_rgba[o + 1] as u64;
                    sb += raw_rgba[o + 2] as u64;
                    let cx = c % w;
                    let cy = c / w;
                    if cx < bx0 { bx0 = cx; }
                    if cy < by0 { by0 = cy; }
                    if cx + 1 > bx1 { bx1 = cx + 1; }
                    if cy + 1 > by1 { by1 = cy + 1; }
                    if let Some([fx0, fy0, fx1, fy1]) = fbox {
                        if (cx as u32) + 12 >= fx0
                            && (cx as u32) <= fx1 + 12
                            && (cy as u32) + 12 >= fy0
                            && (cy as u32) <= fy1 + 12
                        {
                            hits_face = true;
                        }
                    }
                    for nb in [
                        if cx > 0 { Some(c - 1) } else { None },
                        if cx + 1 < w { Some(c + 1) } else { None },
                        if cy > 0 { Some(c - w) } else { None },
                        if cy + 1 < h { Some(c + w) } else { None },
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if pixel_recipe[nb] == r0 && !vis_qw[nb] {
                            vis_qw[nb] = true;
                            q_qw.push_back(nb);
                        }
                    }
                }
                let bw_g = bx1.saturating_sub(bx0);
                let bh_g = by1.saturating_sub(by0);
                if !hits_face && pts.len() < 1_900 && bw_g <= 84 && bh_g <= 60 {
                    let cnt = pts.len().max(1) as u64;
                    let mrgb = [(sr / cnt) as u8, (sg / cnt) as u8, (sb / cnt) as u8];
                    let mlab = rgb_to_lab(mrgb);
                    let mc = mlab[1].hypot(mlab[2]);
                    let base_r0 = recipes[r0 as usize].base_idx;
                    let is_achrom_rec = matches!(base_r0, 17 | 18 | 19);
                    if mc < 14.0 || (is_achrom_rec && mc < 24.0) {
                        for &p in &pts {
                            is_small_achrom[p] = true;
                        }
                        qw_cands.push(QwGlyph {
                            pts,
                            bx0,
                            by0,
                            bx1,
                            by1,
                            cx: ((bx0 + bx1) / 2) as isize,
                            cy: ((by0 + by1) / 2) as isize,
                        });
                    }
                }
            }
        }
        let mut rec_area = vec![0usize; recipes.len()];
        for &r in &pixel_recipe {
            if r >= 0 && (r as usize) < rec_area.len() {
                rec_area[r as usize] += 1;
            }
        }
        let mut dom_bg_rec = vec![-1i32; qw_cands.len()];
        for (gi, g) in qw_cands.iter().enumerate() {
            let rx0 = g.bx0.saturating_sub(4);
            let ry0 = g.by0.saturating_sub(4);
            let rx1 = (g.bx1 + 4).min(w);
            let ry1 = (g.by1 + 4).min(h);
            let mut counts: [(i32, usize); 8] = [(-1, 0); 8];
            let mut clen = 0usize;
            let mut ring_tot = 0usize;
            for yy in ry0..ry1 {
                for xx in rx0..rx1 {
                    let idx = yy * w + xx;
                    if is_small_achrom[idx] {
                        continue;
                    }
                    let nr = pixel_recipe[idx];
                    if nr < 0 {
                        continue;
                    }
                    ring_tot += 1;
                    if let Some(s) = counts[..clen].iter_mut().find(|c| c.0 == nr) {
                        s.1 += 1;
                    } else if clen < counts.len() {
                        counts[clen] = (nr, 1);
                        clen += 1;
                    }
                }
            }
            if ring_tot >= 12 {
                if let Some(&(best_r, best_c)) = counts[..clen].iter().max_by_key(|c| c.1) {
                    let is_large_bg_rec = best_r >= 0
                        && (best_r as usize) < rec_area.len()
                        && rec_area[best_r as usize] >= 25_000;
                    let req_pct = if is_large_bg_rec { 45 } else { 80 };
                    if best_c * 100 >= ring_tot * req_pct {
                        dom_bg_rec[gi] = best_r;
                    }
                }
            }
        }
        let mut absorbed_bg = vec![-1i32; qw_cands.len()];
        for (gi, g) in qw_cands.iter().enumerate() {
            let bg_r = dom_bg_rec[gi];
            if bg_r < 0 {
                continue;
            }
            let in_corner = (g.cy < (h * 18 / 100) as isize || g.cy >= (h * 82 / 100) as isize)
                && (g.cx < (w * 40 / 100) as isize || g.cx >= (w * 60 / 100) as isize)
                && g.pts.len() < 1_900;
            let row_siblings = qw_cands
                .iter()
                .enumerate()
                .filter(|&(gj, other)| {
                    gj != gi
                        && dom_bg_rec[gj] == bg_r
                        && (other.cy - g.cy).abs() <= 24
                        && (other.cx - g.cx).abs() <= 260
                        && (other.cx - g.cx).abs() >= 6
                })
                .count();
            if in_corner || row_siblings >= 2 {
                absorbed_bg[gi] = bg_r;
            }
        }
        // 第二遍：同一水平水印行中若有单字恰好擦到能量弧边缘，随同行已确认水印一同吸收
        for (gi, g) in qw_cands.iter().enumerate() {
            if absorbed_bg[gi] >= 0 || g.pts.len() >= 900 {
                continue;
            }
            let mut hit_bg: Option<i32> = None;
            let mut hit_cnt = 0usize;
            for (gj, other) in qw_cands.iter().enumerate() {
                if gj != gi
                    && absorbed_bg[gj] >= 0
                    && (other.cy - g.cy).abs() <= 20
                    && (other.cx - g.cx).abs() <= 160
                {
                    hit_bg = Some(absorbed_bg[gj]);
                    hit_cnt += 1;
                }
            }
            if hit_cnt >= 2 {
                if let Some(bg_r) = hit_bg {
                    absorbed_bg[gi] = bg_r;
                }
            }
        }
        for (gi, g) in qw_cands.iter().enumerate() {
            let bg_r = absorbed_bg[gi];
            if bg_r >= 0 {
                for &p in &g.pts {
                    pixel_recipe[p] = bg_r;
                    lineart_mask[p] = 0;
                    thin_ridge_mask[p] = 0;
                }
            }
        }
    }

    // 7. 连通域切分 + 仅吸收 < 12 px² 且非 lineart_mask 的微噪点（严守皮肤 vs 白发防坍缩！）
    let mut label_map = vec![-1i32; n];
    let mut comp_recipe: Vec<usize> = Vec::new();
    let mut comp_area: Vec<usize> = Vec::new();
    let mut comp_lineart_px: Vec<usize> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(4096);

    for i in 0..n {
        let r = pixel_recipe[i];
        if r < 0 || label_map[i] >= 0 {
            continue;
        }
        let cid = comp_recipe.len() as i32;
        comp_recipe.push(r as usize);
        let mut area = 0usize;
        let mut la_px = 0usize;
        label_map[i] = cid;
        queue.push_back(i);
        while let Some(curr) = queue.pop_front() {
            area += 1;
            if lineart_mask[curr] >= 90 || thin_ridge_mask[curr] >= 45 {
                la_px += 1;
            }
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
        comp_lineart_px.push(la_px);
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
            let is_la_comp = comp_recipe[cu] == lineart_rec_idx
                || comp_lineart_px[cu] * 2 >= comp_area[cu].max(1);
            if is_la_comp || comp_area[cu] >= 12 {
                continue;
            }
            let cu_is_skin = comp_recipe[cu] == skin_rec_idx || comp_recipe[cu] == skin_shadow_rec_idx;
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
                if nc >= 0 && nc != c && comp_area[nc as usize] >= 12 {
                    let ncu = nc as usize;
                    let nc_is_skin = comp_recipe[ncu] == skin_rec_idx || comp_recipe[ncu] == skin_shadow_rec_idx;
                    let nc_is_hair = comp_recipe[ncu] == ivory_rec_idx;
                    // 严禁把 Skin/SkinShadow 与 HairBase 合并
                    if (cu_is_skin && nc_is_hair) || (comp_recipe[cu] == ivory_rec_idx && nc_is_skin) {
                        continue;
                    }
                    *small_neighbors
                        .entry(cu)
                        .or_default()
                        .entry(ncu)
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
        let is_la_root = comp_recipe[root] == lineart_rec_idx
            || comp_lineart_px[root] * 2 >= comp_area[root].max(1);
        let min_area = if is_la_root { 4 } else { 12 };
        if comp_area[root] < min_area {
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

    let angularities: Vec<f32> = (0..n_regions)
        .into_par_iter()
        .map(|r| compute_region_angularity(&label_map, r as i32, bboxes[r], areas[r]))
        .collect();

    // 统计 1..3px 边界残余过渡碎片特征：内部像素数与贴靠的大区域邻居数
    let mut interior_px = vec![0usize; n_regions];
    let mut large_nb_ids: Vec<[i32; 4]> = vec![[-1; 4]; n_regions];
    let mut large_nb_len = vec![0usize; n_regions];
    for y in 1..h.saturating_sub(1) {
        let row_o = y * w;
        for x in 1..w.saturating_sub(1) {
            let idx = row_o + x;
            let rid = label_map[idx];
            if rid < 0 {
                continue;
            }
            let ru = rid as usize;
            if areas[ru] >= 80 {
                continue;
            }
            let nbs = [
                label_map[idx - 1],
                label_map[idx + 1],
                label_map[idx - w],
                label_map[idx + w],
            ];
            let mut all_same = true;
            for &nr in &nbs {
                if nr != rid {
                    all_same = false;
                    if nr >= 0 && areas[nr as usize] >= 80 {
                        let len = large_nb_len[ru];
                        if !large_nb_ids[ru][..len].contains(&nr) && len < 4 {
                            large_nb_ids[ru][len] = nr;
                            large_nb_len[ru] = len + 1;
                        }
                    }
                }
            }
            if all_same {
                interior_px[ru] += 1;
            }
        }
    }

    let mut regions: Vec<CelRegion> = Vec::with_capacity(n_regions);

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
        let is_lineart = opts.lineart_style != LineartStyle::None
            && rec_idx == lineart_rec_idx
            && la_counts[r] * 100 >= area * 50
            && area < 28_000;

        let slot = if rec_idx == skin_rec_idx {
            ColorSlot::Skin
        } else if rec_idx == skin_shadow_rec_idx {
            ColorSlot::SkinShadow
        } else if rec_idx == ivory_rec_idx {
            let rcx = 0.5 * (bb[0] + bb[2]) as f32;
            let rcy = 0.5 * (bb[1] + bb[3]) as f32;
            let bw_r = bb[2].saturating_sub(bb[0]);
            let bh_r = bb[3].saturating_sub(bb[1]);
            let in_eye = face
                .as_ref()
                .map(|f| {
                    [f.left_eye, f.right_eye].into_iter().flatten().any(|eb| {
                        let ew = eb[2].saturating_sub(eb[0]).max(1);
                        let eh = eb[3].saturating_sub(eb[1]).max(1);
                        rcx >= eb[0] as f32
                            && rcx <= eb[2] as f32
                            && rcy >= eb[1] as f32
                            && rcy <= eb[3] as f32
                            && bw_r <= (ew as f32 * 1.15) as u32
                            && bh_r <= (eh as f32 * 1.15) as u32
                    })
                })
                .unwrap_or(false);
            if in_eye {
                ColorSlot::Eyes
            } else {
                ColorSlot::HairBase
            }
        } else {
            classify_region_slot(
                avg_rgb,
                bb,
                is_lineart,
                rec.is_shared_skin_glaze,
                face.as_ref(),
                matting.fg_bbox,
            )
        };

        let bw_reg = bb[2].saturating_sub(bb[0]);
        let bh_reg = bb[3].saturating_sub(bb[1]);
        let is_thin_strip = bw_reg <= 3
            || bh_reg <= 3
            || ((area as f32) / (bw_reg.max(bh_reg).max(1) as f32) <= 3.2
                && interior_px[r] * 3 <= area);
        let is_boundary = !is_lineart
            && !matches!(slot, ColorSlot::Eyes | ColorSlot::Highlight)
            && area < 80
            && is_thin_strip
            && large_nb_len[r] >= 2;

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
            angularity: angularities[r],
            is_bg_band: false,
            is_boundary,
        });
    }

    // Keep 模式下多层次背景带识别：贴边大背景、横向/纵向渐变或彩虹条带（含 Fit 留白内接条带）、外围背景弧环与射线
    if opts.compose.bg_mode == BgMode::Keep && !regions.is_empty() {
        let mut is_large_bg = vec![false; n_regions];
        for (r, reg) in regions.iter().enumerate() {
            if reg.is_lineart || reg.slot == ColorSlot::Eyes {
                continue;
            }
            let bb = reg.bbox;
            let touch_l = bb[0] <= matting.fg_bbox[0] + 4;
            let touch_r = bb[2] + 4 >= matting.fg_bbox[2];
            let touch_t = bb[1] <= matting.fg_bbox[1] + 4;
            let touch_b = bb[3] + 4 >= matting.fg_bbox[3];
            let touches_edges = (touch_l as u8) + (touch_r as u8) + (touch_t as u8) + (touch_b as u8);
            let bw_r = bb[2].saturating_sub(bb[0]).max(1) as f64;
            let bh_r = bb[3].saturating_sub(bb[1]).max(1) as f64;
            let bbox_fill = reg.area as f64 / (bw_r * bh_r);
            let encloses_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| bb[0] <= fx0 && bb[1] <= fy0 && bb[2] >= fx1 && bb[3] >= fy1)
                .unwrap_or(false);
            // 贴边大背景（>= 120k px 且 >= 2 边触框且非空心细环）即使外框囊括人脸也属 L0 背景；
            // 60k..120k 区域仅在不囊括人脸时判为局部背景块
            if reg.area >= 120_000 && touches_edges >= 2 && bbox_fill >= 0.38 {
                is_large_bg[r] = true;
            } else if reg.area >= 60_000 && touches_edges >= 2 && !encloses_face {
                is_large_bg[r] = true;
            }
        }

        let mut reg_perim = vec![0usize; n_regions];
        let mut adj_large_bg = vec![0usize; n_regions];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let r = label_map[idx];
                if r < 0 {
                    continue;
                }
                let ru = r as usize;
                let mut edge = false;
                for nb_opt in [
                    if x + 1 < w { Some(idx + 1) } else { None },
                    if y + 1 < h { Some(idx + w) } else { None },
                    if x > 0 { Some(idx - 1) } else { None },
                    if y > 0 { Some(idx - w) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    let nr = label_map[nb_opt];
                    if nr != r {
                        edge = true;
                        if nr >= 0 && is_large_bg[nr as usize] {
                            adj_large_bg[ru] += 1;
                        }
                    }
                }
                if edge {
                    reg_perim[ru] += 1;
                }
            }
        }

        for (r, reg) in regions.iter_mut().enumerate() {
            if is_large_bg[r] {
                reg.is_bg_band = true;
                reg.slot = ColorSlot::Background;
                continue;
            }
            if reg.is_lineart || reg.slot == ColorSlot::Skin || reg.slot == ColorSlot::Eyes {
                continue;
            }
            let bb = reg.bbox;
            let bw_r = bb[2].saturating_sub(bb[0]);
            let bh_r = bb[3].saturating_sub(bb[1]);
            let touch_l = bb[0] <= matting.fg_bbox[0] + 4;
            let touch_r = bb[2] + 4 >= matting.fg_bbox[2];
            let touch_t = bb[1] <= matting.fg_bbox[1] + 4;
            let touch_b = bb[3] + 4 >= matting.fg_bbox[3];
            let touches_edges = (touch_l as u8) + (touch_r as u8) + (touch_t as u8) + (touch_b as u8);
            let touches_outer_or_bg =
                touches_edges >= 1 || adj_large_bg[r] * 100 >= reg_perim[r].max(1) * 16;
            let encloses_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| bb[0] <= fx0 && bb[1] <= fy0 && bb[2] >= fx1 && bb[3] >= fy1)
                .unwrap_or(false);
            let bbox_fill = reg.area as f64 / (bw_r.max(1) as f64 * bh_r.max(1) as f64);

            let is_stripe_band = !encloses_face
                && touches_outer_or_bg
                && ((touch_l && touch_r && bh_r <= CANVAS_H / 2)
                    || (touch_t && touch_b && bw_r <= CANVAS_W / 2)
                    || ((bw_r >= CANVAS_W * 45 / 100 || bh_r >= CANVAS_H * 45 / 100)
                        && bbox_fill >= 0.40
                        && reg.area >= 20_000));
            let outside_face_bbox = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    bb[2] <= fx0 || bb[0] >= fx1 || bb[3] <= fy0 || bb[1] >= fy1
                })
                .unwrap_or(true);
            let center_outside_face = fbox
                .map(|[fx0, fy0, fx1, fy1]| {
                    let cx_r = (bb[0] + bb[2]) / 2;
                    let cy_r = (bb[1] + bb[3]) / 2;
                    cx_r < fx0 || cx_r >= fx1 || cy_r < fy0 || cy_r >= fy1
                })
                .unwrap_or(true);
            let near_outer_ring = !encloses_face
                && touches_edges >= 1
                && bbox_fill <= 0.45
                && reg.area >= 1_200
                && outside_face_bbox;
            let interior_curved_band = opts.compose.bg_mode == BgMode::Keep
                && !encloses_face
                && center_outside_face
                && bbox_fill <= 0.36
                && reg.area >= 300
                && reg.area <= 22_000
                && reg.angularity < 0.42
                && (touches_outer_or_bg || !matches!(reg.slot, ColorSlot::HairBase | ColorSlot::HairShadow));

            if is_large_bg[r] || is_stripe_band || near_outer_ring || interior_curved_band {
                reg.is_bg_band = true;
                reg.slot = ColorSlot::Background;
            }
        }
    }

    // 二次收紧 ColorSlot::Skin / SkinShadow 空间约束，防止任何跨框或无脸大色块被误标为皮肤
    for reg in &mut regions {
        if !matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
            continue;
        }
        if reg.is_bg_band || reg.area > (n * 38) / 100 {
            reg.slot = if reg.is_bg_band {
                ColorSlot::Background
            } else {
                ColorSlot::OutfitMain
            };
            continue;
        }
        if let Some([fx0, fy0, fx1, fy1]) = fbox {
            let fw = fx1.saturating_sub(fx0).max(1) as f32;
            let fh = fy1.saturating_sub(fy0).max(1) as f32;
            let ex0 = fx0 as f32 - fw * 0.35;
            let ey0 = fy0 as f32 - fh * 0.12;
            let ex1 = fx1 as f32 + fw * 0.35;
            let ey1 = fy1 as f32 + fh * 0.88;
            let rcx = 0.5 * (reg.bbox[0] + reg.bbox[2]) as f32;
            let rcy = 0.5 * (reg.bbox[1] + reg.bbox[3]) as f32;
            let bw_r = reg.bbox[2].saturating_sub(reg.bbox[0]) as f32;
            let bh_r = reg.bbox[3].saturating_sub(reg.bbox[1]) as f32;
            let in_env = rcx >= ex0 && rcx <= ex1 && rcy >= ey0 && rcy <= ey1;
            if !in_env || bw_r > fw * 2.2 || bh_r > fh * 2.4 {
                let lum = 0.299 * reg.avg_rgb[0] as f32
                    + 0.587 * reg.avg_rgb[1] as f32
                    + 0.114 * reg.avg_rgb[2] as f32;
                let sat = reg.avg_rgb[0].max(reg.avg_rgb[1]).max(reg.avg_rgb[2]) as f32
                    - reg.avg_rgb[0].min(reg.avg_rgb[1]).min(reg.avg_rgb[2]) as f32;
                reg.slot = if lum >= 224.0 && sat <= 26.0 {
                    ColorSlot::HairBase
                } else {
                    ColorSlot::OutfitMain
                };
            }
        } else if reg.area > 35_000 {
            reg.slot = ColorSlot::OutfitMain;
        }
    }

    let mut slot_stats: HashMap<ColorSlot, (usize, [u64; 3], i32)> = HashMap::new();
    for reg in &regions {
        let rec = &recipes[reg.recipe_idx];
        let pid = PALETTE_IDS[rec.base_idx];
        let e = slot_stats.entry(reg.slot.clone()).or_insert((0, [0; 3], pid));
        if reg.area > e.0 / 3 || e.0 == 0 {
            e.2 = pid;
        }
        e.0 += reg.area;
        e.1[0] += reg.avg_rgb[0] as u64 * reg.area as u64;
        e.1[1] += reg.avg_rgb[1] as u64 * reg.area as u64;
        e.1[2] += reg.avg_rgb[2] as u64 * reg.area as u64;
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

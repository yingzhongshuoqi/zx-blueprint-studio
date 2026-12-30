//! 《诛仙绘境》全链路画师求解管线（`ArtisanEngine`）：
//! 架构铁律（彻底消灭脏感与补丁被）：
//! 1. **拟合洁净 `CelDraft` 规范色稿**（仅在五官眼/嘴区保留原图高精细节与清晰 `lineart_mask` 锐利暗线），
//!    绝不追着 JPEG 噪点与微弱渐变胡乱贴补丁！
//! 2. **100% 不透明主干铺面（`Transparency = 100`）+ 唯一规范色板（6~10 色）**：
//!    默认模式下所有结构主干贴纸强制 `Transparency = 100` 且仅允许使用本图规范色，同色拼缝 100% 隐形！
//! 3. **共享非重叠罩色层（`glaze.rs`）**：肤色、皇家蓝衣帽、冰蓝发影采用整区统一不透明底 + 顶层互不重叠共享罩层。
//! 4. **锋利清晰线条专精**：Offset-Silhouette Carving 垫底切线 + 高分辨率 `lineart_mask` 成对同色负空间裁切细线！
//! 5. **跨显卡 `wgpu` DX12/Vulkan LIVE-SDF 联合贴边 + 精确语义 `color_slot` 归属 + V1 Codec 校验**。

use crate::glaze::{insert_shared_canonical_glazes, insert_shared_skin_glaze};
use crate::vector_decomp::{
    build_face_base_and_shadow_layers, decompose_cel_draft, extract_native_hearts,
    extract_smooth_poster_bg_and_ornaments, fit_smooth_ellipse_die_cut_border_colored,
    seed_smooth_band_regions,
};
use crate::wgpu_sdf::{enumerate_gpu_devices, GpuDeviceInfo, SdfAccelerator, CB, CG, CR};
use anyhow::Result;
use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use zx_core::codec::{encode_v1, verify_v1, BlueprintDoc};
use zx_core::palette::{
    build_die_cut_border_stickers, clamp_sticker, paster_id_to_index, shape_verts,
    BlueprintProject, ColorSlot, DieCutBorderKind, SemanticGroup, SemanticLayerMeta, Sticker,
    CANVAS_H, CANVAS_W, MAX_LAYERS, PALETTE_IDS, PALETTE_RGB, SHAPE_ELLIPSE, SHAPE_HEART,
    SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_core::templates::{build_template, TemplateConfig, TemplateKind};
use zx_vision::{
    compile_cel_draft as vision_compile_cel_draft, generate_face_vectors, plan_depth_order,
    ArtisanSticker, BgMode, CelDraft, DraftOptions, LineartStyle, SolverMode,
};

const CLEAN_SHAPES: [i32; 6] = [
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    SHAPE_ELLIPSE,
    SHAPE_HEXAGON,
    SHAPE_TRAPEZOID,
    SHAPE_PARALLELOGRAM,
];

/// 三档画师预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    /// 极简爽图（≤150 层）
    Lean,
    /// 客单精炼（180..=280 层，默认推荐）
    Artisan,
    /// 满配精雕（≤380 层）
    Master,
}

impl Default for QualityPreset {
    fn default() -> Self {
        Self::Artisan
    }
}

impl QualityPreset {
    pub fn target_cap(self) -> usize {
        match self {
            Self::Lean => 148,
            Self::Artisan => 272,
            Self::Master => 376,
        }
    }

    pub fn refine_rounds(self) -> usize {
        match self {
            Self::Lean => 4,
            Self::Artisan => 6,
            Self::Master => 8,
        }
    }
}

/// 求解配置选项（保持严格向后兼容）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveOptions {
    #[serde(default)]
    pub preset: QualityPreset,
    #[serde(default)]
    pub solver_mode: SolverMode,
    #[serde(default)]
    pub die_cut_border: DieCutBorderKind,
    #[serde(default)]
    pub die_cut_accent_paster_id: Option<i32>,
    #[serde(default = "default_outline_width")]
    pub outline_width: f32,
    #[serde(default = "default_max_layers")]
    pub max_layers: usize,
    #[serde(default = "default_template_kind")]
    pub template_kind: TemplateKind,
    #[serde(default)]
    pub template_cfg: TemplateConfig,
    #[serde(default)]
    pub cpu_only: bool,
    #[serde(default)]
    pub soft_gradient: bool,
    #[serde(default)]
    pub lineart_style: LineartStyle,
    #[serde(default = "default_skin_alpha")]
    pub skin_pink_alpha: i32,
    #[serde(default)]
    pub project_name: String,
    #[serde(default)]
    pub sdf_rounds_override: Option<usize>,
}

fn default_max_layers() -> usize {
    MAX_LAYERS
}
fn default_template_kind() -> TemplateKind {
    TemplateKind::Transparent
}
fn default_skin_alpha() -> i32 {
    28
}
fn default_outline_width() -> f32 {
    3.5
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            preset: QualityPreset::Artisan,
            solver_mode: SolverMode::SmoothVector,
            die_cut_border: DieCutBorderKind::None,
            die_cut_accent_paster_id: None,
            outline_width: 3.5,
            max_layers: MAX_LAYERS,
            template_kind: TemplateKind::Transparent,
            template_cfg: TemplateConfig::default(),
            cpu_only: false,
            soft_gradient: false,
            lineart_style: LineartStyle::Auto,
            skin_pink_alpha: 28,
            project_name: "诛仙绘境作品".to_string(),
            sdf_rounds_override: None,
        }
    }
}

/// 实时进度事件（用于 CLI 日志与桌面端 SSE 推送）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveProgress {
    pub stage: String,
    pub stage_name: String,
    pub percent: f32,
    pub layers: usize,
    pub max_layers: usize,
    pub psnr: f64,
    pub backend: String,
    pub message: String,
}

// =============================================================================
// 4D 统一双底 Porter-Duff 渲染、极净规范色板与解析求解核心
// =============================================================================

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

struct UndoRec {
    spans: Vec<Span>,
    saved: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Copy)]
struct MixPair {
    c1: usize,
    a1: i32,
    c2: usize,
    a2: i32,
    eff_a: f64,
    peff: [f64; 3],
    peff2: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rng64(u64);

impl Rng64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn span_subtract(a: &[Span], b: &[Span], out: &mut Vec<Span>) {
    out.clear();
    let mut ia = 0usize;
    let mut ib = 0usize;
    while ia < a.len() {
        let y = a[ia].y;
        while ib < b.len() && b[ib].y < y {
            ib += 1;
        }
        let mut jb = ib;
        while jb < b.len() && b[jb].y == y {
            jb += 1;
        }
        while ia < a.len() && a[ia].y == y {
            let mut cur_l = a[ia].l;
            let cur_r = a[ia].r;
            for sp_b in &b[ib..jb] {
                if cur_l >= cur_r {
                    break;
                }
                if sp_b.r <= cur_l {
                    continue;
                }
                if sp_b.l >= cur_r {
                    break;
                }
                if sp_b.l > cur_l {
                    out.push(Span { y, l: cur_l, r: sp_b.l });
                }
                cur_l = cur_l.max(sp_b.r);
            }
            if cur_l < cur_r {
                out.push(Span { y, l: cur_l, r: cur_r });
            }
            ia += 1;
        }
        ib = jb;
    }
}

struct OptCanvas {
    w: usize,
    h: usize,
    scale: f64,
    transparent_mode: bool,
    soft_gradient: bool,
    lambda_alpha: f32,
    db_rgb: [f32; 3],
    init_px: [f32; 4],
    target: Vec<[f32; 4]>,
    weight: Vec<f32>,
    fg_mask: Vec<u8>,
    lineart_mask: Vec<u8>,
    thin_ridge: Vec<u8>,
    smooth_zone: Vec<u8>,
    face_box: Option<[u32; 4]>,
    eye_boxes: Vec<[u32; 4]>,
    mouth_box: Option<[u32; 4]>,
    pal_p: [[f32; 3]; 20],
    pal_p2: [f32; 20],
    /// 仅允许 `CelDraft` 中真实存在的 100% 不透明规范实色（绝不把仅用于罩色的樱粉/碧青放进不透明色板！）
    canonical_opaque_allowed: [bool; 20],
    /// 全图极净离散规范色卡 `(pal_idx, transparency)`（6~10 组：实色为 100%，发影等为唯一规范低透明度！）
    canonical_swatches: Vec<(usize, i32)>,
    /// 眼眶专属高光瞳色色卡（仅在 `eye_boxes` 内生效，绝不污染头发与衣帽！）
    eye_swatches: Vec<(usize, i32)>,
    /// 嘴部专属微线色卡（仅在 `mouth_box` 内生效，支持暖褐细笑弧与柔和粉唇！）
    mouth_swatches: Vec<(usize, i32)>,
    /// 仅保留来自 `CelDraft.recipes` 的极净规范双层混色配方（≤5 组，绝不放任 70 组杂乱混色！）
    mix_pairs: Vec<MixPair>,
}

impl OptCanvas {
    fn from_draft(
        draft: &CelDraft,
        w: usize,
        h: usize,
        transparent_mode: bool,
        soft_gradient: bool,
        base_bg_stickers: &[Sticker],
        clip_safe_box: Option<[f64; 4]>,
    ) -> Self {
        let scale = w as f64 / CANVAS_W as f64;
        let n = w * h;
        let mut pal_p = [[0.0f32; 3]; 20];
        let mut pal_p2 = [0.0f32; 20];
        for i in 0..20 {
            pal_p[i] = [
                PALETTE_RGB[i][0] as f32 * CR,
                PALETTE_RGB[i][1] as f32 * CG,
                PALETTE_RGB[i][2] as f32 * CB,
            ];
            pal_p2[i] =
                pal_p[i][0] * pal_p[i][0] + pal_p[i][1] * pal_p[i][1] + pal_p[i][2] * pal_p[i][2];
        }

        // 1. 严格区分「100% 不透明实色」与「专属低透明规范色卡（如冰蓝发影）」，
        //    绝对禁止把仅用于低透明罩色的樱粉/碧青/眼瞳亮青泄漏到全图 100% 不透明色板！
        let mut canonical_opaque_allowed = [false; 20];
        let mut canonical_swatches: Vec<(usize, i32)> = Vec::with_capacity(14);
        let mut mix_pairs: Vec<MixPair> = Vec::with_capacity(12);
        let push_swatch = |list: &mut Vec<(usize, i32)>, ci: usize, a: i32| {
            if ci < 20 && !list.iter().any(|&(c, al)| c == ci && al == a) {
                list.push((ci, a));
            }
        };
        let mut add_mp = |c1: usize, a1: i32, c2: usize, a2: i32| {
            if c1 == c2 || c1 >= 20 || c2 >= 20 {
                return;
            }
            if mix_pairs
                .iter()
                .any(|m| m.c1 == c1 && m.a1 == a1 && m.c2 == c2 && m.a2 == a2)
            {
                return;
            }
            let fa1 = a1 as f64 * 0.01;
            let fa2 = a2 as f64 * 0.01;
            let eff_a = 1.0 - (1.0 - fa1) * (1.0 - fa2);
            if eff_a < 1e-4 {
                return;
            }
            let w1 = fa1 * (1.0 - fa2) / eff_a;
            let w2 = fa2 / eff_a;
            let peff = [
                pal_p[c1][0] as f64 * w1 + pal_p[c2][0] as f64 * w2,
                pal_p[c1][1] as f64 * w1 + pal_p[c2][1] as f64 * w2,
                pal_p[c1][2] as f64 * w1 + pal_p[c2][2] as f64 * w2,
            ];
            let peff2 = peff[0] * peff[0] + peff[1] * peff[1] + peff[2] * peff[2];
            mix_pairs.push(MixPair { c1, a1, c2, a2, eff_a, peff, peff2 });
        };

        // 统计脸部以外是否存在真实樱粉主体与鲜红/玫红主体：
        // - 樱粉占比 < 1.8% 时不入全图不透明色板（防止腮红/粉唇污染脸颊与衣袖）；
        // - 鲜红/玫红(1/2/3) 仅存于红瞳内（脸外占比 < 0.8%）时不入全图色板，彻底杜绝白发刘海/脖颈出现红条与洋红条！
        let mut fg_area_tot = 0usize;
        let mut pink_outside_face = 0usize;
        let mut red_outside_face = 0usize;
        let fbox_opt = draft.face.as_ref().map(|f| f.face_box);
        for reg in &draft.regions {
            if reg.is_lineart {
                continue;
            }
            fg_area_tot += reg.area;
            let rec = &draft.recipes[reg.recipe_idx];
            let in_face = fbox_opt
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            if !in_face && rec.glaze_idx.is_none() {
                if rec.base_idx == 0 {
                    pink_outside_face += reg.area;
                } else if matches!(rec.base_idx, 1 | 2 | 3) {
                    red_outside_face += reg.area;
                }
            }
        }
        let allow_global_opaque_pink = fg_area_tot > 0 && pink_outside_face * 1000 >= fg_area_tot * 18;
        let allow_global_opaque_red = fg_area_tot > 0 && red_outside_face * 1000 >= fg_area_tot * 8;
        let global_base_ok = |idx: usize| -> bool {
            if idx == 0 {
                allow_global_opaque_pink
            } else if matches!(idx, 1 | 2 | 3) {
                allow_global_opaque_red
            } else {
                true
            }
        };

        for r in &draft.recipes {
            if r.glaze_idx.is_none() {
                if r.base_idx < 20 && global_base_ok(r.base_idx) {
                    canonical_opaque_allowed[r.base_idx] = true;
                    push_swatch(&mut canonical_swatches, r.base_idx, 100);
                }
            } else if let Some(g) = r.glaze_idx {
                if r.base_idx < 20 && g < 20 {
                    if global_base_ok(r.base_idx) {
                        canonical_opaque_allowed[r.base_idx] = true;
                        push_swatch(&mut canonical_swatches, r.base_idx, 100);
                    }
                    // 仅允许纯白底非肤色冷影（如冰蓝发影 17@100 + 11@28%）进入原子双层 mix_pairs！
                    if !r.is_shared_skin_glaze && r.base_idx == 17 && global_base_ok(g) {
                        add_mp(r.base_idx, 100, g, r.glaze_alpha);
                    }
                }
            }
        }
        // 始终保留象牙白与主线稿色（100% 不透明）
        canonical_opaque_allowed[17] = true;
        push_swatch(&mut canonical_swatches, 17, 100);
        if let Some(li) = paster_id_to_index(draft.lineart_paster_id) {
            canonical_opaque_allowed[li] = true;
            push_swatch(&mut canonical_swatches, li, 100);
        }

        // 眼眶专属瞳色色卡（仅扫描真正瞳孔/高饱和虹膜像素，严禁硬编码藏蓝污染红瞳角色，也严禁误吸眼周肤色！）
        let mut eye_swatches = canonical_swatches.clone();
        push_swatch(&mut eye_swatches, 19, 100);
        push_swatch(&mut eye_swatches, 17, 100);
        let mut eye_boxes: Vec<[u32; 4]> = Vec::new();
        let mut mouth_box: Option<[u32; 4]> = None;
        if let Some(face) = &draft.face {
            let raw_orig = draft.canvas_rgba.as_raw();
            let mut iris_counts = [0usize; 20];
            for eb in [face.left_eye, face.right_eye].into_iter().flatten() {
                eye_boxes.push(eb);
                for y in (eb[1]..eb[3]).step_by(2) {
                    for x in (eb[0]..eb[2]).step_by(2) {
                        let o = ((y * CANVAS_W + x) * 4) as usize;
                        let r = raw_orig[o] as f32;
                        let g = raw_orig[o + 1] as f32;
                        let b = raw_orig[o + 2] as f32;
                        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                        let sat = r.max(g).max(b) - r.min(g).min(b);
                        // 严防浅冰蓝发影(lum >= 165)被误吸为 100% 碧青亮瞳！仅采真正中高饱和暗虹膜像素
                        if sat < 52.0 || lum >= 165.0 {
                            continue;
                        }
                        let ci = zx_core::palette::find_nearest_palette_idx([
                            raw_orig[o],
                            raw_orig[o + 1],
                            raw_orig[o + 2],
                        ]);
                        if !matches!(ci, 0 | 5 | 6 | 7 | 8 | 9 | 12 | 13 | 14 | 18) {
                            iris_counts[ci] += 1;
                        }
                    }
                }
            }
            for (ci, &cnt) in iris_counts.iter().enumerate() {
                if cnt >= 18 {
                    push_swatch(&mut eye_swatches, ci, 100);
                    push_swatch(&mut eye_swatches, ci, 72);
                }
            }
            mouth_box = face.mouth_box;
        }

        // 嘴部专属色卡（仅在 mouth_box 生效：栗褐细微笑弧；仅当原图嘴部确有粉唇填充时才放行樱粉！）
        let mut mouth_swatches = canonical_swatches.clone();
        push_swatch(&mut mouth_swatches, 4, 75);
        push_swatch(&mut mouth_swatches, 4, 100);
        if let Some(li) = paster_id_to_index(draft.lineart_paster_id) {
            push_swatch(&mut mouth_swatches, li, 75);
        }
        if let Some(mb) = mouth_box {
            let raw_orig = draft.canvas_rgba.as_raw();
            let mut pink_lip_cnt = 0usize;
            for y in mb[1]..mb[3] {
                for x in mb[0]..mb[2] {
                    let o = ((y * CANVAS_W + x) * 4) as usize;
                    let r = raw_orig[o] as i32;
                    let g = raw_orig[o + 1] as i32;
                    let b = raw_orig[o + 2] as i32;
                    if r >= 188 && r - g >= 28 && r - b >= 14 {
                        pink_lip_cnt += 1;
                    }
                }
            }
            if pink_lip_cnt >= 16 {
                push_swatch(&mut mouth_swatches, 0, 55);
                push_swatch(&mut mouth_swatches, 0, 82);
            }
        }

        let lambda_alpha = if transparent_mode { 165.0f32 } else { 0.0f32 };
        let light = [255.0f32, 255.0, 255.0];
        let dark = [28.0f32, 34.0, 46.0];
        let bm = [
            0.5 * (light[0] + dark[0]) * CR,
            0.5 * (light[1] + dark[1]) * CG,
            0.5 * (light[2] + dark[2]) * CB,
        ];
        let db_rgb = [
            0.5 * (light[0] - dark[0]),
            0.5 * (light[1] - dark[1]),
            0.5 * (light[2] - dark[2]),
        ];

        let init_px = if transparent_mode {
            [bm[0], bm[1], bm[2], lambda_alpha]
        } else {
            let mut cur = [
                draft.bg_rgb[0] as f32 * CR,
                draft.bg_rgb[1] as f32 * CG,
                draft.bg_rgb[2] as f32 * CB,
            ];
            if let Some(first) = base_bg_stickers.first() {
                if let Some(ci) = paster_id_to_index(first.paster_id) {
                    cur = pal_p[ci];
                }
            }
            [cur[0], cur[1], cur[2], 0.0]
        };

        let mut target = vec![[0.0f32; 4]; n];
        let mut weight = vec![1.0f32; n];
        let mut fg_mask = vec![255u8; n];
        let mut lineart_mask = vec![0u8; n];
        let mut thin_ridge = vec![0u8; n];
        let mut smooth_zone = vec![0u8; n];

        let inv_s = 1.0 / scale;
        let full_w = CANVAS_W as usize;
        // 核心升级：默认直接拟合极净统一的 `draft.cel_preview_rgba`（绝不拟合带噪点/渐变的原图！）；
        // 仅在眼睛/嘴部精密区域保留原始高对比细节（让双眸高光与 2px 微笑保持灵动传神！）
        let raw_cel = draft.cel_preview_rgba.as_raw();
        let raw_orig = draft.canvas_rgba.as_raw();
        let protect_template_bg = !transparent_mode && draft.bg_mode != BgMode::Keep;

        for y in 0..h {
            let fy = ((y as f64 + 0.5) * inv_s).floor().min((CANVAS_H - 1) as f64) as usize;
            for x in 0..w {
                let fx = ((x as f64 + 0.5) * inv_s).floor().min((CANVAS_W - 1) as f64) as usize;
                let fi = fy * full_w + fx;
                let i = y * w + x;
                let o = fi * 4;

                let mut m_val = draft.fg_mask[fi];
                if let Some([sx0, sy0, sx1, sy1]) = clip_safe_box {
                    if (fx as f64) < sx0 || (fx as f64) >= sx1 || (fy as f64) < sy0 || (fy as f64) >= sy1 {
                        m_val = 0;
                    }
                }
                fg_mask[i] = m_val;
                lineart_mask[i] = draft.lineart_mask[fi];
                thin_ridge[i] = draft.thin_ridge_mask[fi];
                smooth_zone[i] = draft.smooth_zone_mask[fi];

                // 仅在眼睛/嘴巴精确框内或 soft_gradient=true 时混用原始清晰细节，其余 100% 锁定洁净 CelDraft！
                let mut in_eye_or_mouth = false;
                if let Some(face) = &draft.face {
                    for eb in [face.left_eye, face.right_eye].into_iter().flatten() {
                        if (fx as u32) >= eb[0] && (fx as u32) < eb[2] && (fy as u32) >= eb[1] && (fy as u32) < eb[3] {
                            in_eye_or_mouth = true;
                        }
                    }
                    if let Some(mb) = face.mouth_box {
                        // 嘴部中心微笑微线保持原图锐利，周围脸颊仍锁死统一肤色！
                        if (fx as u32) >= mb[0] && (fx as u32) < mb[2] && (fy as u32) >= mb[1] && (fy as u32) < mb[3] {
                            if thin_ridge[i] >= 36 || (raw_orig[o] as f32 - 0.5 * (raw_orig[o + 1] as f32 + raw_orig[o + 2] as f32) >= 24.0) {
                                in_eye_or_mouth = true;
                            }
                        }
                    }
                }

                let src = if soft_gradient || in_eye_or_mouth {
                    raw_orig
                } else {
                    raw_cel
                };
                let tr = src[o] as f32 * CR;
                let tg = src[o + 1] as f32 * CG;
                let tb = src[o + 2] as f32 * CB;

                if transparent_mode {
                    let at = fg_mask[i] as f32 / 255.0;
                    let iat = 1.0 - at;
                    target[i] = [
                        at * tr + iat * bm[0],
                        at * tg + iat * bm[1],
                        at * tb + iat * bm[2],
                        lambda_alpha * iat,
                    ];
                } else {
                    target[i] = [tr, tg, tb, 0.0];
                }

                let mut wt = if protect_template_bg && fg_mask[i] >= 128 {
                    1.6f32
                } else {
                    1.0f32
                };
                if let Some(face) = &draft.face {
                    let [fx0, fy0, fx1, fy1] = face.face_box;
                    if (fx as u32) >= fx0 && (fx as u32) < fx1 && (fy as u32) >= fy0 && (fy as u32) < fy1 {
                        wt = wt.max(4.5);
                    }
                    for eb in [face.left_eye, face.right_eye].into_iter().flatten() {
                        if (fx as u32) >= eb[0] && (fx as u32) < eb[2] && (fy as u32) >= eb[1] && (fy as u32) < eb[3] {
                            wt = wt.max(11.5);
                        }
                    }
                    if let Some(mb) = face.mouth_box {
                        if (fx as u32) >= mb[0] && (fx as u32) < mb[2] && (fy as u32) >= mb[1] && (fy as u32) < mb[3] {
                            wt = wt.max(10.0);
                            if thin_ridge[i] >= 30 && smooth_zone[i] >= 180 {
                                wt = wt.max(18.0);
                            }
                        }
                    }
                }
                if lineart_mask[i] >= 110 {
                    wt = wt.max(2.8);
                } else if thin_ridge[i] >= 55 {
                    wt = wt.max(2.2 + 1.4 * (thin_ridge[i] as f32 / 255.0));
                }
                // 高饱和饰品点缀（金冠、金袖口锯齿、明黄纽扣、皇家蓝蝴蝶结）权重加倍，确保锐利清晰！
                let rid = draft.label_map[fi];
                if rid >= 0 && (rid as usize) < draft.regions.len() {
                    if draft.regions[rid as usize].slot == ColorSlot::OutfitAccent {
                        wt = wt.max(5.5);
                    }
                }
                weight[i] = wt;
            }
        }

        let mut oc = Self {
            w,
            h,
            scale,
            transparent_mode,
            soft_gradient,
            lambda_alpha,
            db_rgb,
            init_px,
            target,
            weight,
            fg_mask,
            lineart_mask,
            thin_ridge,
            smooth_zone,
            face_box: draft.face.as_ref().map(|f| f.face_box),
            eye_boxes,
            mouth_box,
            pal_p,
            pal_p2,
            canonical_opaque_allowed,
            canonical_swatches,
            eye_swatches,
            mouth_swatches,
            mix_pairs,
        };

        // 模板底（PolkaDots / Solid / Polaroid 等）：锁定 fg_mask==0 为模板底色，保护花纹波点不被啃切！
        if protect_template_bg {
            let bg_rendered = oc.render_all(base_bg_stickers);
            for i in 0..n {
                if oc.fg_mask[i] == 0 {
                    oc.target[i] = bg_rendered[i];
                } else {
                    let dr = oc.target[i][0] - bg_rendered[i][0];
                    let dg = oc.target[i][1] - bg_rendered[i][1];
                    let db = oc.target[i][2] - bg_rendered[i][2];
                    if dr * dr + dg * dg + db * db > 144.0 {
                        oc.weight[i] = oc.weight[i].max(3.2);
                    }
                }
            }
        }

        if transparent_mode || protect_template_bg {
            let rad = if w >= 1000 { 3i32 } else { 2i32 };
            let mut fg_h = vec![0i32; n];
            for y in 0..h {
                let base = y * w;
                let mut cnt = 0i32;
                for x in 0..w.min((rad + 1) as usize) {
                    if oc.fg_mask[base + x] > 8 { cnt += 1; }
                }
                for x in 0..w {
                    fg_h[base + x] = cnt;
                    let xr = x as i32 - rad;
                    let xa = x as i32 + rad + 1;
                    if xr >= 0 && oc.fg_mask[base + xr as usize] > 8 { cnt -= 1; }
                    if (xa as usize) < w && oc.fg_mask[base + xa as usize] > 8 { cnt += 1; }
                }
            }
            for x in 0..w {
                let mut cnt = 0i32;
                for y in 0..h.min((rad + 1) as usize) {
                    if fg_h[y * w + x] > 0 { cnt += 1; }
                }
                for y in 0..h {
                    let i = y * w + x;
                    if oc.fg_mask[i] == 0 {
                        if cnt == 0 {
                            oc.weight[i] = if transparent_mode { 24.0 } else { 20.0 };
                        } else {
                            oc.weight[i] = if transparent_mode { 6.2 } else { 5.5 };
                        }
                    }
                    let yr = y as i32 - rad;
                    let ya = y as i32 + rad + 1;
                    if yr >= 0 && fg_h[yr as usize * w + x] > 0 { cnt -= 1; }
                    if (ya as usize) < h && fg_h[ya as usize * w + x] > 0 { cnt += 1; }
                }
            }
        }

        oc
    }

    fn scan_spans(&self, s: &Sticker, out: &mut Vec<Span>) {
        out.clear();
        let (cx0, cy0) = s.center();
        let cx = (cx0 * self.scale) as f32;
        let cy = (cy0 * self.scale) as f32;
        let sw = s.size_x * self.scale;
        let sh = s.size_y * self.scale;
        let rad = (s.rotation as f64).to_radians();
        let c = rad.cos() as f32;
        let sn = rad.sin() as f32;
        let wi = self.w as i32;
        let hi = self.h as i32;

        if s.shape_id == SHAPE_ELLIPSE {
            let a = (sw * 0.5) as f32;
            let b = (sh * 0.5) as f32;
            let ext = (sn * a).hypot(c * b);
            if ext < 1e-4 {
                return;
            }
            let slope = c * sn * (a * a - b * b) / (ext * ext);
            let ab_ext = a * b / ext;
            let y0 = ((cy - ext - 0.5).ceil() as i32).max(0);
            let y1 = ((cy + ext - 0.5).ceil() as i32).min(hi);
            for y in y0..y1 {
                let dy = (y as f32 + 0.5) - cy;
                let inside = 1.0 - (dy / ext) * (dy / ext);
                if inside <= 0.0 {
                    continue;
                }
                let r = ab_ext * inside.sqrt();
                let mid = cx + slope * dy;
                let l = ((mid - r - 0.5).ceil() as i32).max(0);
                let u = ((mid + r - 0.5).ceil() as i32).min(wi);
                if l < u {
                    out.push(Span { y, l, r: u });
                }
            }
            return;
        }

        let verts = shape_verts(s.shape_id, 32);
        let nv = verts.len();
        if nv < 3 {
            return;
        }
        let mut edges: Vec<Edge> = Vec::with_capacity(nv);
        let mut lo = hi;
        let mut hi_y = 0i32;

        let mut u0 = (verts[nv - 1][0] * sw) as f32;
        let mut v0 = (verts[nv - 1][1] * sh) as f32;
        let mut x0 = cx + u0 * c - v0 * sn;
        let mut y0 = cy + u0 * sn + v0 * c;

        for v in &verts {
            u0 = (v[0] * sw) as f32;
            v0 = (v[1] * sh) as f32;
            let xi = cx + u0 * c - v0 * sn;
            let yi = cy + u0 * sn + v0 * c;
            let st = (y0.min(yi) - 0.5).ceil() as i32;
            let en = (y0.max(yi) - 0.5).ceil() as i32;
            if en > st {
                let stc = st.max(0);
                let enc = en.min(hi);
                if enc > stc {
                    if stc < lo { lo = stc; }
                    if enc > hi_y { hi_y = enc; }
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

        let mut cross: Vec<i32> = Vec::with_capacity(32);
        for y in lo..hi_y {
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
                let u = cross[j + 1].min(wi);
                if l < u {
                    out.push(Span { y, l, r: u });
                }
                j += 2;
            }
        }
    }

    fn blend_forward(&self, img: &mut [[f32; 4]], s: &Sticker, spans: &mut Vec<Span>) {
        self.scan_spans(s, spans);
        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;
        let ar = a * p[0];
        let ag = a * p[1];
        let ab = a * p[2];

        for sp in spans.iter() {
            let row = (sp.y as usize) * self.w;
            if s.transparency >= 100 {
                img[row + sp.l as usize..row + sp.r as usize].fill([p[0], p[1], p[2], 0.0]);
            } else {
                for x in sp.l as usize..sp.r as usize {
                    let px = &mut img[row + x];
                    px[0] = px[0] * ia + ar;
                    px[1] = px[1] * ia + ag;
                    px[2] = px[2] * ia + ab;
                    px[3] *= ia;
                }
            }
        }
    }

    fn blend_forward_save(&self, img: &mut [[f32; 4]], s: &Sticker, rec: &mut UndoRec) {
        self.scan_spans(s, &mut rec.spans);
        let total: usize = rec.spans.iter().map(|sp| (sp.r - sp.l) as usize).sum();
        rec.saved.clear();
        rec.saved.reserve(total);

        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;
        let ar = a * p[0];
        let ag = a * p[1];
        let ab = a * p[2];

        for sp in &rec.spans {
            let row = (sp.y as usize) * self.w;
            let slice = &mut img[row + sp.l as usize..row + sp.r as usize];
            rec.saved.extend_from_slice(slice);
            if s.transparency >= 100 {
                slice.fill([p[0], p[1], p[2], 0.0]);
            } else {
                for px in slice.iter_mut() {
                    px[0] = px[0] * ia + ar;
                    px[1] = px[1] * ia + ag;
                    px[2] = px[2] * ia + ab;
                    px[3] *= ia;
                }
            }
        }
    }

    fn restore_undo(&self, img: &mut [[f32; 4]], rec: &UndoRec) {
        let mut off = 0usize;
        for sp in &rec.spans {
            let len = (sp.r - sp.l) as usize;
            let row = (sp.y as usize) * self.w;
            img[row + sp.l as usize..row + sp.r as usize]
                .copy_from_slice(&rec.saved[off..off + len]);
            off += len;
        }
    }

    fn blend_backward(&self, over_trans: &mut [[f32; 4]], s: &Sticker, spans: &mut Vec<Span>) {
        self.scan_spans(s, spans);
        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;
        for sp in spans.iter() {
            let row = (sp.y as usize) * self.w;
            for x in sp.l as usize..sp.r as usize {
                let ov = &mut over_trans[row + x];
                let tm = ov[3];
                if tm <= 1e-6 {
                    continue;
                }
                let tma = tm * a;
                ov[0] += tma * p[0];
                ov[1] += tma * p[1];
                ov[2] += tma * p[2];
                ov[3] = tm * ia;
            }
        }
    }

    fn render_all(&self, stickers: &[Sticker]) -> Vec<[f32; 4]> {
        let mut cur = vec![self.init_px; self.w * self.h];
        let mut spans = Vec::with_capacity(512);
        for s in stickers {
            self.blend_forward(&mut cur, s, &mut spans);
        }
        cur
    }

    fn compute_psnr(&self, cur: &[[f32; 4]]) -> f64 {
        let inv_cr = 1.0 / CR;
        let inv_cg = 1.0 / CG;
        let inv_cb = 1.0 / CB;
        let inv_lam = if self.transparent_mode && self.lambda_alpha > 1e-4 {
            1.0 / self.lambda_alpha
        } else {
            0.0
        };
        let db2 = self.db_rgb[0] * self.db_rgb[0]
            + self.db_rgb[1] * self.db_rgb[1]
            + self.db_rgb[2] * self.db_rgb[2];

        let mse_sum: f64 = (0..cur.len())
            .into_par_iter()
            .map(|i| {
                let dr = (self.target[i][0] - cur[i][0]) * inv_cr;
                let dg = (self.target[i][1] - cur[i][1]) * inv_cg;
                let db = (self.target[i][2] - cur[i][2]) * inv_cb;
                let mut e = (dr * dr + dg * dg + db * db) as f64;
                if self.transparent_mode {
                    let dt = (self.target[i][3] - cur[i][3]) * inv_lam;
                    e += (db2 * dt * dt) as f64;
                }
                e
            })
            .sum();

        let mse = mse_sum / (3.0 * cur.len().max(1) as f64);
        if mse < 1e-9 {
            99.0
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        }
    }

    #[inline]
    fn swatches_for_point(&self, cx: f64, cy: f64) -> &[(usize, i32)] {
        for &[x0, y0, x1, y1] in &self.eye_boxes {
            if cx >= x0 as f64 - 4.0 && cx <= x1 as f64 + 4.0 && cy >= y0 as f64 - 4.0 && cy <= y1 as f64 + 4.0 {
                return &self.eye_swatches;
            }
        }
        if let Some([x0, y0, x1, y1]) = self.mouth_box {
            if cx >= x0 as f64 && cx <= x1 as f64 && cy >= y0 as f64 && cy <= y1 as f64 {
                return &self.mouth_swatches;
            }
        }
        &self.canonical_swatches
    }

    /// 精确解析求解任意 Z 深度的最优规范色：
    /// - 严格从离散规范色卡 `swatches: &[(pal_idx, alpha)]` 选取（实色 100% 不透明，发影等锁定唯一规范低透明；绝不乱生荧光绿/荧光青/高饱和粉块！）。
    /// - `fixed_color_alpha = Some((pid, alpha))` 时，锁定共享罩色层的颜色与透明度（只精调几何边，绝不乱变脏色！）。
    #[allow(clippy::too_many_arguments)]
    fn eval_middle_ext(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        spans: &[Span],
        swatches: &[(usize, i32)],
        force_swatches: bool,
        min_alpha: i32,
        allow_mix: bool,
        fixed_color_alpha: Option<(i32, i32)>,
    ) -> (f64, i32, i32, f64, Option<usize>) {
        if spans.is_empty() {
            return (-1e30, 364341, 100, -1e30, None);
        }
        let mut sm2 = 0.0f64;
        let mut smdr = 0.0f64;
        let mut smdg = 0.0f64;
        let mut smdb = 0.0f64;
        let mut smud = 0.0f64;
        let mut sm2ur = 0.0f64;
        let mut sm2ug = 0.0f64;
        let mut sm2ub = 0.0f64;
        let mut sm2u2 = 0.0f64;

        for sp in spans {
            let row = (sp.y as usize) * self.w;
            for x in sp.l as usize..sp.r as usize {
                let idx = row + x;
                let ov = over_trans[idx];
                let m = ov[3];
                if m <= 1e-5 {
                    continue;
                }
                let w = self.weight[idx];
                let wm = (w * m) as f64;
                let wm2 = wm * (m as f64);
                let u = under[idx];
                let t = self.target[idx];
                let dr = (t[0] - (ov[0] + m * u[0])) as f64;
                let dg = (t[1] - (ov[1] + m * u[1])) as f64;
                let db = (t[2] - (ov[2] + m * u[2])) as f64;
                let ur = u[0] as f64;
                let ug = u[1] as f64;
                let ub = u[2] as f64;
                sm2 += wm2;
                smdr += wm * dr;
                smdg += wm * dg;
                smdb += wm * db;
                if self.transparent_mode {
                    let uq = u[3] as f64;
                    let dq = (t[3] - m * u[3]) as f64;
                    smud += wm * (ur * dr + ug * dg + ub * db + uq * dq);
                    sm2u2 += wm2 * (ur * ur + ug * ug + ub * ub + uq * uq);
                } else {
                    smud += wm * (ur * dr + ug * dg + ub * db);
                    sm2u2 += wm2 * (ur * ur + ug * ug + ub * ub);
                }
                sm2ur += wm2 * ur;
                sm2ug += wm2 * ug;
                sm2ub += wm2 * ub;
            }
        }
        if sm2 < 1e-6 {
            return (-1e30, 364341, 100, -1e30, None);
        }

        if let Some((f_pid, f_a)) = fixed_color_alpha {
            let k = paster_id_to_index(f_pid).unwrap_or(17);
            let pr = self.pal_p[k][0] as f64;
            let pg = self.pal_p[k][1] as f64;
            let pb = self.pal_p[k][2] as f64;
            let num = pr * smdr + pg * smdg + pb * smdb - smud;
            let den = sm2 * self.pal_p2[k] as f64
                - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub)
                + sm2u2;
            let a = f_a as f64 * 0.01;
            let g = 2.0 * a * num - a * a * den;
            return (g, f_pid, f_a, -1e30, None);
        }

        let mut best_g = -1e30f64;
        let mut best_pid = 364341i32;
        let mut best_a = 100i32;
        let lo_a = min_alpha.clamp(1, 100);

        if force_swatches {
            for &(k, ai) in swatches {
                let pr = self.pal_p[k][0] as f64;
                let pg = self.pal_p[k][1] as f64;
                let pb = self.pal_p[k][2] as f64;
                let num = pr * smdr + pg * smdg + pb * smdb - smud;
                if num <= 0.0 {
                    continue;
                }
                let den = sm2 * self.pal_p2[k] as f64
                    - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub)
                    + sm2u2;
                if den < 1e-6 {
                    continue;
                }
                let a = ai as f64 * 0.01;
                let mut g = 2.0 * a * num - a * a * den;
                // 强偏好 100% 不透明规范实色，低透明发影色卡仅在无重叠真发影区明显胜出时选用！
                if ai < 100 && g > 0.0 {
                    g *= 0.86;
                }
                if g > best_g {
                    best_g = g;
                    best_pid = PALETTE_IDS[k];
                    best_a = ai;
                }
            }
        } else {
            let mut tried = [false; 20];
            for &(k, _) in swatches {
                if tried[k] { continue; }
                tried[k] = true;
                let pr = self.pal_p[k][0] as f64;
                let pg = self.pal_p[k][1] as f64;
                let pb = self.pal_p[k][2] as f64;
                let num = pr * smdr + pg * smdg + pb * smdb - smud;
                if num <= 0.0 {
                    continue;
                }
                let den = sm2 * self.pal_p2[k] as f64
                    - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub)
                    + sm2u2;
                if den < 1e-6 {
                    continue;
                }
                let ai = ((100.0 * num / den).round() as i32).clamp(lo_a, 100);
                let a = ai as f64 * 0.01;
                let g = 2.0 * a * num - a * a * den;
                if g > best_g {
                    best_g = g;
                    best_pid = PALETTE_IDS[k];
                    best_a = ai;
                }
            }
        }

        let mut best_g2 = -1e30f64;
        let mut best_mix = None;
        if allow_mix {
            for (mi, mp) in self.mix_pairs.iter().enumerate() {
                let pr = mp.peff[0];
                let pg = mp.peff[1];
                let pb = mp.peff[2];
                let num = pr * smdr + pg * smdg + pb * smdb - smud;
                if num <= 0.0 {
                    continue;
                }
                let den = sm2 * mp.peff2 - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub) + sm2u2;
                if den < 1e-6 {
                    continue;
                }
                let a = mp.eff_a;
                let g = 2.0 * a * num - a * a * den;
                if g > best_g2 {
                    best_g2 = g;
                    best_mix = Some(mi);
                }
            }
        }

        (best_g, best_pid, best_a, best_g2, best_mix)
    }

    fn eval_middle_fixed(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        s: &Sticker,
        spans: &mut Vec<Span>,
    ) -> (f64, f64, usize) {
        self.scan_spans(s, spans);
        if spans.is_empty() {
            return (0.0, 0.0, 0);
        }
        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let inv_cr2 = 1.0 / (CR * CR);
        let inv_cg2 = 1.0 / (CG * CG);
        let inv_cb2 = 1.0 / (CB * CB);

        let mut wg = 0.0f64;
        let mut rg = 0.0f64;
        let mut vis = 0usize;

        for sp in spans.iter() {
            let row = (sp.y as usize) * self.w;
            for x in sp.l as usize..sp.r as usize {
                let idx = row + x;
                let ov = over_trans[idx];
                let m = ov[3];
                if m <= 1e-5 {
                    continue;
                }
                vis += 1;
                let am = a * m;
                let u = under[idx];
                let t = self.target[idx];
                let dr = t[0] - (ov[0] + m * u[0]);
                let dg = t[1] - (ov[1] + m * u[1]);
                let db = t[2] - (ov[2] + m * u[2]);
                let vr = am * (p[0] - u[0]);
                let vg = am * (p[1] - u[1]);
                let vb = am * (p[2] - u[2]);
                let gr = vr * (2.0 * dr - vr);
                let gg = vg * (2.0 * dg - vg);
                let gb = vb * (2.0 * db - vb);
                let mut gq = 0.0f32;
                if self.transparent_mode {
                    let dq = t[3] - m * u[3];
                    let vq = -am * u[3];
                    gq = vq * (2.0 * dq - vq);
                }
                wg += (self.weight[idx] * (gr + gg + gb + gq)) as f64;
                rg += (gr * inv_cr2 + gg * inv_cg2 + gb * inv_cb2) as f64;
            }
        }
        (wg, rg, vis)
    }

    fn shape_allowed(&self, s: &Sticker) -> bool {
        if s.shape_id == SHAPE_STAR {
            return false;
        }
        if s.shape_id == SHAPE_HEART {
            if let Some([fx0, fy0, fx1, fy1]) = self.face_box {
                let (cx, cy) = s.center();
                if cx >= fx0 as f64 - 22.0
                    && cx <= fx1 as f64 + 22.0
                    && cy >= fy0 as f64 - 22.0
                    && cy <= fy1 as f64 + 22.0
                {
                    return false;
                }
            }
        }
        true
    }

    /// 精调单层在当前 Z 深度的几何与规范色：
    /// - 共享罩色层 (`is_glaze == true`) 严格锁定其颜色与透明度，仅做边界贴合！
    /// - 其余结构层在 `!soft_gradient` 时严格保持 **`Transparency = 100`**（零半透明叠脏！）且仅限本图规范色！
    fn polish_middle(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        s: &mut Sticker,
        is_glaze: bool,
        allow_soft_alpha: bool,
        ultra_fine: bool,
        spans: &mut Vec<Span>,
    ) -> f64 {
        clamp_sticker(s);
        let force_swatches = !is_glaze && !self.soft_gradient && !allow_soft_alpha;
        let fixed_ca = if is_glaze {
            Some((s.paster_id, s.transparency))
        } else {
            None
        };
        let min_alpha = if is_glaze { 6 } else if allow_soft_alpha { 18 } else { 100 };

        let (mut best_g, _, _) = self.eval_middle_fixed(under, over_trans, s, spans);
        if !self.shape_allowed(s) {
            best_g = -1e30;
        }
        if !is_glaze {
            let (scx, scy) = s.center();
            let sw = self.swatches_for_point(scx, scy);
            let (g0, pid0, a0, _, _) =
                self.eval_middle_ext(under, over_trans, spans, sw, force_swatches, min_alpha, false, fixed_ca);
            if g0 > best_g && self.shape_allowed(s) {
                best_g = g0;
                s.paster_id = pid0;
                s.transparency = a0;
            }
        }

        let steps = if ultra_fine {
            [3.2f64, 1.4, 0.55, 0.22]
        } else {
            [12.0f64, 5.5, 2.4, 0.95]
        };
        let rsteps = if ultra_fine { [4, 2, 1, 1] } else { [14, 6, 3, 1] };

        let eval_cand = |cand: &mut Sticker, spans_buf: &mut Vec<Span>| -> Option<f64> {
            clamp_sticker(cand);
            if !self.shape_allowed(cand) {
                return None;
            }
            self.scan_spans(cand, spans_buf);
            let (ccx, ccy) = cand.center();
            let sw = self.swatches_for_point(ccx, ccy);
            let (g, pid, a, _, _) = self.eval_middle_ext(
                under,
                over_trans,
                spans_buf,
                sw,
                force_swatches,
                min_alpha,
                false,
                fixed_ca,
            );
            cand.paster_id = pid;
            cand.transparency = a;
            Some(g)
        };

        for (st, &d) in steps.iter().enumerate() {
            let dr = rsteps[st];
            let mut improved = true;
            let mut iter = 0;
            while improved && iter < 3 {
                improved = false;
                iter += 1;
                let (cx, cy) = s.center();
                let rad = (s.rotation as f64).to_radians();
                let cs = rad.cos();
                let sn = rad.sin();

                let mut props: Vec<Sticker> = Vec::with_capacity(20);
                for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                    let mut c = s.clone();
                    c.position_x += dx;
                    c.position_y += dy;
                    props.push(c);
                }
                for &(dw, dh) in &[
                    (d * 1.4, 0.0), (-d * 1.4, 0.0),
                    (0.0, d * 1.4), (0.0, -d * 1.4),
                    (d, d), (-d, -d),
                ] {
                    props.push(Sticker::new_centered(
                        s.shape_id, s.paster_id, cx, cy,
                        (s.size_x + dw).max(10.0), (s.size_y + dh).max(10.0),
                        s.rotation, s.transparency,
                    ));
                }
                for &dir in &[-1.0f64, 1.0] {
                    props.push(Sticker::new_centered(
                        s.shape_id, s.paster_id,
                        cx + 0.5 * dir * d * cs, cy + 0.5 * dir * d * sn,
                        (s.size_x + d).max(10.0), s.size_y,
                        s.rotation, s.transparency,
                    ));
                    props.push(Sticker::new_centered(
                        s.shape_id, s.paster_id,
                        cx - 0.5 * dir * d * sn, cy + 0.5 * dir * d * cs,
                        s.size_x, (s.size_y + d).max(10.0),
                        s.rotation, s.transparency,
                    ));
                }
                for &rd in &[dr, -dr] {
                    let mut c = s.clone();
                    c.rotation = (c.rotation + rd).rem_euclid(360);
                    props.push(c);
                }

                for mut c in props {
                    if let Some(g) = eval_cand(&mut c, spans) {
                        if g > best_g + 1.0 {
                            best_g = g;
                            *s = c;
                            improved = true;
                        }
                    }
                }
            }
            if st == 0 || st == 2 {
                for &sh in &CLEAN_SHAPES {
                    if sh == s.shape_id {
                        continue;
                    }
                    let mut c = s.clone();
                    c.shape_id = sh;
                    if let Some(g) = eval_cand(&mut c, spans) {
                        if g > best_g + 1.0 {
                            best_g = g;
                            *s = c;
                        }
                    }
                }
            }
        }
        best_g
    }

    fn optimize_z_order(
        &self,
        layers: &mut [ArtisanSticker],
        locked_prefix: usize,
        locked_suffix: usize,
    ) -> usize {
        let n = layers.len();
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix + 2 {
            return 0;
        }
        let dyn_n = active_end - locked_prefix;
        let npix = self.w * self.h;
        const CKPT: usize = 24;
        let n_blocks = dyn_n.div_ceil(CKPT);

        let mut ckpts: Vec<Vec<[f32; 4]>> = Vec::with_capacity(n_blocks);
        let mut fwd = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(512);
        for item in &layers[..locked_prefix] {
            self.blend_forward(&mut fwd, &item.sticker, &mut spans);
        }
        for idx in 0..dyn_n {
            if idx % CKPT == 0 { ckpts.push(fwd.clone()); }
            self.blend_forward(&mut fwd, &layers[locked_prefix + idx].sticker, &mut spans);
        }

        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
        }

        let mut undos: Vec<UndoRec> = (0..CKPT)
            .map(|_| UndoRec { spans: Vec::with_capacity(256), saved: Vec::with_capacity(2048) })
            .collect();
        let mut sp1 = Vec::with_capacity(256);
        let mut sp2 = Vec::with_capacity(256);
        let mut swapped = 0usize;

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                // 保持共享罩色层、宝石双眼与整组描边分离的 Z 序稳定（严禁交换破坏肤罩或产生腊肠黑圈！）
                let protected_z = |m: &SemanticLayerMeta| {
                    m.locked
                        || m.is_glaze
                        || m.group == SemanticGroup::SkinGlaze
                        || m.group == SemanticGroup::Eyes
                        || m.role == "smooth_concentric_outline"
                        || m.role == "smooth_fill"
                        || m.role == "pair_base"
                        || m.role == "pair_glaze"
                };
                if k + 1 < active_end && !protected_z(&layers[k].meta) && !protected_z(&layers[k + 1].meta) {
                    let a = &layers[k].sticker;
                    let b = &layers[k + 1].sticker;
                    let (ax, ay) = a.center();
                    let (bx, by) = b.center();
                    let ra = 0.5 * a.size_x.hypot(a.size_y);
                    let rb = 0.5 * b.size_x.hypot(b.size_y);
                    if (ax - bx).hypot(ay - by) < ra + rb {
                        self.scan_spans(a, &mut sp1);
                        self.scan_spans(b, &mut sp2);
                        let ca = paster_id_to_index(a.paster_id).unwrap_or(17);
                        let cb = paster_id_to_index(b.paster_id).unwrap_or(17);
                        let pa = self.pal_p[ca];
                        let pb = self.pal_p[cb];
                        let aa = a.transparency as f32 * 0.01;
                        let ia = 1.0 - aa;
                        let ab = b.transparency as f32 * 0.01;
                        let ib = 1.0 - ab;

                        let mut err_ab = 0.0f64;
                        let mut err_ba = 0.0f64;
                        let mut i1 = 0usize;
                        let mut i2 = 0usize;
                        while i1 < sp1.len() && i2 < sp2.len() {
                            if sp1[i1].y < sp2[i2].y { i1 += 1; continue; }
                            if sp2[i2].y < sp1[i1].y { i2 += 1; continue; }
                            let y = sp1[i1].y;
                            let mut j1 = i1;
                            let mut j2 = i2;
                            while j1 < sp1.len() && sp1[j1].y == y { j1 += 1; }
                            while j2 < sp2.len() && sp2[j2].y == y { j2 += 1; }
                            let row = (y as usize) * self.w;
                            for p1 in &sp1[i1..j1] {
                                for p2 in &sp2[i2..j2] {
                                    let l = p1.l.max(p2.l);
                                    let r = p1.r.min(p2.r);
                                    for x in l..r {
                                        let idx = row + x as usize;
                                        let ov = over_trans[idx];
                                        let m = ov[3];
                                        if m <= 1e-5 { continue; }
                                        let w = self.weight[idx] as f64;
                                        let u = under[idx];
                                        let t = self.target[idx];
                                        let c1r = ov[0] + m * ((u[0] * ia + aa * pa[0]) * ib + ab * pb[0]);
                                        let c1g = ov[1] + m * ((u[1] * ia + aa * pa[1]) * ib + ab * pb[1]);
                                        let c1b = ov[2] + m * ((u[2] * ia + aa * pa[2]) * ib + ab * pb[2]);
                                        let c2r = ov[0] + m * ((u[0] * ib + ab * pb[0]) * ia + aa * pa[0]);
                                        let c2g = ov[1] + m * ((u[1] * ib + ab * pb[1]) * ia + aa * pa[1]);
                                        let c2b = ov[2] + m * ((u[2] * ib + ab * pb[2]) * ia + aa * pa[2]);
                                        err_ab += w * ((t[0] - c1r).powi(2) + (t[1] - c1g).powi(2) + (t[2] - c1b).powi(2)) as f64;
                                        err_ba += w * ((t[0] - c2r).powi(2) + (t[1] - c2g).powi(2) + (t[2] - c2b).powi(2)) as f64;
                                    }
                                }
                            }
                            i1 = j1;
                            i2 = j2;
                        }
                        if err_ba + 25.0 < err_ab {
                            layers.swap(k, k + 1);
                            swapped += 1;
                        }
                    }
                    self.blend_backward(&mut over_trans, &layers[k + 1].sticker, &mut spans);
                }
            }
        }
        swapped
    }

    fn global_joint_refine(
        &self,
        layers: &mut [ArtisanSticker],
        locked_prefix: usize,
        locked_suffix: usize,
        ultra_fine: bool,
        do_z_swap: bool,
        use_gpu_sdf: Option<&SdfAccelerator>,
    ) -> Vec<f64> {
        let n = layers.len();
        let mut contribs = vec![1e30f64; n];
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return contribs;
        }
        let dyn_n = active_end - locked_prefix;
        let npix = self.w * self.h;
        const CKPT: usize = 24;
        let n_blocks = dyn_n.div_ceil(CKPT);

        let mut ckpts: Vec<Vec<[f32; 4]>> = Vec::with_capacity(n_blocks);
        let mut fwd = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(512);
        for item in &layers[..locked_prefix] {
            self.blend_forward(&mut fwd, &item.sticker, &mut spans);
        }
        for idx in 0..dyn_n {
            if idx % CKPT == 0 { ckpts.push(fwd.clone()); }
            self.blend_forward(&mut fwd, &layers[locked_prefix + idx].sticker, &mut spans);
        }

        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
        }

        let mut undos: Vec<UndoRec> = (0..CKPT)
            .map(|_| UndoRec { spans: Vec::with_capacity(256), saved: Vec::with_capacity(2048) })
            .collect();

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                let is_pair_glaze = layers[k].meta.role == "pair_glaze";
                let is_pair_base = layers[k].meta.role == "pair_base"
                    && k + 1 < b_end
                    && layers[k + 1].meta.role == "pair_glaze";

                if is_pair_glaze && k > b_start && layers[k - 1].meta.role == "pair_base" {
                    // 延迟至下方 pair_base 一并做数学精确的等效 100% 不透明联合贴边！
                    continue;
                }

                if !layers[k].meta.locked {
                    if is_pair_base {
                        // 原子双层对 (s1 @ 100% + s2 @ a2) 等价于 100% 不透明混合色 peff：联合精修后双层严格同形同步！
                        let c1 = paster_id_to_index(layers[k].sticker.paster_id).unwrap_or(17);
                        let c2 = paster_id_to_index(layers[k + 1].sticker.paster_id).unwrap_or(11);
                        let a2 = (layers[k + 1].sticker.transparency.clamp(1, 100) as f32) * 0.01;
                        let p1 = self.pal_p[c1];
                        let p2 = self.pal_p[c2];
                        let peff = [
                            p1[0] * (1.0 - a2) + p2[0] * a2,
                            p1[1] * (1.0 - a2) + p2[1] * a2,
                            p1[2] * (1.0 - a2) + p2[2] * a2,
                        ];
                        let eval_pair_shape = |cand: &Sticker, sp_buf: &mut Vec<Span>| -> f64 {
                            self.scan_spans(cand, sp_buf);
                            let mut wg = 0.0f64;
                            for sp in sp_buf.iter() {
                                let row = (sp.y as usize) * self.w;
                                for x in sp.l as usize..sp.r as usize {
                                    let idx = row + x;
                                    let ov = over_trans[idx];
                                    let m = ov[3];
                                    if m <= 1e-5 { continue; }
                                    let u = under[idx];
                                    let t = self.target[idx];
                                    let dr = t[0] - (ov[0] + m * u[0]);
                                    let dg = t[1] - (ov[1] + m * u[1]);
                                    let db = t[2] - (ov[2] + m * u[2]);
                                    let vr = m * (peff[0] - u[0]);
                                    let vg = m * (peff[1] - u[1]);
                                    let vb = m * (peff[2] - u[2]);
                                    let mut g = vr * (2.0 * dr - vr) + vg * (2.0 * dg - vg) + vb * (2.0 * db - vb);
                                    if self.transparent_mode {
                                        let dq = t[3] - m * u[3];
                                        let vq = -m * u[3];
                                        g += vq * (2.0 * dq - vq);
                                    }
                                    wg += (self.weight[idx] * g) as f64;
                                }
                            }
                            wg
                        };
                        let mut s = layers[k].sticker.clone();
                        clamp_sticker(&mut s);
                        let orig_area = s.area().max(200.0);
                        let mut best_g = eval_pair_shape(&s, &mut spans);
                        let steps: &[f64] = if ultra_fine { &[2.2, 0.9] } else { &[5.5, 2.2, 0.9] };
                        let rsteps: &[i32] = if ultra_fine { &[2, 1] } else { &[6, 3, 1] };
                        for (st, &d) in steps.iter().enumerate() {
                            let dr = rsteps[st];
                            for _ in 0..2 {
                                let mut imp = false;
                                let (cx, cy) = s.center();
                                let props = [
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx + d, cy, s.size_x, s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx - d, cy, s.size_x, s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy + d, s.size_x, s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy - d, s.size_x, s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, (s.size_x + d * 1.4).max(10.0), s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, (s.size_x - d * 1.4).max(10.0), s.size_y, s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, s.size_x, (s.size_y + d * 1.4).max(10.0), s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, s.size_x, (s.size_y - d * 1.4).max(10.0), s.rotation, s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, s.size_x, s.size_y, (s.rotation + dr).rem_euclid(360), s.transparency),
                                    Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, s.size_x, s.size_y, (s.rotation - dr).rem_euclid(360), s.transparency),
                                ];
                                for mut c in props {
                                    clamp_sticker(&mut c);
                                    if c.area() > orig_area * 1.35 {
                                        continue;
                                    }
                                    let g = eval_pair_shape(&c, &mut spans);
                                    if g > best_g + 2.0 {
                                        best_g = g;
                                        s = c;
                                        imp = true;
                                    }
                                }
                                if !imp { break; }
                            }
                            if st == 0 {
                                for &sh in &CLEAN_SHAPES {
                                    if sh == s.shape_id { continue; }
                                    let mut c = s.clone();
                                    c.shape_id = sh;
                                    clamp_sticker(&mut c);
                                    let g = eval_pair_shape(&c, &mut spans);
                                    if g > best_g + 2.0 {
                                        best_g = g;
                                        s = c;
                                    }
                                }
                            }
                        }
                        contribs[k] = best_g;
                        contribs[k + 1] = best_g;
                        layers[k].sticker = s.clone();
                        let gl = &mut layers[k + 1].sticker;
                        gl.shape_id = s.shape_id;
                        gl.position_x = s.position_x;
                        gl.position_y = s.position_y;
                        gl.size_x = s.size_x;
                        gl.size_y = s.size_y;
                        gl.rotation = s.rotation;
                        self.blend_backward(&mut over_trans, &layers[k + 1].sticker, &mut spans);
                        self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
                        continue;
                    }

                    let is_glaze = layers[k].meta.is_glaze;
                    let lock_color = is_glaze
                        || layers[k].meta.role == "smooth_fill"
                        || layers[k].meta.role == "smooth_concentric_outline"
                        || layers[k].meta.role == "smooth_glaze_clone";
                    let allow_soft_alpha = layers[k].meta.group == SemanticGroup::FaceLineart
                        || layers[k].meta.group == SemanticGroup::FaceShadow
                        || layers[k].meta.role == "paired_carve";
                    if !is_pair_glaze {
                        let g = self.polish_middle(
                            &under,
                            &over_trans,
                            &mut layers[k].sticker,
                            lock_color,
                            allow_soft_alpha,
                            ultra_fine,
                            &mut spans,
                        );
                        contribs[k] = g;
                        if let Some(acc) = use_gpu_sdf {
                            if layers[k].sticker.area() >= 2000.0 && k % 3 == 0 {
                                acc.sdf_polish_single_sticker(
                                    &mut layers[k].sticker,
                                    self.scale,
                                    self.w as u32,
                                    self.h as u32,
                                    &self.target,
                                    &under,
                                    &over_trans,
                                    &self.weight,
                                    self.transparent_mode,
                                );
                            }
                        }
                    }
                }
                self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
            }
        }

        // 同步所有原子双层对 (pair_base -> pair_glaze)，杜绝罩层从白底滑出产生浮空灰蓝方块！
        for k in locked_prefix..active_end.saturating_sub(1) {
            if layers[k].meta.role == "pair_base" && layers[k + 1].meta.role == "pair_glaze" {
                let base_s = layers[k].sticker.clone();
                let g = &mut layers[k + 1].sticker;
                g.shape_id = base_s.shape_id;
                g.position_x = base_s.position_x;
                g.position_y = base_s.position_y;
                g.size_x = base_s.size_x;
                g.size_y = base_s.size_y;
                g.rotation = base_s.rotation;
            }
        }

        if do_z_swap {
            self.optimize_z_order(layers, locked_prefix, locked_suffix);
        }
        contribs
    }

    /// 光滑矢量专用温和纯几何 SDF 贴边（严格锁定 `shape_id`/`paster_id`/`transparency` 绝不变形变色，
    /// 且自动同步配对的「同形放大粗描边」，保持 100% 丝滑平整与零内部黑缝！）。
    #[allow(dead_code)]
    fn smooth_geom_only_refine(
        &self,
        layers: &mut [ArtisanSticker],
        locked_prefix: usize,
        locked_suffix: usize,
        outline_fill_pairs: &[(usize, usize, f64)],
        use_gpu_sdf: Option<&SdfAccelerator>,
    ) {
        let n = layers.len();
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return;
        }
        let dyn_n = active_end - locked_prefix;
        let npix = self.w * self.h;
        const CKPT: usize = 24;
        let n_blocks = dyn_n.div_ceil(CKPT);

        let mut ckpts: Vec<Vec<[f32; 4]>> = Vec::with_capacity(n_blocks);
        let mut fwd = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(512);
        for item in &layers[..locked_prefix] {
            self.blend_forward(&mut fwd, &item.sticker, &mut spans);
        }
        for idx in 0..dyn_n {
            if idx % CKPT == 0 {
                ckpts.push(fwd.clone());
            }
            self.blend_forward(&mut fwd, &layers[locked_prefix + idx].sticker, &mut spans);
        }

        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
        }

        let mut undos: Vec<UndoRec> = (0..CKPT)
            .map(|_| UndoRec {
                spans: Vec::with_capacity(256),
                saved: Vec::with_capacity(2048),
            })
            .collect();

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                let role = layers[k].meta.role.as_str();
                if !layers[k].meta.locked
                    && role != "smooth_concentric_outline"
                    && role != "die_cut_border"
                    && role != "smooth_bg_base"
                    && role != "smooth_bg_glaze"
                {
                    let s = &mut layers[k].sticker;
                    clamp_sticker(s);
                    let (mut best_g, _, _) = self.eval_middle_fixed(&under, &over_trans, s, &mut spans);
                    let fixed_pid = s.paster_id;
                    let fixed_a = s.transparency;
                    let fixed_sh = s.shape_id;

                    // 温和纯几何微调（绝不改变形状类型或颜色！）
                    for &(d, dr) in &[(4.0f64, 4i32), (1.6, 2), (0.6, 1)] {
                        for _ in 0..2 {
                            let mut imp = false;
                            let (cx, cy) = s.center();
                            let rad = (s.rotation as f64).to_radians();
                            let cs = rad.cos();
                            let sn = rad.sin();
                            let props = [
                                Sticker::new_centered(fixed_sh, fixed_pid, cx + d, cy, s.size_x, s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx - d, cy, s.size_x, s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy + d, s.size_x, s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy - d, s.size_x, s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, (s.size_x + d * 1.3).max(10.0), s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, (s.size_x - d * 1.3).max(10.0), s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, s.size_x, (s.size_y + d * 1.3).max(10.0), s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, s.size_x, (s.size_y - d * 1.3).max(10.0), s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx + 0.5 * d * cs, cy + 0.5 * d * sn, (s.size_x + d).max(10.0), s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx - 0.5 * d * cs, cy - 0.5 * d * sn, (s.size_x + d).max(10.0), s.size_y, s.rotation, fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, s.size_x, s.size_y, (s.rotation + dr).rem_euclid(360), fixed_a),
                                Sticker::new_centered(fixed_sh, fixed_pid, cx, cy, s.size_x, s.size_y, (s.rotation - dr).rem_euclid(360), fixed_a),
                            ];
                            for mut c in props {
                                clamp_sticker(&mut c);
                                let (g, _, _) = self.eval_middle_fixed(&under, &over_trans, &c, &mut spans);
                                if g > best_g + 4.0 {
                                    best_g = g;
                                    *s = c;
                                    imp = true;
                                }
                            }
                            if !imp {
                                break;
                            }
                        }
                    }

                    if let Some(acc) = use_gpu_sdf {
                        if s.area() >= 2200.0 && k % 2 == 0 {
                            acc.sdf_polish_single_sticker(
                                s,
                                self.scale,
                                self.w as u32,
                                self.h as u32,
                                &self.target,
                                &under,
                                &over_trans,
                                &self.weight,
                                self.transparent_mode,
                            );
                        }
                    }
                }
                self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
            }
        }

        // 同步所有配对的「同形放大粗描边」与「同形柔和罩层」，确保 100% 同心零错位重影！
        for &(out_idx, fill_idx, expand_px) in outline_fill_pairs {
            if out_idx < layers.len() && fill_idx < layers.len() {
                let f = layers[fill_idx].sticker.clone();
                let pid = layers[out_idx].sticker.paster_id;
                let a = layers[out_idx].sticker.transparency;
                let (cx, cy) = f.center();
                let mut o = Sticker::new_centered(
                    f.shape_id,
                    pid,
                    cx,
                    cy,
                    (f.size_x + expand_px).min(CANVAS_W as f64),
                    (f.size_y + expand_px).min(CANVAS_H as f64),
                    f.rotation,
                    a,
                );
                clamp_sticker(&mut o);
                layers[out_idx].sticker = o;
            }
        }
    }

    /// 100% 不透明规范色多尺度洁净生长（仅使用 `CelDraft` 提取出的极净规范色，杜绝自由半透明叠脏！）。
    #[allow(clippy::too_many_arguments)]
    fn add_best_opaque_canonical_append(
        &self,
        cur: &mut [[f32; 4]],
        layers: &mut Vec<ArtisanSticker>,
        insert_pos: usize,
        max_total: usize,
        roi: [u32; 4],
        min_sz: f64,
        max_sz: f64,
        n_seeds: usize,
        top_k: usize,
        allow_canonical_mix: bool,
        balanced_sampling: bool,
        seed_base: u64,
        meta_group: SemanticGroup,
        meta_slot: ColorSlot,
        meta_label: &str,
    ) -> usize {
        if layers.len() >= max_total {
            return 0;
        }
        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rh = iy1 - iy0;

        let pix_score = |i: usize| -> f64 {
            let dr = self.target[i][0] - cur[i][0];
            let dg = self.target[i][1] - cur[i][1];
            let db = self.target[i][2] - cur[i][2];
            let dq = self.target[i][3] - cur[i][3];
            let err2 = (dr * dr + dg * dg + db * db + dq * dq) as f64;
            let mut w = self.weight[i] as f64;
            if balanced_sampling {
                w = w.max(0.01).powf(0.55);
                if self.transparent_mode && self.fg_mask[i] >= 180 && cur[i][3] > 0.08 * self.lambda_alpha {
                    w *= 3.0;
                }
            }
            w * err2
        };

        let row_err: Vec<f64> = (0..rh)
            .into_par_iter()
            .map(|r| {
                let row = (iy0 + r) * self.w;
                let mut s = 0.0f64;
                for x in ix0..ix1 {
                    s += pix_score(row + x);
                }
                s
            })
            .collect();
        let mut row_cdf = vec![0.0f64; rh];
        let mut total_e = 0.0f64;
        for r in 0..rh {
            total_e += row_err[r];
            row_cdf[r] = total_e;
        }
        if total_e < 1e-6 {
            return 0;
        }

        let force_swatches = !self.soft_gradient;
        let eval_app = |spans: &[Span], cx: f64, cy: f64, allow_m: bool| -> (f64, i32, i32, f64, Option<usize>) {
            if spans.is_empty() {
                return (-1e30, 364341, 100, -1e30, None);
            }
            let (mut sw, mut scr, mut scg, mut scb) = (0.0f64, 0.0, 0.0, 0.0);
            let (mut sdr, mut sdg, mut sdb, mut scd, mut sc2) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
            for sp in spans {
                let row = (sp.y as usize) * self.w;
                for x in sp.l as usize..sp.r as usize {
                    let i = row + x;
                    let w = self.weight[i] as f64;
                    let c = cur[i];
                    let t = self.target[i];
                    let dr = (t[0] - c[0]) as f64;
                    let dg = (t[1] - c[1]) as f64;
                    let db = (t[2] - c[2]) as f64;
                    let cr = c[0] as f64;
                    let cg = c[1] as f64;
                    let cb = c[2] as f64;
                    sw += w;
                    scr += w * cr; scg += w * cg; scb += w * cb;
                    sdr += w * dr; sdg += w * dg; sdb += w * db;
                    if self.transparent_mode {
                        let cq = c[3] as f64;
                        let dq = (t[3] - c[3]) as f64;
                        scd += w * (cr * dr + cg * dg + cb * db + cq * dq);
                        sc2 += w * (cr * cr + cg * cg + cb * cb + cq * cq);
                    } else {
                        scd += w * (cr * dr + cg * dg + cb * db);
                        sc2 += w * (cr * cr + cg * cg + cb * cb);
                    }
                }
            }
            if sw < 1e-6 {
                return (-1e30, 364341, 100, -1e30, None);
            }
            let swatches = self.swatches_for_point(cx, cy);
            let mut best_g = -1e30f64;
            let mut best_pid = 364341i32;
            let mut best_a = 100i32;
            if force_swatches {
                for &(k, ai) in swatches {
                    let pr = self.pal_p[k][0] as f64;
                    let pg = self.pal_p[k][1] as f64;
                    let pb = self.pal_p[k][2] as f64;
                    let num = pr * sdr + pg * sdg + pb * sdb - scd;
                    if num <= 0.0 { continue; }
                    let den = sw * self.pal_p2[k] as f64 - 2.0 * (pr * scr + pg * scg + pb * scb) + sc2;
                    if den < 1e-6 { continue; }
                    let a = ai as f64 * 0.01;
                    let mut g = 2.0 * a * num - a * a * den;
                    if ai < 100 && g > 0.0 {
                        g *= 0.86;
                    }
                    if g > best_g {
                        best_g = g;
                        best_pid = PALETTE_IDS[k];
                        best_a = ai;
                    }
                }
            } else {
                let mut tried = [false; 20];
                for &(k, _) in swatches {
                    if tried[k] { continue; }
                    tried[k] = true;
                    let pr = self.pal_p[k][0] as f64;
                    let pg = self.pal_p[k][1] as f64;
                    let pb = self.pal_p[k][2] as f64;
                    let num = pr * sdr + pg * sdg + pb * sdb - scd;
                    if num <= 0.0 { continue; }
                    let den = sw * self.pal_p2[k] as f64 - 2.0 * (pr * scr + pg * scg + pb * scb) + sc2;
                    if den < 1e-6 { continue; }
                    let ai = ((100.0 * num / den).round() as i32).clamp(24, 100);
                    let a = ai as f64 * 0.01;
                    let g = 2.0 * a * num - a * a * den;
                    if g > best_g {
                        best_g = g;
                        best_pid = PALETTE_IDS[k];
                        best_a = ai;
                    }
                }
            }
            let mut best_g2 = -1e30f64;
            let mut best_mi = None;
            if allow_m {
                for (mi, mp) in self.mix_pairs.iter().enumerate() {
                    let num = mp.peff[0] * sdr + mp.peff[1] * sdg + mp.peff[2] * sdb - scd;
                    if num <= 0.0 { continue; }
                    let den = sw * mp.peff2 - 2.0 * (mp.peff[0] * scr + mp.peff[1] * scg + mp.peff[2] * scb) + sc2;
                    if den < 1e-6 { continue; }
                    let a = mp.eff_a;
                    let g = 2.0 * a * num - a * a * den;
                    if g > best_g2 {
                        best_g2 = g;
                        best_mi = Some(mi);
                    }
                }
            }
            (best_g, best_pid, best_a, best_g2, best_mi)
        };

        let inv_s = 1.0 / self.scale;
        let log_min = min_sz.ln();
        let log_max = max_sz.max(min_sz + 1.0).ln();

        let allow_seed_mix = allow_canonical_mix && layers.len() + 2 <= max_total && !self.mix_pairs.is_empty();
        let can_mix_at = |cx: f64, cy: f64, area: f64| -> bool {
            if !allow_seed_mix || area < 380.0 {
                return false;
            }
            !self
                .face_box
                .map(|[fx0, fy0, fx1, fy1]| {
                    cx >= fx0 as f64 && cx <= fx1 as f64 && cy >= fy0 as f64 && cy <= fy1 as f64
                })
                .unwrap_or(false)
        };
        let eval_eff = |lsp: &[Span], cx: f64, cy: f64, area: f64| -> (f64, i32, i32) {
            let allow_m = can_mix_at(cx, cy, area);
            let (g, pid, a, g2, _) = eval_app(lsp, cx, cy, allow_m);
            let eff = if allow_m && g2 * 0.88 > g { g2 * 0.88 } else { g };
            (eff, pid, a)
        };

        let mut cands: Vec<(f64, Sticker)> = (0..n_seeds)
            .into_par_iter()
            .map(|idx| {
                let mut rng = Rng64(seed_base ^ ((idx as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    acc += pix_score(row + xx);
                    if acc >= rt { x = xx; break; }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let sh = CLEAN_SHAPES[(rng.next_u64() as usize) % CLEAN_SHAPES.len()];
                let mut w = (log_min + rng.f64() * (log_max - log_min)).exp();
                let mut h = (log_min + rng.f64() * (log_max - log_min)).exp();
                if rng.f64() < 0.30 {
                    if rng.f64() < 0.5 { h = (min_sz + rng.f64() * 10.0).min(max_sz); }
                    else { w = (min_sz + rng.f64() * 10.0).min(max_sz); }
                }
                let rot = (rng.next_u64() % 360) as i32;
                let mut s = Sticker::new_centered(sh, 364341, cx, cy, w, h, rot, 100);
                clamp_sticker(&mut s);
                let mut lsp = Vec::with_capacity(256);
                self.scan_spans(&s, &mut lsp);
                let (scx, scy) = s.center();
                let (eff_g, pid, a) = eval_eff(&lsp, scx, scy, s.area());
                s.paster_id = pid;
                s.transparency = a;
                (eff_g, s)
            })
            .collect();

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(top_k.min(cands.len()));

        let polished: Vec<(f64, Sticker)> = cands
            .into_par_iter()
            .map(|(mut best_g, mut s)| {
                let mut lsp = Vec::with_capacity(256);
                for &off in &[90, 180, 270] {
                    let (cx, cy) = s.center();
                    let (nw, nh) = if off == 90 || off == 270 { (s.size_y, s.size_x) } else { (s.size_x, s.size_y) };
                    let mut c = Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, nw, nh, (s.rotation + off) % 360, s.transparency);
                    clamp_sticker(&mut c);
                    self.scan_spans(&c, &mut lsp);
                    let (ccx, ccy) = c.center();
                    let (g, pid, a) = eval_eff(&lsp, ccx, ccy, c.area());
                    if g > best_g + 1.0 {
                        best_g = g; c.paster_id = pid; c.transparency = a; s = c;
                    }
                }
                for (st, &(d, dr)) in [(24.0f64, 24i32), (12.0, 12), (6.0, 6), (2.8, 3), (1.2, 1), (0.5, 1)].iter().enumerate() {
                    let mut imp = true;
                    let mut it = 0;
                    while imp && it < 3 {
                        imp = false;
                        it += 1;
                        let (cx, cy) = s.center();
                        let rad = (s.rotation as f64).to_radians();
                        let cs = rad.cos();
                        let sn = rad.sin();
                        let mut props: Vec<Sticker> = Vec::with_capacity(18);
                        for &(dx, dy) in &[(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d)] {
                            let mut c = s.clone(); c.position_x += dx; c.position_y += dy; props.push(c);
                        }
                        for &(dw, dh) in &[(d * 1.5, 0.0), (-d * 1.5, 0.0), (0.0, d * 1.5), (0.0, -d * 1.5), (d, d), (-d, -d)] {
                            props.push(Sticker::new_centered(s.shape_id, s.paster_id, cx, cy, (s.size_x + dw).max(10.0), (s.size_y + dh).max(10.0), s.rotation, s.transparency));
                        }
                        for &dir in &[-1.0f64, 1.0] {
                            props.push(Sticker::new_centered(s.shape_id, s.paster_id, cx + 0.5 * dir * d * cs, cy + 0.5 * dir * d * sn, (s.size_x + d).max(10.0), s.size_y, s.rotation, s.transparency));
                            props.push(Sticker::new_centered(s.shape_id, s.paster_id, cx - 0.5 * dir * d * sn, cy + 0.5 * dir * d * cs, s.size_x, (s.size_y + d).max(10.0), s.rotation, s.transparency));
                        }
                        for &rd in &[dr, -dr] {
                            let mut c = s.clone(); c.rotation = (c.rotation + rd).rem_euclid(360); props.push(c);
                        }
                        for mut c in props {
                            clamp_sticker(&mut c);
                            self.scan_spans(&c, &mut lsp);
                            let (ccx, ccy) = c.center();
                            let (g, pid, a) = eval_eff(&lsp, ccx, ccy, c.area());
                            if g > best_g + 1.0 {
                                best_g = g; c.paster_id = pid; c.transparency = a; s = c; imp = true;
                            }
                        }
                    }
                    if st == 1 || st == 3 {
                        for &sh in &CLEAN_SHAPES {
                            if sh == s.shape_id { continue; }
                            let mut c = s.clone(); c.shape_id = sh; clamp_sticker(&mut c);
                            self.scan_spans(&c, &mut lsp);
                            let (ccx, ccy) = c.center();
                            let (g, pid, a) = eval_eff(&lsp, ccx, ccy, c.area());
                            if g > best_g + 1.0 {
                                best_g = g; c.paster_id = pid; c.transparency = a; s = c;
                            }
                        }
                    }
                }
                (best_g, s)
            })
            .collect();

        let Some((best_g, mut best_s)) = polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)) else {
            return 0;
        };
        if best_g < 1.0e4 * self.scale * self.scale {
            return 0;
        }

        let mut spans = Vec::with_capacity(256);
        self.scan_spans(&best_s, &mut spans);
        let mk_meta = |suffix: &str, is_glaze: bool, role: &str| SemanticLayerMeta {
            id: format!("base_{insert_pos}_{suffix}"),
            name: format!("{meta_label}{suffix}"),
            group: meta_group,
            color_slot: meta_slot.clone(),
            visible: true,
            locked: false,
            is_glaze,
            role: role.to_string(),
        };

        // 仅允许来自 CelDraft 的纯白底非肤色原子双层配方（如冰蓝发影 17@100 + 11@28%，pair_base/pair_glaze 严格几何锁步！）
        let (bcx, bcy) = best_s.center();
        let allow_m_commit = can_mix_at(bcx, bcy, best_s.area());
        let (g1_single, pid1, a1, g2_mix, mix_opt) = eval_app(&spans, bcx, bcy, allow_m_commit);
        if allow_m_commit {
            if let Some(mi) = mix_opt {
                if g2_mix * 0.88 > g1_single && g2_mix > 2.0e4 * self.scale * self.scale {
                    let mp = self.mix_pairs[mi];
                    let mut s1 = best_s.clone(); s1.paster_id = PALETTE_IDS[mp.c1]; s1.transparency = mp.a1;
                    let mut s2 = best_s; s2.paster_id = PALETTE_IDS[mp.c2]; s2.transparency = mp.a2;
                    self.blend_forward(cur, &s1, &mut spans);
                    self.blend_forward(cur, &s2, &mut spans);
                    layers.insert(insert_pos, ArtisanSticker { sticker: s2, meta: mk_meta("·规范罩层", true, "pair_glaze") });
                    layers.insert(insert_pos, ArtisanSticker { sticker: s1, meta: mk_meta("·规范底面", false, "pair_base") });
                    return 2;
                }
            }
        }
        if g1_single < 1.0e4 * self.scale * self.scale {
            return 0;
        }
        best_s.paster_id = pid1;
        best_s.transparency = a1;
        self.blend_forward(cur, &best_s, &mut spans);
        layers.insert(insert_pos, ArtisanSticker { sticker: best_s, meta: mk_meta("", false, "foundation_clean") });
        1
    }

    /// 多深度 100% 不透明洁净几何插层（用于五官精雕、清晰轮廓切边与高清折面补全）。
    #[allow(clippy::too_many_arguments)]
    fn insert_depth_aware_clean(
        &self,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total: usize,
        roi: [u32; 4],
        min_sz: f64,
        max_sz: f64,
        num_depths: usize,
        seeds_per_depth: usize,
        top_k: usize,
        allow_mix: bool,
        allow_soft_alpha: bool,
        balanced_sampling: bool,
        seed_base: u64,
        meta_group: SemanticGroup,
        meta_slot: ColorSlot,
        meta_label: &str,
    ) -> usize {
        let n = layers.len();
        if n >= max_total {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        let npix = self.w * self.h;

        let mut depths = vec![active_end];
        for off in [4usize, 12, 26, 48, 80, 125] {
            if depths.len() + 1 >= num_depths {
                break;
            }
            if active_end > locked_prefix + off + 1 {
                depths.push(active_end - off);
            }
        }
        // 必含 locked_prefix（整组白发/猫耳底面正下方！）：允许 Stage 3B 自动将 3px 丝滑深色描边垫入整组填色下方，0 腊肠黑圈！
        if !depths.contains(&locked_prefix) {
            depths.push(locked_prefix);
        }

        let mut unders = vec![Vec::new(); depths.len()];
        let mut overs = vec![Vec::new(); depths.len()];
        let mut spans = Vec::with_capacity(512);

        let mut fwd = vec![self.init_px; npix];
        for k in 0..=n {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k { unders[di] = fwd.clone(); }
            }
            if k < n { self.blend_forward(&mut fwd, &layers[k].sticker, &mut spans); }
        }
        let mut bover = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (0..=n).rev() {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k { overs[di] = bover.clone(); }
            }
            if k > 0 { self.blend_backward(&mut bover, &layers[k - 1].sticker, &mut spans); }
        }

        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rh = iy1 - iy0;

        let pix_score = |i: usize| -> f64 {
            let dr = self.target[i][0] - fwd[i][0];
            let dg = self.target[i][1] - fwd[i][1];
            let db = self.target[i][2] - fwd[i][2];
            let dq = self.target[i][3] - fwd[i][3];
            let err2 = (dr * dr + dg * dg + db * db + dq * dq) as f64;
            let mut w = self.weight[i] as f64;
            if balanced_sampling {
                w = w.max(0.01).powf(0.55);
                if self.transparent_mode && self.fg_mask[i] >= 180 && fwd[i][3] > 0.08 * self.lambda_alpha {
                    w *= 2.8;
                }
            }
            w * err2
        };

        let row_err: Vec<f64> = (0..rh)
            .into_par_iter()
            .map(|r| {
                let row = (iy0 + r) * self.w;
                let mut s = 0.0f64;
                for x in ix0..ix1 {
                    s += pix_score(row + x);
                }
                s
            })
            .collect();
        let mut row_cdf = vec![0.0f64; rh];
        let mut total_e = 0.0f64;
        for r in 0..rh {
            total_e += row_err[r];
            row_cdf[r] = total_e;
        }
        if total_e < 1e-6 {
            return 0;
        }

        let force_opaque = !self.soft_gradient && !allow_soft_alpha;
        let total_cands = depths.len() * seeds_per_depth;
        let inv_s = 1.0 / self.scale;
        let log_min = min_sz.ln();
        let log_max = max_sz.max(min_sz + 1.0).ln();

        let mut cands: Vec<(f64, usize, Sticker)> = (0..total_cands)
            .into_par_iter()
            .map(|idx| {
                let di = idx / seeds_per_depth;
                let mut rng = Rng64(seed_base ^ ((idx as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    acc += pix_score(row + xx);
                    if acc >= rt { x = xx; break; }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let sh = CLEAN_SHAPES[(rng.next_u64() as usize) % CLEAN_SHAPES.len()];
                let mut w = (log_min + rng.f64() * (log_max - log_min)).exp();
                let mut h = (log_min + rng.f64() * (log_max - log_min)).exp();
                if rng.f64() < 0.32 {
                    if rng.f64() < 0.5 { h = (min_sz + rng.f64() * 8.0).min(max_sz); }
                    else { w = (min_sz + rng.f64() * 8.0).min(max_sz); }
                }
                let rot = (rng.next_u64() % 360) as i32;
                let mut s = Sticker::new_centered(sh, 364341, cx, cy, w, h, rot, 100);
                clamp_sticker(&mut s);
                let mut lsp = Vec::with_capacity(256);
                self.scan_spans(&s, &mut lsp);
                let (scx, scy) = s.center();
                let sw = self.swatches_for_point(scx, scy);
                let (g, pid, a, _, _) =
                    self.eval_middle_ext(&unders[di], &overs[di], &lsp, sw, force_opaque, 22, false, None);
                s.paster_id = pid;
                s.transparency = a;
                (g, di, s)
            })
            .collect();

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(top_k.min(cands.len()));

        let polished: Vec<(f64, usize, Sticker)> = cands
            .into_par_iter()
            .map(|(_, di, mut s)| {
                let mut lsp = Vec::with_capacity(256);
                let g = self.polish_middle(
                    &unders[di],
                    &overs[di],
                    &mut s,
                    false,
                    allow_soft_alpha,
                    true,
                    &mut lsp,
                );
                (g, di, s)
            })
            .collect();

        let Some((best_g, best_di, best_s)) = polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)) else {
            return 0;
        };
        if best_g < 1.2e4 * self.scale * self.scale {
            return 0;
        }

        let ins_pos = depths[best_di];
        let mk_meta = |suffix: &str, is_glaze: bool, role: &str| SemanticLayerMeta {
            id: format!("sculpt_{ins_pos}_{suffix}"),
            name: format!("{meta_label}{suffix}"),
            group: meta_group,
            color_slot: meta_slot.clone(),
            visible: true,
            locked: false,
            is_glaze,
            role: role.to_string(),
        };

        if allow_mix && n + 2 <= max_total && best_s.area() >= 400.0 {
            self.scan_spans(&best_s, &mut spans);
            let (bcx, bcy) = best_s.center();
            let sw = self.swatches_for_point(bcx, bcy);
            let (_, _, _, g2, mix_opt) =
                self.eval_middle_ext(&unders[best_di], &overs[best_di], &spans, sw, force_opaque, 22, true, None);
            if let Some(mi) = mix_opt {
                if g2 > best_g * 1.06 && (g2 - best_g) > 6.5e4 * self.scale * self.scale {
                    let mp = self.mix_pairs[mi];
                    let mut s1 = best_s.clone(); s1.paster_id = PALETTE_IDS[mp.c1]; s1.transparency = mp.a1;
                    let mut s2 = best_s; s2.paster_id = PALETTE_IDS[mp.c2]; s2.transparency = mp.a2;
                    layers.insert(ins_pos, ArtisanSticker { sticker: s2, meta: mk_meta("·规范罩层", true, "pair_glaze") });
                    layers.insert(ins_pos, ArtisanSticker { sticker: s1, meta: mk_meta("·规范底面", false, "pair_base") });
                    return 2;
                }
            }
        }

        layers.insert(ins_pos, ArtisanSticker { sticker: best_s, meta: mk_meta("", false, "precision_sculpt") });
        1
    }

    /// 锋利清晰细线成对负空间裁切（`S_stroke + S_mask`）：
    /// - 用于 2px 微笑弧线、上睫毛弯弧、发束清晰分割线与二次元细描边！
    /// - 因为周围色面已通过 `CelDraft` 100% 统一纯净，遮挡罩与底色 0 色差（支持单色不透明或唯一肤色双层罩），
    ///   切出锋利如刀刻的 1.5~3.5px 线条，绝无冷白胶布印与灰边！
    #[allow(clippy::too_many_arguments)]
    fn insert_paired_carved_thin_line(
        &self,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total: usize,
        roi: [u32; 4],
        n_seeds: usize,
        seed_base: u64,
        meta_group: SemanticGroup,
        meta_label: &str,
        prefer_lineart_mask: bool,
    ) -> usize {
        let n = layers.len();
        if n + 2 > max_total {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        let npix = self.w * self.h;

        let mut depths = Vec::with_capacity(6);
        // 若为微笑精雕，优先尝试直接插在「共享肤色罩层下方」，象牙白遮罩层被罩层染成 ΔE=0 完美肤色，彻底杜绝浅白圆印！
        if meta_group == SemanticGroup::FaceLineart {
            if let Some(glaze_pos) = layers.iter().position(|x| x.meta.group == SemanticGroup::SkinGlaze) {
                if glaze_pos >= locked_prefix && glaze_pos <= active_end {
                    depths.push(glaze_pos);
                }
            }
        }
        depths.push(active_end);
        for off in [4usize, 14, 32, 68] {
            if active_end > locked_prefix + off + 2 {
                let d = active_end - off;
                if !depths.contains(&d) {
                    depths.push(d);
                }
            }
        }

        let mut unders = vec![Vec::new(); depths.len()];
        let mut overs = vec![Vec::new(); depths.len()];
        let mut spans = Vec::with_capacity(256);

        let mut fwd = vec![self.init_px; npix];
        for k in 0..=n {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k { unders[di] = fwd.clone(); }
            }
            if k < n { self.blend_forward(&mut fwd, &layers[k].sticker, &mut spans); }
        }
        let mut bover = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (0..=n).rev() {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k { overs[di] = bover.clone(); }
            }
            if k > 0 { self.blend_backward(&mut bover, &layers[k - 1].sticker, &mut spans); }
        }

        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rh = iy1 - iy0;

        let is_mouth = meta_group == SemanticGroup::FaceLineart;
        let rcx = 0.5 * (ix0 + ix1) as f64;
        let rcy = 0.5 * (iy0 + iy1) as f64;
        let rrx = (0.42 * (ix1 - ix0) as f64).max(6.0);
        let rry = (0.42 * (iy1 - iy0) as f64).max(6.0);

        let mut row_err = vec![0.0f64; rh];
        let mut row_cdf = vec![0.0f64; rh];
        let mut total_e = 0.0f64;
        for r in 0..rh {
            let y = iy0 + r;
            let row = y * self.w;
            let dy_n = (y as f64 - rcy) / rry;
            let mut s = 0.0f64;
            for x in ix0..ix1 {
                let i = row + x;
                if is_mouth {
                    let dx_n = (x as f64 - rcx) / rrx;
                    if dx_n * dx_n + dy_n * dy_n > 1.0 || self.smooth_zone[i] < 180 {
                        continue;
                    }
                }
                if prefer_lineart_mask && self.lineart_mask[i] < 95 {
                    continue;
                }
                // 严禁在脸部区域内发射宽大纯白负空间裁切条（杜绝横切 Q 版粉腮红与下巴的白色斜杠！）
                if prefer_lineart_mask {
                    if let Some([fx0, fy0, fx1, fy1]) = self.face_box {
                        let gx = (x as f64 / self.scale) as u32;
                        let gy = (y as f64 / self.scale) as u32;
                        if gx + 14 >= fx0 && gx <= fx1 + 14 && gy + 14 >= fy0 && gy <= fy1 + 14 {
                            continue;
                        }
                    }
                }
                let dr = self.target[i][0] - fwd[i][0];
                let dg = self.target[i][1] - fwd[i][1];
                let db = self.target[i][2] - fwd[i][2];
                let mut e = (self.weight[i] * (dr * dr + dg * dg + db * db)) as f64;
                if self.thin_ridge[i] >= 36 {
                    e *= 1.0 + 6.5 * (self.thin_ridge[i] as f64 / 255.0);
                }
                s += e * (e + 1.0).sqrt();
            }
            row_err[r] = s;
            total_e += s;
            row_cdf[r] = total_e;
        }
        if total_e < 1e-6 {
            return 0;
        }

        #[derive(Clone, Copy)]
        struct PParams {
            cx: f64,
            cy: f64,
            w: f64,
            h: f64,
            rot: i32,
            shape: i32,
            dn: f64,
            dw_m: f64,
            dh_m: f64,
        }

        let eval_pair = |di: usize, p: PParams, allow_3: bool, sp1: &mut Vec<Span>, sp2: &mut Vec<Span>, sp_e: &mut Vec<Span>| -> Option<(f64, Sticker, Sticker, Option<Sticker>)> {
            if p.dn.abs() < 1.2 || p.dn.abs() > 4.4 {
                return None;
            }
            let mut s1 = Sticker::new_centered(p.shape, 364328, p.cx, p.cy, p.w, p.h, p.rot, 100);
            clamp_sticker(&mut s1);
            let rad = (s1.rotation as f64).to_radians();
            let nx = -rad.sin();
            let ny = rad.cos();
            let mut s2 = Sticker::new_centered(
                s1.shape_id,
                364341,
                p.cx + nx * p.dn,
                p.cy + ny * p.dn,
                (s1.size_x + p.dw_m).max(10.0),
                (s1.size_y + p.dh_m).max(10.0),
                s1.rotation,
                100,
            );
            clamp_sticker(&mut s2);

            self.scan_spans(&s1, sp1);
            self.scan_spans(&s2, sp2);
            if sp1.is_empty() || sp2.is_empty() {
                return None;
            }
            span_subtract(sp1, sp2, sp_e);
            let ne: usize = sp_e.iter().map(|s| (s.r - s.l) as usize).sum();
            let n1: usize = sp1.iter().map(|s| (s.r - s.l) as usize).sum();
            if ne < 10 || ne * 100 > n1 * 54 {
                return None;
            }

            let force_sw_stroke = prefer_lineart_mask;
            let sw_stroke = self.swatches_for_point(p.cx, p.cy);
            // 仅使用纯净 100% 不透明深色线稿色（绝不发射玫红/灰蓝杂色细针！）
            let (g_e, pid_e, a_e, _, _) = if prefer_lineart_mask {
                let mut dark_sw: Vec<(usize, i32)> = sw_stroke
                    .iter()
                    .copied()
                    .filter(|&(ci, al)| {
                        al == 100
                            && (0.299 * PALETTE_RGB[ci][0] as f32
                                + 0.587 * PALETTE_RGB[ci][1] as f32
                                + 0.114 * PALETTE_RGB[ci][2] as f32)
                                < 95.0
                    })
                    .collect();
                if dark_sw.is_empty() {
                    dark_sw.push((19, 100));
                }
                self.eval_middle_ext(&unders[di], &overs[di], sp_e, &dark_sw, true, 100, false, None)
            } else {
                self.eval_middle_ext(&unders[di], &overs[di], sp_e, sw_stroke, force_sw_stroke, 22, false, None)
            };
            if g_e <= 80.0 {
                return None;
            }
            s1.paster_id = pid_e;
            s1.transparency = a_e;

            let (mut sm2, mut smdr, mut smdg, mut smdb, mut smud) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
            let (mut sm2ur, mut sm2ug, mut sm2ub, mut sm2u2) = (0.0f64, 0.0, 0.0, 0.0);
            for sp in sp2.iter() {
                let row = (sp.y as usize) * self.w;
                for x in sp.l as usize..sp.r as usize {
                    let idx = row + x;
                    let ov = overs[di][idx];
                    let m = ov[3];
                    if m <= 1e-5 { continue; }
                    let w = self.weight[idx];
                    let wm = (w * m) as f64;
                    let wm2 = wm * m as f64;
                    let u = unders[di][idx];
                    let t = self.target[idx];
                    let dr = (t[0] - (ov[0] + m * u[0])) as f64;
                    let dg = (t[1] - (ov[1] + m * u[1])) as f64;
                    let db = (t[2] - (ov[2] + m * u[2])) as f64;
                    sm2 += wm2;
                    smdr += wm * dr; smdg += wm * dg; smdb += wm * db;
                    smud += wm * (u[0] as f64 * dr + u[1] as f64 * dg + u[2] as f64 * db);
                    sm2ur += wm2 * u[0] as f64;
                    sm2ug += wm2 * u[1] as f64;
                    sm2ub += wm2 * u[2] as f64;
                    sm2u2 += wm2 * (u[0] as f64 * u[0] as f64 + u[1] as f64 * u[1] as f64 + u[2] as f64 * u[2] as f64);
                }
            }
            if sm2 < 1e-6 {
                return None;
            }
            let mut best_m1 = -1e30f64;
            let mut best_c1 = 17usize;
            for k in 0..20 {
                if !self.canonical_opaque_allowed[k] { continue; }
                let pr = self.pal_p[k][0] as f64;
                let pg = self.pal_p[k][1] as f64;
                let pb = self.pal_p[k][2] as f64;
                let num = pr * smdr + pg * smdg + pb * smdb - smud;
                let den = sm2 * self.pal_p2[k] as f64 - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub) + sm2u2;
                let g = 2.0 * num - den;
                if g > best_m1 {
                    best_m1 = g;
                    best_c1 = k;
                }
            }

            let mut best_m2 = -1e30f64;
            let mut best_mi = None;
            if allow_3 {
                for (mi, mp) in self.mix_pairs.iter().enumerate() {
                    if mp.a1 < 100 { continue; }
                    let num = mp.peff[0] * smdr + mp.peff[1] * smdg + mp.peff[2] * smdb - smud;
                    let den = sm2 * mp.peff2 - 2.0 * (mp.peff[0] * sm2ur + mp.peff[1] * sm2ug + mp.peff[2] * sm2ub) + sm2u2;
                    let g = 2.0 * num - den;
                    if g > best_m2 {
                        best_m2 = g;
                        best_mi = Some(mi);
                    }
                }
            }

            let (chosen_m, mask2_opt) = if let Some(mi) = best_mi {
                if best_m2 > best_m1 + 1.2e3 * self.scale * self.scale {
                    let mp = self.mix_pairs[mi];
                    s2.paster_id = PALETTE_IDS[mp.c1];
                    s2.transparency = mp.a1;
                    let mut m2 = s2.clone();
                    m2.paster_id = PALETTE_IDS[mp.c2];
                    m2.transparency = mp.a2;
                    (best_m2, Some(m2))
                } else {
                    s2.paster_id = PALETTE_IDS[best_c1];
                    s2.transparency = 100;
                    (best_m1, None)
                }
            } else {
                s2.paster_id = PALETTE_IDS[best_c1];
                s2.transparency = 100;
                (best_m1, None)
            };

            if chosen_m < -0.22 * g_e {
                return None;
            }
            let total_g = g_e + chosen_m;
            if total_g <= 4.5e3 * self.scale * self.scale {
                return None;
            }
            Some((total_g, s1, s2, mask2_opt))
        };

        let est_ridge_angle = |cx: f64, cy: f64| -> Option<i32> {
            let ix = (cx * self.scale).round().clamp(0.0, self.w as f64 - 1.0) as i32;
            let iy = (cy * self.scale).round().clamp(0.0, self.h as f64 - 1.0) as i32;
            let rad = (12.0 * self.scale).round().max(6.0) as i32;
            let (mut sw, mut mx, mut my) = (0.0f64, 0.0, 0.0);
            let y0 = (iy - rad).max(0);
            let y1 = (iy + rad).min(self.h as i32 - 1);
            let x0 = (ix - rad).max(0);
            let x1 = (ix + rad).min(self.w as i32 - 1);
            for y in y0..=y1 {
                let row = y as usize * self.w;
                for x in x0..=x1 {
                    let v = if prefer_lineart_mask {
                        self.lineart_mask[row + x as usize] as f64
                    } else {
                        self.thin_ridge[row + x as usize] as f64
                    };
                    if v < 40.0 { continue; }
                    sw += v; mx += v * x as f64; my += v * y as f64;
                }
            }
            if sw < 200.0 { return None; }
            mx /= sw; my /= sw;
            let (mut cxx, mut cyy, mut cxy) = (0.0f64, 0.0, 0.0);
            for y in y0..=y1 {
                let row = y as usize * self.w;
                for x in x0..=x1 {
                    let v = if prefer_lineart_mask {
                        self.lineart_mask[row + x as usize] as f64
                    } else {
                        self.thin_ridge[row + x as usize] as f64
                    };
                    if v < 40.0 { continue; }
                    let dx = x as f64 - mx;
                    let dy = y as f64 - my;
                    cxx += v * dx * dx; cyy += v * dy * dy; cxy += v * dx * dy;
                }
            }
            let deg = (0.5 * (2.0 * cxy).atan2(cxx - cyy)).to_degrees().round() as i32;
            Some(deg.rem_euclid(360))
        };

        let allow_3 = n + 3 <= max_total;
        let inv_s = 1.0 / self.scale;
        let total_cands = depths.len() * n_seeds;

        let mut cands: Vec<(f64, usize, PParams)> = (0..total_cands)
            .into_par_iter()
            .filter_map(|idx| {
                let di = idx / n_seeds;
                let mut rng = Rng64(seed_base ^ ((idx as u64 + 17).wrapping_mul(0x94d049bb133111eb)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    let i = row + xx;
                    if is_mouth {
                        let dx_n = (xx as f64 - rcx) / rrx;
                        let dy_n = (y as f64 - rcy) / rry;
                        if dx_n * dx_n + dy_n * dy_n > 1.0 || self.smooth_zone[i] < 180 {
                            continue;
                        }
                    }
                    if prefer_lineart_mask && self.lineart_mask[i] < 110 {
                        continue;
                    }
                    let dr = self.target[i][0] - fwd[i][0];
                    let dg = self.target[i][1] - fwd[i][1];
                    let db = self.target[i][2] - fwd[i][2];
                    let mut e = (self.weight[i] * (dr * dr + dg * dg + db * db)) as f64;
                    if self.thin_ridge[i] >= 36 {
                        e *= 1.0 + 6.5 * (self.thin_ridge[i] as f64 / 255.0);
                    }
                    acc += e * (e + 1.0).sqrt();
                    if acc >= rt { x = xx; break; }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let rot = match est_ridge_angle(cx, cy) {
                    Some(ang) if rng.f64() < 0.80 => (ang + ((rng.f64() - 0.5) * 28.0).round() as i32).rem_euclid(360),
                    _ => (rng.next_u64() % 360) as i32,
                };
                let p = PParams {
                    cx,
                    cy,
                    w: 18.0 + rng.f64() * 88.0,
                    h: 10.0 + rng.f64() * 18.0,
                    rot,
                    shape: if rng.f64() < 0.78 { SHAPE_ELLIPSE } else { SHAPE_RECT },
                    dn: (if rng.f64() < 0.5 { 1.0 } else { -1.0 }) * (1.8 + rng.f64() * 2.8),
                    dw_m: (rng.f64() - 0.2) * 5.0,
                    dh_m: (rng.f64() - 0.3) * 4.0,
                };
                let mut sp1 = Vec::with_capacity(128);
                let mut sp2 = Vec::with_capacity(128);
                let mut sp_e = Vec::with_capacity(128);
                let (g, _, _, _) = eval_pair(di, p, allow_3, &mut sp1, &mut sp2, &mut sp_e)?;
                Some((g, di, p))
            })
            .collect();

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(10);

        let polished: Vec<(f64, usize, Sticker, Sticker, Option<Sticker>)> = cands
            .into_par_iter()
            .filter_map(|(_, di, mut p)| {
                let mut sp1 = Vec::with_capacity(128);
                let mut sp2 = Vec::with_capacity(128);
                let mut sp_e = Vec::with_capacity(128);
                let mut best = eval_pair(di, p, allow_3, &mut sp1, &mut sp2, &mut sp_e)?;
                for &(d, dr, ddn) in &[(2.0f64, 5i32, 0.65f64), (0.85, 2, 0.30), (0.35, 1, 0.14)] {
                    for _ in 0..2 {
                        let mut imp = false;
                        let props = [
                            PParams { cx: p.cx + d, ..p },
                            PParams { cx: p.cx - d, ..p },
                            PParams { cy: p.cy + d, ..p },
                            PParams { cy: p.cy - d, ..p },
                            PParams { w: (p.w + d * 1.4).clamp(10.0, 148.0), ..p },
                            PParams { w: (p.w - d * 1.4).clamp(10.0, 148.0), ..p },
                            PParams { h: (p.h + d).clamp(10.0, 40.0), ..p },
                            PParams { h: (p.h - d).clamp(10.0, 40.0), ..p },
                            PParams { dn: p.dn + ddn, ..p },
                            PParams { dn: p.dn - ddn, ..p },
                            PParams { rot: (p.rot + dr).rem_euclid(360), ..p },
                            PParams { rot: (p.rot - dr).rem_euclid(360), ..p },
                        ];
                        for cand in props {
                            if let Some(ev) = eval_pair(di, cand, allow_3, &mut sp1, &mut sp2, &mut sp_e) {
                                if ev.0 > best.0 + 1.0 {
                                    best = ev;
                                    p = cand;
                                    imp = true;
                                }
                            }
                        }
                        if !imp { break; }
                    }
                }
                Some((best.0, di, best.1, best.2, best.3))
            })
            .collect();

        let Some((_, di, s_stroke, s_mask1, s_mask2_opt)) =
            polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
        else {
            return 0;
        };

        let ins_pos = depths[di];
        let mk = |name: String, slot: ColorSlot, is_glaze: bool| SemanticLayerMeta {
            id: format!("carve_{ins_pos}"),
            name,
            group: meta_group,
            color_slot: slot,
            visible: true,
            locked: false,
            is_glaze,
            role: "paired_carve".to_string(),
        };

        if let Some(m2) = s_mask2_opt {
            layers.insert(ins_pos, ArtisanSticker { sticker: m2, meta: mk(format!("{meta_label}·暖肤校色"), ColorSlot::Skin, true) });
            layers.insert(ins_pos, ArtisanSticker { sticker: s_mask1, meta: mk(format!("{meta_label}·同色柔裁"), ColorSlot::Skin, false) });
            layers.insert(ins_pos, ArtisanSticker { sticker: s_stroke, meta: mk(format!("{meta_label}·锐利细线"), ColorSlot::Lineart, false) });
            3
        } else {
            layers.insert(ins_pos, ArtisanSticker { sticker: s_mask1, meta: mk(format!("{meta_label}·同色柔裁"), ColorSlot::HairBase, false) });
            layers.insert(ins_pos, ArtisanSticker { sticker: s_stroke, meta: mk(format!("{meta_label}·锐利细线"), ColorSlot::Lineart, false) });
            2
        }
    }

    fn prune_and_enforce_purity(
        &self,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
    ) -> usize {
        let n = layers.len();
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix + 4 {
            return 0;
        }
        let dyn_n = active_end - locked_prefix;
        let npix = self.w * self.h;
        const CKPT: usize = 24;
        let n_blocks = dyn_n.div_ceil(CKPT);
        let mut ckpts = Vec::with_capacity(n_blocks);
        let mut fwd = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(512);
        for item in &layers[..locked_prefix] {
            self.blend_forward(&mut fwd, &item.sticker, &mut spans);
        }
        for idx in 0..dyn_n {
            if idx % CKPT == 0 { ckpts.push(fwd.clone()); }
            self.blend_forward(&mut fwd, &layers[locked_prefix + idx].sticker, &mut spans);
        }

        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
        }
        let mut undos: Vec<UndoRec> = (0..CKPT)
            .map(|_| UndoRec { spans: Vec::with_capacity(256), saved: Vec::with_capacity(2048) })
            .collect();
        let mut keep = vec![true; n];
        let mut removed = 0usize;
        let min_vis_px = ((16.0 * self.scale * self.scale).round() as usize).max(4);

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                let item = &layers[k];
                if item.meta.locked {
                    self.blend_backward(&mut over_trans, &item.sticker, &mut spans);
                    continue;
                }
                let (wg, _rg, vis_px) =
                    self.eval_middle_fixed(&under, &over_trans, &item.sticker, &mut spans);

                // 光滑矢量模式下真实背景五角星/爱心（poster_ornament / native_heart / smooth_fill）合法放行，严禁误删！
                let is_valid_smooth_icon = (item.meta.role == "smooth_fill"
                    || item.meta.role == "poster_ornament"
                    || item.meta.role == "native_heart")
                    && (item.sticker.shape_id == SHAPE_STAR || item.sticker.shape_id == SHAPE_HEART);
                let bad_star = !is_valid_smooth_icon && !self.shape_allowed(&item.sticker);
                let tiny_dust = !item.meta.is_glaze && vis_px < min_vis_px;
                let muddy_low_alpha = !item.meta.is_glaze && item.sticker.transparency < 14;
                let dead_layer = if item.meta.role == "smooth_concentric_outline"
                    || item.meta.role == "smooth_fill"
                    || item.meta.role == "smooth_glaze_clone"
                {
                    vis_px < min_vis_px || wg < -1200.0
                } else {
                    wg <= 15.0
                };

                if (bad_star || tiny_dust || muddy_low_alpha || dead_layer)
                    && (dyn_n - removed > 4)
                {
                    keep[k] = false;
                    removed += 1;
                } else {
                    self.blend_backward(&mut over_trans, &item.sticker, &mut spans);
                }
            }
        }

        if removed > 0 {
            let mut cleaned = Vec::with_capacity(n - removed);
            for (k, item) in layers.drain(..).enumerate() {
                if keep[k] {
                    cleaned.push(item);
                }
            }
            *layers = cleaned;
        }
        removed
    }
}

/// 《诛仙绘境》核心画师引擎（封装 `wgpu` DX12/Vulkan SDF 加速器与极净规范色求解管线）。
pub struct ArtisanEngine {
    accelerator: SdfAccelerator,
}

/// 根据主色分布自动为双层模切贴纸边挑选高明度互补点缀色（如蓝/粉主体配明黄 `364337`，暖黄/褐主体配樱粉 `354530`）。
fn choose_die_cut_accent(draft: &CelDraft) -> i32 {
    let mut blue_or_pink = 0usize;
    let mut yellow_or_warm = 0usize;
    for reg in &draft.regions {
        if reg.is_lineart || reg.area < 400 {
            continue;
        }
        let r = reg.avg_rgb[0] as i32;
        let g = reg.avg_rgb[1] as i32;
        let b = reg.avg_rgb[2] as i32;
        if b > r + 18 || (r > 200 && g < 190 && b > 140) {
            blue_or_pink += reg.area;
        } else if r > 180 && g > 135 && b < 120 {
            yellow_or_warm += reg.area;
        }
    }
    if yellow_or_warm > blue_or_pink {
        354530 // 樱粉
    } else {
        364337 // 明黄
    }
}

/// 在已生成的贴纸栈中按 `meta.id` 实时重建「同形放大粗描边 / 同形柔和罩层 ↔ 对应主色面」索引配对表（抗插入/剪枝偏移！）。
#[allow(dead_code)]
fn rebuild_outline_fill_pairs(layers: &[ArtisanSticker], expand_px: f64) -> Vec<(usize, usize, f64)> {
    let mut fill_map: HashMap<String, usize> = HashMap::new();
    for (i, item) in layers.iter().enumerate() {
        if item.meta.role == "smooth_fill" {
            if let Some(key) = item.meta.id.strip_prefix("smooth_reg") {
                if let Some((reg_part, idx_part)) = key.split_once("_fill_") {
                    fill_map.insert(format!("{reg_part}_{idx_part}"), i);
                }
            }
        }
    }
    let mut pairs = Vec::new();
    for (i, item) in layers.iter().enumerate() {
        if item.meta.role == "smooth_concentric_outline" {
            if let Some(key) = item.meta.id.strip_prefix("smooth_reg") {
                if let Some((reg_part, idx_part)) = key.split_once("_out_") {
                    if let Some(&fi) = fill_map.get(&format!("{reg_part}_{idx_part}")) {
                        pairs.push((i, fi, expand_px));
                    }
                }
            }
        } else if item.meta.role == "smooth_glaze_clone" {
            if let Some(key) = item.meta.id.strip_prefix("smooth_reg") {
                if let Some((reg_part, idx_part)) = key.split_once("_glaze_") {
                    if let Some(&fi) = fill_map.get(&format!("{reg_part}_{idx_part}")) {
                        pairs.push((i, fi, 0.0));
                    }
                }
            }
        }
    }
    pairs
}

impl ArtisanEngine {
    pub fn new(cpu_only: bool) -> Self {
        Self {
            accelerator: SdfAccelerator::new(cpu_only),
        }
    }

    pub fn gpu_info(&self) -> &GpuDeviceInfo {
        self.accelerator.info()
    }

    pub fn enumerate_devices() -> Vec<GpuDeviceInfo> {
        enumerate_gpu_devices()
    }

    /// Stage 1：秒级编译极净规范赛璐璐色稿 `CelDraft` 供预审。
    pub fn compile_cel_draft(&self, img: &RgbaImage, opts: &DraftOptions) -> Result<CelDraft> {
        Ok(vision_compile_cel_draft(img, opts))
    }

    /// Stage 2~5：从 `CelDraft` 生成极净统一色块、锋利线条且 100% 通过 V1 校验的 `BlueprintProject`。
    pub fn generate_blueprint<F>(
        &self,
        draft: &CelDraft,
        opts: &SolveOptions,
        mut progress_cb: F,
    ) -> Result<BlueprintProject>
    where
        F: FnMut(SolveProgress),
    {
        let backend_label = format!("{} ({})", self.accelerator.info().backend, self.accelerator.info().name);
        let max_total = opts.max_layers.clamp(1, MAX_LAYERS);

        // 1. 客单画框 / 背景模板（自动扣除 400 层总预算）
        let tpl = build_template(opts.template_kind, &opts.template_cfg);
        let bg_stickers = tpl.bg_stickers;
        let fg_frame_stickers = tpl.fg_frame_stickers;
        let tpl_used = bg_stickers.len() + fg_frame_stickers.len();
        let avail_subject = max_total.saturating_sub(tpl_used).max(1);
        let preset_cap = opts.preset.target_cap().min(avail_subject);
        let target_total = (tpl_used + preset_cap).min(max_total);
        let grow_target = target_total.saturating_sub(6).max(tpl_used + 8).min(target_total);
        let transparent_mode =
            opts.template_kind == TemplateKind::Transparent && draft.bg_mode == BgMode::Transparent;

        progress_cb(SolveProgress {
            stage: "stage2_depth".into(),
            stage_name: "极净规范分域铺面与共享罩层".into(),
            percent: 10.0,
            layers: tpl_used,
            max_layers: max_total,
            psnr: 0.0,
            backend: backend_label.clone(),
            message: format!(
                "启动极净不透明矢量铺面（{} 组规范配方 / {} 区域，目标 ≤{} 层，后端：{}）",
                draft.recipes.len(),
                draft.regions.len(),
                target_total,
                self.accelerator.info().backend
            ),
        });

        let depth_plan = plan_depth_order(draft);

        let is_framed_tpl = matches!(
            opts.template_kind,
            TemplateKind::Polaroid
                | TemplateKind::ComicPanels
                | TemplateKind::ChineseRoundWindow
                | TemplateKind::FoldingFan
                | TemplateKind::MagazineFrame
        );
        let clip_box = if is_framed_tpl {
            Some(tpl.safe_subject_box)
        } else {
            None
        };

        let mut oc_half = OptCanvas::from_draft(
            draft,
            640,
            480,
            transparent_mode,
            opts.soft_gradient,
            &bg_stickers,
            clip_box,
        );
        let mut oc_full = OptCanvas::from_draft(
            draft,
            1280,
            960,
            transparent_mode,
            opts.soft_gradient,
            &bg_stickers,
            clip_box,
        );

        let mut all_layers: Vec<ArtisanSticker> = Vec::with_capacity(max_total);
        for (i, s) in bg_stickers.iter().enumerate() {
            all_layers.push(ArtisanSticker {
                sticker: s.clone(),
                meta: SemanticLayerMeta {
                    id: format!("tpl_bg_{i:02}"),
                    name: format!("模板底板 #{}", i + 1),
                    group: SemanticGroup::Background,
                    color_slot: ColorSlot::Background,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "template_bg".to_string(),
                },
            });
        }
        let mut locked_prefix = all_layers.len();
        let locked_suffix = fg_frame_stickers.len();

        let pruned: usize;

        if opts.solver_mode == SolverMode::SmoothVector {
            // =========================================================================
            // 模式 A：光滑矢量叠层（SmoothVector — 白言言铁律唯一肤罩 + 原生双层爱心/五角星 +
            //         两段式严格 Z 轴分层雕刻 + RTX 4090 wgpu LIVE-SDF + 达标即停！）
            // =========================================================================
            let smooth_cap_base = match opts.preset {
                QualityPreset::Lean => 148,
                QualityPreset::Artisan => 220,
                QualityPreset::Master => 280,
            };

            // 1) Z0：海报纯色底 + 5 尖角真五角星/圆点/菱形 + 原生粉白双层爱心（透底/海报通用！）
            let poster_res = extract_smooth_poster_bg_and_ornaments(draft, &depth_plan);
            let has_poster_bg = !poster_res.bg_layers.is_empty();
            for item in poster_res.bg_layers {
                if all_layers.len() + locked_suffix < max_total {
                    all_layers.push(item);
                }
            }
            for item in poster_res.ornament_layers {
                if all_layers.len() + locked_suffix < max_total {
                    all_layers.push(item);
                }
            }

            let hearts_res = extract_native_hearts(draft, &depth_plan, &poster_res.handled_region_ids);
            let has_native_hearts = !hearts_res.heart_layers.is_empty();
            let smooth_cap = if opts.preset == QualityPreset::Artisan && has_native_hearts {
                238
            } else {
                smooth_cap_base
            }
            .min(max_total);
            for item in hearts_res.heart_layers {
                if all_layers.len() + locked_suffix < max_total {
                    all_layers.push(item);
                }
            }

            let mut all_handled_z0 = poster_res.handled_region_ids.clone();
            all_handled_z0.extend_from_slice(&hearts_res.handled_region_ids);

            // 2) Z1：纯椭圆丝滑模切贴纸外描边（自动适配 Q 版纯白模切边 364341 或猫耳图樱粉模切边 354530！）
            let builtin_frame_lp = depth_plan
                .ordered
                .iter()
                .find(|lp| lp.group == SemanticGroup::Frame);
            let has_builtin_diecut = builtin_frame_lp.is_some();
            let builtin_border_pid = builtin_frame_lp
                .map(|lp| {
                    let rec = &draft.recipes[draft.regions[lp.region_id].recipe_idx];
                    PALETTE_IDS[rec.base_idx]
                })
                .unwrap_or(364341);
            let effective_die_cut = if opts.die_cut_border != DieCutBorderKind::None {
                opts.die_cut_border
            } else if has_builtin_diecut {
                DieCutBorderKind::White
            } else {
                DieCutBorderKind::None
            };
            let base_border_pid = if opts.die_cut_border != DieCutBorderKind::None {
                364341
            } else {
                builtin_border_pid
            };
            let exclude_hearts_q4 = if has_native_hearts {
                Some(hearts_res.heart_covered_q4.as_slice())
            } else {
                None
            };
            let mut deferred_die_cut: Vec<ArtisanSticker> = if effective_die_cut != DieCutBorderKind::None {
                let accent_pid = opts
                    .die_cut_accent_paster_id
                    .unwrap_or_else(|| choose_die_cut_accent(draft));
                fit_smooth_ellipse_die_cut_border_colored(
                    draft,
                    &depth_plan,
                    effective_die_cut,
                    base_border_pid,
                    accent_pid,
                    16.0,
                    26.0,
                    &all_handled_z0,
                    exclude_hearts_q4,
                )
            } else {
                Vec::new()
            };

            let z0_end = all_layers.len();
            let place_diecut_upfront = has_builtin_diecut && !deferred_die_cut.is_empty();
            if place_diecut_upfront {
                for item in deferred_die_cut.drain(..) {
                    if all_layers.len() + locked_suffix < max_total {
                        all_layers.push(item);
                    }
                }
            }

            // 为已锁定的 Z0（海报底/真五角星/真粉白爱心）和前置 Z1 模切边建立高权重零误差保护围栏！
            let mut handled_z0_mask = vec![false; draft.regions.len()];
            for &rid in &all_handled_z0 {
                if rid < handled_z0_mask.len() {
                    handled_z0_mask[rid] = true;
                }
            }
            let mut frame_region_mask = vec![false; draft.regions.len()];
            if place_diecut_upfront {
                for lp in &depth_plan.ordered {
                    if lp.group == SemanticGroup::Frame && lp.region_id < frame_region_mask.len() {
                        frame_region_mask[lp.region_id] = true;
                    }
                }
            }
            if has_poster_bg || has_native_hearts || place_diecut_upfront {
                let z0_stickers: Vec<Sticker> = all_layers[..z0_end]
                    .iter()
                    .map(|x| x.sticker.clone())
                    .collect();
                let dc_stickers: Vec<Sticker> = all_layers[z0_end..]
                    .iter()
                    .map(|x| x.sticker.clone())
                    .collect();
                let border_ci = paster_id_to_index(base_border_pid).unwrap_or(17);
                let border_px = [
                    PALETTE_RGB[border_ci][0] as f32 * CR,
                    PALETTE_RGB[border_ci][1] as f32 * CG,
                    PALETTE_RGB[border_ci][2] as f32 * CB,
                    0.0,
                ];
                let q4_w = (CANVAS_W / 4) as usize;
                let q4_h = (CANVAS_H / 4) as usize;
                for oc in [&mut oc_half, &mut oc_full] {
                    let z0_rend = if has_poster_bg || has_native_hearts {
                        Some(oc.render_all(&z0_stickers))
                    } else {
                        None
                    };
                    let dc_rend = if place_diecut_upfront {
                        Some(oc.render_all(&dc_stickers))
                    } else {
                        None
                    };
                    let inv_s = 1.0 / oc.scale;
                    for y in 0..oc.h {
                        let fy = ((y as f64 + 0.5) * inv_s).floor().min((CANVAS_H - 1) as f64) as usize;
                        let frow = fy * (CANVAS_W as usize);
                        let row = y * oc.w;
                        let qy = (fy / 4).min(q4_h - 1);
                        for x in 0..oc.w {
                            let fx = ((x as f64 + 0.5) * inv_s).floor().min((CANVAS_W - 1) as f64) as usize;
                            let i = row + x;
                            let rid = draft.label_map[frow + fx];
                            let qx = (fx / 4).min(q4_w - 1);
                            let in_heart_z0 = has_native_hearts
                                && hearts_res.heart_covered_q4[qy * q4_w + qx]
                                && (rid < 0
                                    || (rid as usize) < handled_z0_mask.len()
                                        && (handled_z0_mask[rid as usize]
                                            || frame_region_mask[rid as usize]));
                            if let Some(ref pr) = z0_rend {
                                if in_heart_z0
                                    || (rid >= 0
                                        && (rid as usize) < handled_z0_mask.len()
                                        && handled_z0_mask[rid as usize])
                                {
                                    // 天空、五角星与原生粉白爱心保持 6.0× 零误差围栏，严禁杂块溢出污染！
                                    oc.target[i] = pr[i];
                                    oc.weight[i] = 6.0;
                                    continue;
                                }
                            }
                            if let Some(ref dr) = dc_rend {
                                let is_frame = rid >= 0
                                    && (rid as usize) < frame_region_mask.len()
                                    && frame_region_mask[rid as usize];
                                let covered_by_dc = if oc.transparent_mode {
                                    dr[i][3] < oc.lambda_alpha * 0.5
                                } else {
                                    is_frame
                                };
                                if is_frame || (oc.transparent_mode && oc.fg_mask[i] < 128 && covered_by_dc) {
                                    oc.fg_mask[i] = 255;
                                    oc.target[i] = border_px;
                                    oc.weight[i] = 3.5;
                                }
                            }
                        }
                    }
                }
            }
            let dc_reserve = deferred_die_cut.len();
            let smooth_grow_target = smooth_cap
                .saturating_sub(dc_reserve + 4)
                .max(all_layers.len() + 20)
                .min(smooth_cap.saturating_sub(dc_reserve));

            // 3) 两段式严格 Z 轴分层雕刻（彻底根治肤色不均、杂色块、腊肠黑圈与气球人！）：
            //    - Z2 (Band 1)：仅拟合后发/后发暗影/衣身等位于脸部下方的结构，绝不触碰脸/眼/嘴！
            //    - Z3~Z6 (锁定五官肤色核心)：
            //        Z3 脸+脖颈 100% 纯象牙白大底 -> Z4 下巴脖影/对称粉腮红/精致嘴鼻 ->
            //        Z5 唯一 1 张共享樱粉椭圆罩层 -> Z6 宝石级多层矢量双眼（全锁定！）
            //    - Z7 (Band 2)：对剩余全部误差（前发刘海、猫耳、礼帽、皇冠、金袖口、蝴蝶结、锐利描边）
            //        执行多尺度规范纯色拟合 + RTX 4090 wgpu LIVE-SDF 联合贴边（达标即停，拉升 PSNR 至 ≥23–26 dB！）
            //    - Z8 (顶层锁定)：穿透前发刘海的锐利细眉！
            let subject_roi = if let Some([sx0, sy0, sx1, sy1]) = clip_box {
                [
                    (sx0.floor() as u32).max(poster_res.subject_roi[0].saturating_sub(8)),
                    (sy0.floor() as u32).max(poster_res.subject_roi[1].saturating_sub(8)),
                    (sx1.ceil() as u32).min((poster_res.subject_roi[2] + 8).min(CANVAS_W)),
                    (sy1.ceil() as u32).min((poster_res.subject_roi[3] + 8).min(CANVAS_H)),
                ]
            } else if has_poster_bg {
                poster_res.subject_roi
            } else if transparent_mode || draft.bg_mode != BgMode::Keep {
                [
                    draft.fg_bbox[0].saturating_sub(10),
                    draft.fg_bbox[1].saturating_sub(10),
                    (draft.fg_bbox[2] + 10).min(CANVAS_W),
                    (draft.fg_bbox[3] + 10).min(CANVAS_H),
                ]
            } else {
                [0, 0, CANVAS_W, CANVAS_H]
            };

            let face_bundle = generate_face_vectors(draft);
            let (face_base_layers, face_shadow_layers) = build_face_base_and_shadow_layers(draft, &depth_plan);
            let has_facial_core = !face_base_layers.is_empty() || !face_bundle.eyes_and_brows.is_empty();

            // 3.1) Z2 (Band 1)：区域几何冷启动 + 规范主干（保持 unlocked 位于锁定脸核 Z3..Z6 之下，Stage 4 全分辨率 GPU 联合拉齐！）
            let mut band1_region_mask = vec![false; draft.regions.len()];
            let mut band1_rids: Vec<usize> = Vec::new();
            let mut band2_rids: Vec<usize> = Vec::new();
            let mut band1_area = 0usize;
            let mut total_subj_area = 0usize;
            for lp in &depth_plan.ordered {
                let rid = lp.region_id;
                if rid < handled_z0_mask.len() && (handled_z0_mask[rid] || frame_region_mask[rid]) {
                    continue;
                }
                let reg = &draft.regions[rid];
                if !reg.is_lineart {
                    total_subj_area += reg.area;
                    if lp.z_tier == 2 {
                        band1_region_mask[rid] = true;
                        band1_rids.push(rid);
                        band1_area += reg.area;
                    } else if lp.z_tier >= 5
                        && !matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow | ColorSlot::Eyes)
                    {
                        band2_rids.push(rid);
                    }
                }
            }

            let band1_start = all_layers.len();
            if has_facial_core && band1_area >= 3_500 {
                // 按 Band 1 真实面积占比动态分配预算（猫耳图约 8~12 层给脖后阴影，Q版芙宁娜约 30~44 层给衣身与后长发！）
                let b1_frac = (band1_area as f64 / total_subj_area.max(1) as f64).clamp(0.06, 0.40);
                let mut oc_b1 = OptCanvas::from_draft(
                    draft,
                    640,
                    480,
                    transparent_mode,
                    opts.soft_gradient,
                    &bg_stickers,
                    clip_box,
                );
                let prefix_stickers: Vec<Sticker> = all_layers.iter().map(|x| x.sticker.clone()).collect();
                let pre_rend = oc_b1.render_all(&prefix_stickers);
                let inv_s = 1.0 / oc_b1.scale;
                let fbox_b1 = draft.face.as_ref().map(|f| f.face_box);
                for y in 0..oc_b1.h {
                    let fy = ((y as f64 + 0.5) * inv_s).floor().min((CANVAS_H - 1) as f64) as usize;
                    let frow = fy * (CANVAS_W as usize);
                    let row = y * oc_b1.w;
                    let yu = fy as u32;
                    for x in 0..oc_b1.w {
                        let fx = ((x as f64 + 0.5) * inv_s).floor().min((CANVAS_W - 1) as f64) as usize;
                        let i = row + x;
                        let rid = draft.label_map[frow + fx];
                        if rid < 0 {
                            continue;
                        }
                        let ru = rid as usize;
                        if handled_z0_mask[ru] || frame_region_mask[ru] {
                            oc_b1.target[i] = pre_rend[i];
                            oc_b1.weight[i] = 6.0;
                        } else if !band1_region_mask[ru] {
                            // 仅在脸部下巴包围盒内允许 Band 1 自由藏边（weight=0）；
                            // 其余前发/礼帽/手臂区域设温和约束，严禁 Band 1 把大深蓝块甩满整张画布！
                            let in_face_tuck = fbox_b1
                                .map(|[fx0, fy0, fx1, fy1]| {
                                    (fx as u32) >= fx0 && (fx as u32) < fx1 && yu >= fy0 && yu < fy1 + 24
                                })
                                .unwrap_or(false);
                            if in_face_tuck {
                                oc_b1.weight[i] = 0.0;
                            } else {
                                oc_b1.target[i] = pre_rend[i];
                                oc_b1.weight[i] = 1.6;
                            }
                        }
                    }
                }
                let band1_quota = ((smooth_grow_target.saturating_sub(all_layers.len()) as f64) * b1_frac)
                    .round()
                    .clamp(8.0, 38.0) as usize;
                let band1_cap = (all_layers.len() + band1_quota).min(smooth_grow_target);
                // 先按 TriMask 洁净 6 形冷启动 Band 1 大区块
                let b1_seeds = seed_smooth_band_regions(
                    draft,
                    &depth_plan,
                    &band1_rids,
                    (band1_quota / 2).clamp(4, 16),
                    2,
                    "b1_seed",
                );
                for s in b1_seeds {
                    if all_layers.len() < band1_cap {
                        all_layers.push(s);
                    }
                }
                let mut cur_b1 = oc_b1.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
                let mut b1_step = 0u64;
                while all_layers.len() < band1_cap {
                    let frac = (all_layers.len() - band1_start) as f64 / band1_quota.max(1) as f64;
                    let max_sz = if frac < 0.35 { 240.0 } else if frac < 0.70 { 135.0 } else { 72.0 };
                    let ins_pos = all_layers.len();
                    let added = oc_b1.add_best_opaque_canonical_append(
                        &mut cur_b1,
                        &mut all_layers,
                        ins_pos,
                        band1_cap,
                        subject_roi,
                        12.0,
                        max_sz,
                        200,
                        14,
                        true,
                        true,
                        480001u64 + b1_step.wrapping_mul(7919),
                        SemanticGroup::Outfit,
                        ColorSlot::OutfitMain,
                        "后景服饰主干",
                    );
                    b1_step += 1;
                    if added == 0 {
                        break;
                    }
                }
                oc_b1.global_joint_refine(&mut all_layers, band1_start, 0, false, true, None);
            }
            let mut facial_start = all_layers.len();

            // 3.2) Z3~Z6 锁定五官肤色核心：
            //      Z3 脸颈 100% 纯白大底 -> Z4 下巴脖影 + 嘴鼻 + 对称粉腮红 -> Z5 唯一共享粉罩 -> Z6 宝石多层双眼！
            let mut facial_core: Vec<ArtisanSticker> = Vec::new();
            facial_core.extend(face_base_layers);
            facial_core.extend(face_shadow_layers);
            facial_core.extend(face_bundle.under_glaze.clone());
            // 白言言铁律：在 Z4 之后、Z6 之前插入唯一 1 张光滑椭圆共享肤色罩层（Z5）！
            insert_shared_skin_glaze(&mut facial_core, draft, smooth_cap);
            facial_core.extend(face_bundle.eyes_and_brows.clone());
            for item in facial_core {
                if all_layers.len() + locked_suffix < max_total {
                    all_layers.push(item);
                }
            }

            // b2_insert_floor 锚定在 Z6 之上（新 Band 2 层只插 Z7）；
            // locked_prefix 锚定在 band1_start（Z3..Z6 全部 locked=true 居中不动，Stage 4 GPU 同时精修 Band 1 与 Band 2！）
            let mut b2_insert_floor = all_layers.len();
            locked_prefix = band1_start;

            // Z6 宝石双眼与 Z4 嘴唇已锁定：屏蔽 Band 2 眼框专属红/蓝瞳色卡，彻底杜绝白刘海上冒出红色/洋红杂条！
            if has_facial_core {
                oc_half.eye_swatches = oc_half.canonical_swatches.clone();
                oc_full.eye_swatches = oc_full.canonical_swatches.clone();
                oc_half.mouth_swatches = oc_half.canonical_swatches.clone();
                oc_full.mouth_swatches = oc_full.canonical_swatches.clone();
            }

            // 附加顶部客单画框（locked_suffix）
            for (i, s) in fg_frame_stickers.iter().enumerate() {
                all_layers.push(ArtisanSticker {
                    sticker: s.clone(),
                    meta: SemanticLayerMeta {
                        id: format!("tpl_fg_{i:02}"),
                        name: format!("客单画框 #{}", i + 1),
                        group: SemanticGroup::Frame,
                        color_slot: ColorSlot::Frame,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "template_frame".to_string(),
                    },
                });
            }

            // 3.3) 奶油级均匀肤色 + 宝石五官绝对零误差围栏：
            //      将 Z3~Z6 已经完美渲染出的净肤像素、下巴脖影、对称腮红、精致嘴唇与宝石双眼
            //      在 oc_half & oc_full 上全部设为 target = 当前渲染值、weight = 9.0！
            //      → Band 2 (Z7) 100% 专注雕刻前发刘海、猫耳、礼帽、皇冠、金袖口、蝴蝶结与锐利描边，
            //         绝对不会往脸上/眼上拍任何一块杂色方块！
            if has_facial_core {
                let prefix_stickers: Vec<Sticker> = all_layers[..b2_insert_floor]
                    .iter()
                    .map(|x| x.sticker.clone())
                    .collect();
                let eye_boxes: Vec<[u32; 4]> = draft
                    .face
                    .as_ref()
                    .map(|f| [f.left_eye, f.right_eye].into_iter().flatten().collect())
                    .unwrap_or_default();
                let mbox_opt = draft.face.as_ref().and_then(|f| f.mouth_box);
                let fbox_opt = draft.face.as_ref().map(|f| f.face_box);
                for oc in [&mut oc_half, &mut oc_full] {
                    let rend = oc.render_all(&prefix_stickers);
                    let inv_s = 1.0 / oc.scale;
                    for y in 0..oc.h {
                        let fy = ((y as f64 + 0.5) * inv_s).floor().min((CANVAS_H - 1) as f64) as usize;
                        let frow = fy * (CANVAS_W as usize);
                        let row = y * oc.w;
                        let yu = fy as u32;
                        for x in 0..oc.w {
                            let fx = ((x as f64 + 0.5) * inv_s).floor().min((CANVAS_W - 1) as f64) as usize;
                            let fi = frow + fx;
                            let rid = draft.label_map[fi];
                            let xu = fx as u32;
                            let i = row + x;

                            let is_front_hair_or_line = (rid >= 0
                                && matches!(
                                    draft.regions[rid as usize].slot,
                                    ColorSlot::HairBase | ColorSlot::HairShadow
                                ))
                                || draft.lineart_mask[fi] >= 125;
                            // 紧致椭圆眼眶护栏（仅锁真实眼球核心，完全放行双眼间与额头垂落的 W 形白刘海尖！）
                            let in_eye = eye_boxes.iter().any(|&[x0, y0, x1, y1]| {
                                let ecx = 0.5 * (x0 + x1) as f32;
                                let ecy = 0.5 * (y0 + y1) as f32;
                                let erx = (0.42 * (x1 - x0) as f32).max(8.0);
                                let ery = (0.40 * (y1 - y0) as f32).max(8.0);
                                let dx = (xu as f32 - ecx) / erx;
                                let dy = (yu as f32 - ecy) / ery;
                                dx * dx + dy * dy <= 1.0
                            });
                            let in_mouth = mbox_opt
                                .map(|[mx0, my0, mx1, my1]| {
                                    let mcx = 0.5 * (mx0 + mx1) as f32;
                                    let mcy = 0.5 * (my0 + my1) as f32;
                                    let mrx = (0.44 * (mx1 - mx0) as f32).max(8.0);
                                    let mry = (0.42 * (my1 - my0) as f32).max(8.0);
                                    let dx = (xu as f32 - mcx) / mrx;
                                    let dy = (yu as f32 - mcy) / mry;
                                    dx * dx + dy * dy <= 1.0
                                })
                                .unwrap_or(false);
                            if (in_eye || in_mouth) && !is_front_hair_or_line {
                                oc.target[i] = rend[i];
                                oc.weight[i] = 9.0;
                                continue;
                            }

                            if rid < 0 || draft.lineart_mask[fi] >= 115 {
                                continue;
                            }
                            let reg = &draft.regions[rid as usize];
                            let in_face_neck = fbox_opt
                                .map(|[fx0, fy0, fx1, fy1]| {
                                    let fh = fy1.saturating_sub(fy0);
                                    let fw = fx1.saturating_sub(fx0);
                                    xu >= fx0.saturating_sub(fw / 4)
                                        && xu < (fx1 + fw / 4).min(CANVAS_W)
                                        && yu >= fy0
                                        && yu < (fy1 + fh).min(CANVAS_H)
                                })
                                .unwrap_or(false);
                            if in_face_neck && (reg.slot == ColorSlot::Skin || reg.slot == ColorSlot::SkinShadow) {
                                // 保护全部平滑覆盖的奶油脸颊、双颊粉腮红与脖颈柔影（仅放行外沿暗下巴线！）
                                oc.target[i] = rend[i];
                                oc.weight[i] = 9.0;
                            }
                        }
                    }
                }
            }

            // 4) Z7 (Band 2)：精简冷启动大区块（仅占 ≤16 层），将 ≥78% 预算交由全威力 Stage 3A 多尺度精补 + RTX 4090 GPU 贴边！
            let b2_full_cap = smooth_grow_target.saturating_sub(face_bundle.brows_over_hair.len());
            let b2_seed_cap = (b2_full_cap.saturating_sub(all_layers.len()) / 5).clamp(6, 16);
            let b2_seeds = seed_smooth_band_regions(
                draft,
                &depth_plan,
                &band2_rids,
                b2_seed_cap,
                2,
                "b2_seed",
            );
            for s in b2_seeds {
                if all_layers.len() < b2_full_cap {
                    let ins = all_layers.len() - locked_suffix;
                    all_layers.insert(ins, s);
                }
            }
            // 对 Band 1 + Band 2 冷启动底形先做一次快速 640×480 联合对齐，彻底贴合边缘！
            oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, None);

            let b2_start = all_layers.len();
            let s3a_target = (b2_start
                + ((b2_full_cap.saturating_sub(b2_start) as f64 * 0.60).round() as usize))
                .min(b2_full_cap);
            let mut cur_half = oc_half.render_all(
                &all_layers[..all_layers.len() - locked_suffix]
                    .iter()
                    .map(|x| x.sticker.clone())
                    .collect::<Vec<_>>(),
            );
            let mut step_s3a = 0u64;
            let mut prev_psnr = oc_half.compute_psnr(&cur_half);
            let mut stall_cnt = 0usize;
            while all_layers.len() < s3a_target {
                let frac = (all_layers.len().saturating_sub(b2_start)) as f64
                    / (s3a_target.saturating_sub(b2_start)).max(1) as f64;
                let max_sz = if frac < 0.22 {
                    320.0
                } else if frac < 0.48 {
                    190.0
                } else if frac < 0.76 {
                    110.0
                } else {
                    62.0
                };
                let min_sz = if frac < 0.22 { 16.0 } else if frac < 0.48 { 12.0 } else { 10.0 };
                let ins_pos = all_layers.len() - locked_suffix;
                let added = oc_half.add_best_opaque_canonical_append(
                    &mut cur_half,
                    &mut all_layers,
                    ins_pos,
                    s3a_target,
                    subject_roi,
                    min_sz,
                    max_sz,
                    260,
                    18,
                    true,
                    true,
                    520001u64 + step_s3a.wrapping_mul(7919),
                    SemanticGroup::FrontHair,
                    ColorSlot::HairBase,
                    "光滑规范主干",
                );
                step_s3a += 1;
                if added == 0 {
                    break;
                }
                if step_s3a % 20 == 0 {
                    let p_now = oc_half.compute_psnr(&cur_half);
                    if p_now >= 28.2 {
                        break; // 达标即停，绝不凑废层！
                    }
                    if p_now >= 26.2 && p_now - prev_psnr < 0.08 && all_layers.len() >= b2_start + 50 {
                        stall_cnt += 1;
                        if stall_cnt >= 2 {
                            break;
                        }
                    } else {
                        stall_cnt = 0;
                    }
                    prev_psnr = p_now;
                }
                if step_s3a % 26 == 0 {
                    oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, None);
                    cur_half = oc_half.render_all(
                        &all_layers[..all_layers.len() - locked_suffix]
                            .iter()
                            .map(|x| x.sticker.clone())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, Some(&self.accelerator));

            let cur_s2 = oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
            let mut prev_psnr = oc_full.compute_psnr(&cur_s2);
            progress_cb(SolveProgress {
                stage: "stage3_focus".into(),
                stage_name: "精准饰品与锋利发丝精雕".into(),
                percent: 55.0,
                layers: all_layers.len(),
                max_layers: max_total,
                psnr: prev_psnr,
                backend: backend_label.clone(),
                message: format!(
                    "两段式规范主干完成（{} 层，色稿保真 {:.2} dB），进入高分辨率饰品与锐利描边精雕",
                    all_layers.len(),
                    prev_psnr
                ),
            });

            // 5) Stage 3B：1280×960 丝滑负空间细描边（猫耳/刘海/呆毛/发束 2~4px 锐利曲线！）+ 皇冠/金袖口/胸针精细补全
            if opts.outline_width > 0.25 && draft.lineart_style != LineartStyle::None {
                let line_pairs = match opts.preset {
                    QualityPreset::Lean => 5,
                    QualityPreset::Artisan => 12,
                    QualityPreset::Master => 16,
                };
                for li in 0..line_pairs {
                    if all_layers.len() + 2 > b2_full_cap {
                        break;
                    }
                    let added = oc_full.insert_paired_carved_thin_line(
                        &mut all_layers,
                        b2_insert_floor,
                        locked_suffix,
                        b2_full_cap,
                        subject_roi,
                        72,
                        850001u64 + (li as u64) * 43271,
                        SemanticGroup::Accessories,
                        "锐利发丝描边",
                        true,
                    );
                    if added == 0 {
                        break;
                    }
                }
            }

            let mut g_step = 0u64;
            let mut stall_cnt = 0usize;
            let has_large_b1 = facial_start > band1_start + 6 && band1_area * 4 >= total_subj_area.max(1);
            let s3b_start_len = all_layers.len();
            while all_layers.len() < b2_full_cap {
                let s3b_frac = (all_layers.len().saturating_sub(s3b_start_len)) as f64
                    / (b2_full_cap.saturating_sub(s3b_start_len)).max(1) as f64;
                // 前半段允许 128px 大图形垫入整组填色正下方(locked_prefix)做平滑外描边，后半段精雕 10~72px 皇冠/袖口/发丝！
                let cur_max_sz = if s3b_frac < 0.45 { 128.0 } else { 72.0 };
                let target_b1 = has_large_b1 && g_step % 4 == 2;
                let added = if target_b1 {
                    let b1_suffix = all_layers.len().saturating_sub(facial_start);
                    let inc = oc_full.insert_depth_aware_clean(
                        &mut all_layers,
                        band1_start,
                        b1_suffix,
                        b2_full_cap,
                        subject_roi,
                        10.0,
                        cur_max_sz,
                        5,
                        68,
                        10,
                        true,
                        false,
                        true,
                        920001u64 + g_step * 37337,
                        SemanticGroup::Outfit,
                        ColorSlot::OutfitMain,
                        "后景服饰精雕",
                    );
                    facial_start += inc;
                    b2_insert_floor += inc;
                    inc
                } else {
                    oc_full.insert_depth_aware_clean(
                        &mut all_layers,
                        b2_insert_floor,
                        locked_suffix,
                        b2_full_cap,
                        subject_roi,
                        10.0,
                        cur_max_sz,
                        7,
                        72,
                        12,
                        true,
                        false,
                        true,
                        920001u64 + g_step * 37337,
                        SemanticGroup::Accessories,
                        ColorSlot::OutfitAccent,
                        "高清饰品与垫底描边",
                    )
                };
                g_step += 1;
                if added == 0 {
                    break;
                }
                if g_step % 14 == 0 {
                    let cur_now = oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
                    let p_now = oc_full.compute_psnr(&cur_now);
                    if p_now >= 28.2 {
                        break;
                    }
                    if p_now >= 26.2 && p_now - prev_psnr < 0.08 {
                        stall_cnt += 1;
                        if stall_cnt >= 2 {
                            break;
                        }
                    } else {
                        stall_cnt = 0;
                    }
                    prev_psnr = p_now;
                }
            }

            // 6) Stage 4：RTX 4090 wgpu LIVE-SDF 4 轮全分辨率联合贴边（同时精修 Band 1 + Band 2，Z3..Z6 锁定居中！）+ 2 轮保护式重生
            let smooth_rounds = opts
                .sdf_rounds_override
                .unwrap_or_else(|| match opts.preset {
                    QualityPreset::Lean => 3,
                    QualityPreset::Artisan => 4,
                    QualityPreset::Master => 5,
                })
                .clamp(1, 6);
            for r in 0..smooth_rounds {
                let ultra = r >= smooth_rounds / 2;
                let use_gpu = if r == 0 || r + 1 == smooth_rounds {
                    Some(&self.accelerator)
                } else {
                    None
                };
                let contribs = oc_full.global_joint_refine(
                    &mut all_layers,
                    locked_prefix,
                    locked_suffix,
                    ultra,
                    true,
                    use_gpu,
                );
                if r < 2 && all_layers.len() > b2_insert_floor + locked_suffix + 24 {
                    let active_end = all_layers.len() - locked_suffix;
                    let mut idxs: Vec<usize> = (b2_insert_floor..active_end)
                        .filter(|&k| {
                            !all_layers[k].meta.locked
                                && !all_layers[k].meta.is_glaze
                                && all_layers[k].meta.role != "paired_carve"
                                && all_layers[k].meta.role != "pair_base"
                                && all_layers[k].meta.role != "pair_glaze"
                        })
                        .collect();
                    idxs.sort_by(|&a, &b| {
                        let sa = contribs[a] * (1.0 + 0.0004 * all_layers[a].sticker.area());
                        let sb = contribs[b] * (1.0 + 0.0004 * all_layers[b].sticker.area());
                        sa.total_cmp(&sb)
                    });
                    let n_drop = (idxs.len() / 12).clamp(4, 14);
                    let mut drop_flags = vec![false; all_layers.len()];
                    for &k in idxs.iter().take(n_drop) {
                        drop_flags[k] = true;
                    }
                    let mut kept = Vec::with_capacity(all_layers.len());
                    for (k, item) in all_layers.into_iter().enumerate() {
                        if !drop_flags[k] {
                            kept.push(item);
                        }
                    }
                    all_layers = kept;
                    let mut rs = 0u64;
                    while all_layers.len() < b2_full_cap {
                        let added = oc_full.insert_depth_aware_clean(
                            &mut all_layers,
                            b2_insert_floor,
                            locked_suffix,
                            b2_full_cap,
                            subject_roi,
                            10.0,
                            68.0,
                            6,
                            68,
                            12,
                            true,
                            false,
                            true,
                            960001u64 + (r as u64) * 100003 + rs * 21317,
                            SemanticGroup::Accessories,
                            ColorSlot::OutfitMain,
                            "光滑精雕重生",
                        );
                        rs += 1;
                        if added == 0 {
                            break;
                        }
                    }
                }
                let cur_r = oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
                let psnr_r = oc_full.compute_psnr(&cur_r);
                let pct = 62.0 + 30.0 * ((r + 1) as f32 / smooth_rounds.max(1) as f32);
                progress_cb(SolveProgress {
                    stage: "stage4_sdf".into(),
                    stage_name: "跨显卡 LIVE-SDF 光滑贴边".into(),
                    percent: pct.min(92.0),
                    layers: all_layers.len(),
                    max_layers: max_total,
                    psnr: psnr_r,
                    backend: backend_label.clone(),
                    message: format!(
                        "第 {}/{} 轮光滑 SDF 贴边完成（{} 层，色稿保真 {:.2} dB）",
                        r + 1,
                        smooth_rounds,
                        all_layers.len(),
                        psnr_r
                    ),
                });
            }

            // 7) Stage 5：精确可见性零废层剪枝 + 置于前发顶层的 Z8 锐利细眉！
            pruned = oc_full.prune_and_enforce_purity(&mut all_layers, locked_prefix, locked_suffix);
            let brow_ins = all_layers.len().saturating_sub(locked_suffix);
            for (bi, item) in face_bundle.brows_over_hair.into_iter().enumerate() {
                if all_layers.len() < max_total {
                    all_layers.insert(brow_ins + bi, item);
                }
            }

            // 8) Stage 5 收官：将用户外加的纯椭圆模切贴纸边垫入角色主体正下方（位于 Z0 之上！）
            if !deferred_die_cut.is_empty() {
                let dc_ins = z0_end.min(all_layers.len());
                for (di, item) in deferred_die_cut.into_iter().enumerate() {
                    if all_layers.len() < max_total {
                        all_layers.insert(dc_ins + di, item);
                    }
                }
            }
        } else {
            // =========================================================================
            // 模式 B：精细几何雕刻（FineCarve — 适合复杂折纸/多面体/高密写实精雕）
            // =========================================================================
            let base_decomp_budget = ((preset_cap as f64) * 0.38).round().clamp(24.0, 128.0) as usize;
            let mut subject_layers = decompose_cel_draft(draft, &depth_plan, base_decomp_budget);
            insert_shared_skin_glaze(&mut subject_layers, draft, preset_cap);
            insert_shared_canonical_glazes(&mut subject_layers, draft, &depth_plan, preset_cap);

            if opts.die_cut_border != DieCutBorderKind::None {
                let sil_cands: Vec<Sticker> = subject_layers
                    .iter()
                    .filter(|x| !x.meta.is_glaze && x.sticker.area() >= 1500.0)
                    .map(|x| x.sticker.clone())
                    .take(14)
                    .collect();
                let accent_pid = opts
                    .die_cut_accent_paster_id
                    .unwrap_or_else(|| choose_die_cut_accent(draft));
                let dc_stickers = build_die_cut_border_stickers(
                    &sil_cands,
                    opts.die_cut_border,
                    accent_pid,
                    16.0,
                    24.0,
                );
                for (di, ds) in dc_stickers.into_iter().take(24).enumerate() {
                    if all_layers.len() + subject_layers.len() + locked_suffix >= max_total {
                        break;
                    }
                    all_layers.push(ArtisanSticker {
                        sticker: ds,
                        meta: SemanticLayerMeta {
                            id: format!("die_cut_{di:02}"),
                            name: format!("模切贴纸外描边 #{}", di + 1),
                            group: SemanticGroup::Frame,
                            color_slot: ColorSlot::Frame,
                            visible: true,
                            locked: true,
                            is_glaze: false,
                            role: "die_cut_border".to_string(),
                        },
                    });
                }
                locked_prefix = all_layers.len();
            }

            all_layers.extend(subject_layers);
            for (i, s) in fg_frame_stickers.iter().enumerate() {
                all_layers.push(ArtisanSticker {
                    sticker: s.clone(),
                    meta: SemanticLayerMeta {
                        id: format!("tpl_fg_{i:02}"),
                        name: format!("客单画框 #{}", i + 1),
                        group: SemanticGroup::Frame,
                        color_slot: ColorSlot::Frame,
                        visible: true,
                        locked: true,
                        is_glaze: false,
                        role: "template_frame".to_string(),
                    },
                });
            }

            let s1_append_seeds = match opts.preset {
                QualityPreset::Lean => 220,
                QualityPreset::Artisan => 260,
                QualityPreset::Master => 340,
            };
            let s1_append_topk = match opts.preset {
                QualityPreset::Lean => 16,
                QualityPreset::Artisan => 18,
                QualityPreset::Master => 22,
            };
            let full_seeds = match opts.preset {
                QualityPreset::Lean => 56,
                QualityPreset::Artisan => 72,
                QualityPreset::Master => 96,
            };

            // 3. Stage 3A：640×480 100% 不透明规范色多尺度精补（彻底零半透明叠脏，先把洁净大色块补齐！）
            oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, None);
            let fg_roi = if let Some([sx0, sy0, sx1, sy1]) = clip_box {
                [
                    (sx0.floor() as u32).max(draft.fg_bbox[0].saturating_sub(8)),
                    (sy0.floor() as u32).max(draft.fg_bbox[1].saturating_sub(8)),
                    (sx1.ceil() as u32).min((draft.fg_bbox[2] + 8).min(CANVAS_W)),
                    (sy1.ceil() as u32).min((draft.fg_bbox[3] + 8).min(CANVAS_H)),
                ]
            } else if transparent_mode || draft.bg_mode != BgMode::Keep {
                [
                    draft.fg_bbox[0].saturating_sub(14),
                    draft.fg_bbox[1].saturating_sub(14),
                    (draft.fg_bbox[2] + 14).min(CANVAS_W),
                    (draft.fg_bbox[3] + 14).min(CANVAS_H),
                ]
            } else {
                [0, 0, CANVAS_W, CANVAS_H]
            };

            let s3a_ratio = if opts.preset == QualityPreset::Lean { 0.76 } else { 0.70 };
            let s3a_target = (locked_prefix + locked_suffix + ((preset_cap as f64 * s3a_ratio).round() as usize))
                .min(grow_target);
            let s3a_start = all_layers.len();
            let mut cur_half = oc_half.render_all(
                &all_layers[..all_layers.len() - locked_suffix]
                    .iter()
                    .map(|x| x.sticker.clone())
                    .collect::<Vec<_>>(),
            );
            let mut step_s3a = 0u64;
            while all_layers.len() < s3a_target {
                let frac = (all_layers.len().saturating_sub(s3a_start)) as f64
                    / (s3a_target.saturating_sub(s3a_start)).max(1) as f64;
                let max_sz = if frac < 0.18 {
                    380.0
                } else if frac < 0.44 {
                    230.0
                } else if frac < 0.72 {
                    135.0
                } else {
                    82.0
                };
                let min_sz = if frac < 0.18 { 20.0 } else if frac < 0.42 { 14.0 } else { 10.0 };
                let ins_pos = all_layers.len() - locked_suffix;
                let added = oc_half.add_best_opaque_canonical_append(
                    &mut cur_half,
                    &mut all_layers,
                    ins_pos,
                    s3a_target,
                    fg_roi,
                    min_sz,
                    max_sz,
                    s1_append_seeds,
                    s1_append_topk,
                    frac < 0.55,
                    true,
                    420001u64 + step_s3a.wrapping_mul(7919),
                    SemanticGroup::Outfit,
                    ColorSlot::OutfitMain,
                    "规范纯色块",
                );
                step_s3a += 1;
                if added == 0 {
                    break;
                }
                if step_s3a % 28 == 0 {
                    oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, None);
                    cur_half = oc_half.render_all(
                        &all_layers[..all_layers.len() - locked_suffix]
                            .iter()
                            .map(|x| x.sticker.clone())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            oc_half.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, false, true, Some(&self.accelerator));

            let cur_h = oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
            let psnr_s3a = oc_full.compute_psnr(&cur_h);
            progress_cb(SolveProgress {
                stage: "stage3_focus".into(),
                stage_name: "五官专精与锋利线条雕刻".into(),
                percent: 45.0,
                layers: all_layers.len(),
                max_layers: max_total,
                psnr: psnr_s3a,
                backend: backend_label.clone(),
                message: format!("100% 纯净规范色块铺面完成（{} 层，色稿保真 {:.2} dB），进入五官与锋利线条精雕", all_layers.len(), psnr_s3a),
            });

            // 4. Stage 3B：1280×960 五官精雕 + 高分辨率清晰线稿成对负空间裁切！
            if let Some(face) = &draft.face {
                let face_budget = ((preset_cap as f64 * 0.18).round() as usize).clamp(12, 48);
                let face_target = (all_layers.len() + face_budget).min(grow_target);

                let has_locked_mouth_s3b = all_layers.iter().any(|x| x.meta.role == "mouth_stroke")
                    && all_layers.iter().any(|x| x.meta.role == "mouth_carve");
                if !has_locked_mouth_s3b {
                    if let Some(mb) = face.mouth_box {
                        for pi in 0..2 {
                            if all_layers.len() + 3 > face_target {
                                break;
                            }
                            let added = oc_full.insert_paired_carved_thin_line(
                                &mut all_layers,
                                locked_prefix,
                                locked_suffix,
                                face_target,
                                mb,
                                full_seeds + 24,
                                710001u64 + pi * 91193,
                                SemanticGroup::FaceLineart,
                                "微笑精雕",
                                false,
                            );
                            if added == 0 { break; }
                        }
                    }
                }

                let eye_boxes: Vec<[u32; 4]> = [face.left_eye, face.right_eye].into_iter().flatten().collect();
                let per_eye_quota = if !eye_boxes.is_empty() {
                    ((face_target.saturating_sub(all_layers.len())) / (eye_boxes.len() + 1)).clamp(4, 16)
                } else {
                    0
                };
                for (ei, &eb) in eye_boxes.iter().enumerate() {
                    if all_layers.len() + 3 <= face_target {
                        oc_full.insert_paired_carved_thin_line(
                            &mut all_layers,
                            locked_prefix,
                            locked_suffix,
                            face_target,
                            eb,
                            full_seeds + 12,
                            750001u64 + (ei as u64) * 31337,
                            SemanticGroup::Eyes,
                            "睫毛弧线",
                            false,
                        );
                    }
                    let mut e_used = 0usize;
                    let mut e_step = 0u64;
                    while e_used < per_eye_quota && all_layers.len() < face_target {
                        let added = oc_full.insert_depth_aware_clean(
                            &mut all_layers,
                            locked_prefix,
                            locked_suffix,
                            face_target,
                            eb,
                            10.0,
                            46.0,
                            6,
                            full_seeds,
                            12,
                            true,
                            false,
                            false,
                            810001u64 + (ei as u64) * 99991 + e_step * 13331,
                            SemanticGroup::Eyes,
                            ColorSlot::Eyes,
                            "眉眼高光",
                        );
                        e_step += 1;
                        if added == 0 { break; }
                        e_used += added;
                    }
                }
            }

            // 4.2 高分辨率清晰暗线（发束分割线、二次元外描边、折纸折线）成对同色裁切精雕！
            if draft.lineart_style != LineartStyle::None {
                let line_pairs = match opts.preset {
                    QualityPreset::Lean => 5,
                    QualityPreset::Artisan => 12,
                    QualityPreset::Master => 18,
                };
                for li in 0..line_pairs {
                    if all_layers.len() + 2 > grow_target {
                        break;
                    }
                    let added = oc_full.insert_paired_carved_thin_line(
                        &mut all_layers,
                        locked_prefix,
                        locked_suffix,
                        grow_target,
                        fg_roi,
                        full_seeds + 16,
                        840001u64 + (li as u64) * 43271,
                        SemanticGroup::Accessories,
                        "锋利描边",
                        true,
                    );
                    if added == 0 {
                        break;
                    }
                }
            }

            // 4.3 用剩余预算在 1280×960 全图补齐 100% 不透明规范细节切面
            let mut g_step = 0u64;
            while all_layers.len() < grow_target {
                let added = oc_full.insert_depth_aware_clean(
                    &mut all_layers,
                    locked_prefix,
                    locked_suffix,
                    grow_target,
                    fg_roi,
                    10.0,
                    78.0,
                    6,
                    full_seeds,
                    12,
                    true,
                    false,
                    true,
                    910001u64 + g_step * 37337,
                    SemanticGroup::Accessories,
                    ColorSlot::OutfitAccent,
                    "高清纯色切面",
                );
                g_step += 1;
                if added == 0 { break; }
            }

            // 5. Stage 4：多轮全图块撤销联合精修 + 跨显卡 wgpu LIVE-SDF 边缘拉齐 + Z 序重排 + 保护式剪枝重生
            let rounds = opts
                .sdf_rounds_override
                .unwrap_or_else(|| opts.preset.refine_rounds());
            let prune_respawn_rounds = match opts.preset {
                QualityPreset::Lean => 2,
                QualityPreset::Artisan => 2,
                QualityPreset::Master => 3,
            };

            for r in 0..rounds {
                let ultra = r >= rounds / 2;
                let use_gpu = if r == 0 || r + 1 == rounds {
                    Some(&self.accelerator)
                } else {
                    None
                };
                let contribs = oc_full.global_joint_refine(
                    &mut all_layers,
                    locked_prefix,
                    locked_suffix,
                    ultra,
                    true,
                    use_gpu,
                );

                if r < prune_respawn_rounds && all_layers.len() > locked_prefix + locked_suffix + 24 {
                    let active_end = all_layers.len() - locked_suffix;
                    let mut idxs: Vec<usize> = (locked_prefix..active_end)
                        .filter(|&k| {
                            !all_layers[k].meta.locked
                                && !all_layers[k].meta.is_glaze
                                && all_layers[k].meta.role != "paired_carve"
                                && all_layers[k].meta.group != SemanticGroup::FaceLineart
                        })
                        .collect();
                    idxs.sort_by(|&a, &b| {
                        let sa = contribs[a] * (1.0 + 0.0005 * all_layers[a].sticker.area());
                        let sb = contribs[b] * (1.0 + 0.0005 * all_layers[b].sticker.area());
                        sa.total_cmp(&sb)
                    });
                    let n_drop = (idxs.len() / 16).clamp(2, 14);
                    let mut drop_flags = vec![false; all_layers.len()];
                    for &k in idxs.iter().take(n_drop) {
                        drop_flags[k] = true;
                    }
                    let mut kept = Vec::with_capacity(all_layers.len());
                    for (k, item) in all_layers.into_iter().enumerate() {
                        if !drop_flags[k] {
                            kept.push(item);
                        }
                    }
                    all_layers = kept;

                    let mut rs = 0u64;
                    while all_layers.len() < grow_target {
                        let roi = if let Some(face) = &draft.face {
                            if rs % 3 == 0 {
                                face.left_eye.unwrap_or(face.face_box)
                            } else if rs % 3 == 1 {
                                face.right_eye.or(face.mouth_box).unwrap_or(face.face_box)
                            } else {
                                fg_roi
                            }
                        } else {
                            fg_roi
                        };
                        let max_s = if roi == fg_roi { 68.0 } else { 42.0 };
                        let added = oc_full.insert_depth_aware_clean(
                            &mut all_layers,
                            locked_prefix,
                            locked_suffix,
                            grow_target,
                            roi,
                            10.0,
                            max_s,
                            6,
                            full_seeds,
                            10,
                            false,
                            false,
                            roi == fg_roi,
                            970001u64 + (r as u64) * 100003 + rs * 19997,
                            SemanticGroup::Accessories,
                            ColorSlot::OutfitMain,
                            "纯色精雕重生",
                        );
                        rs += 1;
                        if added == 0 { break; }
                    }
                }

                let cur_r = oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
                let psnr_r = oc_full.compute_psnr(&cur_r);
                let pct = 60.0 + 32.0 * ((r + 1) as f32 / rounds.max(1) as f32);
                progress_cb(SolveProgress {
                    stage: "stage4_sdf".into(),
                    stage_name: "跨显卡解析 SDF 联合贴边".into(),
                    percent: pct.min(92.0),
                    layers: all_layers.len(),
                    max_layers: max_total,
                    psnr: psnr_r,
                    backend: backend_label.clone(),
                    message: format!("第 {}/{} 轮 SDF 联合贴边完成（{} 层，色稿保真 {:.2} dB）", r + 1, rounds, all_layers.len(), psnr_r),
                });
            }

            // 6. Stage 5：精确可见性剪枝 + 终极表层微笑保护
            pruned = oc_full.prune_and_enforce_purity(&mut all_layers, locked_prefix, locked_suffix);
            let final_cap = target_total.min(max_total);
            let has_locked_mouth_pair = all_layers.iter().any(|x| x.meta.role == "mouth_stroke")
                && all_layers.iter().any(|x| x.meta.role == "mouth_carve");
            if !has_locked_mouth_pair {
                if let Some(face) = &draft.face {
                    if let Some(mb) = face.mouth_box {
                        for pi in 0..2 {
                            if all_layers.len() + 3 > final_cap {
                                break;
                            }
                            let added = oc_full.insert_paired_carved_thin_line(
                                &mut all_layers,
                                locked_prefix,
                                locked_suffix,
                                final_cap,
                                mb,
                                full_seeds + 36,
                                993301u64 + pi * 55511,
                                SemanticGroup::FaceLineart,
                                "终极微笑精雕",
                                false,
                            );
                            if added == 0 { break; }
                        }
                    }
                }
            }
            if pruned > 0 {
                oc_full.global_joint_refine(&mut all_layers, locked_prefix, locked_suffix, true, true, None);
            }
            if has_locked_mouth_pair {
                let mut m_stroke: Option<ArtisanSticker> = None;
                let mut m_carve: Option<ArtisanSticker> = None;
                let mut kept = Vec::with_capacity(all_layers.len() + 1);
                for item in all_layers.into_iter() {
                    if item.meta.role == "mouth_stroke" && m_stroke.is_none() {
                        m_stroke = Some(item);
                    } else if item.meta.role == "mouth_carve" && m_carve.is_none() {
                        m_carve = Some(item);
                    } else {
                        kept.push(item);
                    }
                }
                all_layers = kept;
                if let (Some(ms), Some(mc)) = (m_stroke, m_carve) {
                    let glaze_clone = if draft.skin_glaze_alpha >= 4 && all_layers.len() + 3 <= max_total {
                        let mut gs = mc.sticker.clone();
                        gs.paster_id = draft.skin_glaze_paster_id;
                        gs.transparency = draft.skin_glaze_alpha.clamp(4, 45);
                        Some(ArtisanSticker {
                            sticker: gs,
                            meta: SemanticLayerMeta {
                                id: "face_mouth_carve_glaze".to_string(),
                                name: "微笑上沿同色肤罩".to_string(),
                                group: SemanticGroup::FaceLineart,
                                color_slot: ColorSlot::Skin,
                                visible: true,
                                locked: true,
                                is_glaze: true,
                                role: "mouth_carve_glaze".to_string(),
                            },
                        })
                    } else {
                        None
                    };
                    let ins = all_layers.len().saturating_sub(locked_suffix);
                    if let Some(gc) = glaze_clone {
                        all_layers.insert(ins, gc);
                    }
                    all_layers.insert(ins, mc);
                    all_layers.insert(ins, ms);
                }
            }
        }

        // 按覆盖区域从 CelDraft 为所有主体贴纸精准归属语义 ColorSlot 与 SemanticGroup（0 秒一键换色连片完整！）
        let active_end_meta = all_layers.len().saturating_sub(locked_suffix);
        let mut tmp_spans = Vec::with_capacity(512);
        for item in &mut all_layers[locked_prefix..active_end_meta] {
            if item.meta.locked
                || item.meta.group == SemanticGroup::Background
                || item.meta.group == SemanticGroup::Frame
                || item.meta.group == SemanticGroup::SkinGlaze
                || item.meta.role == "paired_carve"
                || item.meta.role.starts_with("mouth_")
                || item.meta.role == "sclera"
                || item.meta.role == "iris"
                || item.meta.role == "iris_bright"
                || item.meta.role == "pupil"
                || item.meta.role == "eyelash"
                || item.meta.role == "catchlight"
            {
                continue;
            }
            oc_full.scan_spans(&item.sticker, &mut tmp_spans);
            let s_rgb = zx_core::palette::paster_id_to_rgb(item.sticker.paster_id)
                .unwrap_or([238, 247, 242]);
            let mut slot_votes: HashMap<ColorSlot, f64> = HashMap::new();
            let mut total_vote = 0.0f64;
            for sp in &tmp_spans {
                let row = (sp.y as usize) * (CANVAS_W as usize);
                for x in (sp.l as usize..sp.r as usize).step_by(2) {
                    let rid = draft.label_map[row + x];
                    if rid < 0 { continue; }
                    let reg = &draft.regions[rid as usize];
                    let d2 = zx_core::palette::perceptual_dist_sq(s_rgb, reg.avg_rgb) as f64;
                    let w_vote = 1.0 / (1.0 + d2 / 1200.0);
                    *slot_votes.entry(reg.slot.clone()).or_insert(0.0) += w_vote;
                    total_vote += w_vote;
                }
            }
            let hair_frac = slot_votes.get(&ColorSlot::HairBase).copied().unwrap_or(0.0) / total_vote.max(1e-6);
            let chosen_slot = if item.sticker.paster_id == 364341
                && item.sticker.transparency == 100
                && hair_frac >= 0.45
                && !draft.face.as_ref().map(|f| {
                    let (cx, cy) = item.sticker.center();
                    let w_f = (f.face_box[2] - f.face_box[0]) as f64;
                    let h_f = (f.face_box[3] - f.face_box[1]) as f64;
                    cx >= f.face_box[0] as f64 + 0.18 * w_f
                        && cx <= f.face_box[2] as f64 - 0.18 * w_f
                        && cy >= f.face_box[1] as f64 + 0.22 * h_f
                        && cy <= f.face_box[3] as f64 - 0.18 * h_f
                }).unwrap_or(false)
            {
                Some(ColorSlot::HairBase)
            } else {
                slot_votes
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(s, _)| s)
            };
            if let Some(best_slot) = chosen_slot {
                let grp = match best_slot {
                    ColorSlot::HairBase | ColorSlot::HairShadow => {
                        let (_, cy) = item.sticker.center();
                        if let Some(f) = &draft.face {
                            if cy > f.face_box[3] as f64 + 20.0 {
                                SemanticGroup::BackHair
                            } else {
                                SemanticGroup::FrontHair
                            }
                        } else {
                            SemanticGroup::FrontHair
                        }
                    }
                    ColorSlot::Skin => SemanticGroup::FaceBase,
                    ColorSlot::SkinShadow => SemanticGroup::FaceShadow,
                    ColorSlot::Eyes => SemanticGroup::Eyes,
                    ColorSlot::Lineart => SemanticGroup::Accessories,
                    ColorSlot::OutfitAccent | ColorSlot::Highlight => SemanticGroup::Accessories,
                    ColorSlot::OutfitMain => SemanticGroup::Outfit,
                    _ => item.meta.group,
                };
                item.meta.color_slot = best_slot;
                item.meta.group = grp;
            }
        }

        let mut stickers: Vec<Sticker> = Vec::with_capacity(all_layers.len());
        let mut layer_meta: Vec<SemanticLayerMeta> = Vec::with_capacity(all_layers.len());
        let mut slot_primary: HashMap<String, i32> = HashMap::new();

        for (idx, mut item) in all_layers.into_iter().enumerate() {
            clamp_sticker(&mut item.sticker);
            item.meta.id = format!("layer_{idx:03}");
            let slot_key = serde_json::to_string(&item.meta.color_slot)
                .unwrap_or_else(|_| "\"outfit_main\"".to_string())
                .trim_matches('"')
                .to_string();
            slot_primary.entry(slot_key).or_insert(item.sticker.paster_id);
            stickers.push(item.sticker);
            layer_meta.push(item.meta);
        }

        let cur_final = oc_full.render_all(&stickers);
        let final_psnr = oc_full.compute_psnr(&cur_final);

        let doc = BlueprintDoc::from_stickers(stickers.clone());
        verify_v1(&doc, true)?;
        let _ = encode_v1(&stickers)?;

        progress_cb(SolveProgress {
            stage: "done".into(),
            stage_name: "蓝图生成与校验完成".into(),
            percent: 100.0,
            layers: stickers.len(),
            max_layers: max_total,
            psnr: final_psnr,
            backend: backend_label,
            message: format!(
                "完成！共 {} 层（精简 {} 废层），规范色稿保真 {:.2} dB，官方 V1 校验 100% 通过。",
                stickers.len(),
                pruned,
                final_psnr
            ),
        });

        let tpl_id = serde_json::to_string(&opts.template_kind)
            .unwrap_or_else(|_| "\"transparent\"".to_string())
            .trim_matches('"')
            .to_string();

        Ok(BlueprintProject {
            name: if opts.project_name.is_empty() {
                "诛仙绘境作品".to_string()
            } else {
                opts.project_name.clone()
            },
            canvas_w: CANVAS_W,
            canvas_h: CANVAS_H,
            stickers,
            layer_meta,
            template_id: tpl_id,
            color_slots: slot_primary,
            notes: format!(
                "preset={:?}, backend={}, cel_psnr={:.2}dB, pruned={}",
                opts.preset,
                self.accelerator.info().backend,
                final_psnr,
                pruned
            ),
        })
    }

    /// 局部框选 ROI 毫秒级精修：仅针对相交于 `roi=[x0,y0,x1,y1]` 的贴纸做精细贴边，并补充 ≤6 层极净不透明细节。
    pub fn refine_region(
        &self,
        project: &mut BlueprintProject,
        target_rgba: &RgbaImage,
        roi: [u32; 4],
        opts: &SolveOptions,
    ) -> Result<usize> {
        project.ensure_meta_synced();
        let draft = vision_compile_cel_draft(
            target_rgba,
            &DraftOptions {
                lineart_style: opts.lineart_style,
                skin_pink_alpha: opts.skin_pink_alpha,
                soft_gradient: opts.soft_gradient,
                ..Default::default()
            },
        );
        let transparent_mode = project.template_id == "transparent";
        let oc = OptCanvas::from_draft(
            &draft,
            1280,
            960,
            transparent_mode,
            opts.soft_gradient,
            &[],
            None,
        );

        let mut layers: Vec<ArtisanSticker> = project
            .stickers
            .iter()
            .cloned()
            .zip(project.layer_meta.iter().cloned())
            .map(|(sticker, meta)| ArtisanSticker { sticker, meta })
            .collect();

        let orig_locks: Vec<bool> = layers.iter().map(|l| l.meta.locked).collect();
        let [rx0, ry0, rx1, ry1] = roi;
        for l in &mut layers {
            let (cx, cy) = l.sticker.center();
            let rad = 0.5 * l.sticker.size_x.hypot(l.sticker.size_y);
            let overlaps = cx + rad >= rx0 as f64
                && cx - rad <= rx1 as f64
                && cy + rad >= ry0 as f64
                && cy - rad <= ry1 as f64;
            if !overlaps || l.meta.group == SemanticGroup::Background || l.meta.group == SemanticGroup::Frame {
                l.meta.locked = true;
            }
        }

        let target_n = (layers.len() + 6).min(opts.max_layers.clamp(1, MAX_LAYERS));
        let mut added = 0usize;
        let mut step = 0u64;
        while layers.len() < target_n {
            let inc = oc.insert_depth_aware_clean(
                &mut layers,
                0,
                0,
                target_n,
                roi,
                10.0,
                54.0,
                5,
                48,
                10,
                true,
                false,
                false,
                555001u64 + step * 31337,
                SemanticGroup::Other,
                ColorSlot::OutfitMain,
                "局部框选精修",
            );
            step += 1;
            if inc == 0 { break; }
            added += inc;
        }
        oc.global_joint_refine(&mut layers, 0, 0, true, true, Some(&self.accelerator));

        for (i, l) in layers.iter_mut().enumerate() {
            clamp_sticker(&mut l.sticker);
            if let Some(&was_locked) = orig_locks.get(i) {
                l.meta.locked = was_locked;
            }
            l.meta.id = format!("layer_{i:03}");
        }

        project.stickers = layers.iter().map(|l| l.sticker.clone()).collect();
        project.layer_meta = layers.into_iter().map(|l| l.meta).collect();
        Ok(added)
    }
}

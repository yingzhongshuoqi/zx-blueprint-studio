//! 《诛仙绘境》纯实色几何遮挡拟合与 `GpuCanvasSession` 联合求解管线（`ArtisanEngine`）：
//! 1. **100% 纯实色层次遮挡（`Transparency = 100`）**：
//!    默认 `skin_pink_alpha == 0` 下，全面禁用 `mix_pairs` 自由叠色、禁用半透明眼/嘴色卡、
//!    禁用所有独立半透明罩层，全部输出图层 `Transparency = 100`。
//! 2. **由底向面 `L0..L4` (`z_tier 0..=4`) 数据驱动自适应拟合**：
//!    消费 `CelRegion.angularity`、`is_bg_band`、`FeatureRoi`（4.0..=18.0 权重与 `min_prim_px >= 10.0`）
//!    与带置信度豁免的 `SymmetryPairHint`（`< 0.65` 自动豁免）。
//! 3. **负空间遮挡反切（Occlusion Carving）**：
//!    正反色椭圆/三角削尖（锐利发梢/月牙尖刺）+ 成对细线裁切 `paired_carve` 联合安全边界约束。
//! 4. **接入 `GpuCanvasSession` 10 标量充分统计量批量联合优化 + 滑窗 Z 序重排 + 精确留一法剪枝重生**。

use crate::glaze::insert_shared_skin_glaze;
use crate::smooth_engine::{solve_smooth_engine, SmoothEngineConfig};
use crate::vector_decomp::{
    build_face_base_and_shadow_layers, compute_layer_quota, enforce_paired_carve_joint_bounds,
    extract_l0_background_and_ornaments, extract_native_hearts, fit_angular_polygon_chain,
    fit_g1_ellipse_chain, fit_smooth_ellipse_die_cut_border_colored, seed_curved_lineart_arcs,
    seed_feature_rois, seed_smooth_band_regions, seed_smooth_band_regions_with_outlines,
    shape_angularity_weight, smooth_trimask_morphological_close,
};
use crate::wgpu_sdf::{
    enumerate_gpu_devices, GpuCandidate, GpuCanvasSession, GpuDeviceInfo, SdfAccelerator,
    SdfGradResult, CB, CG, CR,
};
use anyhow::Result;
use image::RgbaImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use zx_core::codec::{encode_v1, verify_v1, BlueprintDoc};
use zx_core::palette::{
    clamp_sticker, find_nearest_palette_idx, paster_id_to_index, shape_verts, BlueprintProject,
    ColorSlot, DieCutBorderKind, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W,
    MAX_LAYERS, MIN_SIZE, PALETTE_IDS, PALETTE_RGB, SHAPE_ELLIPSE, SHAPE_HEART, SHAPE_HEXAGON,
    SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_STAR, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_core::templates::{build_template, TemplateConfig, TemplateKind};
use zx_vision::{
    build_face_guidance, compile_cel_draft as vision_compile_cel_draft, plan_depth_order,
    ArtisanSticker, BgMode, CelDraft, DraftOptions, FeatureRoi, LineartStyle, SolverMode,
    SymmetryPairHint, TriMask,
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

const EYE_ELLIPSE_ONLY: [i32; 1] = [SHAPE_ELLIPSE];

const ANGULAR_SHAPES: [i32; 5] = [
    SHAPE_TRIANGLE,
    SHAPE_RECT,
    SHAPE_TRAPEZOID,
    SHAPE_PARALLELOGRAM,
    SHAPE_HEXAGON,
];

const MIXED_ANGULAR_SHAPES: [i32; 4] = [
    SHAPE_ELLIPSE,
    SHAPE_TRIANGLE,
    SHAPE_RECT,
    SHAPE_TRAPEZOID,
];

const SMOOTH_TIP_SHAPES: [i32; 2] = [SHAPE_ELLIPSE, SHAPE_TRIANGLE];

/// 三档画师预设（对应不同图层上限与迭代深度）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    /// 极速轻量档（<=160 层，2 轮联合精修）
    Lean,
    /// 常规较快档（<=280..320 层，5 轮联合精修 + 2 轮重生，默认推荐）
    Artisan,
    /// 高精慢速迭代档（<=400 层，全分辨率 + 10..14 轮联合精修 + 滑窗 Z 序 + 4..5 轮重生）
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
            Self::Lean => 156,
            Self::Artisan => 296,
            Self::Master => 396,
        }
    }

    pub fn refine_rounds(self) -> usize {
        match self {
            Self::Lean => 1,
            Self::Artisan => 2,
            Self::Master => 3,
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
    /// 同形叠色混色栈与同心软腮红开关（`None` 时按预设自动：`Master` 默认开启，除非 `solid_only = true`；`Lean`/`Artisan` 默认关闭）
    #[serde(default)]
    pub tone_stack: Option<bool>,
    /// 强制 100% 纯实色输出（`Master` 下禁用 `tone_stack` 同形混色与软腮红，回退全 `Transparency = 100`）
    #[serde(default)]
    pub solid_only: bool,
}

fn default_max_layers() -> usize {
    MAX_LAYERS
}
fn default_template_kind() -> TemplateKind {
    TemplateKind::Transparent
}
fn default_skin_alpha() -> i32 {
    0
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
            skin_pink_alpha: 0,
            project_name: "诛仙绘境作品".to_string(),
            sdf_rounds_override: None,
            tone_stack: None,
            solid_only: false,
        }
    }
}

impl SolveOptions {
    /// 计算本轮求解是否启用同形混色栈 (`SameShapeColorStack`) 与同心软腮红。
    pub fn effective_tone_stack(&self) -> bool {
        if self.solid_only {
            return false;
        }
        self.tone_stack.unwrap_or(self.preset == QualityPreset::Master)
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
// 4D 双底渲染、纯实色充分统计量求解与滑窗 Z 序核心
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
                    out.push(Span {
                        y,
                        l: cur_l,
                        r: sp_b.l,
                    });
                }
                cur_l = cur_l.max(sp_b.r);
            }
            if cur_l < cur_r {
                out.push(Span {
                    y,
                    l: cur_l,
                    r: cur_r,
                });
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
    solver_mode: SolverMode,
    lambda_alpha: f32,
    db_rgb: [f32; 3],
    init_px: [f32; 4],
    target: Vec<[f32; 4]>,
    weight: Vec<f32>,
    fg_mask: Vec<u8>,
    lineart_mask: Vec<u8>,
    thin_ridge: Vec<u8>,
    angularity_map: Vec<f32>,
    label_map: Vec<i32>,
    cel_palette_idx: Vec<u8>,
    region_z_tiers: Vec<u8>,
    region_groups: Vec<SemanticGroup>,
    face_box: Option<[u32; 4]>,
    eye_boxes: Vec<[u32; 4]>,
    mouth_box: Option<[u32; 4]>,
    feature_rois: Vec<FeatureRoi>,
    symmetry_hints: Vec<SymmetryPairHint>,
    pal_p: [[f32; 3]; 20],
    pal_p2: [f32; 20],
    /// 全部纯实色索引（100% 不透明）
    canonical_indices: Vec<usize>,
    eye_indices: Vec<usize>,
    mouth_indices: Vec<usize>,
}

impl OptCanvas {
    fn from_draft(
        draft: &CelDraft,
        w: usize,
        h: usize,
        transparent_mode: bool,
        solver_mode: SolverMode,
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

        let face_guide = build_face_guidance(draft);

        // 1. 收集全图 100% 纯实色合法色板（禁用半透明 mix_pairs / 眼嘴半透明色卡）
        let mut canonical_indices: Vec<usize> = Vec::with_capacity(20);
        let push_idx = |list: &mut Vec<usize>, ci: usize| {
            if ci < 20 && !list.contains(&ci) {
                list.push(ci);
            }
        };

        let mut non_bg_fg_area = 0usize;
        let mut pink_outside_face = 0usize;
        let mut pink_inside_face = 0usize;
        let mut red_outside_face = 0usize;
        let mut recipe_area = vec![0usize; draft.recipes.len()];
        let mut region_max_area = [0usize; 20];
        let mut real_5_area = 0usize;
        let mut real_18_area = 0usize;
        let mut roi_5_area = 0usize;
        let mut roi_18_area = 0usize;
        let fbox_opt = draft.face.as_ref().map(|f| f.face_box);
        let overlaps_detail_roi = |bb: [u32; 4]| -> bool {
            face_guide.feature_rois.iter().any(|r| {
                r.name != "face"
                    && bb[2] > r.bbox[0]
                    && bb[0] < r.bbox[2]
                    && bb[3] > r.bbox[1]
                    && bb[1] < r.bbox[3]
            })
        };
        for reg in &draft.regions {
            if reg.is_lineart {
                continue;
            }
            if !reg.is_bg_band {
                non_bg_fg_area += reg.area;
            }
            if reg.recipe_idx < recipe_area.len() {
                recipe_area[reg.recipe_idx] += reg.area;
            }
            let rec = &draft.recipes[reg.recipe_idx];
            if rec.base_idx < 20 {
                region_max_area[rec.base_idx] = region_max_area[rec.base_idx].max(reg.area);
            }
            if rec.base_idx == 5 && reg.area >= 420 {
                real_5_area += reg.area;
                if overlaps_detail_roi(reg.bbox) {
                    roi_5_area += reg.area;
                }
            } else if rec.base_idx == 18 && reg.area >= 240 {
                real_18_area += reg.area;
                if overlaps_detail_roi(reg.bbox) {
                    roi_18_area += reg.area;
                }
            }
            let in_face = fbox_opt
                .map(|[fx0, fy0, fx1, fy1]| {
                    reg.bbox[2] > fx0 && reg.bbox[0] < fx1 && reg.bbox[3] > fy0 && reg.bbox[1] < fy1
                })
                .unwrap_or(false);
            if !in_face {
                if rec.base_idx == 0 {
                    pink_outside_face += reg.area;
                } else if matches!(rec.base_idx, 1 | 2 | 3) {
                    red_outside_face += reg.area;
                }
            } else if rec.base_idx == 0 {
                pink_inside_face += reg.area;
            }
        }
        // 检查 face_box 内部是否存在真实暖粉腮红像素（如鲸鱼娘 // 腮红，避免被全图占比门槛误杀）
        let mut has_face_blush = pink_inside_face >= 40;
        if !has_face_blush {
            if let Some([fx0, fy0, fx1, fy1]) = fbox_opt {
                let raw_orig = draft.canvas_rgba.as_raw();
                let mut blush_cnt = 0usize;
                for y in fy0..fy1 {
                    for x in fx0..fx1 {
                        let fi = (y * CANVAS_W + x) as usize;
                        if draft.fg_mask[fi] < 128 {
                            continue;
                        }
                        let o = fi * 4;
                        let r = raw_orig[o] as i32;
                        let g = raw_orig[o + 1] as i32;
                        let b = raw_orig[o + 2] as i32;
                        if r >= 190 && (r - b) >= 14 && (r - g) >= 8 {
                            blush_cnt += 1;
                        }
                    }
                }
                if blush_cnt >= 36 {
                    has_face_blush = true;
                }
            }
        }
        let allow_global_5 = real_5_area >= 450;
        let allow_global_18 = real_18_area >= 320 || region_max_area[18] >= 240;
        let allow_roi_5 = roi_5_area >= 280;
        let allow_roi_18 = roi_18_area >= 240;
        // 分母改为非背景前景总面积，且独立连通域 >= 80px 或脸内腮红无条件放行！
        let fg_denom = non_bg_fg_area.max(1_000);
        let allow_global_pink = has_face_blush
            || region_max_area[0] >= 80
            || pink_outside_face * 1000 >= fg_denom * 8;
        let allow_global_red = region_max_area[1] >= 80
            || region_max_area[2] >= 80
            || region_max_area[3] >= 80
            || red_outside_face * 1000 >= fg_denom * 5;
        let global_base_ok = |idx: usize| -> bool {
            if idx == 0 {
                allow_global_pink
            } else if matches!(idx, 1 | 2 | 3) {
                allow_global_red
            } else if idx == 5 {
                allow_global_5
            } else if idx == 18 {
                allow_global_18
            } else {
                true
            }
        };

        for (ri, r) in draft.recipes.iter().enumerate() {
            let bi = r.base_idx;
            if bi < 20
                && (recipe_area.get(ri).copied().unwrap_or(0) >= 360 || region_max_area[bi] >= 120)
                && global_base_ok(bi)
            {
                push_idx(&mut canonical_indices, bi);
            }
        }
        if canonical_indices.is_empty() {
            for r in &draft.recipes {
                if r.base_idx < 20 && global_base_ok(r.base_idx) {
                    push_idx(&mut canonical_indices, r.base_idx);
                }
            }
        }
        // 独立显著连通域（如五条悟紫弧 1 玫红、鼻影 4 栗褐、冰蓝 10 碧青）与脸颊腮红无条件加入 canonical_indices
        for (bi, &max_a) in region_max_area.iter().enumerate() {
            if max_a >= 80 && (bi != 5 || allow_global_5) && (bi != 18 || allow_global_18) {
                push_idx(&mut canonical_indices, bi);
            }
        }
        if has_face_blush {
            push_idx(&mut canonical_indices, 0);
        }
        // 补充脸部真实肤色/肤影纯实色槽
        for reg in &draft.regions {
            if matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
                let bi = draft.recipes[reg.recipe_idx].base_idx;
                if bi < 20 && (bi != 5 || allow_global_5) && (bi != 18 || allow_global_18) {
                    push_idx(&mut canonical_indices, bi);
                }
            }
        }
        push_idx(&mut canonical_indices, 17);
        if let Some(li) = paster_id_to_index(draft.lineart_paster_id) {
            let safe_li = if li == 18 && !allow_global_18 { 19 } else { li };
            push_idx(&mut canonical_indices, safe_li);
        }

        // 眼部与嘴部纯实色（100% 不透明，严禁直接继承全图的 樱粉0 / 灰绿5 / 米黄12 / 古金14 / 烟灰18）
        let mut eye_boxes: Vec<[u32; 4]> = Vec::new();
        let mut mouth_box: Option<[u32; 4]> = None;
        let mut eye_area_counts = [0usize; 20];
        let mut skin_votes = [0usize; 20];
        for reg in &draft.regions {
            if matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
                let bi = draft.recipes[reg.recipe_idx].base_idx;
                if bi < 20 && bi != 5 && bi != 18 {
                    skin_votes[bi] += reg.area;
                }
            }
        }
        let dom_skin_ci = skin_votes
            .iter()
            .enumerate()
            .max_by_key(|&(_, v)| *v)
            .filter(|&(_, v)| *v > 0)
            .map(|(i, _)| i)
            .unwrap_or(17);

        let raw_li_global = paster_id_to_index(draft.lineart_paster_id).unwrap_or(19);
        let safe_li_eye = if raw_li_global == 18 && !allow_roi_18 {
            19
        } else {
            raw_li_global
        };

        let mut eye_indices: Vec<usize> = Vec::new();
        push_idx(&mut eye_indices, 17);
        push_idx(&mut eye_indices, 19);
        push_idx(&mut eye_indices, safe_li_eye);
        for &ci in &canonical_indices {
            // 绝不盲目继承 0/5/12/14/18；仅继承真正的深蓝/青/红/棕等主结构色
            if !matches!(ci, 0 | 5 | 12 | 14 | 18) {
                push_idx(&mut eye_indices, ci);
            }
        }

        if let Some(face) = &draft.face {
            let raw_orig = draft.canvas_rgba.as_raw();
            let mut iris_counts = [0usize; 20];
            for eb in [face.left_eye, face.right_eye].into_iter().flatten() {
                eye_boxes.push(eb);
                for y in eb[1]..eb[3] {
                    for x in eb[0]..eb[2] {
                        let o = ((y * CANVAS_W + x) * 4) as usize;
                        let r = raw_orig[o] as f32;
                        let g = raw_orig[o + 1] as f32;
                        let b = raw_orig[o + 2] as f32;
                        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                        let sat = r.max(g).max(b) - r.min(g).min(b);
                        let ci = find_nearest_palette_idx([raw_orig[o], raw_orig[o + 1], raw_orig[o + 2]]);
                        eye_area_counts[ci] += 1;
                        if sat >= 45.0 && lum < 175.0 {
                            iris_counts[ci] += 1;
                        }
                    }
                }
            }
            for (ci, &cnt) in iris_counts.iter().enumerate() {
                if matches!(ci, 0 | 5 | 12 | 14 | 18) {
                    // 仅当眼眶内部自身确实存在 >= 64px 该纯色面积（且非皮肤/非灰边）时才放行（如红瞳/粉瞳）
                    let has_reg_in_eye = draft.regions.iter().any(|reg| {
                        !reg.is_lineart
                            && reg.area >= 64
                            && !matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow)
                            && draft.recipes[reg.recipe_idx].base_idx == ci
                            && eye_boxes.iter().any(|eb| {
                                reg.bbox[2] > eb[0]
                                    && reg.bbox[0] < eb[2]
                                    && reg.bbox[3] > eb[1]
                                    && reg.bbox[1] < eb[3]
                            })
                    });
                    if cnt >= 64 && has_reg_in_eye {
                        push_idx(&mut eye_indices, ci);
                    }
                } else if cnt >= 24 {
                    push_idx(&mut eye_indices, ci);
                }
            }
            // 同时允许主肤色用于上睫毛皮肤遮挡裁切
            push_idx(&mut eye_indices, dom_skin_ci);
            mouth_box = face.mouth_box;
        }

        let mut mouth_indices: Vec<usize> = canonical_indices
            .iter()
            .copied()
            .filter(|&ci| (ci != 5 || allow_roi_5) && ci != 18)
            .collect();
        push_idx(&mut mouth_indices, 4);
        push_idx(&mut mouth_indices, dom_skin_ci);
        push_idx(&mut mouth_indices, safe_li_eye);
        if let Some(mb) = mouth_box {
            let raw_orig = draft.canvas_rgba.as_raw();
            let mut pink_lip_cnt = 0usize;
            for y in mb[1]..mb[3] {
                for x in mb[0]..mb[2] {
                    let o = ((y * CANVAS_W + x) * 4) as usize;
                    let r = raw_orig[o] as i32;
                    let g = raw_orig[o + 1] as i32;
                    let b = raw_orig[o + 2] as i32;
                    if r >= 180 && r - g >= 24 && r - b >= 12 {
                        pink_lip_cnt += 1;
                    }
                }
            }
            if pink_lip_cnt >= 14 {
                push_idx(&mut mouth_indices, 0);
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
        let mut angularity_map = vec![0.25f32; n];
        let mut label_map = vec![-1i32; n];
        let mut cel_palette_idx = vec![17u8; n];

        let depth_plan_local = plan_depth_order(draft);
        let mut region_z_tiers = vec![3u8; draft.regions.len()];
        let mut region_groups = vec![SemanticGroup::FrontHair; draft.regions.len()];
        for lp in &depth_plan_local.ordered {
            if lp.region_id < draft.regions.len() {
                region_z_tiers[lp.region_id] = lp.z_tier;
                region_groups[lp.region_id] = lp.group;
            }
        }

        let inv_s = 1.0 / scale;
        let full_w = CANVAS_W as usize;
        let raw_cel = draft.cel_preview_rgba.as_raw();
        let raw_orig = draft.canvas_rgba.as_raw();
        let protect_template_bg = !transparent_mode && draft.bg_mode != BgMode::Keep;

        for y in 0..h {
            let fy = ((y as f64 + 0.5) * inv_s)
                .floor()
                .min((CANVAS_H - 1) as f64) as usize;
            for x in 0..w {
                let fx = ((x as f64 + 0.5) * inv_s)
                    .floor()
                    .min((CANVAS_W - 1) as f64) as usize;
                let fi = fy * full_w + fx;
                let i = y * w + x;
                let o = fi * 4;

                let mut m_val = draft.fg_mask[fi];
                if let Some([sx0, sy0, sx1, sy1]) = clip_safe_box {
                    if (fx as f64) < sx0
                        || (fx as f64) >= sx1
                        || (fy as f64) < sy0
                        || (fy as f64) >= sy1
                    {
                        m_val = 0;
                    }
                }
                fg_mask[i] = m_val;
                lineart_mask[i] = draft.lineart_mask[fi];
                thin_ridge[i] = draft.thin_ridge_mask[fi];

                let rid = draft.label_map[fi];
                label_map[i] = rid;
                if rid >= 0 && (rid as usize) < draft.regions.len() {
                    angularity_map[i] = draft.regions[rid as usize].angularity;
                }
                let cel_ci = zx_core::palette::find_nearest_palette_idx([
                    raw_cel[o],
                    raw_cel[o + 1],
                    raw_cel[o + 2],
                ]);
                cel_palette_idx[i] = cel_ci as u8;

                // 消费 M2 FeatureRoi 显著性权重倍率 (4.0..=18.0)
                let mut roi_wt = 1.0f32;
                let mut in_detail_roi = false;
                let mut in_mouth_roi = false;
                for roi in &face_guide.feature_rois {
                    let [rx0, ry0, rx1, ry1] = roi.bbox;
                    if (fx as u32) >= rx0
                        && (fx as u32) < rx1
                        && (fy as u32) >= ry0
                        && (fy as u32) < ry1
                    {
                        roi_wt = roi_wt.max(roi.weight_mul);
                        if roi.name != "face" {
                            in_detail_roi = true;
                            if roi.name == "mouth" {
                                in_mouth_roi = true;
                            }
                        }
                    }
                }

                // 在眼/嘴/鼻 FeatureRoi 内融合原始高对比精细特征：
                // 1. 若 CelDraft 已在 mouth/eye 保留了细线线稿（lineart_mask >= 55 / thin_ridge >= 18 / 深色线稿），直接尊重 raw_cel 绝不抹除嘴线！
                // 2. 严禁把抗锯齿半灰过渡像素强行量化成 烟灰(18) 或 灰绿(5)。
                let (tr, tg, tb) = if in_detail_roi {
                    let cel_is_lineart = lineart_mask[i] >= 55
                        || thin_ridge[i] >= 18
                        || (rid >= 0
                            && (rid as usize) < draft.regions.len()
                            && draft.regions[rid as usize].is_lineart);
                    let r = raw_orig[o] as f32;
                    let g = raw_orig[o + 1] as f32;
                    let b = raw_orig[o + 2] as f32;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    let is_pale_skin = rid >= 0
                        && (rid as usize) < draft.regions.len()
                        && matches!(draft.regions[rid as usize].slot, ColorSlot::Skin)
                        && !cel_is_lineart
                        && lum >= 158.0
                        && sat < 58.0;
                    if cel_is_lineart || is_pale_skin {
                        (
                            raw_cel[o] as f32 * CR,
                            raw_cel[o + 1] as f32 * CG,
                            raw_cel[o + 2] as f32 * CB,
                        )
                    } else {
                        let ci = if lineart_mask[i] >= 115 {
                            safe_li_eye
                        } else if sat < 46.0 && lum >= 186.0 {
                            17
                        } else if sat < 46.0 && lum < 92.0 {
                            safe_li_eye
                        } else if sat < 46.0 {
                            // 睫毛-肤色抗锯齿过渡像素按局部亮度二值归入线稿色或主肤色，绝不生成粉色睫毛边/灰绿眼眶
                            if lum < 136.0 {
                                safe_li_eye
                            } else {
                                dom_skin_ci
                            }
                        } else {
                            let pool: &[usize] = if in_mouth_roi {
                                &mouth_indices
                            } else {
                                &eye_indices
                            };
                            let rr = r * CR;
                            let gg = g * CG;
                            let bb = b * CB;
                            pool.iter()
                                .copied()
                                .filter(|&idx| {
                                    (idx != 5 || allow_roi_5)
                                        && (idx != 18 || (!in_mouth_roi && allow_roi_18))
                                })
                                .min_by(|&a, &b_idx| {
                                    let pa = pal_p[a];
                                    let pb = pal_p[b_idx];
                                    let da = (rr - pa[0]).powi(2)
                                        + (gg - pa[1]).powi(2)
                                        + (bb - pa[2]).powi(2);
                                    let db = (rr - pb[0]).powi(2)
                                        + (gg - pb[1]).powi(2)
                                        + (bb - pb[2]).powi(2);
                                    da.total_cmp(&db)
                                })
                                .unwrap_or(17)
                        };
                        let p = PALETTE_RGB[ci];
                        (p[0] as f32 * CR, p[1] as f32 * CG, p[2] as f32 * CB)
                    }
                } else {
                    (
                        raw_cel[o] as f32 * CR,
                        raw_cel[o + 1] as f32 * CG,
                        raw_cel[o + 2] as f32 * CB,
                    )
                };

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
                wt = wt.max(roi_wt);
                if lineart_mask[i] >= 110 {
                    wt = wt.max(3.6);
                } else if thin_ridge[i] >= 55 {
                    wt = wt.max(2.4 + 1.5 * (thin_ridge[i] as f32 / 255.0));
                }
                if rid >= 0 && (rid as usize) < draft.regions.len() {
                    let reg = &draft.regions[rid as usize];
                    if reg.slot == ColorSlot::OutfitAccent {
                        wt = wt.max(5.0);
                    }
                    if reg.angularity >= 0.55 {
                        wt = wt.max(1.8);
                    }
                    // 对高曲率细弧线（如五条悟青/紫能量弧）赋予高保真权重，防止被 Stage 4 丢弃
                    if reg.is_bg_band && (100..=22_000).contains(&reg.area) {
                        let bw = (reg.bbox[2] - reg.bbox[0]).max(1) as f64;
                        let bh = (reg.bbox[3] - reg.bbox[1]).max(1) as f64;
                        if (reg.area as f64) / (bw * bh) <= 0.36 {
                            wt = wt.max(6.5);
                        }
                    }
                }
                // face_box 内暖粉腮红像素高权保护（防止鲸鱼娘 // 腮红丢失）
                if !in_detail_roi {
                    if let Some([fx0, fy0, fx1, fy1]) = fbox_opt {
                        if (fx as u32) >= fx0
                            && (fx as u32) < fx1
                            && (fy as u32) >= fy0
                            && (fy as u32) < fy1
                        {
                            let r_i = raw_orig[o] as i32;
                            let g_i = raw_orig[o + 1] as i32;
                            let b_i = raw_orig[o + 2] as i32;
                            if r_i >= 190 && (r_i - b_i) >= 14 && (r_i - g_i) >= 8 {
                                wt = wt.max(8.0);
                            }
                        }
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
            solver_mode,
            lambda_alpha,
            db_rgb,
            init_px,
            target,
            weight,
            fg_mask,
            lineart_mask,
            thin_ridge,
            angularity_map,
            label_map,
            cel_palette_idx,
            region_z_tiers,
            region_groups,
            face_box: draft.face.as_ref().map(|f| f.face_box),
            eye_boxes,
            mouth_box,
            feature_rois: face_guide.feature_rois,
            symmetry_hints: face_guide.symmetry_hints,
            pal_p,
            pal_p2,
            canonical_indices,
            eye_indices,
            mouth_indices,
        };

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
                    if oc.fg_mask[base + x] > 8 {
                        cnt += 1;
                    }
                }
                for x in 0..w {
                    fg_h[base + x] = cnt;
                    let xr = x as i32 - rad;
                    let xa = x as i32 + rad + 1;
                    if xr >= 0 && oc.fg_mask[base + xr as usize] > 8 {
                        cnt -= 1;
                    }
                    if (xa as usize) < w && oc.fg_mask[base + xa as usize] > 8 {
                        cnt += 1;
                    }
                }
            }
            for x in 0..w {
                let mut cnt = 0i32;
                for y in 0..h.min((rad + 1) as usize) {
                    if fg_h[y * w + x] > 0 {
                        cnt += 1;
                    }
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
                    if yr >= 0 && fg_h[yr as usize * w + x] > 0 {
                        cnt -= 1;
                    }
                    if (ya as usize) < h && fg_h[ya as usize * w + x] > 0 {
                        cnt += 1;
                    }
                }
            }
        }

        // LIVE UDF 边界引导平滑权重 (0..4px: 1.0 + 1.8 * exp(-d / 2.5)) + <16px 孤立噪点降权
        if draft.regions.len() > 4 {
        let mut udf_dist = vec![255u8; n];
        let mut udf_q = VecDeque::new();
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let rid_i = oc.label_map[i];
                let clean_i = rid_i >= 0
                    && (rid_i as usize) < draft.regions.len()
                    && !draft.regions[rid_i as usize].is_lineart
                    && draft.regions[rid_i as usize].area >= 120;
                if !clean_i {
                    continue;
                }
                let mut is_edge = false;
                for nb in [
                    if x > 0 { Some(i - 1) } else { None },
                    if x + 1 < w { Some(i + 1) } else { None },
                    if y > 0 { Some(i - w) } else { None },
                    if y + 1 < h { Some(i + w) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    if oc.label_map[nb] != rid_i || (transparent_mode && oc.fg_mask[nb] < 128) {
                        is_edge = true;
                        break;
                    }
                }
                if is_edge {
                    udf_dist[i] = 0;
                    udf_q.push_back(i);
                }
            }
        }
        while let Some(c) = udf_q.pop_front() {
            let d_cur = udf_dist[c];
            if d_cur >= 4 {
                continue;
            }
            let x = c % w;
            let y = c / w;
            for nb in [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < w { Some(c + 1) } else { None },
                if y > 0 { Some(c - w) } else { None },
                if y + 1 < h { Some(c + w) } else { None },
            ]
            .into_iter()
            .flatten()
            {
                if udf_dist[nb] > d_cur + 1 {
                    udf_dist[nb] = d_cur + 1;
                    udf_q.push_back(nb);
                }
            }
        }
        for i in 0..n {
            if oc.weight[i] >= 12.0 {
                continue;
            }
            let rid = oc.label_map[i];
            let is_tiny_noise = rid >= 0
                && (rid as usize) < draft.regions.len()
                && draft.regions[rid as usize].area < 16
                && !draft.regions[rid as usize].is_lineart
                && oc.lineart_mask[i] < 55
                && oc.thin_ridge[i] < 18;
            if is_tiny_noise {
                oc.weight[i] = (oc.weight[i] * 0.45).max(0.25);
            } else if udf_dist[i] <= 4 {
                let d = udf_dist[i] as f32;
                let udf_boost = 1.0 + 1.8 * (-d / 2.5).exp();
                oc.weight[i] = oc.weight[i].max(udf_boost);
            }
        }
        }

        oc
    }

    /// 轻量构建用于 `scan_spans`/`render_all`/`compute_psnr` 的 `1280×960` 原图画布（避免非 Master 档触发昂贵全分辨率 BFS）。
    pub fn from_raw_orig_light(
        draft: &CelDraft,
        w: usize,
        h: usize,
        transparent_mode: bool,
        solver_mode: SolverMode,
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
        let lambda_alpha = if transparent_mode { 165.0f32 } else { 0.0f32 };
        let bm = [141.5f32 * CR, 144.5f32 * CG, 150.5f32 * CB];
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
        let full_w = CANVAS_W as usize;
        let inv_s = 1.0 / scale;
        for y in 0..h {
            let fy = ((y as f64 + 0.5) * inv_s).floor().min((CANVAS_H - 1) as f64) as usize;
            for x in 0..w {
                let fx = ((x as f64 + 0.5) * inv_s).floor().min((CANVAS_W - 1) as f64) as usize;
                let fi = fy * full_w + fx;
                let i = y * w + x;
                let mut m_val = draft.fg_mask[fi];
                if let Some([sx0, sy0, sx1, sy1]) = clip_safe_box {
                    if (fx as f64) < sx0 || (fx as f64) >= sx1 || (fy as f64) < sy0 || (fy as f64) >= sy1 {
                        m_val = 0;
                    }
                }
                fg_mask[i] = m_val;
                let [hr, hg, hb] = crate::smooth_engine::hybrid_rgb_at_pixel(
                    &draft.canvas_rgba,
                    draft,
                    fx,
                    fy,
                    &[],
                );
                let tr = hr as f32 * CR;
                let tg = hg as f32 * CG;
                let tb = hb as f32 * CB;
                if transparent_mode {
                    let at = m_val as f32 / 255.0;
                    let iat = 1.0 - at;
                    target[i] = [at * tr + iat * bm[0], at * tg + iat * bm[1], at * tb + iat * bm[2], lambda_alpha * iat];
                    if m_val == 0 {
                        weight[i] = 8.0;
                    }
                } else {
                    target[i] = [tr, tg, tb, 0.0];
                }
            }
        }
        Self {
            w,
            h,
            scale,
            transparent_mode,
            solver_mode,
            lambda_alpha,
            db_rgb: [113.5, 110.5, 104.5],
            init_px,
            target,
            weight,
            fg_mask,
            lineart_mask: Vec::new(),
            thin_ridge: Vec::new(),
            angularity_map: Vec::new(),
            label_map: Vec::new(),
            cel_palette_idx: Vec::new(),
            region_z_tiers: Vec::new(),
            region_groups: Vec::new(),
            face_box: draft.face.as_ref().map(|f| f.face_box),
            eye_boxes: Vec::new(),
            mouth_box: None,
            feature_rois: Vec::new(),
            symmetry_hints: Vec::new(),
            pal_p,
            pal_p2,
            canonical_indices: (0..20).collect(),
            eye_indices: (0..20).collect(),
            mouth_indices: (0..20).collect(),
        }
    }

    /// 以 `1280×960` 原图原始像素 (`draft.canvas_rgba`) 构建亚像素抛光画布，严禁用量化 `CelDraft` 覆盖目标像素。
    pub fn from_raw_orig(
        draft: &CelDraft,
        w: usize,
        h: usize,
        transparent_mode: bool,
        solver_mode: SolverMode,
        base_bg_stickers: &[Sticker],
        clip_safe_box: Option<[f64; 4]>,
    ) -> Self {
        let mut oc = Self::from_draft(
            draft,
            w,
            h,
            transparent_mode,
            solver_mode,
            base_bg_stickers,
            clip_safe_box,
        );
        let full_w = CANVAS_W as usize;
        let inv_s = 1.0 / oc.scale;
        let light = [255.0f32, 255.0, 255.0];
        let dark = [28.0f32, 34.0, 46.0];
        let bm = [
            0.5 * (light[0] + dark[0]) * CR,
            0.5 * (light[1] + dark[1]) * CG,
            0.5 * (light[2] + dark[2]) * CB,
        ];
        for y in 0..oc.h {
            let fy = ((y as f64 + 0.5) * inv_s)
                .floor()
                .min((CANVAS_H - 1) as f64) as usize;
            for x in 0..oc.w {
                let fx = ((x as f64 + 0.5) * inv_s)
                    .floor()
                    .min((CANVAS_W - 1) as f64) as usize;
                let fi = fy * full_w + fx;
                let [hr, hg, hb] = crate::smooth_engine::hybrid_rgb_at_pixel(
                    &draft.canvas_rgba,
                    draft,
                    fx,
                    fy,
                    &[],
                );
                let tr = hr as f32 * CR;
                let tg = hg as f32 * CG;
                let tb = hb as f32 * CB;
                let i = y * oc.w + x;
                if oc.transparent_mode {
                    let at = oc.fg_mask[i] as f32 / 255.0;
                    let iat = 1.0 - at;
                    oc.target[i] = [
                        at * tr + iat * bm[0],
                        at * tg + iat * bm[1],
                        at * tb + iat * bm[2],
                        oc.lambda_alpha * iat,
                    ];
                    if oc.fg_mask[i] == 0 {
                        oc.weight[i] = oc.weight[i].max(8.0);
                    }
                } else {
                    oc.target[i] = [tr, tg, tb, 0.0];
                    if draft.bg_mode == BgMode::Keep
                        && draft.fg_mask.get(fi).copied().unwrap_or(255) == 0
                        && (fy < 140 || (fy > 820 && fx < 420))
                    {
                        oc.weight[i] *= 0.40;
                    }
                }
            }
        }
        let protect_template_bg = !transparent_mode && draft.bg_mode != BgMode::Keep;
        if protect_template_bg {
            let bg_rendered = oc.render_all(base_bg_stickers);
            for i in 0..oc.w * oc.h {
                if oc.fg_mask[i] == 0 {
                    oc.target[i] = bg_rendered[i];
                }
            }
        }
        oc
    }

    fn apply_hybrid_eye_boxes(&mut self, draft: &CelDraft, verified_eye_boxes: &[[f64; 4]]) {
        if verified_eye_boxes.is_empty() {
            return;
        }
        let inv_s = 1.0 / self.scale;
        let light = [255.0f32, 255.0, 255.0];
        let dark = [28.0f32, 34.0, 46.0];
        let bm = [
            0.5 * (light[0] + dark[0]) * CR,
            0.5 * (light[1] + dark[1]) * CG,
            0.5 * (light[2] + dark[2]) * CB,
        ];
        for &[ex0, ey0, ex1, ey1] in verified_eye_boxes {
            let y0 = ((ey0 * self.scale).floor().max(0.0) as usize).min(self.h);
            let y1 = ((ey1 * self.scale).ceil().max(0.0) as usize).min(self.h);
            let x0 = ((ex0 * self.scale).floor().max(0.0) as usize).min(self.w);
            let x1 = ((ex1 * self.scale).ceil().max(0.0) as usize).min(self.w);
            for y in y0..y1 {
                let fy = ((y as f64 + 0.5) * inv_s)
                    .floor()
                    .min((CANVAS_H - 1) as f64) as usize;
                for x in x0..x1 {
                    let fx = ((x as f64 + 0.5) * inv_s)
                        .floor()
                        .min((CANVAS_W - 1) as f64) as usize;
                    let [hr, hg, hb] = crate::smooth_engine::hybrid_rgb_at_pixel(
                        &draft.canvas_rgba,
                        draft,
                        fx,
                        fy,
                        verified_eye_boxes,
                    );
                    let tr = hr as f32 * CR;
                    let tg = hg as f32 * CG;
                    let tb = hb as f32 * CB;
                    let i = y * self.w + x;
                    if self.transparent_mode {
                        let at = self.fg_mask[i] as f32 / 255.0;
                        let iat = 1.0 - at;
                        self.target[i] = [
                            at * tr + iat * bm[0],
                            at * tg + iat * bm[1],
                            at * tb + iat * bm[2],
                            self.lambda_alpha * iat,
                        ];
                    } else {
                        self.target[i] = [tr, tg, tb, 0.0];
                    }
                    self.weight[i] = self.weight[i].max(2.4);
                }
            }
        }
        if let Some([fx0, fy0, fx1, fy1]) = self.face_box {
            let y0 = ((fy0 as f64 * self.scale).floor().max(0.0) as usize).min(self.h);
            let y1 = ((fy1 as f64 * self.scale).ceil().max(0.0) as usize).min(self.h);
            let x0 = ((fx0 as f64 * self.scale).floor().max(0.0) as usize).min(self.w);
            let x1 = ((fx1 as f64 * self.scale).ceil().max(0.0) as usize).min(self.w);
            for y in y0..y1 {
                let row = y * self.w;
                for x in x0..x1 {
                    self.weight[row + x] = self.weight[row + x].max(1.55);
                }
            }
        }
    }

    /// 硬保护已由 `extract_native_hearts` 拟合的平滑原生爱心区域，严禁白矩形或灰/黄椭圆覆盖爱心。
    fn apply_native_heart_protection(
        &mut self,
        draft: &CelDraft,
        handled_heart_rids: &[usize],
        heart_layers: &[ArtisanSticker],
    ) {
        if handled_heart_rids.is_empty() || heart_layers.is_empty() {
            return;
        }
        let mut is_heart_rid = vec![false; draft.regions.len()];
        for &rid in handled_heart_rids {
            if rid < is_heart_rid.len() {
                is_heart_rid[rid] = true;
            }
        }
        let heart_stickers: Vec<Sticker> = heart_layers.iter().map(|l| l.sticker.clone()).collect();
        let heart_rendered = self.render_all(&heart_stickers);
        let inv_s = 1.0 / self.scale;
        let full_w = CANVAS_W as usize;
        for y in 0..self.h {
            let fy = ((y as f64 + 0.5) * inv_s)
                .floor()
                .min((CANVAS_H - 1) as f64) as usize;
            let row = y * self.w;
            let frow = fy * full_w;
            for x in 0..self.w {
                let fx = ((x as f64 + 0.5) * inv_s)
                    .floor()
                    .min((CANVAS_W - 1) as f64) as usize;
                let rid = draft.label_map[frow + fx];
                if rid >= 0 && (rid as usize) < is_heart_rid.len() && is_heart_rid[rid as usize] {
                    let i = row + x;
                    self.target[i] = heart_rendered[i];
                    self.weight[i] = 0.0;
                }
            }
        }
    }

    #[inline]
    fn angularity_at(&self, cx: f64, cy: f64) -> f32 {
        if self.angularity_map.is_empty() {
            return 0.72;
        }
        let ix = ((cx * self.scale).round() as usize).min(self.w - 1);
        let iy = ((cy * self.scale).round() as usize).min(self.h - 1);
        self.angularity_map[iy * self.w + ix]
    }

    #[inline]
    fn in_eye_or_mouth_roi(&self, cx: f64, cy: f64) -> bool {
        self.feature_rois.iter().any(|r| {
            (r.name == "left_eye" || r.name == "right_eye" || r.name == "mouth")
                && cx >= r.bbox[0] as f64 - 4.0
                && cx <= r.bbox[2] as f64 + 4.0
                && cy >= r.bbox[1] as f64 - 4.0
                && cy <= r.bbox[3] as f64 + 4.0
        })
    }

    #[inline]
    fn in_detail_feature_roi(&self, cx: f64, cy: f64) -> bool {
        self.feature_rois.iter().any(|r| {
            r.name != "face"
                && cx >= r.bbox[0] as f64 - 4.0
                && cx <= r.bbox[2] as f64 + 4.0
                && cy >= r.bbox[1] as f64 - 4.0
                && cy <= r.bbox[3] as f64 + 4.0
        })
    }

    #[inline]
    fn is_detail_roi_box(&self, roi: [u32; 4]) -> bool {
        self.feature_rois
            .iter()
            .any(|r| r.name != "face" && r.bbox == roi)
    }

    #[inline]
    fn is_top_protected_widget(role: &str) -> bool {
        matches!(role, "roi_highlight" | "roi_mouth" | "roi_mouth_carve")
    }

    #[inline]
    fn is_protected_facial_widget(role: &str) -> bool {
        matches!(
            role,
            "roi_eyelash"
                | "roi_eyelash_carve"
                | "roi_lower_lash"
                | "roi_lower_lash_carve"
                | "roi_sclera"
                | "roi_iris"
                | "roi_iris_crescent"
                | "roi_pupil"
                | "roi_mouth"
                | "roi_mouth_carve"
                | "roi_highlight"
        )
    }

    #[inline]
    fn first_facial_widget_idx(layers: &[ArtisanSticker], locked_prefix: usize, active_end: usize) -> usize {
        (locked_prefix..active_end)
            .find(|&k| Self::is_protected_facial_widget(layers[k].meta.role.as_str()))
            .unwrap_or(active_end)
    }

    #[inline]
    fn layer_z_tier(layer: &ArtisanSticker) -> u8 {
        let role = layer.meta.role.as_str();
        if Self::is_protected_facial_widget(role) {
            return 4;
        }
        if role == "roi_blush" {
            return 2;
        }
        match layer.meta.group {
            SemanticGroup::Background => 0,
            SemanticGroup::BackHair | SemanticGroup::Outfit => 1,
            SemanticGroup::FaceBase | SemanticGroup::FaceShadow | SemanticGroup::SkinGlaze => 2,
            SemanticGroup::FrontHair | SemanticGroup::Accessories | SemanticGroup::Other => 3,
            SemanticGroup::Eyes | SemanticGroup::FaceLineart | SemanticGroup::Frame => 4,
        }
    }

    #[inline]
    fn color_slot_for_group(grp: SemanticGroup) -> ColorSlot {
        match grp {
            SemanticGroup::Background => ColorSlot::Background,
            SemanticGroup::BackHair => ColorSlot::HairShadow,
            SemanticGroup::FrontHair => ColorSlot::HairBase,
            SemanticGroup::FaceBase | SemanticGroup::SkinGlaze => ColorSlot::Skin,
            SemanticGroup::FaceShadow => ColorSlot::SkinShadow,
            SemanticGroup::Outfit => ColorSlot::OutfitMain,
            SemanticGroup::Accessories | SemanticGroup::Other => ColorSlot::OutfitAccent,
            SemanticGroup::Eyes => ColorSlot::Eyes,
            SemanticGroup::FaceLineart => ColorSlot::Lineart,
            SemanticGroup::Frame => ColorSlot::Frame,
        }
    }

    fn crosses_detail_roi(&self, s: &Sticker) -> bool {
        let (cx, cy) = s.center();
        let rad = (s.rotation as f64).to_radians();
        let ac = rad.cos().abs();
        let as_ = rad.sin().abs();
        let hw = 0.5 * (s.size_x * ac + s.size_y * as_);
        let hh = 0.5 * (s.size_x * as_ + s.size_y * ac);
        let sx0 = cx - hw;
        let sy0 = cy - hh;
        let sx1 = cx + hw;
        let sy1 = cy + hh;
        let area = s.area();
        for r in &self.feature_rois {
            if r.name != "left_eye" && r.name != "right_eye" && r.name != "mouth" {
                continue;
            }
            let [rx0, ry0, rx1, ry1] = r.bbox;
            let ix0 = sx0.max(rx0 as f64);
            let iy0 = sy0.max(ry0 as f64);
            let ix1 = sx1.min(rx1 as f64);
            let iy1 = sy1.min(ry1 as f64);
            if ix1 <= ix0 || iy1 <= iy0 {
                continue;
            }
            let inter = (ix1 - ix0) * (iy1 - iy0);
            let roi_area = ((rx1 - rx0).max(1) as f64) * ((ry1 - ry0).max(1) as f64);
            let rcx = 0.5 * (rx0 + rx1) as f64;
            let rcy = 0.5 * (ry0 + ry1) as f64;
            let covers_center = rcx >= sx0 && rcx <= sx1 && rcy >= sy0 && rcy <= sy1;
            if (area > 640.0 && (inter >= roi_area * 0.25 || covers_center))
                || inter >= roi_area * 0.55
            {
                return true;
            }
        }
        false
    }

    fn local_cel_palette_mask(&self, cx: f64, cy: f64, sx: f64, sy: f64, pad_full: f64) -> [bool; 20] {
        if self.cel_palette_idx.is_empty() {
            return [true; 20];
        }
        let mut present = [false; 20];
        let half = 0.5 * sx.hypot(sy) + pad_full;
        let x0 = (((cx - half) * self.scale).floor() as i32).clamp(0, self.w as i32 - 1) as usize;
        let y0 = (((cy - half) * self.scale).floor() as i32).clamp(0, self.h as i32 - 1) as usize;
        let x1 = (((cx + half) * self.scale).ceil() as i32).clamp(x0 as i32 + 1, self.w as i32) as usize;
        let y1 = (((cy + half) * self.scale).ceil() as i32).clamp(y0 as i32 + 1, self.h as i32) as usize;
        let step = if (x1 - x0) * (y1 - y0) > 16_000 { 2 } else { 1 };
        for y in (y0..y1).step_by(step) {
            let row = y * self.w;
            for x in (x0..x1).step_by(step) {
                let ci = self.cel_palette_idx[row + x] as usize;
                if ci < 20 {
                    present[ci] = true;
                }
            }
        }
        present
    }

    #[inline]
    fn shapes_for_point(&self, cx: f64, cy: f64) -> &'static [i32] {
        let ang = self.angularity_at(cx, cy);
        if self.in_eye_or_mouth_roi(cx, cy) || (self.in_detail_feature_roi(cx, cy) && ang < 0.52) {
            &EYE_ELLIPSE_ONLY
        } else if self.solver_mode == SolverMode::FineCarve {
            if ang >= 0.52 {
                &ANGULAR_SHAPES
            } else {
                &CLEAN_SHAPES
            }
        } else if ang >= 0.68 {
            &MIXED_ANGULAR_SHAPES
        } else if ang >= 0.52 {
            &SMOOTH_TIP_SHAPES
        } else {
            &SMOOTH_CURVE_SHAPES
        }
    }

    #[inline]
    fn palette_indices_for_point(&self, cx: f64, cy: f64) -> &[usize] {
        for &[x0, y0, x1, y1] in &self.eye_boxes {
            if cx >= x0 as f64 - 4.0
                && cx <= x1 as f64 + 4.0
                && cy >= y0 as f64 - 4.0
                && cy <= y1 as f64 + 4.0
            {
                return &self.eye_indices;
            }
        }
        if let Some([x0, y0, x1, y1]) = self.mouth_box {
            if cx >= x0 as f64 && cx <= x1 as f64 && cy >= y0 as f64 && cy <= y1 as f64 {
                return &self.mouth_indices;
            }
        }
        &self.canonical_indices
    }

    /// 对称性软加分评估（`SymmetryPairHint.confidence >= 0.65` 时生效，`< 0.65` 自动豁免）。
    fn symmetry_multiplier(&self, s: &Sticker, peers: &[ArtisanSticker]) -> f64 {
        let (cx, cy) = s.center();
        for hint in &self.symmetry_hints {
            if hint.confidence < 0.65 {
                continue;
            }
            let in_left = cx >= hint.left_bbox[0] as f64
                && cx <= hint.left_bbox[2] as f64
                && cy >= hint.left_bbox[1] as f64
                && cy <= hint.left_bbox[3] as f64;
            let in_right = cx >= hint.right_bbox[0] as f64
                && cx <= hint.right_bbox[2] as f64
                && cy >= hint.right_bbox[1] as f64
                && cy <= hint.right_bbox[3] as f64;
            if !in_left && !in_right {
                continue;
            }
            let mir_x = 2.0 * hint.axis_x as f64 - cx;
            let matched = peers.iter().any(|p| {
                let (px, py) = p.sticker.center();
                p.sticker.paster_id == s.paster_id
                    && (px - mir_x).abs() <= 14.0
                    && (py - cy).abs() <= 14.0
                    && (p.sticker.size_x / s.size_x.max(1.0) - 1.0).abs() <= 0.35
            });
            if matched {
                return 1.0 + 0.04 * hint.confidence as f64;
            }
        }
        1.0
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
                    if stc < lo {
                        lo = stc;
                    }
                    if enc > hi_y {
                        hi_y = enc;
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

    /// 计算面部 ROI 局部 PSNR（`face_box.is_none()` 时安全返回 `None`）。
    fn compute_face_roi_psnr(&self, cur: &[[f32; 4]]) -> Option<f64> {
        let [fx0, fy0, fx1, fy1] = self.face_box?;
        let x0 = ((fx0 as f64 * self.scale).floor() as usize).min(self.w);
        let y0 = ((fy0 as f64 * self.scale).floor() as usize).min(self.h);
        let x1 = ((fx1 as f64 * self.scale).ceil() as usize).min(self.w);
        let y1 = ((fy1 as f64 * self.scale).ceil() as usize).min(self.h);
        if x1 <= x0 || y1 <= y0 || cur.len() != self.w * self.h {
            return None;
        }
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

        let mut mse_sum = 0.0f64;
        let mut cnt = 0usize;
        for y in y0..y1 {
            let row = y * self.w;
            for x in x0..x1 {
                let i = row + x;
                let dr = (self.target[i][0] - cur[i][0]) * inv_cr;
                let dg = (self.target[i][1] - cur[i][1]) * inv_cg;
                let db = (self.target[i][2] - cur[i][2]) * inv_cb;
                let mut e = (dr * dr + dg * dg + db * db) as f64;
                if self.transparent_mode {
                    let dt = (self.target[i][3] - cur[i][3]) * inv_lam;
                    e += (db2 * dt * dt) as f64;
                }
                mse_sum += e;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return None;
        }
        let mse = mse_sum / (3.0 * cnt as f64);
        Some(if mse < 1e-9 {
            99.0
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        })
    }

    fn compute_weighted_psnr(&self, cur: &[[f32; 4]]) -> f64 {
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

        let (werr_sum, w_sum): (f64, f64) = (0..cur.len())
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
                let w = self.weight[i] as f64;
                (w * e, w)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));

        let mse = werr_sum / (3.0 * w_sum.max(1.0));
        if mse < 1e-9 {
            99.0
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        }
    }

    /// 基于 Milestone 3 `GpuCanvasSession` 10 标量充分统计量批量求解严格最优纯实色与增益。
    #[allow(clippy::too_many_arguments)]
    fn eval_cands_gpu_stats(
        &self,
        acc: &SdfAccelerator,
        session: Option<&GpuCanvasSession>,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        cands: &[Sticker],
        allowed_indices: &[usize],
        angularity: f32,
    ) -> Vec<(f64, i32)> {
        if cands.is_empty() {
            return Vec::new();
        }
        let mut x0 = self.w as u32;
        let mut y0 = self.h as u32;
        let mut x1 = 0u32;
        let mut y1 = 0u32;
        let mut gpu_cands = Vec::with_capacity(cands.len());
        for s in cands {
            let gc = GpuCandidate::from_sticker(s, self.scale);
            let rad = 0.5 * gc.sx.hypot(gc.sy) + 3.0;
            x0 = x0.min((gc.cx - rad).floor().max(0.0) as u32);
            y0 = y0.min((gc.cy - rad).floor().max(0.0) as u32);
            x1 = x1.max(((gc.cx + rad).ceil() as u32).min(self.w as u32));
            y1 = y1.max(((gc.cy + rad).ceil() as u32).min(self.h as u32));
            gpu_cands.push(gc);
        }
        if x1 <= x0 || y1 <= y0 {
            return vec![(-1e30, 364341); cands.len()];
        }

        let stats = acc.eval_batch_sufficient_stats(
            session,
            self.w as u32,
            self.h as u32,
            [x0, y0, x1, y1],
            &gpu_cands,
            &self.target,
            under,
            over_trans,
            &self.weight,
            self.transparent_mode,
            1.0,
        );
        let sel = SdfAccelerator::select_best_solid_from_stats(
            &stats,
            allowed_indices,
            &self.pal_p,
            &self.pal_p2,
        );
        sel.into_iter()
            .zip(cands.iter())
            .map(|(r, s)| {
                let mut g = r.best_gain;
                if g > 0.0 {
                    g *= shape_angularity_weight(s.shape_id, angularity, self.solver_mode);
                }
                (g, r.best_paster_id)
            })
            .collect()
    }

    /// 精确解析求解任意 Z 深度的严格纯实色 (`Transparency = 100`) 最优 `PasterId` 与增益。
    fn eval_middle_solid(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        spans: &[Span],
        allowed_indices: &[usize],
        fixed_paster_id: Option<i32>,
    ) -> (f64, i32) {
        if spans.is_empty() {
            return (-1e30, 364341);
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

        let mut span_total = 0usize;
        let mut span_void_bg = 0usize;
        for sp in spans {
            let row = (sp.y as usize) * self.w;
            for x in sp.l as usize..sp.r as usize {
                let idx = row + x;
                span_total += 1;
                if self.transparent_mode && self.fg_mask[idx] == 0 {
                    span_void_bg += 1;
                }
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
            return (-1e30, 364341);
        }

        if let Some(f_pid) = fixed_paster_id {
            let k = paster_id_to_index(f_pid).unwrap_or(17);
            let pr = self.pal_p[k][0] as f64;
            let pg = self.pal_p[k][1] as f64;
            let pb = self.pal_p[k][2] as f64;
            let num = pr * smdr + pg * smdg + pb * smdb - smud;
            let den = sm2 * self.pal_p2[k] as f64
                - 2.0 * (pr * sm2ur + pg * sm2ug + pb * sm2ub)
                + sm2u2;
            let g = 2.0 * num - den;
            return (g, f_pid);
        }

        let forbid_smoke_on_void =
            self.transparent_mode && span_total > 0 && span_void_bg * 100 > span_total * 20;
        let mut best_g = -1e30f64;
        let mut best_pid = 364341i32;
        for &k in allowed_indices {
            if k >= 20 || (k == 18 && forbid_smoke_on_void) {
                continue;
            }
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
            let g = 2.0 * num - den;
            if g > best_g {
                best_g = g;
                best_pid = PALETTE_IDS[k];
            }
        }
        (best_g, best_pid)
    }

    /// 精确评估固定纯实色或（显式肤罩）单层贴纸的 4D 加权增益与可见像素数。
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

    /// 非破坏性可见像素净收益统计：`(good_vis, bad_vis, good_w_gain, bad_w_loss)`
    /// - `good_vis`: 覆盖可见像素中 `err(cand) + 120 < err(under)` 的数量与加权净改善
    /// - `bad_vis`:  覆盖可见像素中 `err(under) + 120 < err(cand)`（破坏已有正确前景像素）的数量与加权损失
    fn eval_cand_vis_good_bad(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        s: &Sticker,
        spans: &mut Vec<Span>,
    ) -> (usize, usize, f64, f64) {
        self.scan_spans(s, spans);
        if spans.is_empty() {
            return (0, 0, 0.0, 0.0);
        }
        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let inv_a = 1.0 - a;
        let mut good_vis = 0usize;
        let mut bad_vis = 0usize;
        let mut good_w = 0.0f64;
        let mut bad_w = 0.0f64;

        for sp in spans.iter() {
            let row = (sp.y as usize) * self.w;
            for x in sp.l as usize..sp.r as usize {
                let idx = row + x;
                let ov = over_trans[idx];
                let m = ov[3];
                if m <= 1e-5 {
                    continue;
                }
                let u = under[idx];
                let t = self.target[idx];
                let cur_r = ov[0] + m * u[0];
                let cur_g = ov[1] + m * u[1];
                let cur_b = ov[2] + m * u[2];
                let new_u_r = a * p[0] + inv_a * u[0];
                let new_u_g = a * p[1] + inv_a * u[1];
                let new_u_b = a * p[2] + inv_a * u[2];
                let new_r = ov[0] + m * new_u_r;
                let new_g = ov[1] + m * new_u_g;
                let new_b = ov[2] + m * new_u_b;
                let mut err_u = (t[0] - cur_r).powi(2) + (t[1] - cur_g).powi(2) + (t[2] - cur_b).powi(2);
                let mut err_c = (t[0] - new_r).powi(2) + (t[1] - new_g).powi(2) + (t[2] - new_b).powi(2);
                if self.transparent_mode {
                    err_u += (t[3] - m * u[3]).powi(2);
                    err_c += (t[3] - m * inv_a * u[3]).powi(2);
                }
                let w = self.weight[idx] as f64;
                if err_c + 120.0 < err_u {
                    good_vis += 1;
                    good_w += w * (err_u - err_c) as f64;
                } else if err_u + 120.0 < err_c {
                    bad_vis += 1;
                    bad_w += w * (err_c - err_u) as f64;
                }
            }
        }
        (good_vis, bad_vis, good_w, bad_w)
    }

    /// SmoothVector 下检测非椭圆多边形角点是否刺出外轮廓/邻域色差界，阻止硬角刺破平滑轮廓。
    fn corner_protrusion_multiplier(&self, s: &Sticker) -> f64 {
        if self.solver_mode != SolverMode::SmoothVector || s.shape_id == SHAPE_ELLIPSE {
            return 1.0;
        }
        let corners: &[[f64; 2]] = match s.shape_id {
            SHAPE_RECT => &[[-0.48, -0.48], [0.48, -0.48], [0.48, 0.48], [-0.48, 0.48]],
            SHAPE_TRIANGLE => &[[0.0, -0.48], [0.48, 0.48], [-0.48, 0.48]],
            SHAPE_TRAPEZOID => &[[-0.29, -0.29], [0.29, -0.29], [0.48, 0.29], [-0.48, 0.29]],
            SHAPE_PARALLELOGRAM => &[[-0.48, -0.30], [0.15, -0.30], [0.48, 0.30], [-0.15, 0.30]],
            _ => return 0.72,
        };
        let (cx, cy) = s.center();
        let rad = (s.rotation as f64).to_radians();
        let cs = rad.cos();
        let sn = rad.sin();
        let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let mut bad = 0usize;
        for &[ux, uy] in corners {
            let wx = cx + (ux * s.size_x) * cs - (uy * s.size_y) * sn;
            let wy = cy + (ux * s.size_x) * sn + (uy * s.size_y) * cs;
            let ix = ((wx * self.scale).round() as i32).clamp(0, self.w as i32 - 1) as usize;
            let iy = ((wy * self.scale).round() as i32).clamp(0, self.h as i32 - 1) as usize;
            let idx = iy * self.w + ix;
            if self.transparent_mode && self.fg_mask[idx] < 128 {
                bad += 1;
            } else {
                let t = self.target[idx];
                let d2 = (t[0] - p[0]).powi(2) + (t[1] - p[1]).powi(2) + (t[2] - p[2]).powi(2);
                if d2 > 2200.0 {
                    bad += 1;
                }
            }
        }
        match bad {
            0 => 1.0,
            1 => 0.74,
            _ => 0.48,
        }
    }

    fn shape_allowed(&self, s: &Sticker) -> bool {
        if s.shape_id == SHAPE_STAR || s.shape_id == SHAPE_HEART {
            return false;
        }
        let (cx, cy) = s.center();
        if self.in_eye_or_mouth_roi(cx, cy) {
            return s.shape_id == SHAPE_ELLIPSE;
        }
        let ang = self.angularity_at(cx, cy);
        if self.in_detail_feature_roi(cx, cy) && ang < 0.52 {
            return s.shape_id == SHAPE_ELLIPSE;
        }
        if self.solver_mode == SolverMode::SmoothVector && ang < 0.52 {
            if matches!(
                s.shape_id,
                SHAPE_HEXAGON | SHAPE_TRAPEZOID | SHAPE_PARALLELOGRAM | SHAPE_TRIANGLE
            ) {
                return false;
            }
            if s.shape_id == SHAPE_RECT && !(s.size_y <= 14.0 && s.size_x >= s.size_y * 2.2) {
                return false;
            }
        } else if self.solver_mode == SolverMode::SmoothVector
            && ang < 0.68
            && matches!(s.shape_id, SHAPE_HEXAGON | SHAPE_PARALLELOGRAM)
        {
            return false;
        }
        if s.shape_id == SHAPE_HEART {
            if let Some([fx0, fy0, fx1, fy1]) = self.face_box {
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

    /// 精调单层纯实色（`Transparency = 100`）几何与色号（可选接入 `GpuCanvasSession` 多级退火批评估）。
    #[allow(clippy::too_many_arguments)]
    fn polish_middle_solid(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        s: &mut Sticker,
        lock_color: bool,
        ultra_fine: bool,
        spans: &mut Vec<Span>,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> f64 {
        self.polish_middle_solid_guarded(
            under,
            over_trans,
            s,
            lock_color,
            ultra_fine,
            None,
            false,
            None,
            spans,
            gpu_ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn polish_middle_solid_guarded(
        &self,
        under: &[[f32; 4]],
        over_trans: &[[f32; 4]],
        s: &mut Sticker,
        lock_color: bool,
        ultra_fine: bool,
        ellipse_aspect_guard: Option<(f64, f64)>,
        lock_shape_ellipse: bool,
        geom_guard: Option<([f64; 2], f64, f64, f64)>,
        spans: &mut Vec<Span>,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> f64 {
        if !lock_color {
            s.transparency = 100;
        }
        clamp_sticker(s);
        let (scx, scy) = s.center();
        let ang = self.angularity_at(scx, scy);
        let allowed_idx = self.palette_indices_for_point(scx, scy);
        let shapes = self.shapes_for_point(scx, scy);

        let (mut best_g, _, _) = self.eval_middle_fixed(under, over_trans, s, spans);
        if !self.shape_allowed(s) {
            best_g = -1e30;
        } else if best_g > 0.0 {
            best_g *= shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                * self.corner_protrusion_multiplier(s);
        }

        if !lock_color {
            let (g0, pid0) = self.eval_middle_solid(under, over_trans, spans, allowed_idx, None);
            let mut c_tmp = s.clone();
            c_tmp.paster_id = pid0;
            let wg0 = if g0 > 0.0 {
                g0 * shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                    * self.corner_protrusion_multiplier(&c_tmp)
            } else {
                g0
            };
            if wg0 > best_g && self.shape_allowed(s) {
                best_g = wg0;
                s.paster_id = pid0;
                s.transparency = 100;
            }
        }

        let steps = if ultra_fine {
            [3.2f64, 1.4, 0.55, 0.22]
        } else {
            [12.0f64, 5.5, 2.4, 0.95]
        };
        let rsteps = if ultra_fine {
            [4, 2, 1, 1]
        } else {
            [14, 6, 3, 1]
        };

        let use_gpu_batch = matches!(gpu_ctx, Some((_, Some(_)))) && s.area() >= 600.0;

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
                    (d * 1.4, 0.0),
                    (-d * 1.4, 0.0),
                    (0.0, d * 1.4),
                    (0.0, -d * 1.4),
                    (d, d),
                    (-d, -d),
                ] {
                    props.push(Sticker::new_centered(
                        s.shape_id,
                        s.paster_id,
                        cx,
                        cy,
                        (s.size_x + dw).max(10.0),
                        (s.size_y + dh).max(10.0),
                        s.rotation,
                        s.transparency,
                    ));
                }
                for &dir in &[-1.0f64, 1.0] {
                    props.push(Sticker::new_centered(
                        s.shape_id,
                        s.paster_id,
                        cx + 0.5 * dir * d * cs,
                        cy + 0.5 * dir * d * sn,
                        (s.size_x + d).max(10.0),
                        s.size_y,
                        s.rotation,
                        s.transparency,
                    ));
                    props.push(Sticker::new_centered(
                        s.shape_id,
                        s.paster_id,
                        cx - 0.5 * dir * d * sn,
                        cy + 0.5 * dir * d * cs,
                        s.size_x,
                        (s.size_y + d).max(10.0),
                        s.rotation,
                        s.transparency,
                    ));
                }
                for &rd in &[dr, -dr] {
                    let mut c = s.clone();
                    c.rotation = (c.rotation + rd).rem_euclid(360);
                    props.push(c);
                }
                if (st == 0 || st == 2) && !lock_shape_ellipse && geom_guard.is_none() {
                    for &sh in shapes {
                        if sh != s.shape_id {
                            let mut c = s.clone();
                            c.shape_id = sh;
                            props.push(c);
                        }
                    }
                }

                let mut valid_cands = Vec::with_capacity(props.len());
                for mut c in props {
                    if !lock_color {
                        c.transparency = 100;
                    }
                    if lock_shape_ellipse {
                        c.shape_id = SHAPE_ELLIPSE;
                    }
                    if let Some((amin, amax)) = ellipse_aspect_guard {
                        let asp = c.size_x / c.size_y.max(1.0);
                        if asp < amin || asp > amax {
                            continue;
                        }
                        if amax <= 1.35 && (c.size_x > 18.0 || c.size_y > 18.0) {
                            continue;
                        }
                    }
                    if let Some(([ox, oy], max_drift, max_sx, max_sy)) = geom_guard {
                        let (ccx, ccy) = c.center();
                        if (ccx - ox).hypot(ccy - oy) > max_drift
                            || c.size_x > max_sx
                            || c.size_y > max_sy
                        {
                            continue;
                        }
                    }
                    clamp_sticker(&mut c);
                    if self.shape_allowed(&c) {
                        valid_cands.push(c);
                    }
                }

                if use_gpu_batch && !lock_color && valid_cands.len() >= 4 {
                    if let Some((acc, sess)) = gpu_ctx {
                        let evals = self.eval_cands_gpu_stats(
                            acc,
                            sess,
                            under,
                            over_trans,
                            &valid_cands,
                            allowed_idx,
                            ang,
                        );
                        for (mut c, (g, pid)) in valid_cands.into_iter().zip(evals.into_iter()) {
                            c.paster_id = pid;
                            c.transparency = 100;
                            if self.transparent_mode && pid == 364342 {
                                self.scan_spans(&c, spans);
                                let mut tot = 0usize;
                                let mut vbg = 0usize;
                                for sp in spans.iter() {
                                    let row = sp.y as usize * self.w;
                                    for x in sp.l as usize..sp.r as usize {
                                        tot += 1;
                                        if self.fg_mask[row + x] == 0 {
                                            vbg += 1;
                                        }
                                    }
                                }
                                if tot > 0 && vbg * 100 > tot * 20 {
                                    continue;
                                }
                            }
                            if g > best_g + 1.0 {
                                best_g = g;
                                *s = c;
                                improved = true;
                            }
                        }
                        continue;
                    }
                }

                for mut c in valid_cands {
                    self.scan_spans(&c, spans);
                    let g = if lock_color {
                        let (raw_g, _, _) = self.eval_middle_fixed(under, over_trans, &c, spans);
                        if raw_g > 0.0 {
                            raw_g
                                * shape_angularity_weight(c.shape_id, ang, self.solver_mode)
                                * self.corner_protrusion_multiplier(&c)
                        } else {
                            raw_g
                        }
                    } else {
                        let (ccx, ccy) = c.center();
                        let a_idx = self.palette_indices_for_point(ccx, ccy);
                        let (raw_g, pid) =
                            self.eval_middle_solid(under, over_trans, spans, a_idx, None);
                        c.paster_id = pid;
                        c.transparency = 100;
                        if raw_g > 0.0 {
                            raw_g
                                * shape_angularity_weight(c.shape_id, ang, self.solver_mode)
                                * self.corner_protrusion_multiplier(&c)
                        } else {
                            raw_g
                        }
                    };
                    if g > best_g + 1.0 {
                        best_g = g;
                        *s = c;
                        improved = true;
                    }
                }
            }
        }
        best_g
    }

    /// 滑动窗口 Z 序重排（在 `Artisan` / `Master` 下对重叠贴纸评估 `±1..±max_shift` 位移，修复遮挡错序）。
    fn optimize_z_order(
        &self,
        layers: &mut [ArtisanSticker],
        locked_prefix: usize,
        locked_suffix: usize,
        max_shift: usize,
    ) -> usize {
        let n = layers.len();
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix + 2 || max_shift == 0 {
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
        let mut tmp_sp = Vec::with_capacity(256);
        let mut swapped = 0usize;

        let protected_z = |m: &SemanticLayerMeta| {
            m.locked
                || m.is_glaze
                || m.group == SemanticGroup::SkinGlaze
                || m.group == SemanticGroup::Background
                || m.group == SemanticGroup::Frame
                || m.role == "smooth_concentric_outline"
                || m.role == "smooth_fill"
                || m.role == "paired_carve"
                || m.role == "paired_carve_ellipse"
                || m.role == "smooth_arc_crescent"
                || m.role == "l0_arc_crescent"
                || m.role == "opposite_carve_base"
                || m.role == "opposite_carve_cut"
                || Self::is_protected_facial_widget(m.role.as_str())
                || m.role == "roi_blush"
        };

        // 计算贴纸在画布像素网格上的紧致局部 tile，快速评估窗口序调整误差
        let local_order_err =
            |window_slice: &[ArtisanSticker], under_base: &[[f32; 4]], over_top: &[[f32; 4]], tile: [usize; 4], sp_buf: &mut Vec<Span>| -> f64 {
                let [tx0, ty0, tx1, ty1] = tile;
                let tw = tx1 - tx0;
                let th = ty1 - ty0;
                let mut buf = vec![[0.0f32; 4]; tw * th];
                for ly in 0..th {
                    let y = ty0 + ly;
                    buf[ly * tw..(ly + 1) * tw]
                        .copy_from_slice(&under_base[y * self.w + tx0..y * self.w + tx1]);
                }
                for item in window_slice {
                    self.scan_spans(&item.sticker, sp_buf);
                    let ci = paster_id_to_index(item.sticker.paster_id).unwrap_or(17);
                    let p = self.pal_p[ci];
                    let a = (item.sticker.transparency.clamp(1, 100) as f32) * 0.01;
                    let ia = 1.0 - a;
                    for sp in sp_buf.iter() {
                        let y = sp.y as usize;
                        if y < ty0 || y >= ty1 {
                            continue;
                        }
                        let l = (sp.l as usize).max(tx0);
                        let r = (sp.r as usize).min(tx1);
                        if l >= r {
                            continue;
                        }
                        let row = (y - ty0) * tw;
                        if item.sticker.transparency >= 100 {
                            buf[row + (l - tx0)..row + (r - tx0)].fill([p[0], p[1], p[2], 0.0]);
                        } else {
                            for x in l..r {
                                let px = &mut buf[row + (x - tx0)];
                                px[0] = px[0] * ia + a * p[0];
                                px[1] = px[1] * ia + a * p[1];
                                px[2] = px[2] * ia + a * p[2];
                                px[3] *= ia;
                            }
                        }
                    }
                }
                let mut err = 0.0f64;
                for ly in 0..th {
                    let y = ty0 + ly;
                    let g_row = y * self.w;
                    let b_row = ly * tw;
                    for lx in 0..tw {
                        let x = tx0 + lx;
                        let gi = g_row + x;
                        let ov = over_top[gi];
                        let m = ov[3];
                        if m <= 1e-5 {
                            continue;
                        }
                        let u = buf[b_row + lx];
                        let t = self.target[gi];
                        let cr = ov[0] + m * u[0];
                        let cg = ov[1] + m * u[1];
                        let cb = ov[2] + m * u[2];
                        let mut e = ((t[0] - cr).powi(2) + (t[1] - cg).powi(2) + (t[2] - cb).powi(2)) as f64;
                        if self.transparent_mode {
                            e += (t[3] - m * u[3]).powi(2) as f64;
                        }
                        err += (self.weight[gi] as f64) * e;
                    }
                }
                err
            };

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                if k + 1 < active_end && !protected_z(&layers[k].meta) {
                    let win_end = (k + 1 + max_shift).min(active_end);
                    // 仅允许在非受保护窗口内移动，且至少有一个交叠贴纸
                    let mut actual_end = k + 1;
                    while actual_end < win_end && !protected_z(&layers[actual_end].meta) {
                        actual_end += 1;
                    }
                    if actual_end > k + 1 {
                        let a = &layers[k].sticker;
                        let (ax, ay) = a.center();
                        let ra = 0.5 * a.size_x.hypot(a.size_y);
                        let has_overlap = (k + 1..actual_end).any(|m_idx| {
                            let b = &layers[m_idx].sticker;
                            let (bx, by) = b.center();
                            let rb = 0.5 * b.size_x.hypot(b.size_y);
                            (ax - bx).hypot(ay - by) < ra + rb
                        });

                        if has_overlap {
                            let tx0 = (((ax - ra) * self.scale).floor() as usize).min(self.w - 1);
                            let ty0 = (((ay - ra) * self.scale).floor() as usize).min(self.h - 1);
                            let tx1 = (((ax + ra) * self.scale).ceil() as usize).clamp(tx0 + 1, self.w);
                            let ty1 = (((ay + ra) * self.scale).ceil() as usize).clamp(ty0 + 1, self.h);

                            // 若候选窗口区域不过大，执行滑动窗口 Z 序重排
                            if (tx1 - tx0) * (ty1 - ty0) <= 65_536 {
                                let mut win: Vec<ArtisanSticker> = layers[k..actual_end].to_vec();
                                // 构建窗口顶部的 over_top
                                let mut over_top = over_trans.clone();
                                for m_idx in (k + 1..actual_end).rev() {
                                    self.blend_backward(
                                        &mut over_top,
                                        &layers[m_idx].sticker,
                                        &mut tmp_sp,
                                    );
                                }
                                let base_err =
                                    local_order_err(&win, &under, &over_top, [tx0, ty0, tx1, ty1], &mut tmp_sp);
                                let mut best_pos = 0usize;
                                let mut best_err = base_err;
                                for shift in 1..win.len() {
                                    let mut cand_win = win.clone();
                                    let item = cand_win.remove(0);
                                    cand_win.insert(shift, item);
                                    let e = local_order_err(
                                        &cand_win,
                                        &under,
                                        &over_top,
                                        [tx0, ty0, tx1, ty1],
                                        &mut tmp_sp,
                                    );
                                    if e + 20.0 < best_err {
                                        best_err = e;
                                        best_pos = shift;
                                    }
                                }
                                if best_pos > 0 {
                                    let item = win.remove(0);
                                    win.insert(best_pos, item);
                                    for (off, it) in win.into_iter().enumerate() {
                                        layers[k + off] = it;
                                    }
                                    swapped += 1;
                                }
                            }
                        }
                    }
                }
                if k + 1 < active_end {
                    self.blend_backward(&mut over_trans, &layers[k + 1].sticker, &mut spans);
                }
            }
        }
        swapped
    }

    /// CPU 端计算非椭圆形状在 `SmoothVector` 模式下多边形角点落在 `M_out` 的越界惩罚梯度 `[d_cx, d_cy, d_sx, d_sy, d_rot]`。
    fn compute_corner_mout_penalty_grad(
        &self,
        shape_id: i32,
        paster_id: i32,
        cx_opt: f64,
        cy_opt: f64,
        sx_opt: f64,
        sy_opt: f64,
        rot_deg: f64,
    ) -> [f64; 5] {
        if self.solver_mode != SolverMode::SmoothVector || shape_id == SHAPE_ELLIPSE {
            return [0.0; 5];
        }
        // 锐利发梢 / 折纸切面 / 方框眼等高锐度区域豁免非椭圆角点惩罚，严禁把锐角拉钝成圆团！
        if self.angularity_at(cx_opt / self.scale, cy_opt / self.scale) >= 0.42 {
            return [0.0; 5];
        }
        let corners: &[[f64; 2]] = match shape_id {
            SHAPE_RECT => &[[-0.48, -0.48], [0.48, -0.48], [0.48, 0.48], [-0.48, 0.48]],
            SHAPE_TRIANGLE => &[[0.0, -0.48], [0.48, 0.48], [-0.48, 0.48]],
            SHAPE_TRAPEZOID => &[[-0.29, -0.29], [0.29, -0.29], [0.48, 0.29], [-0.48, 0.29]],
            SHAPE_PARALLELOGRAM => &[[-0.48, -0.30], [0.15, -0.30], [0.48, 0.30], [-0.15, 0.30]],
            _ => &[[-0.45, 0.0], [0.45, 0.0], [0.0, -0.42], [0.0, 0.42]],
        };
        let ci = paster_id_to_index(paster_id).unwrap_or(17);
        let p = self.pal_p[ci];
        let penalty_eval = |cx: f64, cy: f64, sx: f64, sy: f64, r_deg: f64| -> f64 {
            let rad = r_deg.to_radians();
            let cs = rad.cos();
            let sn = rad.sin();
            let mut cost = 0.0f64;
            for &[ux, uy] in corners {
                let wx = cx + (ux * sx) * cs - (uy * sy) * sn;
                let wy = cy + (ux * sx) * sn + (uy * sy) * cs;
                let ix = (wx.round() as i32).clamp(0, self.w as i32 - 1) as usize;
                let iy = (wy.round() as i32).clamp(0, self.h as i32 - 1) as usize;
                let idx = iy * self.w + ix;
                if self.transparent_mode && self.fg_mask[idx] < 128 {
                    cost += 2.2e4 * (self.weight[idx] as f64).min(8.0);
                } else {
                    let t = self.target[idx];
                    let d2 = ((t[0] - p[0]).powi(2) + (t[1] - p[1]).powi(2) + (t[2] - p[2]).powi(2))
                        as f64;
                    if d2 > 2200.0 {
                        cost += (d2 - 2200.0) * (self.weight[idx] as f64).min(4.0);
                    }
                }
            }
            cost
        };

        let d_xy = 0.5;
        let d_s = 0.6;
        let d_r = 1.0;
        [
            (penalty_eval(cx_opt + d_xy, cy_opt, sx_opt, sy_opt, rot_deg)
                - penalty_eval(cx_opt - d_xy, cy_opt, sx_opt, sy_opt, rot_deg))
                / (2.0 * d_xy),
            (penalty_eval(cx_opt, cy_opt + d_xy, sx_opt, sy_opt, rot_deg)
                - penalty_eval(cx_opt, cy_opt - d_xy, sx_opt, sy_opt, rot_deg))
                / (2.0 * d_xy),
            (penalty_eval(cx_opt, cy_opt, sx_opt + d_s, sy_opt, rot_deg)
                - penalty_eval(cx_opt, cy_opt, (sx_opt - d_s).max(2.0), sy_opt, rot_deg))
                / (2.0 * d_s),
            (penalty_eval(cx_opt, cy_opt, sx_opt, sy_opt + d_s, rot_deg)
                - penalty_eval(cx_opt, cy_opt, sx_opt, (sy_opt - d_s).max(2.0), rot_deg))
                / (2.0 * d_s),
            (penalty_eval(cx_opt, cy_opt, sx_opt, sy_opt, rot_deg + d_r)
                - penalty_eval(cx_opt, cy_opt, sx_opt, sy_opt, rot_deg - d_r))
                / (2.0 * d_r),
        ]
    }

    /// 互斥包围盒图着色分批锁步 GPU 可微连续 SDF Adam 联合优化：
    /// - 对 `< 256 px²` 超小 ROI 直接走 CPU 无栅栏秒算；
    /// - 对其余图层按 `pad = 4px` 互斥包围盒图着色为 `8..24` 张互不重叠批，
    ///   每批复用 1 次 `upload_layer_context` + `eval_batch_sdf_gradients(..., skip_ctx_upload = true)`；
    /// - 维护连续 `f64` 影子参数 `(cx, cy, sx, sy, rot_deg)` 执行 Adam + `aa_eps` 退火 + 相对损失/步长早停，
    ///   最后精确投影回 `1280×960` 并做单调收益校对。
    #[allow(clippy::too_many_arguments)]
    fn gpu_adam_joint_refine(
        &self,
        layers: &mut [ArtisanSticker],
        locked_prefix: usize,
        locked_suffix: usize,
        round_idx: usize,
        total_rounds: usize,
        adam_steps: usize,
        z_window: usize,
        acc: &SdfAccelerator,
        gpu_sess: Option<&GpuCanvasSession>,
    ) -> Vec<f64> {
        let n = layers.len();
        let mut contribs = vec![1e30f64; n];
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return contribs;
        }

        let (eps_start, eps_end) = if round_idx == 0 {
            (2.8f32, 2.0f32)
        } else if round_idx + 1 < total_rounds {
            (1.6f32, 1.6f32)
        } else {
            (1.22f32, 1.05f32)
        };
        let lr_scale = if round_idx == 0 {
            1.0
        } else if round_idx + 1 < total_rounds {
            0.70
        } else {
            0.45
        };

        #[derive(Clone)]
        struct OptSpec {
            layer_idx: usize,
            tile: [u32; 4],
            lock_color: bool,
            aspect_guard: Option<(f64, f64)>,
            lock_ellipse: bool,
            geom_guard: Option<([f64; 2], f64, f64, f64)>,
            is_tiny_cpu: bool,
            is_huge_inline: bool,
        }

        let pad_px = (10.0 * self.scale).ceil().max(10.0);
        let clamp_geom_to_tile =
            |cx: f64, cy: f64, sx: f64, sy: f64, rot_deg: f64, tile: [u32; 4], min_sz: f64| -> (f64, f64, f64, f64) {
                let tw = (tile[2] - tile[0]) as f64;
                let th = (tile[3] - tile[1]) as f64;
                let rad = rot_deg.to_radians();
                let ac = rad.cos().abs();
                let as_ = rad.sin().abs();
                let max_bw = (tw - 3.0).max(min_sz);
                let max_bh = (th - 3.0).max(min_sz);
                let mut csx = sx.clamp(min_sz, max_bw);
                let mut csy = sy.clamp(min_sz, max_bh);
                let cur_bw = csx * ac + csy * as_;
                let cur_bh = csx * as_ + csy * ac;
                let scale_fit = (max_bw / cur_bw.max(1.0)).min(max_bh / cur_bh.max(1.0)).min(1.0);
                if scale_fit < 1.0 {
                    csx = (csx * scale_fit).max(min_sz);
                    csy = (csy * scale_fit).max(min_sz);
                }
                let half_bw = 0.5 * (csx * ac + csy * as_);
                let half_bh = 0.5 * (csx * as_ + csy * ac);
                let lx = tile[0] as f64 + half_bw + 1.0;
                let rx = (tile[2] as f64 - half_bw - 1.0).max(lx);
                let ty = tile[1] as f64 + half_bh + 1.0;
                let by = (tile[3] as f64 - half_bh - 1.0).max(ty);
                (cx.clamp(lx, rx), cy.clamp(ty, by), csx, csy)
            };
        let mut specs: Vec<OptSpec> = Vec::new();
        for k in locked_prefix..active_end {
            if layers[k].meta.locked {
                continue;
            }
            let role = layers[k].meta.role.as_str();
            let is_glaze = layers[k].meta.is_glaze;
            let is_roi_hi = role == "roi_highlight";
            let is_roi_carve = matches!(
                role,
                "roi_eyelash"
                    | "roi_eyelash_carve"
                    | "roi_lower_lash"
                    | "roi_lower_lash_carve"
                    | "roi_mouth"
                    | "roi_mouth_carve"
            );
            let is_roi_core = matches!(
                role,
                "roi_pupil" | "roi_iris" | "roi_iris_crescent" | "roi_sclera" | "roi_blush"
            );
            let is_arc_or_carve_ellipse = matches!(
                role,
                "paired_carve_ellipse" | "smooth_arc_crescent" | "l0_arc_crescent"
            );
            let lock_color = is_glaze
                || is_roi_hi
                || is_roi_carve
                || is_roi_core
                || is_arc_or_carve_ellipse
                || role == "smooth_concentric_outline"
                || role == "paired_carve";
            let aspect_guard = if is_roi_hi {
                Some((0.76, 1.32))
            } else if role == "roi_pupil" {
                Some((0.62, 1.62))
            } else {
                None
            };
            let lock_ellipse =
                is_roi_hi || is_roi_core || is_roi_carve || is_arc_or_carve_ellipse;
            let (ocx, ocy) = layers[k].sticker.center();
            let geom_guard = if is_roi_hi {
                Some(([ocx, ocy], 2.5, 16.0, 16.0))
            } else if is_roi_carve {
                Some((
                    [ocx, ocy],
                    2.0,
                    (layers[k].sticker.size_x * 1.15).max(10.0),
                    (layers[k].sticker.size_y * 1.15).max(10.0),
                ))
            } else if is_arc_or_carve_ellipse {
                Some((
                    [ocx, ocy],
                    3.0,
                    (layers[k].sticker.size_x * 1.14).max(10.0),
                    (layers[k].sticker.size_y * 1.14).max(10.0),
                ))
            } else {
                None
            };

            let s = &layers[k].sticker;
            let rad_opt = 0.5 * s.size_x.hypot(s.size_y) * self.scale + pad_px + 4.0;
            let cx_opt = ocx * self.scale;
            let cy_opt = ocy * self.scale;
            let tx0 = (cx_opt - rad_opt).floor().max(0.0) as u32;
            let ty0 = (cy_opt - rad_opt).floor().max(0.0) as u32;
            let tx1 = (cx_opt + rad_opt).ceil().min(self.w as f64) as u32;
            let ty1 = (cy_opt + rad_opt).ceil().min(self.h as f64) as u32;
            if tx1 <= tx0 || ty1 <= ty0 {
                continue;
            }
            let tile = [tx0, ty0, tx1, ty1];
            let tile_pix = (tx1 - tx0) as usize * (ty1 - ty0) as usize;
            let is_tiny_cpu = s.area() < 256.0;
            let is_huge_inline = !is_tiny_cpu && tile_pix > 160_000;
            specs.push(OptSpec {
                layer_idx: k,
                tile,
                lock_color,
                aspect_guard,
                lock_ellipse,
                geom_guard,
                is_tiny_cpu,
                is_huge_inline,
            });
        }

        if specs.is_empty() {
            return contribs;
        }

        // 1. 一次前向/后向扫描提取上下文：
        //    - `< 256 px²` 微小 ROI 与 `> 160k px` 超大图层在扫描期即刻就地优化；
        //    - 中小主干图层按局部 tile 缓存 `(under_tile, over_tile)` 供图着色分批锁步 GPU Adam。
        struct TileCtx {
            tile: [u32; 4],
            under: Vec<[f32; 4]>,
            over: Vec<[f32; 4]>,
        }
        let mut spec_idx_by_layer = vec![usize::MAX; n];
        for (si, sp) in specs.iter().enumerate() {
            spec_idx_by_layer[sp.layer_idx] = si;
        }
        let mut saved_ctxs: Vec<Option<TileCtx>> = (0..specs.len()).map(|_| None).collect();

        let extract_tile = |buf: &[[f32; 4]], tile: [u32; 4]| -> Vec<[f32; 4]> {
            let tw = (tile[2] - tile[0]) as usize;
            let th = (tile[3] - tile[1]) as usize;
            let mut out = Vec::with_capacity(tw * th);
            for y in tile[1] as usize..tile[3] as usize {
                let row = y * self.w + tile[0] as usize;
                out.extend_from_slice(&buf[row..row + tw]);
            }
            out
        };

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

        // 连续 Adam 单步更新辅助（维护 f64 影子参数）
        let run_adam_on_slice = |s_orig: &Sticker,
                                 tile: [u32; 4],
                                 under_full: &[[f32; 4]],
                                 over_full: &[[f32; 4]],
                                 sp_spec: &OptSpec,
                                 use_gpu: bool,
                                 steps: usize| -> Sticker {
            let mut cx = s_orig.center().0 * self.scale;
            let mut cy = s_orig.center().1 * self.scale;
            let mut sx = s_orig.size_x * self.scale;
            let mut sy = s_orig.size_y * self.scale;
            let mut rot_deg = s_orig.rotation as f64;
            let min_opt_sz = MIN_SIZE * self.scale;

            let mut m = [0.0f64; 5];
            let mut v = [0.0f64; 5];
            let beta1 = 0.9f64;
            let beta2 = 0.999f64;
            let eps_adam = 1e-8f64;
            let mut prev_loss = f64::MAX;

            if use_gpu {
                if let Some(sess) = gpu_sess {
                    acc.upload_layer_context(sess, tile, under_full, over_full);
                }
            }

            for step in 0..steps {
                let aa_eps = if step * 2 < steps { eps_start } else { eps_end };
                let rad_r = rot_deg.to_radians();
                let ci = paster_id_to_index(s_orig.paster_id).unwrap_or(17);
                let cand = GpuCandidate {
                    cx: cx as f32,
                    cy: cy as f32,
                    sx: sx as f32,
                    sy: sy as f32,
                    cos_r: rad_r.cos() as f32,
                    sin_r: rad_r.sin() as f32,
                    shape_idx: zx_core::palette::shape_id_to_index(s_orig.shape_id).unwrap_or(0) as u32,
                    alpha: (s_orig.transparency.clamp(1, 100) as f32) * 0.01,
                    pr: self.pal_p[ci][0],
                    pg: self.pal_p[ci][1],
                    pb: self.pal_p[ci][2],
                    _pad: 0.0,
                };
                let g: SdfGradResult = acc.eval_batch_sdf_gradients(
                    if use_gpu { gpu_sess } else { None },
                    self.w as u32,
                    self.h as u32,
                    tile,
                    &[cand],
                    &self.target,
                    under_full,
                    over_full,
                    &self.weight,
                    self.transparent_mode,
                    aa_eps,
                    use_gpu,
                )[0];

                let pen_g = self.compute_corner_mout_penalty_grad(
                    s_orig.shape_id,
                    s_orig.paster_id,
                    cx,
                    cy,
                    sx,
                    sy,
                    rot_deg,
                );
                let grads = [
                    g.d_cx as f64 + pen_g[0],
                    g.d_cy as f64 + pen_g[1],
                    g.d_sx as f64 + pen_g[2],
                    g.d_sy as f64 + pen_g[3],
                    g.d_rot as f64 + pen_g[4],
                ];

                let decay = if step * 2 < steps { 1.0 } else { 0.65 };
                let lrs = [
                    1.15 * lr_scale * decay,
                    1.15 * lr_scale * decay,
                    1.25 * lr_scale * decay,
                    1.25 * lr_scale * decay,
                    2.20 * lr_scale * decay,
                ];
                let t_step = (step + 1) as i32;
                let b1_corr = 1.0 - beta1.powi(t_step);
                let b2_corr = 1.0 - beta2.powi(t_step);
                let mut deltas = [0.0f64; 5];
                for i in 0..5 {
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grads[i];
                    v[i] = beta2 * v[i] + (1.0 - beta2) * grads[i] * grads[i];
                    let m_hat = m[i] / b1_corr;
                    let v_hat = v[i] / b2_corr;
                    deltas[i] = lrs[i] * m_hat / (v_hat.sqrt() + eps_adam);
                }

                let nrot = rot_deg - deltas[4];
                let (next_cx, next_cy, mut next_sx, mut next_sy) = clamp_geom_to_tile(
                    cx - deltas[0],
                    cy - deltas[1],
                    sx - deltas[2],
                    sy - deltas[3],
                    nrot,
                    tile,
                    min_opt_sz,
                );
                let next_rot = nrot;

                if let Some((amin, amax)) = sp_spec.aspect_guard {
                    let asp = next_sx / next_sy.max(1.0);
                    if asp < amin {
                        next_sx = (next_sy * amin).max(min_opt_sz);
                    } else if asp > amax {
                        next_sy = (next_sx / amax).max(min_opt_sz);
                    }
                    if amax <= 1.35 {
                        next_sx = next_sx.min(18.0 * self.scale);
                        next_sy = next_sy.min(18.0 * self.scale);
                    }
                }
                let (next_cx, next_cy, next_sx, next_sy) =
                    clamp_geom_to_tile(next_cx, next_cy, next_sx, next_sy, next_rot, tile, min_opt_sz);
                let mut ok_geom = true;
                if let Some(([ox, oy], max_drift, max_sx, max_sy)) = sp_spec.geom_guard {
                    if (next_cx / self.scale - ox).hypot(next_cy / self.scale - oy) > max_drift
                        || next_sx / self.scale > max_sx
                        || next_sy / self.scale > max_sy
                    {
                        ok_geom = false;
                    }
                }
                let max_step = deltas[0].abs().max(deltas[1].abs()).max(deltas[2].abs()).max(deltas[3].abs());
                if ok_geom {
                    cx = next_cx;
                    cy = next_cy;
                    sx = next_sx;
                    sy = next_sy;
                    rot_deg = next_rot;
                }
                let cur_loss = g.loss as f64;
                let rel_loss = (prev_loss - cur_loss).abs() / prev_loss.abs().max(1.0);
                prev_loss = cur_loss;
                if step >= 3 && rel_loss < 1e-4 && max_step < 0.05 {
                    break;
                }
            }

            let inv_s = 1.0 / self.scale;
            let mut out_s = Sticker::new_centered(
                if sp_spec.lock_ellipse { SHAPE_ELLIPSE } else { s_orig.shape_id },
                s_orig.paster_id,
                cx * inv_s,
                cy * inv_s,
                (sx * inv_s).max(MIN_SIZE),
                (sy * inv_s).max(MIN_SIZE),
                (rot_deg.round() as i32).rem_euclid(360),
                s_orig.transparency,
            );
            clamp_sticker(&mut out_s);
            out_s
        };

        for bi in (0..n_blocks).rev() {
            let b_start = locked_prefix + bi * CKPT;
            let b_end = active_end.min(b_start + CKPT);
            let mut under = ckpts[bi].clone();
            for k in b_start..b_end {
                self.blend_forward_save(&mut under, &layers[k].sticker, &mut undos[k - b_start]);
            }
            for k in (b_start..b_end).rev() {
                self.restore_undo(&mut under, &undos[k - b_start]);
                let si = spec_idx_by_layer[k];
                if si != usize::MAX {
                    let sp = &specs[si];
                    if sp.is_tiny_cpu || (sp.is_huge_inline && gpu_sess.is_none()) {
                        let cand_s = run_adam_on_slice(
                            &layers[k].sticker,
                            sp.tile,
                            &under,
                            &over_trans,
                            sp,
                            false,
                            adam_steps.min(10),
                        );
                        let (g0, _, _) = self.eval_middle_fixed(
                            &under,
                            &over_trans,
                            &layers[k].sticker,
                            &mut spans,
                        );
                        let (g1, _, _) =
                            self.eval_middle_fixed(&under, &over_trans, &cand_s, &mut spans);
                        if g1 > g0 && self.shape_allowed(&cand_s) {
                            layers[k].sticker = cand_s;
                            contribs[k] = g1;
                        } else {
                            contribs[k] = g0;
                        }
                    } else if sp.is_huge_inline {
                        let huge_steps = adam_steps.min(if total_rounds >= 3 { 6 } else { 4 });
                        let cand_s = run_adam_on_slice(
                            &layers[k].sticker,
                            sp.tile,
                            &under,
                            &over_trans,
                            sp,
                            true,
                            huge_steps,
                        );
                        let (g0, _, _) = self.eval_middle_fixed(
                            &under,
                            &over_trans,
                            &layers[k].sticker,
                            &mut spans,
                        );
                        let (g1, _, _) =
                            self.eval_middle_fixed(&under, &over_trans, &cand_s, &mut spans);
                        if g1 > g0 && self.shape_allowed(&cand_s) {
                            layers[k].sticker = cand_s;
                            contribs[k] = g1;
                        } else {
                            contribs[k] = g0;
                        }
                    } else {
                        saved_ctxs[si] = Some(TileCtx {
                            tile: sp.tile,
                            under: extract_tile(&under, sp.tile),
                            over: extract_tile(&over_trans, sp.tile),
                        });
                    }
                }
                self.blend_backward(&mut over_trans, &layers[k].sticker, &mut spans);
            }
        }

        // 2. 互斥包围盒图着色分批（8..24 张互不重叠贴纸）锁步 GPU Adam 联合精修
        let mut batch_pool: Vec<usize> = (0..specs.len())
            .filter(|&si| saved_ctxs[si].is_some())
            .collect();
        // 按空间栅格排序使相邻不重叠图层紧凑聚集，最小化 union_tile 空洞
        batch_pool.sort_by_key(|&si| {
            let t = specs[si].tile;
            let cx = (t[0] + t[2]) / 2;
            let cy = (t[1] + t[3]) / 2;
            (cy / 128, cx / 128, cy, cx)
        });

        let mut assigned = vec![false; specs.len()];
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let intersects = |a: [u32; 4], b: [u32; 4]| -> bool {
            a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
        };
        let union_of = |a: [u32; 4], b: [u32; 4]| -> [u32; 4] {
            [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
        };

        for idx_pos in 0..batch_pool.len() {
            let seed_si = batch_pool[idx_pos];
            if assigned[seed_si] {
                continue;
            }
            assigned[seed_si] = true;
            let mut batch = vec![seed_si];
            let mut u_tile = specs[seed_si].tile;

            for &cand_si in &batch_pool[(idx_pos + 1)..] {
                if assigned[cand_si] || batch.len() >= 24 {
                    continue;
                }
                let ct = specs[cand_si].tile;
                if batch.iter().any(|&b_si| intersects(specs[b_si].tile, ct)) {
                    continue;
                }
                let next_u = union_of(u_tile, ct);
                let next_area = (next_u[2] - next_u[0]) as usize * (next_u[3] - next_u[1]) as usize;
                let area_lim = if batch.len() < 8 { 512 * 512 } else { 384 * 384 };
                if next_area > area_lim {
                    continue;
                }
                assigned[cand_si] = true;
                batch.push(cand_si);
                u_tile = next_u;
            }
            batches.push(batch);
        }

        let mut batch_under = vec![[0.0f32; 4]; npix];
        let mut batch_over = vec![[0.0f32; 4]; npix];

        for batch in batches {
            let mut union_tile = [self.w as u32, self.h as u32, 0u32, 0u32];
            for &si in &batch {
                let ctx = saved_ctxs[si].as_ref().unwrap();
                union_tile[0] = union_tile[0].min(ctx.tile[0]);
                union_tile[1] = union_tile[1].min(ctx.tile[1]);
                union_tile[2] = union_tile[2].max(ctx.tile[2]);
                union_tile[3] = union_tile[3].max(ctx.tile[3]);
            }
            // 每批启动前清零 union_tile 区域底衬/顶遮挡缓冲，彻底杜绝跨批脏缓冲污染！
            let uw = (union_tile[2].saturating_sub(union_tile[0])) as usize;
            if uw > 0 {
                for gy in union_tile[1] as usize..union_tile[3] as usize {
                    let off = gy * self.w + union_tile[0] as usize;
                    batch_under[off..off + uw].fill(self.init_px);
                    batch_over[off..off + uw].fill([0.0f32, 0.0, 0.0, 1.0]);
                }
            }
            for &si in &batch {
                let ctx = saved_ctxs[si].as_ref().unwrap();
                let tw = (ctx.tile[2] - ctx.tile[0]) as usize;
                let th = (ctx.tile[3] - ctx.tile[1]) as usize;
                for ly in 0..th {
                    let gy = ctx.tile[1] as usize + ly;
                    let dst_off = gy * self.w + ctx.tile[0] as usize;
                    let src_off = ly * tw;
                    batch_under[dst_off..dst_off + tw]
                        .copy_from_slice(&ctx.under[src_off..src_off + tw]);
                    batch_over[dst_off..dst_off + tw]
                        .copy_from_slice(&ctx.over[src_off..src_off + tw]);
                }
            }

            if let Some(sess) = gpu_sess {
                acc.upload_layer_context(sess, union_tile, &batch_under, &batch_over);
            }

            let m_len = batch.len();
            let mut shadow: Vec<[f64; 5]> = Vec::with_capacity(m_len);
            let mut m_adam = vec![[0.0f64; 5]; m_len];
            let mut v_adam = vec![[0.0f64; 5]; m_len];
            let mut prev_loss = vec![f64::MAX; m_len];
            let mut done_flag = vec![false; m_len];

            for &si in &batch {
                let s = &layers[specs[si].layer_idx].sticker;
                let (cx, cy) = s.center();
                shadow.push([
                    cx * self.scale,
                    cy * self.scale,
                    s.size_x * self.scale,
                    s.size_y * self.scale,
                    s.rotation as f64,
                ]);
            }

            let min_opt_sz = MIN_SIZE * self.scale;
            for step in 0..adam_steps {
                let aa_eps = if step * 2 < adam_steps { eps_start } else { eps_end };
                let grads: Vec<SdfGradResult> = if gpu_sess.is_some() {
                    let cands: Vec<GpuCandidate> = batch
                        .iter()
                        .enumerate()
                        .map(|(bi, &si)| {
                            let s = &layers[specs[si].layer_idx].sticker;
                            let p = shadow[bi];
                            let rad = p[4].to_radians();
                            let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
                            GpuCandidate {
                                cx: p[0] as f32,
                                cy: p[1] as f32,
                                sx: p[2] as f32,
                                sy: p[3] as f32,
                                cos_r: rad.cos() as f32,
                                sin_r: rad.sin() as f32,
                                shape_idx: zx_core::palette::shape_id_to_index(s.shape_id)
                                    .unwrap_or(0) as u32,
                                alpha: (s.transparency.clamp(1, 100) as f32) * 0.01,
                                pr: self.pal_p[ci][0],
                                pg: self.pal_p[ci][1],
                                pb: self.pal_p[ci][2],
                                _pad: 0.0,
                            }
                        })
                        .collect();
                    acc.eval_batch_sdf_gradients(
                        gpu_sess,
                        self.w as u32,
                        self.h as u32,
                        union_tile,
                        &cands,
                        &self.target,
                        &batch_under,
                        &batch_over,
                        &self.weight,
                        self.transparent_mode,
                        aa_eps,
                        true,
                    )
                } else {
                    // `--cpu-only`：逐张紧致 tile_k Rayon 并行计算，100% 数值等价且无空扫
                    (0..m_len)
                        .into_par_iter()
                        .map(|bi| {
                            if done_flag[bi] {
                                return SdfGradResult::default();
                            }
                            let si = batch[bi];
                            let s = &layers[specs[si].layer_idx].sticker;
                            let p = shadow[bi];
                            let rad = p[4].to_radians();
                            let ci = paster_id_to_index(s.paster_id).unwrap_or(17);
                            let cand = GpuCandidate {
                                cx: p[0] as f32,
                                cy: p[1] as f32,
                                sx: p[2] as f32,
                                sy: p[3] as f32,
                                cos_r: rad.cos() as f32,
                                sin_r: rad.sin() as f32,
                                shape_idx: zx_core::palette::shape_id_to_index(s.shape_id)
                                    .unwrap_or(0) as u32,
                                alpha: (s.transparency.clamp(1, 100) as f32) * 0.01,
                                pr: self.pal_p[ci][0],
                                pg: self.pal_p[ci][1],
                                pb: self.pal_p[ci][2],
                                _pad: 0.0,
                            };
                            acc.eval_batch_sdf_gradients(
                                None,
                                self.w as u32,
                                self.h as u32,
                                specs[si].tile,
                                &[cand],
                                &self.target,
                                &batch_under,
                                &batch_over,
                                &self.weight,
                                self.transparent_mode,
                                aa_eps,
                                false,
                            )[0]
                        })
                        .collect()
                };

                let beta1 = 0.9f64;
                let beta2 = 0.999f64;
                let eps_adam = 1e-8f64;
                let t_step = (step + 1) as i32;
                let b1_corr = 1.0 - beta1.powi(t_step);
                let b2_corr = 1.0 - beta2.powi(t_step);
                let decay = if step * 2 < adam_steps { 1.0 } else { 0.65 };
                let lrs = [
                    1.15 * lr_scale * decay,
                    1.15 * lr_scale * decay,
                    1.25 * lr_scale * decay,
                    1.25 * lr_scale * decay,
                    2.20 * lr_scale * decay,
                ];

                let mut active_cnt = 0usize;
                for bi in 0..m_len {
                    if done_flag[bi] {
                        continue;
                    }
                    let si = batch[bi];
                    let sp = &specs[si];
                    let s_orig = &layers[sp.layer_idx].sticker;
                    let g = grads[bi];
                    let pen_g = self.compute_corner_mout_penalty_grad(
                        s_orig.shape_id,
                        s_orig.paster_id,
                        shadow[bi][0],
                        shadow[bi][1],
                        shadow[bi][2],
                        shadow[bi][3],
                        shadow[bi][4],
                    );
                    let gv = [
                        g.d_cx as f64 + pen_g[0],
                        g.d_cy as f64 + pen_g[1],
                        g.d_sx as f64 + pen_g[2],
                        g.d_sy as f64 + pen_g[3],
                        g.d_rot as f64 + pen_g[4],
                    ];
                    let mut deltas = [0.0f64; 5];
                    for d_i in 0..5 {
                        m_adam[bi][d_i] = beta1 * m_adam[bi][d_i] + (1.0 - beta1) * gv[d_i];
                        v_adam[bi][d_i] =
                            beta2 * v_adam[bi][d_i] + (1.0 - beta2) * gv[d_i] * gv[d_i];
                        let m_hat = m_adam[bi][d_i] / b1_corr;
                        let v_hat = v_adam[bi][d_i] / b2_corr;
                        deltas[d_i] = lrs[d_i] * m_hat / (v_hat.sqrt() + eps_adam);
                    }
                    let nrot = shadow[bi][4] - deltas[4];
                    let (ncx, ncy, mut nsx, mut nsy) = clamp_geom_to_tile(
                        shadow[bi][0] - deltas[0],
                        shadow[bi][1] - deltas[1],
                        shadow[bi][2] - deltas[2],
                        shadow[bi][3] - deltas[3],
                        nrot,
                        sp.tile,
                        min_opt_sz,
                    );

                    if let Some((amin, amax)) = sp.aspect_guard {
                        let asp = nsx / nsy.max(1.0);
                        if asp < amin {
                            nsx = (nsy * amin).max(min_opt_sz);
                        } else if asp > amax {
                            nsy = (nsx / amax).max(min_opt_sz);
                        }
                        if amax <= 1.35 {
                            nsx = nsx.min(18.0 * self.scale);
                            nsy = nsy.min(18.0 * self.scale);
                        }
                    }
                    let (ncx, ncy, nsx, nsy) =
                        clamp_geom_to_tile(ncx, ncy, nsx, nsy, nrot, sp.tile, min_opt_sz);
                    let mut ok_geom = true;
                    if let Some(([ox, oy], max_drift, max_sx, max_sy)) = sp.geom_guard {
                        if (ncx / self.scale - ox).hypot(ncy / self.scale - oy) > max_drift
                            || nsx / self.scale > max_sx
                            || nsy / self.scale > max_sy
                        {
                            ok_geom = false;
                        }
                    }
                    let max_step = deltas[0]
                        .abs()
                        .max(deltas[1].abs())
                        .max(deltas[2].abs())
                        .max(deltas[3].abs());
                    if ok_geom {
                        shadow[bi] = [ncx, ncy, nsx, nsy, nrot];
                    }
                    let cur_loss = g.loss as f64;
                    let rel_loss = (prev_loss[bi] - cur_loss).abs() / prev_loss[bi].abs().max(1.0);
                    prev_loss[bi] = cur_loss;
                    if step >= 4 && rel_loss < 1e-4 && max_step < 0.05 {
                        done_flag[bi] = true;
                    } else {
                        active_cnt += 1;
                    }
                }
                if active_cnt == 0 {
                    break;
                }
            }

            // 投影回 1280×960 整数坐标并做单调收益校对（非锁色层顺便校对最优纯实色）
            let inv_s = 1.0 / self.scale;
            for (bi, &si) in batch.iter().enumerate() {
                let sp = &specs[si];
                let k = sp.layer_idx;
                let s_orig = layers[k].sticker.clone();
                let p = shadow[bi];
                let (fcx, fcy, fsx, fsy) =
                    clamp_geom_to_tile(p[0], p[1], p[2], p[3], p[4], sp.tile, min_opt_sz);
                let mut cand_s = Sticker::new_centered(
                    if sp.lock_ellipse { SHAPE_ELLIPSE } else { s_orig.shape_id },
                    s_orig.paster_id,
                    fcx * inv_s,
                    fcy * inv_s,
                    (fsx * inv_s).max(MIN_SIZE),
                    (fsy * inv_s).max(MIN_SIZE),
                    (p[4].round() as i32).rem_euclid(360),
                    s_orig.transparency,
                );
                clamp_sticker(&mut cand_s);

                let (g0, _, _) =
                    self.eval_middle_fixed(&batch_under, &batch_over, &s_orig, &mut spans);
                let (mut g1, _, _) =
                    self.eval_middle_fixed(&batch_under, &batch_over, &cand_s, &mut spans);
                if !sp.lock_color && self.shape_allowed(&cand_s) {
                    let (ccx, ccy) = cand_s.center();
                    let a_idx = self.palette_indices_for_point(ccx, ccy);
                    let local_mask =
                        self.local_cel_palette_mask(ccx, ccy, cand_s.size_x, cand_s.size_y, 12.0);
                    let orig_ci = paster_id_to_index(s_orig.paster_id);
                    let mut filtered_idx: Vec<usize> = a_idx
                        .iter()
                        .copied()
                        .filter(|&ci| local_mask[ci] || orig_ci == Some(ci))
                        .collect();
                    if filtered_idx.is_empty() {
                        if let Some(oci) = orig_ci {
                            filtered_idx.push(oci);
                        }
                    }
                    if !filtered_idx.is_empty() {
                        self.scan_spans(&cand_s, &mut spans);
                        let (g_sol, pid_sol) = self.eval_middle_solid(
                            &batch_under,
                            &batch_over,
                            &spans,
                            &filtered_idx,
                            None,
                        );
                        if g_sol > g1 {
                            g1 = g_sol;
                            cand_s.paster_id = pid_sol;
                            cand_s.transparency = 100;
                        }
                    }
                }
                let ang = self.angularity_at(cand_s.center().0, cand_s.center().1);
                let w_g0 = if g0 > 0.0 {
                    g0 * shape_angularity_weight(s_orig.shape_id, ang, self.solver_mode)
                        * self.corner_protrusion_multiplier(&s_orig)
                } else {
                    g0
                };
                let w_g1 = if g1 > 0.0 {
                    g1 * shape_angularity_weight(cand_s.shape_id, ang, self.solver_mode)
                        * self.corner_protrusion_multiplier(&cand_s)
                } else {
                    g1
                };
                if w_g1 > w_g0 && self.shape_allowed(&cand_s) {
                    layers[k].sticker = cand_s;
                    contribs[k] = g1;
                } else {
                    contribs[k] = g0;
                }
            }
        }

        if z_window > 0 {
            self.optimize_z_order(layers, locked_prefix, locked_suffix, z_window);
        }
        contribs
    }

    /// 区域引导残差分裂（Region-Guided Residual Splitting）：
    /// 统计当前渲染高误差连通残差域，按加权残差能量由高到低提取主色并构建 `TriMask`，
    /// 调用 `fit_g1_ellipse_chain` / `fit_angular_polygon_chain` 拟合对齐轮廓贴片并在最佳 Z 深度插入，
    /// 全面替代盲目随机散点涂抹！
    #[allow(clippy::too_many_arguments)]
    fn region_guided_residual_split(
        &self,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total: usize,
        roi: [u32; 4],
        max_insert: usize,
        is_carve: bool,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> usize {
        let n = layers.len();
        if n >= max_total || max_insert == 0 {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        let protect_detail = !self.is_detail_roi_box(roi);
        let mut widget_floor = if protect_detail {
            Self::first_facial_widget_idx(layers, locked_prefix, active_end)
        } else {
            active_end
        };
        let npix = self.w * self.h;

        // 为每个语义 Z 层级 (0..=4) 预备不越层插入深度（严禁 Background/BackHair/Outfit/FaceBase 压到 FrontHair/Eyes 之上）
        let mut tier_end = [widget_floor; 5];
        for t in 0u8..=4u8 {
            let cap_t = (locked_prefix..widget_floor)
                .find(|&k| Self::layer_z_tier(&layers[k]) > t)
                .unwrap_or(widget_floor);
            tier_end[t as usize] = cap_t;
        }
        let mut depths: Vec<usize> = Vec::new();
        for t in 0..=4 {
            let te = tier_end[t];
            depths.push(te);
            for off in [4usize, 14, 32] {
                if te > locked_prefix + off + 1 {
                    depths.push(te - off);
                }
            }
        }
        depths.push(locked_prefix);
        depths.sort_unstable();
        depths.dedup();

        let mut unders = vec![Vec::new(); depths.len()];
        let mut overs = vec![Vec::new(); depths.len()];
        let mut spans = Vec::with_capacity(512);
        let mut fwd = vec![self.init_px; npix];
        for k in 0..=n {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k {
                    unders[di] = fwd.clone();
                }
            }
            if k < n {
                self.blend_forward(&mut fwd, &layers[k].sticker, &mut spans);
            }
        }
        let mut bover = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (0..=n).rev() {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k {
                    overs[di] = bover.clone();
                }
            }
            if k > 0 {
                self.blend_backward(&mut bover, &layers[k - 1].sticker, &mut spans);
            }
        }

        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rw = ix1 - ix0;
        let rh = iy1 - iy0;
        if rw < 4 || rh < 4 {
            return 0;
        }

        let inv_cr2 = 1.0 / (CR * CR);
        let inv_cg2 = 1.0 / (CG * CG);
        let inv_cb2 = 1.0 / (CB * CB);
        let mut hot = vec![false; rw * rh];
        let mut err_energy = vec![0.0f64; rw * rh];

        for ry in 0..rh {
            let y = iy0 + ry;
            let row = y * self.w;
            for rx in 0..rw {
                let x = ix0 + rx;
                let gi = row + x;
                let dr = self.target[gi][0] - fwd[gi][0];
                let dg = self.target[gi][1] - fwd[gi][1];
                let db = self.target[gi][2] - fwd[gi][2];
                let dq = self.target[gi][3] - fwd[gi][3];
                let raw_c2 = dr * dr * inv_cr2 + dg * dg * inv_cg2 + db * db * inv_cb2;
                let w_err = (self.weight[gi] as f64) * ((dr * dr + dg * dg + db * db + dq * dq) as f64);
                if raw_c2 > 380.0 || (self.transparent_mode && dq.abs() > 42.0) {
                    hot[ry * rw + rx] = true;
                    err_energy[ry * rw + rx] = w_err;
                }
            }
        }

        let min_comp_px = ((18.0 * self.scale * self.scale).round() as usize).max(6);
        let mut vis = vec![false; rw * rh];
        let mut q = VecDeque::new();
        struct ResComp {
            energy: f64,
            bbox_opt: [usize; 4],
            pts: Vec<usize>,
            cx: f64,
            cy: f64,
        }
        let mut comps: Vec<ResComp> = Vec::new();
        for i in 0..(rw * rh) {
            if !hot[i] || vis[i] {
                continue;
            }
            vis[i] = true;
            q.push_back(i);
            let mut pts = Vec::new();
            let mut e_sum = 0.0f64;
            let (mut x0, mut y0, mut x1, mut y1) = (rw, rh, 0usize, 0usize);
            let (mut sx, mut sy) = (0.0f64, 0.0f64);
            while let Some(c) = q.pop_front() {
                pts.push(c);
                e_sum += err_energy[c];
                let rx = c % rw;
                let ry = c / rw;
                x0 = x0.min(rx);
                y0 = y0.min(ry);
                x1 = x1.max(rx + 1);
                y1 = y1.max(ry + 1);
                sx += (ix0 + rx) as f64;
                sy += (iy0 + ry) as f64;
                for nb in [
                    if rx > 0 { Some(c - 1) } else { None },
                    if rx + 1 < rw { Some(c + 1) } else { None },
                    if ry > 0 { Some(c - rw) } else { None },
                    if ry + 1 < rh { Some(c + rw) } else { None },
                ]
                .into_iter()
                .flatten()
                {
                    if hot[nb] && !vis[nb] {
                        vis[nb] = true;
                        q.push_back(nb);
                    }
                }
            }
            if pts.len() >= min_comp_px {
                let cnt = pts.len() as f64;
                comps.push(ResComp {
                    energy: e_sum,
                    bbox_opt: [ix0 + x0, iy0 + y0, ix0 + x1, iy0 + y1],
                    pts,
                    cx: (sx / cnt) / self.scale,
                    cy: (sy / cnt) / self.scale,
                });
            }
        }

        if comps.is_empty() {
            return 0;
        }
        comps.sort_by(|a, b| b.energy.total_cmp(&a.energy));

        let hi_protect_pts: Vec<(f64, f64)> = layers
            .iter()
            .filter(|l| matches!(l.meta.role.as_str(), "roi_highlight" | "roi_mouth" | "roi_mouth_carve"))
            .map(|l| l.sticker.center())
            .collect();

        let mut inserted = 0usize;
        let mut occupied_boxes: Vec<[usize; 4]> = Vec::new();
        let inv_s = 1.0 / self.scale;

        for comp in comps.into_iter().take(max_insert * 3) {
            if inserted >= max_insert || layers.len() >= max_total {
                break;
            }
            if hi_protect_pts
                .iter()
                .any(|&(hx, hy)| (comp.cx - hx).hypot(comp.cy - hy) < 10.0)
            {
                continue;
            }
            let [bx0, by0, bx1, by1] = comp.bbox_opt;
            if occupied_boxes
                .iter()
                .any(|b| bx0 < b[2] && bx1 > b[0] && by0 < b[3] && by1 > b[1])
            {
                continue;
            }

            // 统计残差区域在 CelDraft 中的真实语义层级 (z_tier + SemanticGroup) 与主导目标调色盘颜色
            let a_idx = self.palette_indices_for_point(comp.cx, comp.cy);
            let mut votes = [0usize; 20];
            let mut rid_votes: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for &c_idx in &comp.pts {
                let rx = c_idx % rw;
                let ry = c_idx / rw;
                let gi = (iy0 + ry) * self.w + (ix0 + rx);
                let rid = self.label_map[gi];
                if rid >= 0 && (rid as usize) < self.region_z_tiers.len() {
                    *rid_votes.entry(rid as usize).or_insert(0) += 1;
                }
                let t = self.target[gi];
                let best_ci = a_idx
                    .iter()
                    .copied()
                    .min_by(|&a, &b| {
                        let pa = self.pal_p[a];
                        let pb = self.pal_p[b];
                        let da = (t[0] - pa[0]).powi(2) + (t[1] - pa[1]).powi(2) + (t[2] - pa[2]).powi(2);
                        let db = (t[0] - pb[0]).powi(2) + (t[1] - pb[1]).powi(2) + (t[2] - pb[2]).powi(2);
                        da.total_cmp(&db)
                    })
                    .unwrap_or(17);
                votes[best_ci] += 1;
            }
            let dom_ci = votes
                .iter()
                .enumerate()
                .max_by_key(|&(_, v)| *v)
                .map(|(i, _)| i)
                .unwrap_or(17);
            let dom_pid = PALETTE_IDS[dom_ci];
            let dom_p = self.pal_p[dom_ci];
            let dom_rid_opt = rid_votes.into_iter().max_by_key(|&(_, cnt)| cnt).map(|(r, _)| r);
            let (mut comp_z_tier, comp_group) = match dom_rid_opt {
                Some(r) => (
                    self.region_z_tiers[r].min(4),
                    self.region_groups[r],
                ),
                None => (1u8, SemanticGroup::Outfit),
            };
            if protect_detail && comp_z_tier >= 4 {
                comp_z_tier = 3;
            }
            let comp_slot = Self::color_slot_for_group(comp_group);
            let max_allowed_ins = if protect_detail {
                tier_end[comp_z_tier as usize].min(widget_floor)
            } else {
                active_end
            };

            let pad = 4usize;
            let tx0 = bx0.saturating_sub(pad);
            let ty0 = by0.saturating_sub(pad);
            let tx1 = (bx1 + pad).min(self.w);
            let ty1 = (by1 + pad).min(self.h);
            let tw = tx1 - tx0;
            let th = ty1 - ty0;
            let mut tm_data = vec![0u8; tw * th];
            let mut m_in_cnt = 0usize;

            for ly in 0..th {
                let gy = ty0 + ly;
                let row = gy * self.w;
                for lx in 0..tw {
                    let gx = tx0 + lx;
                    let gi = row + gx;
                    let rx = gx.wrapping_sub(ix0);
                    let ry = gy.wrapping_sub(iy0);
                    let is_hot = rx < rw && ry < rh && hot[ry * rw + rx];
                    let t = self.target[gi];
                    let d_dom = (t[0] - dom_p[0]).powi(2) + (t[1] - dom_p[1]).powi(2) + (t[2] - dom_p[2]).powi(2);
                    if is_hot && d_dom <= 950.0 {
                        tm_data[ly * tw + lx] = 1;
                        m_in_cnt += 1;
                    } else if d_dom <= 450.0 {
                        tm_data[ly * tw + lx] = 2;
                    } else {
                        tm_data[ly * tw + lx] = 0;
                    }
                }
            }
            if m_in_cnt < min_comp_px {
                continue;
            }
            let tm = TriMask {
                x0: tx0 as u32,
                y0: ty0 as u32,
                w: tw,
                h: th,
                data: tm_data,
                m_in_count: m_in_cnt,
            };
            let mut uncovered: Vec<bool> = tm.data.iter().map(|&v| v == 1).collect();
            let ang = self.angularity_at(comp.cx, comp.cy);
            let use_angular = is_carve || (ang >= if self.solver_mode == SolverMode::FineCarve { 0.52 } else { 0.68 });
            let mode_use = if use_angular {
                SolverMode::FineCarve
            } else {
                self.solver_mode
            };
            let prims = if use_angular {
                fit_angular_polygon_chain(&tm, &mut uncovered, dom_pid, 1, 4.2, &[], ang, mode_use)
            } else {
                fit_g1_ellipse_chain(&tm, &mut uncovered, dom_pid, 1, 4.2, &[], mode_use)
            };
            let Some(mut cand) = prims.into_iter().next() else {
                continue;
            };
            // 从 OptCanvas 坐标还原至 1280×960 画布坐标
            let (ccx, ccy) = cand.center();
            cand = Sticker::new_centered(
                cand.shape_id,
                dom_pid,
                ccx * inv_s,
                ccy * inv_s,
                (cand.size_x * inv_s).max(MIN_SIZE),
                (cand.size_y * inv_s).max(MIN_SIZE),
                cand.rotation,
                100,
            );
            if !self.shape_allowed(&cand) || (protect_detail && self.crosses_detail_roi(&cand)) {
                continue;
            }

            let mut best_di = None;
            let mut best_g = -1e30f64;
            let mut best_s = cand.clone();
            for di in 0..depths.len() {
                if depths[di] > max_allowed_ins {
                    continue;
                }
                let mut c = cand.clone();
                let g = self.polish_middle_solid_guarded(
                    &unders[di],
                    &overs[di],
                    &mut c,
                    false,
                    true,
                    None,
                    ang < 0.52,
                    None,
                    &mut spans,
                    gpu_ctx,
                );
                if g > best_g
                    && self.shape_allowed(&c)
                    && (!protect_detail || !self.crosses_detail_roi(&c))
                {
                    let (gv, bv, gw, bw) =
                        self.eval_cand_vis_good_bad(&unders[di], &overs[di], &c, &mut spans);
                    if gv > 0 && bv * 100 <= gv * 20 && bw <= gw * 0.25 {
                        best_g = g;
                        best_di = Some(di);
                        best_s = c;
                    }
                }
            }
            let Some(best_di) = best_di else {
                continue;
            };
            if best_g < 9.0e2 * self.scale * self.scale {
                continue;
            }
            best_s.transparency = 100;
            clamp_sticker(&mut best_s);
            let ins_pos = depths[best_di];
            layers.insert(
                ins_pos,
                ArtisanSticker {
                    sticker: best_s,
                    meta: SemanticLayerMeta {
                        id: format!("res_split_{ins_pos}_{inserted}"),
                        name: "区域引导残差分裂".to_string(),
                        group: comp_group,
                        color_slot: comp_slot,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "residual_split".to_string(),
                    },
                },
            );
            occupied_boxes.push([bx0, by0, bx1, by1]);
            inserted += 1;
            // 更新 depths 与 tier_end 下标偏移以兼容后续同轮次插入
            for d in &mut depths {
                if *d >= ins_pos {
                    *d += 1;
                }
            }
            for t_idx in (comp_z_tier as usize)..=4 {
                if tier_end[t_idx] >= ins_pos {
                    tier_end[t_idx] += 1;
                }
            }
            if widget_floor >= ins_pos {
                widget_floor += 1;
            }
        }

        inserted
    }

    /// 大块漏缺检测与平滑完整补全清扫（`macro_block_completeness_sweep`）：
    /// 逐一核对所有 `area >= 600 px` 的主体/背景语义区（排除合法高 Z 遮挡 `M_free`）的颜色匹配覆盖率；
    /// 若覆盖率 `< 88%` 且存在连通面积 `>= 220 px` 的漏缺块，严格在对应 `z_tier` 深度内用平滑椭圆链/直边多边形补全，
    /// 彻底消灭“漏掉的大块色块”且绝不盖住五官或前发。
    #[allow(clippy::too_many_arguments)]
    fn macro_block_completeness_sweep(
        &self,
        draft: &CelDraft,
        depth_plan: &zx_vision::DepthPlan,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total: usize,
        transparent_mode: bool,
        is_carve: bool,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> usize {
        if layers.len() >= max_total {
            return 0;
        }
        let mut active_end = layers.len().saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return 0;
        }

        let mut cur = self.render_all(
            &layers[..active_end]
                .iter()
                .map(|x| x.sticker.clone())
                .collect::<Vec<_>>(),
        );
        let mut inserted = 0usize;
        let min_missing_px = ((220.0 * self.scale * self.scale).round() as usize).max(55);
        let inv_s = 1.0 / self.scale;
        let mut spans = Vec::with_capacity(512);

        let mut cand_regions: Vec<(usize, u8, SemanticGroup, ColorSlot)> = Vec::new();
        for lp in &depth_plan.ordered {
            let rid = lp.region_id;
            if rid >= draft.regions.len() || draft.is_boundary_region(rid) {
                continue;
            }
            let reg = &draft.regions[rid];
            if reg.is_lineart || reg.area < 600 || lp.group == SemanticGroup::Frame {
                continue;
            }
            if lp.z_tier == 0 && (transparent_mode || draft.bg_mode != BgMode::Keep) {
                continue;
            }
            if matches!(lp.group, SemanticGroup::Eyes | SemanticGroup::FaceLineart) {
                continue;
            }
            cand_regions.push((rid, lp.z_tier.min(3), lp.group, reg.slot.clone()));
        }

        for (rid, reg_z, reg_grp, reg_slot) in cand_regions {
            if layers.len() >= max_total {
                break;
            }
            let reg = &draft.regions[rid];
            let tm_full = depth_plan.build_tri_mask_smooth(draft, rid, 4);
            if tm_full.m_in_count < 240 {
                continue;
            }
            let base_ci = draft.recipes[reg.recipe_idx].base_idx;
            let base_pid = PALETTE_IDS[base_ci];
            let base_p = self.pal_p[base_ci];

            let ox0 = ((tm_full.x0 as f64 * self.scale).floor() as usize).min(self.w - 1);
            let oy0 = ((tm_full.y0 as f64 * self.scale).floor() as usize).min(self.h - 1);
            let ox1 = (((tm_full.x0 as usize + tm_full.w) as f64 * self.scale).ceil() as usize)
                .clamp(ox0 + 1, self.w);
            let oy1 = (((tm_full.y0 as usize + tm_full.h) as f64 * self.scale).ceil() as usize)
                .clamp(oy0 + 1, self.h);
            let ow = ox1 - ox0;
            let oh = oy1 - oy0;
            if ow < 4 || oh < 4 {
                continue;
            }

            let mut hot = vec![false; ow * oh];
            let mut matched_mask = vec![false; ow * oh];
            let mut free_mask = vec![false; ow * oh];
            let mut total_in = 0usize;
            let mut matched_in = 0usize;

            for ly in 0..oh {
                let gy = oy0 + ly;
                let fy = ((gy as f64 + 0.5) * inv_s).floor() as usize;
                let ty = fy.saturating_sub(tm_full.y0 as usize).min(tm_full.h - 1);
                let row = gy * self.w;
                for lx in 0..ow {
                    let gx = ox0 + lx;
                    let fx = ((gx as f64 + 0.5) * inv_s).floor() as usize;
                    let tx = fx.saturating_sub(tm_full.x0 as usize).min(tm_full.w - 1);
                    let st = tm_full.data[ty * tm_full.w + tx];
                    let li = ly * ow + lx;
                    if st == 2 {
                        free_mask[li] = true;
                        continue;
                    }
                    if st != 1 {
                        continue;
                    }
                    total_in += 1;
                    let gi = row + gx;
                    let c = cur[gi];
                    let d_base = (c[0] - base_p[0]).powi(2)
                        + (c[1] - base_p[1]).powi(2)
                        + (c[2] - base_p[2]).powi(2);
                    let t = self.target[gi];
                    let d_tgt =
                        (c[0] - t[0]).powi(2) + (c[1] - t[1]).powi(2) + (c[2] - t[2]).powi(2);
                    if d_base <= 900.0 || d_tgt <= 750.0 {
                        matched_in += 1;
                        matched_mask[li] = true;
                    } else {
                        hot[li] = true;
                    }
                }
            }

            if total_in == 0 || matched_in * 100 >= total_in * 88 {
                continue;
            }

            // 查找 >= 220 px 漏缺连通块
            let mut vis = vec![false; ow * oh];
            let mut q = VecDeque::new();
            let mut missing_union = vec![false; ow * oh];
            let mut missing_cnt = 0usize;
            for i in 0..(ow * oh) {
                if !hot[i] || vis[i] {
                    continue;
                }
                vis[i] = true;
                q.push_back(i);
                let mut comp = Vec::new();
                while let Some(c) = q.pop_front() {
                    comp.push(c);
                    let rx = c % ow;
                    let ry = c / ow;
                    for nb in [
                        if rx > 0 { Some(c - 1) } else { None },
                        if rx + 1 < ow { Some(c + 1) } else { None },
                        if ry > 0 { Some(c - ow) } else { None },
                        if ry + 1 < oh { Some(c + ow) } else { None },
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if hot[nb] && !vis[nb] {
                            vis[nb] = true;
                            q.push_back(nb);
                        }
                    }
                }
                if comp.len() >= min_missing_px {
                    missing_cnt += comp.len();
                    for idx in comp {
                        missing_union[idx] = true;
                    }
                }
            }
            if missing_cnt < min_missing_px {
                continue;
            }

            // 严禁把 matched_mask 设为 M_free=2！仅真正在更高 z_tier 的遮挡区 free_mask 允许置 2
            let mut tm_data = vec![0u8; ow * oh];
            for i in 0..(ow * oh) {
                if missing_union[i] {
                    tm_data[i] = 1;
                } else if free_mask[i] {
                    tm_data[i] = 2;
                }
            }
            let mut tm_opt = TriMask {
                x0: ox0 as u32,
                y0: oy0 as u32,
                w: ow,
                h: oh,
                data: tm_data,
                m_in_count: missing_cnt,
            };
            smooth_trimask_morphological_close(&mut tm_opt);
            if tm_opt.m_in_count < min_missing_px / 2 {
                continue;
            }
            let mut uncovered: Vec<bool> = tm_opt.data.iter().map(|&v| v == 1).collect();
            let max_prims = if missing_cnt >= 3_600 { 4 } else { 2 }
                .min(max_total.saturating_sub(layers.len()));
            let use_angular = is_carve
                || (reg.angularity >= if self.solver_mode == SolverMode::FineCarve { 0.52 } else { 0.68 });
            let mode_use = if use_angular {
                SolverMode::FineCarve
            } else {
                self.solver_mode
            };
            let prims = if use_angular {
                fit_angular_polygon_chain(
                    &tm_opt,
                    &mut uncovered,
                    base_pid,
                    max_prims,
                    4.2,
                    &[],
                    reg.angularity,
                    mode_use,
                )
            } else {
                fit_g1_ellipse_chain(
                    &tm_opt,
                    &mut uncovered,
                    base_pid,
                    max_prims,
                    4.2,
                    &[],
                    mode_use,
                )
            };
            if prims.is_empty() {
                continue;
            }

            let widget_floor = Self::first_facial_widget_idx(layers, locked_prefix, active_end);
            // 严格按 reg_z 插入对应语义层末尾，绝不越层插到前发/帽子/五官之上
            let ins_pos = (locked_prefix..widget_floor)
                .find(|&k| Self::layer_z_tier(&layers[k]) > reg_z)
                .unwrap_or(widget_floor);

            let npix = self.w * self.h;
            let mut under_buf = vec![self.init_px; npix];
            for item in &layers[..ins_pos] {
                self.blend_forward(&mut under_buf, &item.sticker, &mut spans);
            }
            let mut over_buf = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
            for k in (ins_pos..layers.len()).rev() {
                self.blend_backward(&mut over_buf, &layers[k].sticker, &mut spans);
            }

            let mut added_reg = 0usize;
            for p in prims {
                if layers.len() >= max_total {
                    break;
                }
                let (pcx, pcy) = p.center();
                let cand_cx = pcx * inv_s;
                let cand_cy = pcy * inv_s;
                let cand_sx = (p.size_x * inv_s).max(MIN_SIZE);
                let cand_sy = (p.size_y * inv_s).max(MIN_SIZE);
                let mut cand = Sticker::new_centered(
                    p.shape_id,
                    base_pid,
                    cand_cx,
                    cand_cy,
                    cand_sx,
                    cand_sy,
                    p.rotation,
                    100,
                );
                clamp_sticker(&mut cand);
                if !self.shape_allowed(&cand) || self.crosses_detail_roi(&cand) {
                    continue;
                }
                let guard = Some(([cand_cx, cand_cy], 5.0, cand_sx * 1.12, cand_sy * 1.12));
                let g = self.polish_middle_solid_guarded(
                    &under_buf,
                    &over_buf,
                    &mut cand,
                    true,
                    true,
                    None,
                    !use_angular,
                    guard,
                    &mut spans,
                    gpu_ctx,
                );
                if g < 1.2e3 * self.scale * self.scale || self.crosses_detail_roi(&cand) {
                    continue;
                }
                let (gv, bv, gw, bw) =
                    self.eval_cand_vis_good_bad(&under_buf, &over_buf, &cand, &mut spans);
                if gv == 0 || bv * 100 > gv * 20 || bw > gw * 0.25 {
                    continue;
                }
                cand.transparency = 100;
                clamp_sticker(&mut cand);
                self.blend_forward(&mut under_buf, &cand, &mut spans);
                layers.insert(
                    ins_pos + added_reg,
                    ArtisanSticker {
                        sticker: cand,
                        meta: SemanticLayerMeta {
                            id: format!("macro_complete_{rid}_{added_reg}"),
                            name: format!("大块语义平滑补全 #{rid}"),
                            group: reg_grp,
                            color_slot: reg_slot.clone(),
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "macro_complete".to_string(),
                        },
                    },
                );
                added_reg += 1;
                inserted += 1;
                active_end += 1;
            }
            if added_reg > 0 {
                cur = self.render_all(
                    &layers[..active_end]
                        .iter()
                        .map(|x| x.sticker.clone())
                        .collect::<Vec<_>>(),
                );
            }
        }

        inserted
    }

    /// 纯实色多尺度增量铺底/补全（支持 `GpuCanvasSession` 10 标量充分统计量批量求解）。
    #[allow(clippy::too_many_arguments)]
    fn add_best_solid_append(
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
        balanced_sampling: bool,
        seed_base: u64,
        meta_group: SemanticGroup,
        meta_slot: ColorSlot,
        meta_label: &str,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> usize {
        if layers.len() >= max_total {
            return 0;
        }
        let protect_detail = !self.is_detail_roi_box(roi);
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
                if self.transparent_mode
                    && self.fg_mask[i] >= 180
                    && cur[i][3] > 0.08 * self.lambda_alpha
                {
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

        let inv_s = 1.0 / self.scale;
        let log_min = min_sz.ln();
        let log_max = max_sz.max(min_sz + 1.0).ln();

        // 1. 先按高误差热点采样种子几何
        let mut seed_stickers: Vec<Sticker> = (0..n_seeds)
            .into_par_iter()
            .map(|idx| {
                let mut rng =
                    Rng64(seed_base ^ ((idx as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    acc += pix_score(row + xx);
                    if acc >= rt {
                        x = xx;
                        break;
                    }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let shapes = self.shapes_for_point(cx, cy);
                let sh = shapes[(rng.next_u64() as usize) % shapes.len()];
                let mut w = (log_min + rng.f64() * (log_max - log_min)).exp();
                let mut h = (log_min + rng.f64() * (log_max - log_min)).exp();
                if rng.f64() < 0.30 {
                    if rng.f64() < 0.5 {
                        h = (min_sz + rng.f64() * 10.0).min(max_sz);
                    } else {
                        w = (min_sz + rng.f64() * 10.0).min(max_sz);
                    }
                }
                let rot = (rng.next_u64() % 360) as i32;
                let mut s = Sticker::new_centered(sh, 364341, cx, cy, w, h, rot, 100);
                clamp_sticker(&mut s);
                s
            })
            .collect();

        let over_all_opaque = vec![[0.0f32, 0.0, 0.0, 1.0]; self.w * self.h];
        let mut cands: Vec<(f64, Sticker)> = if let Some((acc, Some(sess))) = gpu_ctx {
            let evals = self.eval_cands_gpu_stats(
                acc,
                Some(sess),
                cur,
                &over_all_opaque,
                &seed_stickers,
                &self.canonical_indices,
                0.35,
            );
            seed_stickers
                .drain(..)
                .zip(evals.into_iter())
                .map(|(mut s, (mut g, pid))| {
                    let (scx, scy) = s.center();
                    if self.transparent_mode && pid == 364342 {
                        let mut lsp = Vec::with_capacity(256);
                        self.scan_spans(&s, &mut lsp);
                        let mut tot = 0usize;
                        let mut vbg = 0usize;
                        for sp in &lsp {
                            let row = sp.y as usize * self.w;
                            for x in sp.l as usize..sp.r as usize {
                                tot += 1;
                                if self.fg_mask[row + x] == 0 {
                                    vbg += 1;
                                }
                            }
                        }
                        if tot > 0 && vbg * 100 > tot * 20 {
                            let a_idx = self.palette_indices_for_point(scx, scy);
                            let (ng, npid) =
                                self.eval_middle_solid(cur, &over_all_opaque, &lsp, a_idx, None);
                            s.paster_id = npid;
                            s.transparency = 100;
                            let ang = self.angularity_at(scx, scy);
                            let wg = if ng > 0.0 {
                                ng * shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                                    * self.symmetry_multiplier(&s, layers)
                            } else {
                                ng
                            };
                            return (wg, s);
                        }
                    }
                    let ang = self.angularity_at(scx, scy);
                    s.paster_id = pid;
                    s.transparency = 100;
                    if g > 0.0 {
                        g *= shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                            * self.symmetry_multiplier(&s, layers);
                    }
                    (g, s)
                })
                .collect()
        } else {
            seed_stickers
                .into_par_iter()
                .map(|mut s| {
                    let mut lsp = Vec::with_capacity(256);
                    self.scan_spans(&s, &mut lsp);
                    let (scx, scy) = s.center();
                    let a_idx = self.palette_indices_for_point(scx, scy);
                    let (mut g, pid) =
                        self.eval_middle_solid(cur, &over_all_opaque, &lsp, a_idx, None);
                    s.paster_id = pid;
                    s.transparency = 100;
                    if g > 0.0 {
                        let ang = self.angularity_at(scx, scy);
                        g *= shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                            * self.symmetry_multiplier(&s, layers);
                    }
                    (g, s)
                })
                .collect()
        };

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(top_k.min(cands.len()));

        let polished: Vec<(f64, Sticker)> = cands
            .into_par_iter()
            .map(|(mut best_g, mut s)| {
                let mut lsp = Vec::with_capacity(256);
                let eval_one = |c: &mut Sticker, sp_buf: &mut Vec<Span>| -> f64 {
                    clamp_sticker(c);
                    if !self.shape_allowed(c) || (protect_detail && self.crosses_detail_roi(c)) {
                        return -1e30;
                    }
                    self.scan_spans(c, sp_buf);
                    let (ccx, ccy) = c.center();
                    let a_idx = self.palette_indices_for_point(ccx, ccy);
                    let (raw_g, pid) =
                        self.eval_middle_solid(cur, &over_all_opaque, sp_buf, a_idx, None);
                    c.paster_id = pid;
                    c.transparency = 100;
                    if raw_g > 0.0 {
                        let ang = self.angularity_at(ccx, ccy);
                        raw_g
                            * shape_angularity_weight(c.shape_id, ang, self.solver_mode)
                            * self.symmetry_multiplier(c, layers)
                    } else {
                        raw_g
                    }
                };

                for &off in &[90, 180, 270] {
                    let (cx, cy) = s.center();
                    let (nw, nh) = if off == 90 || off == 270 {
                        (s.size_y, s.size_x)
                    } else {
                        (s.size_x, s.size_y)
                    };
                    let mut c = Sticker::new_centered(
                        s.shape_id,
                        s.paster_id,
                        cx,
                        cy,
                        nw,
                        nh,
                        (s.rotation + off) % 360,
                        100,
                    );
                    let g = eval_one(&mut c, &mut lsp);
                    if g > best_g + 1.0 {
                        best_g = g;
                        s = c;
                    }
                }
                for (st, &(d, dr)) in [
                    (24.0f64, 24i32),
                    (12.0, 12),
                    (6.0, 6),
                    (2.8, 3),
                    (1.2, 1),
                    (0.5, 1),
                ]
                .iter()
                .enumerate()
                {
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
                            let mut c = s.clone();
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
                                s.shape_id,
                                s.paster_id,
                                cx,
                                cy,
                                (s.size_x + dw).max(10.0),
                                (s.size_y + dh).max(10.0),
                                s.rotation,
                                100,
                            ));
                        }
                        for &dir in &[-1.0f64, 1.0] {
                            props.push(Sticker::new_centered(
                                s.shape_id,
                                s.paster_id,
                                cx + 0.5 * dir * d * cs,
                                cy + 0.5 * dir * d * sn,
                                (s.size_x + d).max(10.0),
                                s.size_y,
                                s.rotation,
                                100,
                            ));
                            props.push(Sticker::new_centered(
                                s.shape_id,
                                s.paster_id,
                                cx - 0.5 * dir * d * sn,
                                cy + 0.5 * dir * d * cs,
                                s.size_x,
                                (s.size_y + d).max(10.0),
                                s.rotation,
                                100,
                            ));
                        }
                        for &rd in &[dr, -dr] {
                            let mut c = s.clone();
                            c.rotation = (c.rotation + rd).rem_euclid(360);
                            props.push(c);
                        }
                        for mut c in props {
                            let g = eval_one(&mut c, &mut lsp);
                            if g > best_g + 1.0 {
                                best_g = g;
                                s = c;
                                imp = true;
                            }
                        }
                    }
                    if st == 1 || st == 3 {
                        let (cx, cy) = s.center();
                        for &sh in self.shapes_for_point(cx, cy) {
                            if sh == s.shape_id {
                                continue;
                            }
                            let mut c = s.clone();
                            c.shape_id = sh;
                            let g = eval_one(&mut c, &mut lsp);
                            if g > best_g + 1.0 {
                                best_g = g;
                                s = c;
                            }
                        }
                    }
                }
                (best_g, s)
            })
            .collect();

        let Some((best_g, mut best_s)) = polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
        else {
            return 0;
        };
        if best_g < 1.0e4 * self.scale * self.scale || (protect_detail && self.crosses_detail_roi(&best_s)) {
            return 0;
        }

        let safe_ins_pos = if protect_detail {
            insert_pos.min(Self::first_facial_widget_idx(
                layers,
                0,
                insert_pos.min(layers.len()),
            ))
        } else {
            insert_pos
        };
        let mut spans = Vec::with_capacity(256);
        self.scan_spans(&best_s, &mut spans);
        let (bcx, bcy) = best_s.center();
        let a_idx = self.palette_indices_for_point(bcx, bcy);
        let (g_commit, pid_commit) =
            self.eval_middle_solid(cur, &over_all_opaque, &spans, a_idx, None);
        if g_commit < 1.0e4 * self.scale * self.scale || (protect_detail && self.crosses_detail_roi(&best_s)) {
            return 0;
        }
        best_s.paster_id = pid_commit;
        best_s.transparency = 100;
        if protect_detail {
            let (gv, bv, gw, bw) =
                self.eval_cand_vis_good_bad(cur, &over_all_opaque, &best_s, &mut spans);
            if gv == 0 || bv * 100 > gv * 30 || bw > gw * 0.35 {
                return 0;
            }
        }
        self.blend_forward(cur, &best_s, &mut spans);
        layers.insert(
            safe_ins_pos,
            ArtisanSticker {
                sticker: best_s,
                meta: SemanticLayerMeta {
                    id: format!("solid_{safe_ins_pos}"),
                    name: meta_label.to_string(),
                    group: meta_group,
                    color_slot: meta_slot,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "solid_fill".to_string(),
                },
            },
        );
        1
    }

    /// 多深度 100% 纯实色几何插层（用于 FeatureRoi 五官精雕、折纸锐角切面与残差热点重生）。
    #[allow(clippy::too_many_arguments)]
    fn insert_depth_aware_solid(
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
        balanced_sampling: bool,
        seed_base: u64,
        meta_group: SemanticGroup,
        meta_slot: ColorSlot,
        meta_label: &str,
        gpu_ctx: Option<(&SdfAccelerator, Option<&GpuCanvasSession>)>,
    ) -> usize {
        let n = layers.len();
        if n >= max_total {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        let protect_detail = !self.is_detail_roi_box(roi);
        let depth_cap = if protect_detail {
            Self::first_facial_widget_idx(layers, locked_prefix, active_end)
        } else {
            active_end
        };
        let npix = self.w * self.h;

        let mut depths = vec![depth_cap];
        for off in [4usize, 12, 26, 48, 80, 125] {
            if depths.len() + 1 >= num_depths {
                break;
            }
            if depth_cap > locked_prefix + off + 1 {
                depths.push(depth_cap - off);
            }
        }
        if !depths.contains(&locked_prefix) {
            depths.push(locked_prefix);
        }

        let mut unders = vec![Vec::new(); depths.len()];
        let mut overs = vec![Vec::new(); depths.len()];
        let mut spans = Vec::with_capacity(512);

        let mut fwd = vec![self.init_px; npix];
        for k in 0..=n {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k {
                    unders[di] = fwd.clone();
                }
            }
            if k < n {
                self.blend_forward(&mut fwd, &layers[k].sticker, &mut spans);
            }
        }
        let mut bover = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (0..=n).rev() {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k {
                    overs[di] = bover.clone();
                }
            }
            if k > 0 {
                self.blend_backward(&mut bover, &layers[k - 1].sticker, &mut spans);
            }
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
                if self.transparent_mode
                    && self.fg_mask[i] >= 180
                    && fwd[i][3] > 0.08 * self.lambda_alpha
                {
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

        let hi_protect_pts: Vec<(f64, f64)> = layers
            .iter()
            .filter(|l| {
                matches!(
                    l.meta.role.as_str(),
                    "roi_highlight" | "roi_mouth" | "roi_mouth_carve"
                )
            })
            .map(|l| l.sticker.center())
            .collect();

        let total_cands = depths.len() * seeds_per_depth;
        let inv_s = 1.0 / self.scale;
        let log_min = min_sz.ln();
        let log_max = max_sz.max(min_sz + 1.0).ln();

        let mut cands: Vec<(f64, usize, Sticker)> = (0..total_cands)
            .into_par_iter()
            .map(|idx| {
                let di = idx / seeds_per_depth;
                let mut rng =
                    Rng64(seed_base ^ ((idx as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    acc += pix_score(row + xx);
                    if acc >= rt {
                        x = xx;
                        break;
                    }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                if hi_protect_pts
                    .iter()
                    .any(|&(hx, hy)| (cx - hx).hypot(cy - hy) < 11.0)
                    || (protect_detail && self.in_eye_or_mouth_roi(cx, cy))
                {
                    return (-1e30, di, Sticker::new_centered(SHAPE_ELLIPSE, 364341, cx, cy, 10.0, 10.0, 0, 100));
                }
                let shapes = self.shapes_for_point(cx, cy);
                let sh = shapes[(rng.next_u64() as usize) % shapes.len()];
                let mut w = (log_min + rng.f64() * (log_max - log_min)).exp();
                let mut h = (log_min + rng.f64() * (log_max - log_min)).exp();
                if rng.f64() < 0.32 {
                    if rng.f64() < 0.5 {
                        h = (min_sz + rng.f64() * 8.0).min(max_sz);
                    } else {
                        w = (min_sz + rng.f64() * 8.0).min(max_sz);
                    }
                }
                let rot = (rng.next_u64() % 360) as i32;
                let mut s = Sticker::new_centered(sh, 364341, cx, cy, w, h, rot, 100);
                clamp_sticker(&mut s);
                let mut lsp = Vec::with_capacity(256);
                self.scan_spans(&s, &mut lsp);
                let (scx, scy) = s.center();
                let a_idx = self.palette_indices_for_point(scx, scy);
                let (mut g, pid) =
                    self.eval_middle_solid(&unders[di], &overs[di], &lsp, a_idx, None);
                s.paster_id = pid;
                s.transparency = 100;
                if g > 0.0 {
                    let ang = self.angularity_at(scx, scy);
                    g *= shape_angularity_weight(s.shape_id, ang, self.solver_mode)
                        * self.symmetry_multiplier(&s, layers);
                }
                (g, di, s)
            })
            .collect();

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(top_k.min(cands.len()));

        let polished: Vec<(f64, usize, Sticker)> = cands
            .into_par_iter()
            .map(|(_, di, mut s)| {
                let mut lsp = Vec::with_capacity(256);
                let g = self.polish_middle_solid(
                    &unders[di],
                    &overs[di],
                    &mut s,
                    false,
                    true,
                    &mut lsp,
                    gpu_ctx,
                );
                (g, di, s)
            })
            .collect();

        let Some((best_g, best_di, mut best_s)) =
            polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
        else {
            return 0;
        };
        if best_g < 1.0e4 * self.scale * self.scale || (protect_detail && self.crosses_detail_roi(&best_s)) {
            return 0;
        }
        best_s.transparency = 100;
        clamp_sticker(&mut best_s);
        let ins_pos = depths[best_di];
        if protect_detail {
            let mut tmp_spans = Vec::with_capacity(256);
            let (gv, bv, gw, bw) = self.eval_cand_vis_good_bad(
                &unders[best_di],
                &overs[best_di],
                &best_s,
                &mut tmp_spans,
            );
            if gv == 0 || bv * 100 > gv * 30 || bw > gw * 0.35 {
                return 0;
            }
        }
        layers.insert(
            ins_pos,
            ArtisanSticker {
                sticker: best_s,
                meta: SemanticLayerMeta {
                    id: format!("sculpt_{ins_pos}"),
                    name: meta_label.to_string(),
                    group: meta_group,
                    color_slot: meta_slot,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "precision_sculpt".to_string(),
                },
            },
        );
        1
    }

    /// 负空间正反色椭圆/三角削尖（借鉴五条悟发丝削尖：底色椭圆/三角 + 错位前景/背景色椭圆/三角削出锐利月牙弧尖）。
    #[allow(clippy::too_many_arguments)]
    fn insert_opposite_carve_tip(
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
    ) -> usize {
        let n = layers.len();
        if n + 2 > max_total {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return 0;
        }

        let npix = self.w * self.h;
        let mut fwd = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(256);
        for item in &layers[..active_end] {
            self.blend_forward(&mut fwd, &item.sticker, &mut spans);
        }
        let mut over = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over, &layers[k].sticker, &mut spans);
        }

        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rh = iy1 - iy0;

        let mut row_err = vec![0.0f64; rh];
        let mut row_cdf = vec![0.0f64; rh];
        let mut total_e = 0.0f64;
        for r in 0..rh {
            let y = iy0 + r;
            let row = y * self.w;
            let mut s = 0.0f64;
            for x in ix0..ix1 {
                let i = row + x;
                // 聚焦边缘轮廓或细脊误差热点
                let edge_boost = if self.thin_ridge[i] >= 30 || self.lineart_mask[i] >= 80 {
                    3.0
                } else {
                    1.0
                };
                let dr = self.target[i][0] - fwd[i][0];
                let dg = self.target[i][1] - fwd[i][1];
                let db = self.target[i][2] - fwd[i][2];
                let e = (self.weight[i] * (dr * dr + dg * dg + db * db)) as f64 * edge_boost;
                s += e;
            }
            row_err[r] = s;
            total_e += s;
            row_cdf[r] = total_e;
        }
        if total_e < 1e-6 {
            return 0;
        }

        let inv_s = 1.0 / self.scale;
        let eval_tip_pair = |s1: &Sticker, s2: &Sticker| -> Option<(f64, Sticker, Sticker)> {
            let mut sp1 = Vec::with_capacity(128);
            let mut sp2 = Vec::with_capacity(128);
            let mut sp_e = Vec::with_capacity(128);
            let mut c1 = s1.clone();
            let mut c2 = s2.clone();
            c1.transparency = 100;
            c2.transparency = 100;
            clamp_sticker(&mut c1);
            clamp_sticker(&mut c2);

            self.scan_spans(&c1, &mut sp1);
            self.scan_spans(&c2, &mut sp2);
            if sp1.is_empty() || sp2.is_empty() {
                return None;
            }
            span_subtract(&sp1, &sp2, &mut sp_e);
            let ne: usize = sp_e.iter().map(|s| (s.r - s.l) as usize).sum();
            let n1: usize = sp1.iter().map(|s| (s.r - s.l) as usize).sum();
            if ne < 12 || ne * 100 > n1 * 72 {
                return None;
            }
            if self.transparent_mode {
                let n2: usize = sp2.iter().map(|s| (s.r - s.l) as usize).sum();
                if n2 == 0 {
                    return None;
                }
                let mut bg2 = 0usize;
                for sp in &sp2 {
                    let row = sp.y as usize * self.w;
                    for x in sp.l..sp.r {
                        if self.fg_mask[row + x as usize] < 128 {
                            bg2 += 1;
                        }
                    }
                }
                if bg2 * 100 > n2 * 12 {
                    return None;
                }
                let mut bge = 0usize;
                for sp in &sp_e {
                    let row = sp.y as usize * self.w;
                    for x in sp.l..sp.r {
                        if self.fg_mask[row + x as usize] < 128 {
                            bge += 1;
                        }
                    }
                }
                if bge * 100 > ne * 18 {
                    return None;
                }
            }

            let (cx, cy) = c1.center();
            let a_idx = self.palette_indices_for_point(cx, cy);
            let (g1, pid1) = self.eval_middle_solid(&fwd, &over, &sp_e, a_idx, None);
            if g1 <= 4.0e3 * self.scale * self.scale {
                return None;
            }
            c1.paster_id = pid1;

            // 在 s2 覆盖区允许从全规范纯实色（包括背景/相邻阴影）中寻找最佳反向切削色
            let (g2, pid2) = self.eval_middle_solid(&fwd, &over, &sp2, &self.canonical_indices, None);
            if g2 <= 0.0 || pid2 == pid1 {
                return None;
            }
            c2.paster_id = pid2;
            let total_g = g1 + g2;
            if total_g <= 1.5e4 * self.scale * self.scale {
                return None;
            }
            Some((total_g, c1, c2))
        };

        let cands: Vec<(f64, Sticker, Sticker)> = (0..n_seeds)
            .into_par_iter()
            .filter_map(|idx| {
                let mut rng = Rng64(seed_base ^ ((idx as u64 + 13).wrapping_mul(0x517cc1b727220a95)));
                let tr = rng.f64() * total_e;
                let rr = row_cdf.partition_point(|&v| v < tr).min(rh - 1);
                let y = iy0 + rr;
                let rt = rng.f64() * row_err[rr];
                let mut acc = 0.0f64;
                let mut x = ix0;
                let row = y * self.w;
                for xx in ix0..ix1 {
                    let i = row + xx;
                    let edge_boost = if self.thin_ridge[i] >= 30 || self.lineart_mask[i] >= 80 {
                        3.0
                    } else {
                        1.0
                    };
                    let dr = self.target[i][0] - fwd[i][0];
                    let dg = self.target[i][1] - fwd[i][1];
                    let db = self.target[i][2] - fwd[i][2];
                    acc += (self.weight[i] * (dr * dr + dg * dg + db * db)) as f64 * edge_boost;
                    if acc >= rt {
                        x = xx;
                        break;
                    }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let ang = self.angularity_at(cx, cy);
                let use_smooth_crescent =
                    self.solver_mode == SolverMode::SmoothVector || ang < 0.50;
                let sh = if ang >= 0.55 {
                    SHAPE_TRIANGLE
                } else if use_smooth_crescent || rng.f64() < 0.92 {
                    SHAPE_ELLIPSE
                } else {
                    SHAPE_TRIANGLE
                };
                let (w, h, dn, dt) = if use_smooth_crescent {
                    (
                        28.0 + rng.f64() * 96.0,
                        14.0 + rng.f64() * 38.0,
                        (if rng.f64() < 0.5 { 1.0 } else { -1.0 }) * (3.0 + rng.f64() * 8.5),
                        (rng.f64() - 0.5) * 9.0,
                    )
                } else {
                    (
                        22.0 + rng.f64() * 76.0,
                        12.0 + rng.f64() * 34.0,
                        (if rng.f64() < 0.5 { 1.0 } else { -1.0 }) * (4.0 + rng.f64() * 14.0),
                        (rng.f64() - 0.5) * 12.0,
                    )
                };
                let rot = (rng.next_u64() % 360) as i32;
                let rad = (rot as f64).to_radians();
                let nx = -rad.sin();
                let ny = rad.cos();
                let tx = rad.cos();
                let ty = rad.sin();

                let s1 = Sticker::new_centered(sh, 364341, cx, cy, w, h, rot, 100);
                if !self.shape_allowed(&s1) {
                    return None;
                }
                let s2 = Sticker::new_centered(
                    sh,
                    364343,
                    cx + nx * dn + tx * dt,
                    cy + ny * dn + ty * dt,
                    (w * (0.88 + rng.f64() * 0.24)).max(10.0),
                    (h * (0.88 + rng.f64() * 0.24)).max(10.0),
                    (rot + ((rng.f64() - 0.5) * 14.0).round() as i32).rem_euclid(360),
                    100,
                );
                eval_tip_pair(&s1, &s2)
            })
            .collect();

        let Some((_, best_s1, best_s2)) = cands.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
        else {
            return 0;
        };

        let ins_pos = active_end;
        layers.insert(
            ins_pos,
            ArtisanSticker {
                sticker: best_s2,
                meta: SemanticLayerMeta {
                    id: format!("tip_cut_{ins_pos}"),
                    name: format!("{meta_label}·反切削尖"),
                    group: meta_group,
                    color_slot: ColorSlot::Background,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "opposite_carve_cut".to_string(),
                },
            },
        );
        layers.insert(
            ins_pos,
            ArtisanSticker {
                sticker: best_s1,
                meta: SemanticLayerMeta {
                    id: format!("tip_base_{ins_pos}"),
                    name: format!("{meta_label}·发梢弧基"),
                    group: meta_group,
                    color_slot: ColorSlot::HairBase,
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "opposite_carve_base".to_string(),
                },
            },
        );
        2
    }

    /// 100% 纯实色成对细线裁切 (`paired_carve`, `Transparency = 100`) + 联合安全边界护栏：
    /// 底层暗条 + 上移 `1.8~3.8px` 同色遮盖块；保证 `clamp_sticker` 绝不吞没偏移量！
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
        if meta_group == SemanticGroup::FaceLineart {
            if let Some(glaze_pos) = layers
                .iter()
                .position(|x| x.meta.group == SemanticGroup::SkinGlaze)
            {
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
                if dp == k {
                    unders[di] = fwd.clone();
                }
            }
            if k < n {
                self.blend_forward(&mut fwd, &layers[k].sticker, &mut spans);
            }
        }
        let mut bover = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for k in (0..=n).rev() {
            for (di, &dp) in depths.iter().enumerate() {
                if dp == k {
                    overs[di] = bover.clone();
                }
            }
            if k > 0 {
                self.blend_backward(&mut bover, &layers[k - 1].sticker, &mut spans);
            }
        }

        let ix0 = ((roi[0] as f64 * self.scale).floor() as usize).min(self.w - 1);
        let iy0 = ((roi[1] as f64 * self.scale).floor() as usize).min(self.h - 1);
        let ix1 = ((roi[2] as f64 * self.scale).ceil() as usize).clamp(ix0 + 1, self.w);
        let iy1 = ((roi[3] as f64 * self.scale).ceil() as usize).clamp(iy0 + 1, self.h);
        let rh = iy1 - iy0;

        let mut row_err = vec![0.0f64; rh];
        let mut row_cdf = vec![0.0f64; rh];
        let mut total_e = 0.0f64;
        for r in 0..rh {
            let y = iy0 + r;
            let row = y * self.w;
            let mut s = 0.0f64;
            for x in ix0..ix1 {
                let i = row + x;
                if prefer_lineart_mask && self.lineart_mask[i] < 85 && self.thin_ridge[i] < 36 {
                    continue;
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

        let eval_pair = |di: usize,
                         p: PParams,
                         sp1: &mut Vec<Span>,
                         sp2: &mut Vec<Span>,
                         sp_e: &mut Vec<Span>|
         -> Option<(f64, Sticker, Sticker)> {
            if p.dn.abs() < 1.5 || p.dn.abs() > 4.2 || self.in_eye_or_mouth_roi(p.cx, p.cy) {
                return None;
            }
            let mut s1 =
                Sticker::new_centered(p.shape, 364328, p.cx, p.cy, p.w, p.h, p.rot, 100);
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
            // 联合边界约束：在 1280×960 四边下绝不因 clamp_sticker 吞没偏移量！
            if !enforce_paired_carve_joint_bounds(&mut s1, &mut s2, 1.5) {
                return None;
            }

            self.scan_spans(&s1, sp1);
            self.scan_spans(&s2, sp2);
            if sp1.is_empty() || sp2.is_empty() {
                return None;
            }
            span_subtract(sp1, sp2, sp_e);
            let ne: usize = sp_e.iter().map(|s| (s.r - s.l) as usize).sum();
            let n1: usize = sp1.iter().map(|s| (s.r - s.l) as usize).sum();
            if ne < 10 || ne * 100 > n1 * 56 {
                return None;
            }

            let sw_idx = self.palette_indices_for_point(p.cx, p.cy);
            let (g_e, pid_e) = if prefer_lineart_mask {
                let mut dark_idx: Vec<usize> = sw_idx
                    .iter()
                    .copied()
                    .filter(|&ci| {
                        (0.299 * PALETTE_RGB[ci][0] as f32
                            + 0.587 * PALETTE_RGB[ci][1] as f32
                            + 0.114 * PALETTE_RGB[ci][2] as f32)
                            < 105.0
                    })
                    .collect();
                if dark_idx.is_empty() {
                    dark_idx.push(19);
                }
                self.eval_middle_solid(&unders[di], &overs[di], sp_e, &dark_idx, None)
            } else {
                self.eval_middle_solid(&unders[di], &overs[di], sp_e, sw_idx, None)
            };
            if g_e <= 80.0 {
                return None;
            }
            s1.paster_id = pid_e;
            s1.transparency = 100;

            let (chosen_m, pid_m) = self.eval_middle_solid(
                &unders[di],
                &overs[di],
                sp2,
                &self.canonical_indices,
                None,
            );
            s2.paster_id = pid_m;
            s2.transparency = 100;

            if chosen_m < -0.20 * g_e {
                return None;
            }
            let total_g = g_e + chosen_m;
            if total_g <= 4.2e3 * self.scale * self.scale {
                return None;
            }
            Some((total_g, s1, s2))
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
                    if v < 36.0 {
                        continue;
                    }
                    sw += v;
                    mx += v * x as f64;
                    my += v * y as f64;
                }
            }
            if sw < 180.0 {
                return None;
            }
            mx /= sw;
            my /= sw;
            let (mut cxx, mut cyy, mut cxy) = (0.0f64, 0.0, 0.0);
            for y in y0..=y1 {
                let row = y as usize * self.w;
                for x in x0..=x1 {
                    let v = if prefer_lineart_mask {
                        self.lineart_mask[row + x as usize] as f64
                    } else {
                        self.thin_ridge[row + x as usize] as f64
                    };
                    if v < 36.0 {
                        continue;
                    }
                    let dx = x as f64 - mx;
                    let dy = y as f64 - my;
                    cxx += v * dx * dx;
                    cyy += v * dy * dy;
                    cxy += v * dx * dy;
                }
            }
            let deg = (0.5 * (2.0 * cxy).atan2(cxx - cyy)).to_degrees().round() as i32;
            Some(deg.rem_euclid(360))
        };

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
                    if prefer_lineart_mask && self.lineart_mask[i] < 85 && self.thin_ridge[i] < 36 {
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
                    if acc >= rt {
                        x = xx;
                        break;
                    }
                }
                let cx = (x as f64 + 0.5) * inv_s;
                let cy = (y as f64 + 0.5) * inv_s;
                let ang = self.angularity_at(cx, cy);
                let rot = match est_ridge_angle(cx, cy) {
                    Some(a) if rng.f64() < 0.80 => {
                        (a + ((rng.f64() - 0.5) * 28.0).round() as i32).rem_euclid(360)
                    }
                    _ => (rng.next_u64() % 360) as i32,
                };
                let shape = if self.solver_mode == SolverMode::SmoothVector || ang < 0.60 {
                    SHAPE_ELLIPSE
                } else if ang >= 0.60 || rng.f64() >= 0.72 {
                    SHAPE_RECT
                } else {
                    SHAPE_ELLIPSE
                };
                let (w_arc, h_arc) = if shape == SHAPE_ELLIPSE {
                    (24.0 + rng.f64() * 92.0, 12.0 + rng.f64() * 24.0)
                } else {
                    (18.0 + rng.f64() * 88.0, 10.0 + rng.f64() * 18.0)
                };
                let p = PParams {
                    cx,
                    cy,
                    w: w_arc,
                    h: h_arc,
                    rot,
                    shape,
                    dn: (if rng.f64() < 0.5 { 1.0 } else { -1.0 }) * (1.8 + rng.f64() * 2.0),
                    dw_m: (rng.f64() - 0.2) * 5.0,
                    dh_m: (rng.f64() - 0.3) * 4.0,
                };
                let mut sp1 = Vec::with_capacity(128);
                let mut sp2 = Vec::with_capacity(128);
                let mut sp_e = Vec::with_capacity(128);
                let (g, _, _) = eval_pair(di, p, &mut sp1, &mut sp2, &mut sp_e)?;
                Some((g, di, p))
            })
            .collect();

        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(10);

        let polished: Vec<(f64, usize, Sticker, Sticker)> = cands
            .into_par_iter()
            .filter_map(|(_, di, mut p)| {
                let mut sp1 = Vec::with_capacity(128);
                let mut sp2 = Vec::with_capacity(128);
                let mut sp_e = Vec::with_capacity(128);
                let mut best = eval_pair(di, p, &mut sp1, &mut sp2, &mut sp_e)?;
                for &(d, dr, ddn) in &[(2.0f64, 5i32, 0.60f64), (0.85, 2, 0.28), (0.35, 1, 0.14)] {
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
                            if let Some(ev) = eval_pair(di, cand, &mut sp1, &mut sp2, &mut sp_e) {
                                if ev.0 > best.0 + 1.0 {
                                    best = ev;
                                    p = cand;
                                    imp = true;
                                }
                            }
                        }
                        if !imp {
                            break;
                        }
                    }
                }
                Some((best.0, di, best.1, best.2))
            })
            .collect();

        let Some((_, di, s_stroke, s_mask)) =
            polished.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))
        else {
            return 0;
        };

        let ins_pos = depths[di];
        let mk = |name: String, slot: ColorSlot| SemanticLayerMeta {
            id: format!("carve_{ins_pos}"),
            name,
            group: meta_group,
            color_slot: slot,
            visible: true,
            locked: false,
            is_glaze: false,
            role: "paired_carve".to_string(),
        };

        layers.insert(
            ins_pos,
            ArtisanSticker {
                sticker: s_mask,
                meta: mk(format!("{meta_label}·同色裁切遮罩"), ColorSlot::HairBase),
            },
        );
        layers.insert(
            ins_pos,
            ArtisanSticker {
                sticker: s_stroke,
                meta: mk(format!("{meta_label}·锐利细线"), ColorSlot::Lineart),
            },
        );
        2
    }

    /// 精确留一法剪除 `vis_px == 0` 死层与无效微尘（**强制兜底保留 `>= 1` 层合法贴纸**）。
    fn prune_dead_layers(
        &self,
        layers: &mut Vec<ArtisanSticker>,
        locked_prefix: usize,
        locked_suffix: usize,
    ) -> usize {
        let n = layers.len();
        if n <= 1 {
            return 0;
        }
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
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
        let mut keep = vec![true; n];
        let mut removed = 0usize;
        let min_vis_px = ((10.0 * self.scale * self.scale).round() as usize).max(2);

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

                let role = item.meta.role.as_str();
                let protected_visible = vis_px > 0
                    && matches!(
                        role,
                        "roi_highlight"
                            | "roi_mouth"
                            | "roi_mouth_carve"
                            | "roi_blush"
                            | "roi_pupil"
                            | "roi_sclera"
                            | "roi_iris"
                            | "roi_iris_crescent"
                            | "roi_eyelash"
                            | "roi_eyelash_carve"
                            | "roi_lower_lash"
                            | "roi_lower_lash_carve"
                            | "paired_carve_ellipse"
                            | "l0_arc_crescent"
                            | "smooth_arc_crescent"
                            | "native_heart"
                            | "poster_ornament"
                    );
                let is_valid_icon = (role == "poster_ornament" || role == "native_heart")
                    && (item.sticker.shape_id == SHAPE_STAR || item.sticker.shape_id == SHAPE_HEART);
                let bad_star = !is_valid_icon && !self.shape_allowed(&item.sticker);
                let zero_vis = vis_px == 0;
                let tiny_dust =
                    !protected_visible && !item.meta.is_glaze && vis_px < min_vis_px && wg < 250.0;
                let dead_neg = !protected_visible
                    && !item.meta.is_glaze
                    && wg <= 10.0
                    && role != "smooth_concentric_outline";

                // 强制兜底保留 >= 1 层合法贴纸（即使极简纯白画布也绝不剪空！）
                if (bad_star || zero_vis || (tiny_dust && !protected_visible) || dead_neg)
                    && (n - removed > 1)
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

    /// R1 & R3.2：在阶段 4 GPU 抛光结束后原位执行的 `fit_tones` 同形叠色升格 (`SameShapeColorStack`)。
    /// 保证底层 (`tr=100`) 与顶层 (`tr in 6..=67`) 几何 0.000 偏差完全重合，且仅当在可见前景像素上
    /// 严格降低对 `orig_1280` 的 L1 与 SSE 误差时才提交，绝不使用 `5 灰绿` 污染皮肤或白发。
    fn fit_tones_color_stack(
        &self,
        all_layers: &mut Vec<ArtisanSticker>,
        draft: &CelDraft,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total_layers: usize,
    ) -> usize {
        let avail_budget = max_total_layers.saturating_sub(all_layers.len());
        if avail_budget == 0 || self.w != CANVAS_W as usize || self.h != CANVAS_H as usize {
            return 0;
        }
        let n = all_layers.len();
        let active_end = n.saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return 0;
        }
        let raw_orig = draft.canvas_rgba.as_raw();
        let npix = self.w * self.h;
        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        let mut spans = Vec::with_capacity(512);
        for k in (active_end..n).rev() {
            self.blend_backward(&mut over_trans, &all_layers[k].sticker, &mut spans);
        }

        struct StackPlan {
            layer_idx: usize,
            top1_k: usize,
            top1_tr: i32,
            top2_opt: Option<(usize, i32)>,
            rank_score: f64,
        }

        let inv_cr = 1.0f64 / CR as f64;
        let inv_cg = 1.0f64 / CG as f64;
        let inv_cb = 1.0f64 / CB as f64;
        let mut plans: Vec<StackPlan> = Vec::new();

        for i in (locked_prefix..active_end).rev() {
            let item = &all_layers[i];
            let s = &item.sticker;
            let meta = &item.meta;

            let is_coral_mouth_layer = s.transparency == 100
                && !meta.locked
                && meta.role == "roi_verified"
                && (s.paster_id == 354530 || s.paster_id == 364326)
                && draft.face.as_ref().and_then(|f| f.mouth_box).map_or(false, |mb| {
                    let (cx_m, cy_m) = s.center();
                    cx_m >= mb[0] as f64 - 16.0
                        && cx_m <= mb[2] as f64 + 16.0
                        && cy_m >= mb[1] as f64 - 14.0
                        && cy_m <= mb[3] as f64 + 14.0
                });

            let eligible = is_coral_mouth_layer
                || (s.transparency == 100
                    && !meta.locked
                    && !meta.is_glaze
                    && !matches!(
                        meta.group,
                        SemanticGroup::Background
                            | SemanticGroup::Frame
                            | SemanticGroup::SkinGlaze
                            | SemanticGroup::Eyes
                    )
                    && !matches!(
                        meta.color_slot,
                        ColorSlot::Background
                            | ColorSlot::Frame
                            | ColorSlot::Eyes
                            | ColorSlot::Highlight
                            | ColorSlot::Lineart
                    )
                    && !matches!(
                        meta.role.as_str(),
                        "roi_highlight"
                            | "roi_verified"
                            | "outline_under_fill"
                            | "tone_stack"
                            | "soft_blush"
                            | "l0_bg_base"
                            | "template_bg"
                            | "template_frame"
                    ));

            if eligible {
                if let Some(base_k) = paster_id_to_index(s.paster_id) {
                    self.scan_spans(s, &mut spans);
                    let mut vis_samples: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
                    let mut sum_w = 0.0f64;
                    let mut t_sum = [0.0f64; 3];
                    let c_base = [
                        PALETTE_RGB[base_k][0] as f64,
                        PALETTE_RGB[base_k][1] as f64,
                        PALETTE_RGB[base_k][2] as f64,
                    ];
                    let mut sse_base = 0.0f64;
                    let mut l1_base_sum = 0.0f64;

                    for sp in &spans {
                        let row = (sp.y as usize) * self.w;
                        for x in sp.l as usize..sp.r as usize {
                            let idx = row + x;
                            if self.transparent_mode && self.fg_mask[idx] < 128 {
                                continue;
                            }
                            let ov = over_trans[idx];
                            let m = ov[3] as f64;
                            if m <= 0.05 {
                                continue;
                            }
                            let o = idx * 4;
                            let orig_rgb = [
                                raw_orig[o] as f64,
                                raw_orig[o + 1] as f64,
                                raw_orig[o + 2] as f64,
                            ];
                            let ov_rgb = [
                                ov[0] as f64 * inv_cr,
                                ov[1] as f64 * inv_cg,
                                ov[2] as f64 * inv_cb,
                            ];
                            let wt = self.weight[idx] as f64;
                            let er = ov_rgb[0] + m * c_base[0] - orig_rgb[0];
                            let eg = ov_rgb[1] + m * c_base[1] - orig_rgb[1];
                            let eb = ov_rgb[2] + m * c_base[2] - orig_rgb[2];
                            sse_base += wt * (er * er + eg * eg + eb * eb);
                            l1_base_sum += (er.abs() + eg.abs() + eb.abs()) / 3.0;

                            let wm = wt * m;
                            sum_w += wt * m * m;
                            t_sum[0] += wm * (orig_rgb[0] - ov_rgb[0]);
                            t_sum[1] += wm * (orig_rgb[1] - ov_rgb[1]);
                            t_sum[2] += wm * (orig_rgb[2] - ov_rgb[2]);
                            vis_samples.push((orig_rgb, ov_rgb, m, wt));
                        }
                    }

                    let vis_cnt = vis_samples.len();
                    if (vis_cnt >= 180 || (is_coral_mouth_layer && vis_cnt >= 50)) && sum_w > 1e-6 {
                        let t_opt = [t_sum[0] / sum_w, t_sum[1] / sum_w, t_sum[2] / sum_w];
                        let l1_base = l1_base_sum / vis_cnt as f64;

                        // 结合 draft 语义标签与人脸/颈侧邻域，识别实际承担脸部/颈侧皮肤的贴片
                        let (cx_s, cy_s) = s.center();
                        let near_face_neck = draft.face.as_ref().map_or(false, |f| {
                            let [fx0, fy0, fx1, fy1] = f.face_box;
                            cx_s >= fx0 as f64 - 72.0
                                && cx_s <= fx1 as f64 + 72.0
                                && cy_s >= fy0 as f64 - 36.0
                                && cy_s <= fy1 as f64 + 96.0
                        });
                        let mut skin_slot_hits = 0usize;
                        let mut slot_samples = 0usize;
                        for sp in &spans {
                            let row = (sp.y as usize) * self.w;
                            for x in (sp.l as usize..sp.r as usize).step_by(2) {
                                let idx = row + x;
                                if self.transparent_mode && self.fg_mask[idx] < 128 {
                                    continue;
                                }
                                if over_trans[idx][3] <= 0.05 {
                                    continue;
                                }
                                slot_samples += 1;
                                if let Some(reg) = draft.label_map.get(idx).and_then(|&rid| {
                                    if rid >= 0 {
                                        draft.regions.get(rid as usize)
                                    } else {
                                        None
                                    }
                                }) {
                                    if matches!(reg.slot, ColorSlot::Skin | ColorSlot::SkinShadow) {
                                        skin_slot_hits += 1;
                                    }
                                }
                            }
                        }
                        let base_lum = 0.299 * c_base[0] + 0.587 * c_base[1] + 0.114 * c_base[2];
                        let covers_skin_region = slot_samples >= 40
                            && skin_slot_hits * 100 >= slot_samples * 32
                            && base_lum >= 130.0;
                        let is_skin_or_face = matches!(
                            meta.color_slot,
                            ColorSlot::Skin | ColorSlot::SkinShadow
                        ) || matches!(
                            meta.group,
                            SemanticGroup::FaceBase | SemanticGroup::FaceShadow
                        ) || covers_skin_region;
                        // 皮肤、人脸基底、下颌/颈侧阴影与发影区严禁 5 灰绿与 18 烟灰混色（防止灰泥块）
                        let ban_5 = is_skin_or_face
                            || near_face_neck
                            || meta.color_slot == ColorSlot::HairShadow;
                        let ban_18 = is_skin_or_face || near_face_neck;

                        let sse_req_ratio = if is_coral_mouth_layer || is_skin_or_face {
                            0.985
                        } else {
                            0.96
                        };
                        let sse_req_diff = if is_coral_mouth_layer {
                            120.0
                        } else if is_skin_or_face {
                            600.0
                        } else {
                            1500.0
                        };
                        let l1_req_gain = if is_coral_mouth_layer || is_skin_or_face {
                            0.20
                        } else {
                            0.60
                        };

                        let mut best_2: Option<(usize, i32, f64, f64, [f64; 3])> = None;
                        for k2 in 0..20 {
                            if k2 == base_k || (ban_5 && k2 == 5) || (ban_18 && k2 == 18) {
                                continue;
                            }
                            if is_coral_mouth_layer && !matches!(k2, 0 | 2) {
                                continue;
                            }
                            let c_top = [
                                PALETTE_RGB[k2][0] as f64,
                                PALETTE_RGB[k2][1] as f64,
                                PALETTE_RGB[k2][2] as f64,
                            ];
                            let d = [
                                c_top[0] - c_base[0],
                                c_top[1] - c_base[1],
                                c_top[2] - c_base[2],
                            ];
                            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if d2 < 25.0 {
                                continue;
                            }
                            let num = (t_opt[0] - c_base[0]) * d[0]
                                + (t_opt[1] - c_base[1]) * d[1]
                                + (t_opt[2] - c_base[2]) * d[2];
                            let alpha_opt = num / d2;
                            if alpha_opt < 0.04 || alpha_opt > 0.80 {
                                continue;
                            }
                            let tr0 = (alpha_opt * 100.0).round() as i32;
                            let cands = [
                                tr0.clamp(6, 67),
                                (tr0 - 4).clamp(6, 67),
                                (tr0 + 4).clamp(6, 67),
                            ];
                            for &tr_c in &cands {
                                let a = tr_c as f64 * 0.01;
                                let c_mix = [
                                    a * c_top[0] + (1.0 - a) * c_base[0],
                                    a * c_top[1] + (1.0 - a) * c_base[1],
                                    a * c_top[2] + (1.0 - a) * c_base[2],
                                ];
                                let mut sse_a = 0.0f64;
                                let mut l1_a_sum = 0.0f64;
                                for &(orig_rgb, ov_rgb, m, wt) in &vis_samples {
                                    let er = ov_rgb[0] + m * c_mix[0] - orig_rgb[0];
                                    let eg = ov_rgb[1] + m * c_mix[1] - orig_rgb[1];
                                    let eb = ov_rgb[2] + m * c_mix[2] - orig_rgb[2];
                                    sse_a += wt * (er * er + eg * eg + eb * eb);
                                    l1_a_sum += (er.abs() + eg.abs() + eb.abs()) / 3.0;
                                }
                                let l1_a = l1_a_sum / vis_cnt as f64;
                                if sse_a < sse_base * sse_req_ratio
                                    && sse_base - sse_a > sse_req_diff
                                    && l1_a + l1_req_gain <= l1_base
                                {
                                    let gain = sse_base - sse_a;
                                    if best_2.as_ref().map_or(true, |b| gain > b.2) {
                                        best_2 = Some((k2, tr_c, gain, sse_a, c_mix));
                                    }
                                }
                            }
                        }

                        if let Some((k2, tr1, gain2, sse2, c_mix2)) = best_2 {
                            let mut top2_opt = None;
                            let is_high_prio = is_skin_or_face
                                || meta.color_slot == ColorSlot::HairShadow;
                            if is_high_prio && vis_cnt >= 900 && avail_budget >= 4 {
                                let l1_2: f64 = vis_samples
                                    .iter()
                                    .map(|&(orig_rgb, ov_rgb, m, _)| {
                                        let er = (ov_rgb[0] + m * c_mix2[0] - orig_rgb[0]).abs();
                                        let eg = (ov_rgb[1] + m * c_mix2[1] - orig_rgb[1]).abs();
                                        let eb = (ov_rgb[2] + m * c_mix2[2] - orig_rgb[2]).abs();
                                        (er + eg + eb) / 3.0
                                    })
                                    .sum::<f64>()
                                    / vis_cnt as f64;
                                let mut best_3: Option<(usize, i32, f64)> = None;
                                for k3 in 0..20 {
                                    if k3 == base_k
                                        || k3 == k2
                                        || (ban_5 && k3 == 5)
                                        || (ban_18 && k3 == 18)
                                    {
                                        continue;
                                    }
                                    let c_top3 = [
                                        PALETTE_RGB[k3][0] as f64,
                                        PALETTE_RGB[k3][1] as f64,
                                        PALETTE_RGB[k3][2] as f64,
                                    ];
                                    let d = [
                                        c_top3[0] - c_mix2[0],
                                        c_top3[1] - c_mix2[1],
                                        c_top3[2] - c_mix2[2],
                                    ];
                                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                                    if d2 < 25.0 {
                                        continue;
                                    }
                                    let num = (t_opt[0] - c_mix2[0]) * d[0]
                                        + (t_opt[1] - c_mix2[1]) * d[1]
                                        + (t_opt[2] - c_mix2[2]) * d[2];
                                    let a3_opt = num / d2;
                                    if a3_opt < 0.05 || a3_opt > 0.48 {
                                        continue;
                                    }
                                    let tr3 = (a3_opt * 100.0).round() as i32;
                                    let tr3_c = tr3.clamp(6, 42);
                                    let a3 = tr3_c as f64 * 0.01;
                                    let c_mix3 = [
                                        a3 * c_top3[0] + (1.0 - a3) * c_mix2[0],
                                        a3 * c_top3[1] + (1.0 - a3) * c_mix2[1],
                                        a3 * c_top3[2] + (1.0 - a3) * c_mix2[2],
                                    ];
                                    let mut sse3 = 0.0f64;
                                    let mut l1_3_sum = 0.0f64;
                                    for &(orig_rgb, ov_rgb, m, wt) in &vis_samples {
                                        let er = ov_rgb[0] + m * c_mix3[0] - orig_rgb[0];
                                        let eg = ov_rgb[1] + m * c_mix3[1] - orig_rgb[1];
                                        let eb = ov_rgb[2] + m * c_mix3[2] - orig_rgb[2];
                                        sse3 += wt * (er * er + eg * eg + eb * eb);
                                        l1_3_sum += (er.abs() + eg.abs() + eb.abs()) / 3.0;
                                    }
                                    let l1_3 = l1_3_sum / vis_cnt as f64;
                                    if sse3 < sse2 * 0.88
                                        && l1_3 + 0.5 <= l1_2
                                        && (sse_base - sse3) >= gain2 * 1.12
                                    {
                                        let g3 = sse2 - sse3;
                                        if best_3.as_ref().map_or(true, |b| g3 > b.2) {
                                            best_3 = Some((k3, tr3_c, g3));
                                        }
                                    }
                                }
                                if let Some((k3, tr3_c, _)) = best_3 {
                                    top2_opt = Some((k3, tr3_c));
                                }
                            }
                            let is_explicit_face_base =
                                meta.group == SemanticGroup::FaceBase || meta.role == "face_base";
                            let inside_face_box = draft.face.as_ref().map_or(false, |f| {
                                let [fx0, fy0, fx1, fy1] = f.face_box;
                                cx_s >= fx0 as f64 - 16.0
                                    && cx_s <= fx1 as f64 + 16.0
                                    && cy_s >= fy0 as f64 - 12.0
                                    && cy_s <= fy1 as f64 + 16.0
                            });
                            let prio_w = if is_explicit_face_base
                                || is_coral_mouth_layer
                                || (is_skin_or_face && inside_face_box)
                            {
                                4.5
                            } else if is_high_prio {
                                1.85
                            } else {
                                1.0
                            };
                            plans.push(StackPlan {
                                layer_idx: i,
                                top1_k: k2,
                                top1_tr: tr1,
                                top2_opt,
                                rank_score: gain2 * prio_w,
                            });
                        }
                    }
                }
            }
            self.blend_backward(&mut over_trans, &all_layers[i].sticker, &mut spans);
        }

        if plans.is_empty() {
            return 0;
        }
        plans.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));

        let reserve_mcut = if draft.face.as_ref().and_then(|f| f.mouth_box).is_some() && avail_budget >= 2 {
            1usize
        } else {
            0usize
        };
        let stack_budget = avail_budget.saturating_sub(reserve_mcut);
        let mut selected: Vec<StackPlan> = Vec::new();
        let mut used_budget = 0usize;
        for mut p in plans {
            if used_budget >= stack_budget {
                break;
            }
            if p.top2_opt.is_some() && used_budget + 2 > stack_budget {
                p.top2_opt = None;
            }
            used_budget += 1 + p.top2_opt.is_some() as usize;
            selected.push(p);
        }
        // 按 layer_idx 降序原位插入，保证索引偏移零误差且底层/顶层紧邻零阻挡
        selected.sort_by(|a, b| b.layer_idx.cmp(&a.layer_idx));
        let mut added = 0usize;
        let mut fb_tone_opt: Option<(usize, i32)> = None;
        for p in &selected {
            let base = &all_layers[p.layer_idx];
            if base.meta.group == SemanticGroup::FaceBase || base.meta.role == "face_base" {
                fb_tone_opt = Some((p.top1_k, p.top1_tr));
            }
        }
        for p in selected {
            let base = &all_layers[p.layer_idx];
            let mut s1 = base.sticker.clone();
            s1.paster_id = PALETTE_IDS[p.top1_k];
            s1.transparency = p.top1_tr;
            let meta1 = SemanticLayerMeta {
                id: String::new(),
                name: format!("{}·同形混色({}%)", base.meta.name, p.top1_tr),
                group: base.meta.group,
                color_slot: base.meta.color_slot.clone(),
                visible: true,
                locked: false,
                is_glaze: false,
                role: "tone_stack".to_string(),
            };
            if let Some((k3, tr3)) = p.top2_opt {
                let mut s2 = base.sticker.clone();
                s2.paster_id = PALETTE_IDS[k3];
                s2.transparency = tr3;
                let meta2 = SemanticLayerMeta {
                    id: String::new(),
                    name: format!("{}·三层混色({}%)", base.meta.name, tr3),
                    group: base.meta.group,
                    color_slot: base.meta.color_slot.clone(),
                    visible: true,
                    locked: false,
                    is_glaze: false,
                    role: "tone_stack".to_string(),
                };
                all_layers.insert(p.layer_idx + 1, ArtisanSticker { sticker: s2, meta: meta2 });
                added += 1;
            }
            all_layers.insert(p.layer_idx + 1, ArtisanSticker { sticker: s1, meta: meta1 });
            added += 1;
        }
        // 若 FaceBase 已获取浅桃混色，为嘴部 Paired Carve 中露出的 17 象牙白 m_cut 反切遮罩同步叠加同款混色顶层，消除嘴周白圈
        if let (Some((fk, ftr)), Some(mbox)) = (fb_tone_opt, draft.face.as_ref().and_then(|f| f.mouth_box)) {
            if all_layers.len() < max_total_layers {
                let cur_end = all_layers.len().saturating_sub(locked_suffix);
                let mut mcut_indices = Vec::new();
                for idx_m in locked_prefix..cur_end {
                    let it = &all_layers[idx_m];
                    if it.meta.role == "roi_verified"
                        && it.sticker.paster_id == 364341
                        && it.sticker.transparency == 100
                        && it.sticker.size_x <= 70.0
                        && it.sticker.size_y <= 32.0
                        && all_layers
                            .get(idx_m + 1)
                            .map_or(true, |nx| nx.meta.role != "tone_stack")
                    {
                        let (cx_m, cy_m) = it.sticker.center();
                        if cx_m >= mbox[0] as f64 - 16.0
                            && cx_m <= mbox[2] as f64 + 16.0
                            && cy_m >= mbox[1] as f64 - 14.0
                            && cy_m <= mbox[3] as f64 + 14.0
                        {
                            mcut_indices.push(idx_m);
                        }
                    }
                }
                for idx_m in mcut_indices.into_iter().rev() {
                    if all_layers.len() >= max_total_layers {
                        break;
                    }
                    let base = &all_layers[idx_m];
                    let mut s_mc = base.sticker.clone();
                    s_mc.paster_id = PALETTE_IDS[fk];
                    s_mc.transparency = ftr;
                    let meta_mc = SemanticLayerMeta {
                        id: String::new(),
                        name: format!("嘴周反切同形混色({}%)", ftr),
                        group: SemanticGroup::FaceBase,
                        color_slot: ColorSlot::Skin,
                        visible: true,
                        locked: false,
                        is_glaze: false,
                        role: "tone_stack".to_string(),
                    };
                    all_layers.insert(idx_m + 1, ArtisanSticker { sticker: s_mc, meta: meta_mc });
                    added += 1;
                }
            }
        }
        added
    }

    /// R3.2：在确认脸颊自然粉红腮红梯度且非蒙眼/无颊区遮挡时，叠加 `3` 层同心缩圈 `0 樱粉 (354530)` 软腮红。
    fn insert_concentric_soft_blush(
        &self,
        all_layers: &mut Vec<ArtisanSticker>,
        draft: &CelDraft,
        locked_prefix: usize,
        locked_suffix: usize,
        max_total_layers: usize,
        verified_eye_count: usize,
    ) -> usize {
        if verified_eye_count == 0
            || self.w != CANVAS_W as usize
            || self.h != CANVAS_H as usize
            || all_layers.len() + 3 > max_total_layers
        {
            return 0;
        }
        let Some(ref face) = draft.face else {
            return 0;
        };
        let active_end = all_layers.len().saturating_sub(locked_suffix);
        if active_end <= locked_prefix {
            return 0;
        }

        // 插入位：紧贴在所有 Eyes / FrontHair / roi_* 保护层下方（覆盖全部皮肤底层与面部过渡色块之上）
        let first_top = (locked_prefix..active_end)
            .find(|&k| {
                let m = &all_layers[k].meta;
                matches!(m.group, SemanticGroup::Eyes | SemanticGroup::FrontHair)
                    || matches!(m.role.as_str(), "roi_verified" | "roi_highlight")
            })
            .unwrap_or(active_end);
        let insert_idx = first_top.clamp(locked_prefix, active_end);

        let [fx0, fy0, fx1, fy1] = face.face_box;
        let fw = (fx1.saturating_sub(fx0)) as f64;
        let fh = (fy1.saturating_sub(fy0)) as f64;
        if fw < 60.0 || fh < 60.0 {
            return 0;
        }

        let raw_orig = draft.canvas_rgba.as_raw();
        let sample_mean_rgb = |cx: f64, cy: f64, rx: f64, ry: f64| -> (f64, f64, f64, f64, usize, f64, f64) {
            let x0 = (cx - rx).floor().max(0.0) as usize;
            let x1 = ((cx + rx).ceil() as usize).min(self.w);
            let y0 = (cy - ry).floor().max(0.0) as usize;
            let y1 = ((cy + ry).ceil() as usize).min(self.h);
            let mut sr = 0.0;
            let mut sg = 0.0;
            let mut sb = 0.0;
            let mut tot = 0usize;
            let mut dark = 0usize;
            let mut pink_slash_cnt = 0usize;
            let mut pink_sx = 0.0f64;
            let mut pink_sy = 0.0f64;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = py * self.w + px;
                    if self.fg_mask[idx] < 128 {
                        continue;
                    }
                    let o = idx * 4;
                    let r = raw_orig[o] as f64;
                    let g = raw_orig[o + 1] as f64;
                    let b = raw_orig[o + 2] as f64;
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    if lum < 130.0 {
                        dark += 1;
                    } else {
                        sr += r;
                        sg += g;
                        sb += b;
                        if lum >= 180.0 && r - g >= 16.0 && r - b >= 20.0 {
                            pink_slash_cnt += 1;
                            pink_sx += px as f64 + 0.5;
                            pink_sy += py as f64 + 0.5;
                        }
                    }
                    tot += 1;
                }
            }
            let light_cnt = tot.saturating_sub(dark).max(1) as f64;
            let dark_frac = dark as f64 / tot.max(1) as f64;
            let pcx = if pink_slash_cnt > 0 { pink_sx / pink_slash_cnt as f64 } else { cx };
            let pcy = if pink_slash_cnt > 0 { pink_sy / pink_slash_cnt as f64 } else { cy };
            (sr / light_cnt, sg / light_cnt, sb / light_cnt, dark_frac, pink_slash_cnt, pcx, pcy)
        };

        let (ref_r, ref_g, ref_b, _, _, _, _) = sample_mean_rgb(
            fx0 as f64 + 0.50 * fw,
            fy0 as f64 + 0.24 * fh,
            0.14 * fw,
            0.06 * fh,
        );
        let ref_rg = ref_r - ref_g;

        let left_cheek = if let Some(le) = face.left_eye {
            (
                (le[0] + le[2]) as f64 * 0.5 - 0.02 * fw,
                (le[3] as f64 + 0.13 * fh).min(fy1 as f64 - 0.24 * fh),
            )
        } else {
            (fx0 as f64 + 0.27 * fw, fy0 as f64 + 0.56 * fh)
        };
        let right_cheek = if let Some(re) = face.right_eye {
            (
                (re[0] + re[2]) as f64 * 0.5 + 0.02 * fw,
                (re[3] as f64 + 0.13 * fh).min(fy1 as f64 - 0.24 * fh),
            )
        } else {
            (fx0 as f64 + 0.73 * fw, fy0 as f64 + 0.56 * fh)
        };

        let npix = self.w * self.h;
        let mut under = vec![self.init_px; npix];
        let mut spans = Vec::with_capacity(512);
        for item in &all_layers[..insert_idx] {
            self.blend_forward(&mut under, &item.sticker, &mut spans);
        }
        let mut over_trans = vec![[0.0f32, 0.0, 0.0, 1.0]; npix];
        for item in all_layers[insert_idx..].iter().rev() {
            self.blend_backward(&mut over_trans, &item.sticker, &mut spans);
        }

        let inv_cr = 1.0f64 / CR as f64;
        let inv_cg = 1.0f64 / CG as f64;
        let inv_cb = 1.0f64 / CB as f64;
        let rot = face.eye_tilt_deg.round() as i32;
        let w0_grad = (fw * 0.24).clamp(24.0, 96.0);
        let h0_grad = (fh * 0.14).clamp(16.0, 56.0);
        let mut to_insert: Vec<ArtisanSticker> = Vec::new();

        for (side_idx, (ccx, ccy)) in [left_cheek, right_cheek].into_iter().enumerate() {
            if all_layers.len() + to_insert.len() + 3 > max_total_layers {
                break;
            }
            let (cr, cg, cb, dark_frac, pink_cnt, pink_cx, pink_cy) =
                sample_mean_rgb(ccx, ccy, w0_grad * 0.35, h0_grad * 0.35);
            let has_grad_blush = (cr - cg) - ref_rg >= 5.5 && cr > cg + 8.0 && cr > cb + 12.0;
            let has_slash_blush = pink_cnt >= 8 && cr >= cg + 4.0 && cr >= cb + 8.0;
            if dark_frac >= 0.28
                || (!has_grad_blush && !has_slash_blush)
                || ref_r + ref_g + ref_b < 200.0
            {
                continue;
            }

            let (use_cx, use_cy, use_w0, use_h0, use_trs) = if has_slash_blush {
                (
                    pink_cx,
                    pink_cy,
                    (fw * 0.22).clamp(24.0, 38.0),
                    (fh * 0.12).clamp(12.0, 16.0),
                    [15i32, 12, 9],
                )
            } else {
                (ccx, ccy, w0_grad, h0_grad, [13i32, 11, 9])
            };

            let mut rings = Vec::with_capacity(3);
            for (ri, &tr) in use_trs.iter().enumerate() {
                let scale_k = 0.78f64.powi(ri as i32);
                let mut s = Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    354530,
                    use_cx + (ri as f64 - 1.0) * 0.35,
                    use_cy,
                    (use_w0 * scale_k).max(12.0),
                    (use_h0 * scale_k).max(MIN_SIZE),
                    rot,
                    tr,
                );
                clamp_sticker(&mut s);
                rings.push(s);
            }

            // 模拟叠合后对 orig_1280 误差净改善校验
            self.scan_spans(&rings[0], &mut spans);
            let mut before_sse = 0.0f64;
            let mut after_sse = 0.0f64;
            let mut cur_local = under.clone();
            let mut ring_sp = Vec::with_capacity(256);
            for rs in &rings {
                self.blend_forward(&mut cur_local, rs, &mut ring_sp);
            }
            for sp in &spans {
                let row = (sp.y as usize) * self.w;
                for x in sp.l as usize..sp.r as usize {
                    let idx = row + x;
                    if self.transparent_mode && self.fg_mask[idx] < 128 {
                        continue;
                    }
                    let ov = over_trans[idx];
                    let m = ov[3] as f64;
                    if m <= 0.10 {
                        continue;
                    }
                    let o = idx * 4;
                    let or = raw_orig[o] as f64;
                    let og = raw_orig[o + 1] as f64;
                    let ob = raw_orig[o + 2] as f64;
                    let wt = self.weight[idx] as f64;

                    let bu = under[idx];
                    let br = (ov[0] + ov[3] * bu[0]) as f64 * inv_cr - or;
                    let bg = (ov[1] + ov[3] * bu[1]) as f64 * inv_cg - og;
                    let bb = (ov[2] + ov[3] * bu[2]) as f64 * inv_cb - ob;
                    before_sse += wt * (br * br + bg * bg + bb * bb);

                    let au = cur_local[idx];
                    let ar = (ov[0] + ov[3] * au[0]) as f64 * inv_cr - or;
                    let ag = (ov[1] + ov[3] * au[1]) as f64 * inv_cg - og;
                    let ab = (ov[2] + ov[3] * au[2]) as f64 * inv_cb - ob;
                    after_sse += wt * (ar * ar + ag * ag + ab * ab);
                }
            }

            if after_sse + 120.0 < before_sse {
                for (ri, s) in rings.into_iter().enumerate() {
                    to_insert.push(ArtisanSticker {
                        sticker: s,
                        meta: SemanticLayerMeta {
                            id: String::new(),
                            name: format!("同心软腮红 #{}-{}", side_idx + 1, ri + 1),
                            group: SemanticGroup::FaceShadow,
                            color_slot: ColorSlot::SkinShadow,
                            visible: true,
                            locked: false,
                            is_glaze: false,
                            role: "soft_blush".to_string(),
                        },
                    });
                }
            }
        }

        let added = to_insert.len();
        if added > 0 {
            all_layers.splice(insert_idx..insert_idx, to_insert);
        }
        added
    }
}

/// 《诛仙绘境》核心画师引擎（封装 `wgpu` DX12/Vulkan `GpuCanvasSession` 加速器与纯实色遮挡求解管线）。
pub struct ArtisanEngine {
    accelerator: SdfAccelerator,
}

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
        354530
    } else {
        364337
    }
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

    /// Stage 1：编译极净赛璐璐色稿 `CelDraft` 供预审。
    pub fn compile_cel_draft(&self, img: &RgbaImage, opts: &DraftOptions) -> Result<CelDraft> {
        Ok(vision_compile_cel_draft(img, opts))
    }

    /// Stage 2~5：纯实色几何遮挡由底向面 (`L0..L4`) 分层求解，并导出 100% 通过 V1 校验的 `BlueprintProject`。
    pub fn generate_blueprint<F>(
        &self,
        draft: &CelDraft,
        opts: &SolveOptions,
        mut progress_cb: F,
    ) -> Result<BlueprintProject>
    where
        F: FnMut(SolveProgress),
    {
        let backend_label = format!(
            "{} ({})",
            self.accelerator.info().backend,
            self.accelerator.info().name
        );
        let max_total = opts.max_layers.clamp(1, MAX_LAYERS);

        // 1. 客单画框 / 背景模板预算扣除
        let tpl = build_template(opts.template_kind, &opts.template_cfg);
        let bg_stickers = tpl.bg_stickers;
        let fg_frame_stickers = tpl.fg_frame_stickers;
        let tpl_used = bg_stickers.len() + fg_frame_stickers.len();
        let avail_subject = max_total.saturating_sub(tpl_used).max(1);

        let complex_image = draft.regions.len() >= 48;
        let preset_cap = match opts.preset {
            QualityPreset::Lean => QualityPreset::Lean.target_cap(),
            QualityPreset::Artisan => {
                if complex_image {
                    316
                } else {
                    QualityPreset::Artisan.target_cap()
                }
            }
            QualityPreset::Master => QualityPreset::Master.target_cap(),
        }
        .min(avail_subject);
        let target_total = (tpl_used + preset_cap).min(max_total);

        let transparent_mode =
            opts.template_kind == TemplateKind::Transparent && draft.bg_mode == BgMode::Transparent;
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
        let effective_bg_mode = if transparent_mode || draft.bg_mode == BgMode::Transparent {
            BgMode::Transparent
        } else {
            BgMode::Keep
        };

        progress_cb(SolveProgress {
            stage: "stage2_smooth".into(),
            stage_name: "smooth_engine 面向原图矢量分解与 MRF 轮廓光滑拟合".into(),
            percent: 10.0,
            layers: tpl_used,
            max_layers: max_total,
            psnr: 0.0,
            backend: backend_label.clone(),
            message: format!(
                "启动 smooth_engine（mode={:?}, preset={:?}, bg={:?}, 目标 ≤{} 层，后端：{}）",
                opts.solver_mode,
                opts.preset,
                effective_bg_mode,
                target_total,
                self.accelerator.info().backend
            ),
        });

        // 可选模切外描边（仅显式指定时生效）
        let mut deferred_die_cut: Vec<ArtisanSticker> = Vec::new();
        if opts.die_cut_border != DieCutBorderKind::None && avail_subject >= 16 {
            let depth_plan = plan_depth_order(draft);
            let accent_pid = opts
                .die_cut_accent_paster_id
                .unwrap_or_else(|| choose_die_cut_accent(draft));
            deferred_die_cut = fit_smooth_ellipse_die_cut_border_colored(
                draft,
                &depth_plan,
                opts.die_cut_border,
                364341,
                accent_pid,
                16.0,
                26.0,
                &[],
                None,
            );
            let dc_cap = (avail_subject / 5).min(target_total.saturating_sub(tpl_used + 4));
            deferred_die_cut.truncate(dc_cap);
        }

        let use_tone_stack = opts.effective_tone_stack();
        let tone_reserve = if use_tone_stack && target_total >= 120 {
            (target_total / 14).clamp(16, 28)
        } else {
            0
        };
        let smooth_budget = target_total
            .saturating_sub(tpl_used + deferred_die_cut.len() + tone_reserve)
            .max(1);
        let smooth_cfg = SmoothEngineConfig {
            solver_mode: opts.solver_mode,
            preset: opts.preset,
            bg_mode: effective_bg_mode,
            max_layers: smooth_budget,
            seed: 20250401,
            allow_polish: true,
            ..Default::default()
        };

        let mut on_smooth_prog = |cur: usize, tot: usize| {
            let frac = cur as f32 / tot.max(1) as f32;
            progress_cb(SolveProgress {
                stage: "stage2_smooth".into(),
                stage_name: "smooth_engine 扫描线拟合与 MRF 轮廓光滑".into(),
                percent: 12.0 + 58.0 * frac.min(1.0),
                layers: tpl_used + cur,
                max_layers: max_total,
                psnr: 0.0,
                backend: backend_label.clone(),
                message: format!(
                    "面向原图纯实色拟合与 MRF 轮廓光滑：{}/{} 层",
                    cur, tot
                ),
            });
        };

        let smooth_out = solve_smooth_engine(
            &draft.canvas_rgba,
            Some(draft),
            &smooth_cfg,
            Some(&mut on_smooth_prog),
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
        for item in deferred_die_cut {
            if all_layers.len() + fg_frame_stickers.len() < target_total {
                all_layers.push(item);
            }
        }
        let locked_prefix = all_layers.len();
        let locked_suffix = fg_frame_stickers.len();

        let mut is_protected_vec = vec![false; smooth_out.stickers.len()];
        for &pi in &smooth_out.protected_indices {
            if pi < is_protected_vec.len() {
                is_protected_vec[pi] = true;
            }
        }
        let mut is_highlight_vec = vec![false; smooth_out.stickers.len()];
        for &hi in &smooth_out.highlight_indices {
            if hi < is_highlight_vec.len() {
                is_highlight_vec[hi] = true;
            }
        }
        let mut is_outline_vec = vec![false; smooth_out.stickers.len()];
        for &oi in &smooth_out.outline_indices {
            if oi < is_outline_vec.len() {
                is_outline_vec[oi] = true;
            }
        }
        let mut is_face_base_vec = vec![false; smooth_out.stickers.len()];
        for &fi in &smooth_out.face_base_indices {
            if fi < is_face_base_vec.len() {
                is_face_base_vec[fi] = true;
            }
        }

        let mut protected_layer_indices: Vec<usize> = Vec::new();
        let mut outline_layer_indices: Vec<usize> = Vec::new();
        for (si, mut sticker) in smooth_out.stickers.into_iter().enumerate() {
            if all_layers.len() + locked_suffix >= target_total {
                break;
            }
            if opts.skin_pink_alpha == 0 && !use_tone_stack {
                sticker.transparency = 100;
            }
            if let Some([sx0, sy0, sx1, sy1]) = clip_box {
                let is_full_bg = sticker.size_x >= (CANVAS_W as f64 - 2.0)
                    && sticker.size_y >= (CANVAS_H as f64 - 2.0);
                if !is_full_bg {
                    let (mut cx, mut cy) = sticker.center();
                    let bw = (sx1 - sx0).max(MIN_SIZE);
                    let bh = (sy1 - sy0).max(MIN_SIZE);
                    sticker.size_x = sticker.size_x.clamp(MIN_SIZE, bw.max(MIN_SIZE));
                    sticker.size_y = sticker.size_y.clamp(MIN_SIZE, bh.max(MIN_SIZE));
                    cx = cx.clamp(sx0 + sticker.size_x * 0.5, (sx1 - sticker.size_x * 0.5).max(sx0));
                    cy = cy.clamp(sy0 + sticker.size_y * 0.5, (sy1 - sticker.size_y * 0.5).max(sy0));
                    sticker = Sticker::new_centered(
                        sticker.shape_id,
                        sticker.paster_id,
                        cx,
                        cy,
                        sticker.size_x,
                        sticker.size_y,
                        sticker.rotation,
                        sticker.transparency,
                    );
                }
            }
            clamp_sticker(&mut sticker);

            let is_prot = is_protected_vec[si];
            let is_hi = is_highlight_vec[si];
            let is_ouf = is_outline_vec[si];
            let is_fb = is_face_base_vec[si];
            let is_full_bg = si == 0
                && effective_bg_mode == BgMode::Keep
                && sticker.size_x >= CANVAS_W as f64 - 2.0
                && sticker.size_y >= CANVAS_H as f64 - 2.0;

            let layer_idx = all_layers.len();
            if is_prot {
                protected_layer_indices.push(layer_idx);
            }
            if is_ouf {
                outline_layer_indices.push(layer_idx);
            }
            all_layers.push(ArtisanSticker {
                sticker,
                meta: SemanticLayerMeta {
                    id: format!("layer_{layer_idx:03}"),
                    name: if is_full_bg {
                        "背景纯实色底板".to_string()
                    } else if is_hi {
                        "实测眼神高光".to_string()
                    } else if is_prot {
                        "实测五官与微件".to_string()
                    } else if is_ouf {
                        "底框先行轮廓层".to_string()
                    } else if is_fb {
                        "独立人脸光滑基底".to_string()
                    } else {
                        format!("光滑几何贴片 #{si}")
                    },
                    group: if is_full_bg {
                        SemanticGroup::Background
                    } else if is_prot {
                        SemanticGroup::Eyes
                    } else if is_fb {
                        SemanticGroup::FaceBase
                    } else {
                        SemanticGroup::Other
                    },
                    color_slot: if is_full_bg {
                        ColorSlot::Background
                    } else if is_hi {
                        ColorSlot::Highlight
                    } else if is_prot {
                        ColorSlot::Eyes
                    } else if is_ouf {
                        ColorSlot::Lineart
                    } else if is_fb {
                        ColorSlot::Skin
                    } else {
                        ColorSlot::OutfitMain
                    },
                    visible: true,
                    locked: is_full_bg,
                    is_glaze: false,
                    role: if is_full_bg {
                        "l0_bg_base".to_string()
                    } else if is_hi {
                        "roi_highlight".to_string()
                    } else if is_prot {
                        "roi_verified".to_string()
                    } else if is_ouf {
                        "outline_under_fill".to_string()
                    } else if is_fb {
                        "face_base".to_string()
                    } else {
                        "smooth_layer".to_string()
                    },
                },
            });
        }

        for (i, s) in fg_frame_stickers.into_iter().enumerate() {
            all_layers.push(ArtisanSticker {
                sticker: s,
                meta: SemanticLayerMeta {
                    id: format!("tpl_fg_{i:02}"),
                    name: format!("画框前景边框 #{}", i + 1),
                    group: SemanticGroup::Frame,
                    color_slot: ColorSlot::Frame,
                    visible: true,
                    locked: true,
                    is_glaze: false,
                    role: "template_frame".to_string(),
                },
            });
        }

        // 2. 构建以原始对齐 1280×960 像素为目标的 `OptCanvas`，
        //    执行 1280×960 GPU 可微连续 SDF 亚像素最终抛光（--cpu-only 走 Rayon 同构回退）
        let mut oc_full = if opts.preset == QualityPreset::Master {
            OptCanvas::from_raw_orig(
                draft,
                1280,
                960,
                transparent_mode,
                opts.solver_mode,
                &bg_stickers,
                clip_box,
            )
        } else {
            OptCanvas::from_raw_orig_light(
                draft,
                1280,
                960,
                transparent_mode,
                opts.solver_mode,
                &bg_stickers,
                clip_box,
            )
        };
        oc_full.apply_hybrid_eye_boxes(draft, &smooth_out.verified_eye_boxes);

        if all_layers.len() > locked_prefix + locked_suffix + 2 {
            for &pi in protected_layer_indices.iter().chain(outline_layer_indices.iter()) {
                if pi < all_layers.len() {
                    all_layers[pi].meta.locked = true;
                }
            }
            let gpu_active = !opts.cpu_only && self.accelerator.is_gpu_active();
            let sess_full = if gpu_active {
                self.accelerator.create_canvas_session(
                    oc_full.w as u32,
                    oc_full.h as u32,
                    &oc_full.target,
                    &oc_full.weight,
                    transparent_mode,
                )
            } else {
                None
            };
            let (default_rounds, adam_steps) = match opts.preset {
                QualityPreset::Lean => (1usize, 6usize),
                QualityPreset::Artisan => (if gpu_active { 2 } else { 1 }, 8usize),
                QualityPreset::Master => (
                    if opts.cpu_only { 2 } else { 4 },
                    if opts.cpu_only { 8 } else { 20 },
                ),
            };
            let rounds = opts.sdf_rounds_override.unwrap_or(default_rounds).clamp(1, 5);
            let c0 = oc_full.render_all(
                &all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>(),
            );
            let mut best_psnr = oc_full.compute_psnr(&c0);
            let mut best_face_psnr = oc_full.compute_face_roi_psnr(&c0);

            for r in 0..rounds {
                let snapshot = all_layers.clone();
                let _ = oc_full.gpu_adam_joint_refine(
                    &mut all_layers,
                    locked_prefix,
                    locked_suffix,
                    r,
                    rounds,
                    adam_steps,
                    0,
                    &self.accelerator,
                    sess_full.as_ref(),
                );
                let cur_r = oc_full.render_all(
                    &all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>(),
                );
                let psnr_r = oc_full.compute_psnr(&cur_r);
                let face_psnr_r = oc_full.compute_face_roi_psnr(&cur_r);
                let face_degraded = match (face_psnr_r, best_face_psnr) {
                    (Some(fr), Some(bf)) => fr + 0.08 < bf,
                    _ => false,
                };
                if psnr_r + 0.05 < best_psnr || face_degraded {
                    all_layers = snapshot;
                    break;
                }
                best_psnr = psnr_r;
                if let Some(fr) = face_psnr_r {
                    best_face_psnr = Some(best_face_psnr.map_or(fr, |bf| bf.max(fr)));
                }
                progress_cb(SolveProgress {
                    stage: "stage4_sdf".into(),
                    stage_name: "1280×960 GPU 可微 SDF 亚像素最终抛光".into(),
                    percent: 72.0 + 20.0 * ((r + 1) as f32 / rounds as f32),
                    layers: all_layers.len(),
                    max_layers: max_total,
                    psnr: psnr_r,
                    backend: backend_label.clone(),
                    message: format!(
                        "1280×960 原图亚像素抛光 第 {}/{} 轮完成（{} 层，PSNR {:.2} dB）",
                        r + 1,
                        rounds,
                        all_layers.len(),
                        psnr_r
                    ),
                });
            }
            for &pi in protected_layer_indices.iter().chain(outline_layer_indices.iter()) {
                if pi < all_layers.len() {
                    all_layers[pi].meta.locked = false;
                }
            }
        }

        // 3. 按可见区域归属语义 ColorSlot 与 SemanticGroup（在 skin glaze 插入前先完成肤色槽归属，确保 recolor 与 glaze 100% 正常工作）
        let active_end_meta = all_layers.len().saturating_sub(locked_suffix);
        let mut tmp_spans = Vec::with_capacity(512);
        for item in &mut all_layers[locked_prefix.min(active_end_meta)..active_end_meta] {
            if item.meta.locked
                || item.meta.group == SemanticGroup::Background
                || item.meta.group == SemanticGroup::Frame
                || item.meta.group == SemanticGroup::SkinGlaze
                || item.meta.role == "roi_verified"
                || item.meta.role == "face_base"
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
                    if rid < 0 {
                        continue;
                    }
                    let reg = &draft.regions[rid as usize];
                    let d2 = zx_core::palette::perceptual_dist_sq(s_rgb, reg.avg_rgb) as f64;
                    let w_vote = 1.0 / (1.0 + d2 / 1200.0);
                    *slot_votes.entry(reg.slot.clone()).or_insert(0.0) += w_vote;
                    total_vote += w_vote;
                }
            }
            let hair_frac =
                slot_votes.get(&ColorSlot::HairBase).copied().unwrap_or(0.0) / total_vote.max(1e-6);
            let chosen_slot = if item.sticker.paster_id == 364341
                && item.sticker.transparency == 100
                && hair_frac >= 0.45
                && !draft
                    .face
                    .as_ref()
                    .map(|f| {
                        let (cx, cy) = item.sticker.center();
                        let w_f = (f.face_box[2] - f.face_box[0]) as f64;
                        let h_f = (f.face_box[3] - f.face_box[1]) as f64;
                        cx >= f.face_box[0] as f64 + 0.18 * w_f
                            && cx <= f.face_box[2] as f64 - 0.18 * w_f
                            && cy >= f.face_box[1] as f64 + 0.22 * h_f
                            && cy <= f.face_box[3] as f64 - 0.18 * h_f
                    })
                    .unwrap_or(false)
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
                    ColorSlot::Lineart | ColorSlot::OutfitAccent | ColorSlot::Highlight => {
                        SemanticGroup::Accessories
                    }
                    ColorSlot::OutfitMain => SemanticGroup::Outfit,
                    _ => item.meta.group,
                };
                item.meta.color_slot = best_slot;
                item.meta.group = grp;
            }
        }

        // 在阶段 4 GPU 抛光结束且语义槽归属完成后，原位执行 fit_tones 同形叠色升格 + 同心软腮红
        // （100% 保证底层与顶层几何 0.000 偏差完全重合，绝不拆开 SameShapeColorStack）
        if use_tone_stack && all_layers.len() < target_total {
            let _blush_added = oc_full.insert_concentric_soft_blush(
                &mut all_layers,
                draft,
                locked_prefix,
                locked_suffix,
                target_total,
                smooth_out.verified_eye_count,
            );
            let _tone_added = oc_full.fit_tones_color_stack(
                &mut all_layers,
                draft,
                locked_prefix,
                locked_suffix,
                target_total,
            );
        }

        // 显式启用 --skin-glaze > 0 且存在足够剩余配额时才介入可控肤色罩层（此时 FaceBase 已归属完成）
        if opts.skin_pink_alpha > 0 && all_layers.len() < target_total {
            let cap_with_glaze = target_total.saturating_sub(locked_suffix);
            if all_layers.len() < cap_with_glaze {
                let mut tmp_layers: Vec<ArtisanSticker> = all_layers
                    .drain(..all_layers.len().saturating_sub(locked_suffix))
                    .collect();
                let mut tmp_draft = draft.clone();
                tmp_draft.skin_glaze_alpha = opts.skin_pink_alpha.clamp(1, 35);
                let _ = insert_shared_skin_glaze(&mut tmp_layers, &tmp_draft, cap_with_glaze);
                tmp_layers.extend(all_layers);
                all_layers = tmp_layers;
            }
        }

        // 4. 硬配额守卫与官方 V1 Codec 严格校验
        while all_layers.len() > max_total && all_layers.len() > 1 {
            if let Some(pos) = all_layers
                .iter()
                .rposition(|l| !l.meta.locked && l.meta.role != "roi_verified")
            {
                all_layers.remove(pos);
            } else {
                all_layers.pop();
            }
        }
        if all_layers.is_empty() {
            let fallback_pid = PALETTE_IDS[find_nearest_palette_idx(draft.bg_rgb)];
            all_layers.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_RECT,
                    fallback_pid,
                    CANVAS_W as f64 * 0.5,
                    CANVAS_H as f64 * 0.5,
                    64.0,
                    64.0,
                    0,
                    100,
                ),
                meta: SemanticLayerMeta::default_for_index(0),
            });
        }

        let mut stickers: Vec<Sticker> = Vec::with_capacity(all_layers.len());
        let mut layer_meta: Vec<SemanticLayerMeta> = Vec::with_capacity(all_layers.len());
        let mut slot_primary: HashMap<String, i32> = HashMap::new();

        for (idx, mut item) in all_layers.into_iter().enumerate() {
            let keep_tone_alpha =
                use_tone_stack && matches!(item.meta.role.as_str(), "tone_stack" | "soft_blush");
            if opts.skin_pink_alpha == 0 && !item.meta.is_glaze && !keep_tone_alpha {
                item.sticker.transparency = 100;
            }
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
                "完成！共 {} 层（实测眼 {} / 嘴 {}），原图保真 {:.2} dB，官方 V1 校验 100% 通过。",
                stickers.len(),
                smooth_out.verified_eye_count,
                smooth_out.verified_mouth_count,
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
                "engine=smooth_engine, preset={:?}, mode={:?}, tone_stack={}, backend={}, orig_psnr={:.2}dB, eyes={}, mouths={}",
                opts.preset,
                opts.solver_mode,
                use_tone_stack,
                self.accelerator.info().backend,
                final_psnr,
                smooth_out.verified_eye_count,
                smooth_out.verified_mouth_count
            ),
        })
    }

    #[allow(dead_code, unused_variables, unused_mut)]
    fn generate_blueprint_legacy<F>(
        &self,
        draft: &CelDraft,
        opts: &SolveOptions,
        mut progress_cb: F,
    ) -> Result<BlueprintProject>
    where
        F: FnMut(SolveProgress),
    {
        let backend_label = format!(
            "{} ({})",
            self.accelerator.info().backend,
            self.accelerator.info().name
        );
        let max_total = opts.max_layers.clamp(1, MAX_LAYERS);

        // 1. 客单画框 / 背景模板
        let tpl = build_template(opts.template_kind, &opts.template_cfg);
        let bg_stickers = tpl.bg_stickers;
        let fg_frame_stickers = tpl.fg_frame_stickers;
        let tpl_used = bg_stickers.len() + fg_frame_stickers.len();
        let avail_subject = max_total.saturating_sub(tpl_used).max(1);

        // 复杂图在 Artisan 下允许上探至 320 层
        let complex_image = draft.regions.len() >= 48;
        let preset_cap = match opts.preset {
            QualityPreset::Lean => QualityPreset::Lean.target_cap(),
            QualityPreset::Artisan => {
                if complex_image {
                    316
                } else {
                    QualityPreset::Artisan.target_cap()
                }
            }
            QualityPreset::Master => QualityPreset::Master.target_cap(),
        }
        .min(avail_subject);
        let target_total = (tpl_used + preset_cap).min(max_total);
        let transparent_mode =
            opts.template_kind == TemplateKind::Transparent && draft.bg_mode == BgMode::Transparent;
        let is_carve = opts.solver_mode == SolverMode::FineCarve;

        progress_cb(SolveProgress {
            stage: "stage2_depth".into(),
            stage_name: "L0..L4 纯实色几何遮挡分层规划".into(),
            percent: 10.0,
            layers: tpl_used,
            max_layers: max_total,
            psnr: 0.0,
            backend: backend_label.clone(),
            message: format!(
                "启动纯实色几何遮挡求解（mode={:?}, preset={:?}, 区域={}，目标 ≤{} 层，后端：{}）",
                opts.solver_mode,
                opts.preset,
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

        let use_full_res = opts.preset == QualityPreset::Master;
        let oc_half_opt = if !use_full_res {
            Some(OptCanvas::from_draft(
                draft,
                640,
                480,
                transparent_mode,
                opts.solver_mode,
                &bg_stickers,
                clip_box,
            ))
        } else {
            None
        };
        let mut oc_full = OptCanvas::from_draft(
            draft,
            1280,
            960,
            transparent_mode,
            opts.solver_mode,
            &bg_stickers,
            clip_box,
        );

        let sess_half = if let Some(ref och) = oc_half_opt {
            if !opts.cpu_only && self.accelerator.is_gpu_active() {
                self.accelerator.create_canvas_session(
                    och.w as u32,
                    och.h as u32,
                    &och.target,
                    &och.weight,
                    transparent_mode,
                )
            } else {
                None
            }
        } else {
            None
        };
        let sess_full = if use_full_res && !opts.cpu_only && self.accelerator.is_gpu_active() {
            self.accelerator.create_canvas_session(
                oc_full.w as u32,
                oc_full.h as u32,
                &oc_full.target,
                &oc_full.weight,
                transparent_mode,
            )
        } else {
            None
        };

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
        let locked_suffix = fg_frame_stickers.len();

        // 400 层分层硬配额调度（含 `--max-layers < 80` 等比缩放与 FeatureRoi 硬保底）
        let subject_total_budget = target_total.saturating_sub(tpl_used + locked_suffix).max(1);
        let quota = compute_layer_quota(
            subject_total_budget,
            draft.bg_mode == BgMode::Keep && !transparent_mode,
            draft.face.is_some(),
        );

        // ---------------------------------------------------------------------
        // L0：多层次背景带（Keep <= 12% / Transparent = 0）、严格孤立装饰件与原生爱心
        // ---------------------------------------------------------------------
        let l0_call_budget = if quota.l0_cap > 0 {
            quota.l0_cap
        } else {
            (subject_total_budget / 16).min(8)
        };
        let poster_res = extract_l0_background_and_ornaments(draft, &depth_plan, l0_call_budget);
        let has_l0_bg = !poster_res.bg_layers.is_empty();
        let mut l0_added = 0usize;
        if quota.l0_cap > 0 {
            for item in poster_res.bg_layers {
                if l0_added >= quota.l0_cap || all_layers.len() + locked_suffix >= target_total {
                    break;
                }
                all_layers.push(item);
                l0_added += 1;
            }
        }
        let orn_cap = if quota.l0_cap > 0 {
            quota.l0_cap.saturating_sub(l0_added)
        } else {
            l0_call_budget
        };
        let mut orn_added = 0usize;
        for item in poster_res.ornament_layers {
            if orn_added >= orn_cap || all_layers.len() + locked_suffix >= target_total {
                break;
            }
            all_layers.push(item);
            orn_added += 1;
        }

        let hearts_res =
            extract_native_hearts(draft, &depth_plan, &poster_res.handled_region_ids);
        let has_native_hearts = !hearts_res.heart_layers.is_empty();
        let mut oc_half_mut = oc_half_opt;
        if has_native_hearts {
            oc_full.apply_native_heart_protection(
                draft,
                &hearts_res.handled_region_ids,
                &hearts_res.heart_layers,
            );
            if let Some(ref mut och) = oc_half_mut {
                och.apply_native_heart_protection(
                    draft,
                    &hearts_res.handled_region_ids,
                    &hearts_res.heart_layers,
                );
            }
        }
        for item in hearts_res.heart_layers {
            if all_layers.len() + locked_suffix < target_total {
                all_layers.push(item);
            }
        }

        let mut all_handled_l0 = poster_res.handled_region_ids.clone();
        all_handled_l0.extend_from_slice(&hearts_res.handled_region_ids);
        let mut handled_l0_mask = vec![false; draft.regions.len()];
        for &rid in &all_handled_l0 {
            if rid < handled_l0_mask.len() {
                handled_l0_mask[rid] = true;
            }
        }

        // L1 模切贴纸外描边（Pure Solid Transparency = 100）
        let builtin_frame_lp = depth_plan
            .ordered
            .iter()
            .find(|lp| lp.group == SemanticGroup::Frame);
        let has_builtin_diecut = builtin_frame_lp.is_some();
        let raw_border_pid = builtin_frame_lp
            .map(|lp| PALETTE_IDS[draft.recipes[draft.regions[lp.region_id].recipe_idx].base_idx])
            .unwrap_or(364341);
        let builtin_border_pid = if matches!(raw_border_pid, 364342 | 364329) {
            364341
        } else {
            raw_border_pid
        };
        let effective_die_cut = if opts.die_cut_border != DieCutBorderKind::None {
            opts.die_cut_border
        } else if has_builtin_diecut && subject_total_budget >= 48 {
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
        let mut deferred_die_cut: Vec<ArtisanSticker> =
            if effective_die_cut != DieCutBorderKind::None {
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
                    &all_handled_l0,
                    exclude_hearts_q4,
                )
            } else {
                Vec::new()
            };

        let l0_end = all_layers.len();
        let place_diecut_upfront = has_builtin_diecut && !deferred_die_cut.is_empty();
        if place_diecut_upfront {
            for item in deferred_die_cut.drain(..) {
                if all_layers.len() + locked_suffix < target_total {
                    all_layers.push(item);
                }
            }
        }
        let locked_prefix = all_layers
            .iter()
            .take_while(|l| l.meta.locked)
            .count();

        let dc_reserve = deferred_die_cut.len().min(target_total / 5);
        deferred_die_cut.truncate(dc_reserve);
        let active_cap = target_total
            .saturating_sub(dc_reserve + locked_suffix)
            .max(all_layers.len() + 1)
            .min(target_total.saturating_sub(locked_suffix));

        let subject_roi = if let Some([sx0, sy0, sx1, sy1]) = clip_box {
            [
                (sx0.floor() as u32).max(poster_res.subject_roi[0].saturating_sub(8)),
                (sy0.floor() as u32).max(poster_res.subject_roi[1].saturating_sub(8)),
                (sx1.ceil() as u32).min((poster_res.subject_roi[2] + 8).min(CANVAS_W)),
                (sy1.ceil() as u32).min((poster_res.subject_roi[3] + 8).min(CANVAS_H)),
            ]
        } else if has_l0_bg {
            poster_res.subject_roi
        } else if transparent_mode || draft.bg_mode != BgMode::Keep {
            [
                draft.fg_bbox[0].saturating_sub(12),
                draft.fg_bbox[1].saturating_sub(12),
                (draft.fg_bbox[2] + 12).min(CANVAS_W),
                (draft.fg_bbox[3] + 12).min(CANVAS_H),
            ]
        } else {
            [0, 0, CANVAS_W, CANVAS_H]
        };

        // ---------------------------------------------------------------------
        // L1..L3 结构化矢量分解（严格跳过 is_boundary_region，绝不侵占 roi_reserve！）
        // ---------------------------------------------------------------------
        let mut l1_rids: Vec<usize> = Vec::new();
        let mut l3_rids: Vec<usize> = Vec::new();
        let mut l4_rids: Vec<usize> = Vec::new();
        let min_reg_area = if is_carve { 60 } else { 95 };

        for lp in &depth_plan.ordered {
            let rid = lp.region_id;
            if (rid < handled_l0_mask.len() && handled_l0_mask[rid]) || draft.is_boundary_region(rid) {
                continue;
            }
            if lp.group == SemanticGroup::Frame {
                continue;
            }
            let reg = &draft.regions[rid];
            if reg.is_lineart || reg.area < min_reg_area {
                continue;
            }
            match lp.z_tier {
                0 => {}
                1 => l1_rids.push(rid),
                2 => {} // L2 由 build_face_base_and_shadow_layers 处理
                3 => l3_rids.push(rid),
                _ => l4_rids.push(rid),
            }
        }

        let outline_w = if transparent_mode {
            if is_carve { 4.0f32 } else { 3.4f32 }
        } else {
            0.0f32
        };

        // 硬预留 FeatureRoi 保底池与 paired_carve 配额，绝不允许 L1..L3 挤死五官高光
        let roi_hard_reserve = quota.roi_reserve.min(active_cap.saturating_sub(all_layers.len()));
        let roi_seeds = if roi_hard_reserve > 0 {
            seed_feature_rois(
                draft,
                &depth_plan,
                roi_hard_reserve.max(if subject_total_budget >= 80 { 48 } else { 6 }),
                opts.solver_mode,
            )
        } else {
            Vec::new()
        };
        let effective_roi_reserve = if quota.roi_reserve > 0 {
            quota.roi_reserve.max(roi_seeds.len().min(quota.roi_reserve + 6))
                .min(active_cap.saturating_sub(all_layers.len()) / 2)
        } else {
            0
        };
        let main_phase_cap = active_cap
            .saturating_sub(effective_roi_reserve)
            .max(all_layers.len());
        let l1_l3_end_cap = (all_layers.len() + quota.l1_l3_cap).min(main_phase_cap);

        let l1_l3_budget = l1_l3_end_cap.saturating_sub(all_layers.len());
        let l1_area: usize = l1_rids.iter().map(|&r| draft.regions[r].area).sum();
        let l3_area: usize = l3_rids.iter().map(|&r| draft.regions[r].area).sum();
        let l1_share = if l1_rids.is_empty() {
            0.0
        } else if l3_rids.is_empty() {
            1.0
        } else {
            (l1_area as f64 / (l1_area + l3_area).max(1) as f64).clamp(0.24, 0.58)
        };
        let l1_budget = ((l1_l3_budget as f64) * l1_share).round().max(if l1_rids.is_empty() { 0.0 } else { 1.0 }) as usize;
        let max_per_reg = if is_carve { 12 } else { 10 };
        let l1_seeds = seed_smooth_band_regions_with_outlines(
            draft,
            &depth_plan,
            &l1_rids,
            l1_budget.min(l1_l3_end_cap.saturating_sub(all_layers.len())),
            max_per_reg,
            outline_w,
            transparent_mode,
            "l1_seed",
        );
        for s in l1_seeds {
            if all_layers.len() < l1_l3_end_cap {
                all_layers.push(s);
            }
        }

        // L2：脸颈纯实色底形与明暗二分（不早期硬锁，允许 L3 刘海自然反压裁剪！）
        let (face_base_layers, face_shadow_layers) =
            build_face_base_and_shadow_layers(draft, &depth_plan);
        for item in face_base_layers {
            if all_layers.len() < l1_l3_end_cap {
                all_layers.push(item);
            }
        }
        for item in face_shadow_layers {
            if all_layers.len() < l1_l3_end_cap {
                all_layers.push(item);
            }
        }

        // 显式可控肤色微调：默认 skin_pink_alpha == 0 时 0 层半透明，100% 纯实色！
        if opts.skin_pink_alpha > 0 && draft.skin_glaze_alpha > 0 {
            let mut tmp_draft = draft.clone();
            tmp_draft.skin_glaze_alpha = opts.skin_pink_alpha.clamp(1, 35);
            insert_shared_skin_glaze(&mut all_layers, &tmp_draft, l1_l3_end_cap);
        }

        // 将 roi_blush 放在 L2 脸底之上，眼底层（睫毛/眼白/虹膜/瞳孔）放在 L3 前发之前使刘海可自然遮挡眼角，
        // 仅将高亮高光点 roi_highlight 与薄唇线 roi_mouth 置顶保护在主体最上层！
        let mut blush_roi_seeds = Vec::new();
        let mut eye_base_widgets = Vec::new();
        let mut top_roi_seeds = Vec::new();
        for item in roi_seeds {
            if item.meta.role == "roi_blush" {
                blush_roi_seeds.push(item);
            } else if OptCanvas::is_top_protected_widget(item.meta.role.as_str()) {
                top_roi_seeds.push(item);
            } else {
                eye_base_widgets.push(item);
            }
        }
        let mut blush_used = 0usize;
        let top_hold = top_roi_seeds.len().min(effective_roi_reserve);
        for item in blush_roi_seeds {
            if all_layers.len() < active_cap.saturating_sub(top_hold + eye_base_widgets.len().min(effective_roi_reserve)) {
                all_layers.push(item);
                blush_used += 1;
            }
        }
        let mut eye_base_used = 0usize;
        let eye_base_cap = active_cap.saturating_sub(top_hold);
        let mut active_open_eyes: Vec<String> = Vec::new();
        for item in &eye_base_widgets {
            if all_layers.len() < eye_base_cap {
                if item.meta.id.contains("left_eye") && !active_open_eyes.iter().any(|s| s == "left_eye") {
                    active_open_eyes.push("left_eye".to_string());
                } else if item.meta.id.contains("right_eye") && !active_open_eyes.iter().any(|s| s == "right_eye") {
                    active_open_eyes.push("right_eye".to_string());
                }
                all_layers.push(item.clone());
                eye_base_used += 1;
            }
        }
        let rem_roi_reserve = effective_roi_reserve.saturating_sub(blush_used + eye_base_used);
        let main_phase_cap = active_cap.saturating_sub(rem_roi_reserve).max(all_layers.len());
        let l1_l3_end_cap = l1_l3_end_cap.min(main_phase_cap);

        // L3：前发/服饰/折纸 G¹ 椭圆链 & 直边多边形结构分解
        let l3_budget = l1_l3_end_cap.saturating_sub(all_layers.len());
        let l3_seeds = seed_smooth_band_regions_with_outlines(
            draft,
            &depth_plan,
            &l3_rids,
            l3_budget,
            max_per_reg,
            outline_w,
            transparent_mode,
            "l3_seed",
        );
        for s in l3_seeds {
            if all_layers.len() < l1_l3_end_cap {
                all_layers.push(s);
            }
        }

        // L4 冷启动高光/顶层细眉
        let l4_cap = l1_l3_end_cap.saturating_sub(all_layers.len()).min(12);
        let l4_seeds = seed_smooth_band_regions(
            draft,
            &depth_plan,
            &l4_rids,
            l4_cap,
            2,
            "l4_seed",
        );
        for s in l4_seeds {
            if all_layers.len() < l1_l3_end_cap {
                all_layers.push(s);
            }
        }

        // 曲率拐点切分的 paired_carve_ellipse 曲线描边与细弧线（严格遵守 paired_carve_cap 配额）
        let carve_phase_cap = (all_layers.len() + quota.paired_carve_cap).min(main_phase_cap);
        let lineart_pairs = (quota.paired_carve_cap / 2).clamp(0, 28);
        let l3_lineart = seed_curved_lineart_arcs(draft, &depth_plan, lineart_pairs, transparent_mode);
        let mut carve_layers_used = 0usize;
        for s in l3_lineart {
            if all_layers.len() < carve_phase_cap {
                all_layers.push(s);
                carve_layers_used += 1;
            }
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

        // Stage 3A：主体补面（Master 在 1280×960 全分辨率，Artisan/Lean 在 640×480）
        let stage3_sess = if use_full_res { sess_full.as_ref() } else { sess_half.as_ref() };
        let stage3_oc = if use_full_res {
            &oc_full
        } else {
            oc_half_mut.as_ref().unwrap()
        };
        let gpu_stage3_ctx = Some((&self.accelerator, stage3_sess));

        let s3a_steps_init = match opts.preset {
            QualityPreset::Lean => 4,
            QualityPreset::Artisan => 6,
            QualityPreset::Master => 10,
        };
        stage3_oc.gpu_adam_joint_refine(
            &mut all_layers,
            locked_prefix,
            locked_suffix,
            0,
            3,
            s3a_steps_init,
            0,
            &self.accelerator,
            stage3_sess,
        );

        let rem_carve_for_s3b = quota.paired_carve_cap.saturating_sub(carve_layers_used) / 2;
        let s3a_avail = active_cap
            .saturating_sub(all_layers.len().saturating_sub(locked_suffix) + rem_roi_reserve + rem_carve_for_s3b);
        let s3a_ratio = if subject_total_budget < 40 {
            0.35
        } else {
            match opts.preset {
                QualityPreset::Lean => 0.55,
                QualityPreset::Artisan => 0.52,
                QualityPreset::Master => 0.48,
            }
        };
        let s3a_budget = ((s3a_avail as f64) * s3a_ratio).round() as usize;
        let s3a_target = (all_layers.len() + s3a_budget)
            .min(active_cap + locked_suffix - rem_roi_reserve);

        // 先用区域引导残差分裂补足主体大残差连通区，不足再用多尺度补面
        let mut s3a_split_round = 0usize;
        while all_layers.len() < s3a_target && s3a_split_round < 6 {
            let max_ins = (s3a_target - all_layers.len()).min(10);
            let added = stage3_oc.region_guided_residual_split(
                &mut all_layers,
                locked_prefix,
                locked_suffix,
                s3a_target,
                subject_roi,
                max_ins,
                is_carve,
                gpu_stage3_ctx,
            );
            s3a_split_round += 1;
            if added == 0 {
                break;
            }
        }

        let seed_cnt_s3a = if opts.cpu_only {
            110
        } else {
            match opts.preset {
                QualityPreset::Lean => 140,
                QualityPreset::Artisan => 180,
                QualityPreset::Master => 220,
            }
        };
        let mut cur_s3a_buf = stage3_oc.render_all(
            &all_layers[..all_layers.len() - locked_suffix]
                .iter()
                .map(|x| x.sticker.clone())
                .collect::<Vec<_>>(),
        );
        let mut step_s3a = 0u64;
        let mut prev_psnr_s3a = stage3_oc.compute_psnr(&cur_s3a_buf);
        let mut stall_s3a = 0usize;
        while all_layers.len() < s3a_target {
            let frac = step_s3a as f64 / s3a_budget.max(1) as f64;
            let max_sz = if frac < 0.35 { 240.0 } else { 110.0 };
            let ins_pos = all_layers.len() - locked_suffix;
            let added = stage3_oc.add_best_solid_append(
                &mut cur_s3a_buf,
                &mut all_layers,
                ins_pos,
                s3a_target,
                subject_roi,
                10.0,
                max_sz,
                seed_cnt_s3a,
                12,
                true,
                520001u64 + step_s3a.wrapping_mul(7919),
                SemanticGroup::FrontHair,
                ColorSlot::HairBase,
                "纯实色遮挡主干",
                gpu_stage3_ctx,
            );
            step_s3a += 1;
            if added == 0 {
                break;
            }
            if step_s3a % 16 == 0 {
                let p_now = stage3_oc.compute_psnr(&cur_s3a_buf);
                if p_now >= 29.0 || (p_now >= 26.8 && p_now - prev_psnr_s3a < 0.06 && {
                    stall_s3a += 1;
                    stall_s3a >= 2
                }) {
                    break;
                }
                if p_now - prev_psnr_s3a >= 0.06 {
                    stall_s3a = 0;
                }
                prev_psnr_s3a = p_now;
            }
        }

        // 大块漏缺检测与平滑完整补全清扫（在 L1..L3 与 Stage 3A 后、Stage 3B 前核查 >=600px 语义大区，绝不盖住五官/前发）
        let macro_cap = (active_cap + locked_suffix).saturating_sub(rem_roi_reserve);
        let _macro_added = stage3_oc.macro_block_completeness_sweep(
            draft,
            &depth_plan,
            &mut all_layers,
            locked_prefix,
            locked_suffix,
            macro_cap,
            transparent_mode,
            is_carve,
            gpu_stage3_ctx,
        );

        let cur_s3a =
            oc_full.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
        let psnr_s3a = oc_full.compute_psnr(&cur_s3a);
        progress_cb(SolveProgress {
            stage: "stage3_carve".into(),
            stage_name: "负空间遮挡反切与 FeatureRoi 五官精雕".into(),
            percent: 48.0,
            layers: all_layers.len(),
            max_layers: max_total,
            psnr: psnr_s3a,
            backend: backend_label.clone(),
            message: format!(
                "结构化分解与主干完成（{} 层，色稿保真 {:.2} dB），进入尖角削尖、五官硬保底与区域残差分裂",
                all_layers.len(),
                psnr_s3a
            ),
        });

        // ---------------------------------------------------------------------
        // Stage 3B：尖角削尖 + 细线补充 + FeatureRoi 硬保底注入 + 区域引导残差分裂补足 100%
        // ---------------------------------------------------------------------
        let s3b_cap = active_cap + locked_suffix;
        let full_seeds = if opts.cpu_only {
            36
        } else {
            match opts.preset {
                QualityPreset::Lean => 40,
                QualityPreset::Artisan => 56,
                QualityPreset::Master => 72,
            }
        };

        // 1) 正反色椭圆/三角削尖（发梢/翘尖月牙锐利反切，受 paired_carve_cap 约束）
        let tip_pairs = if subject_total_budget < 40 {
            0
        } else {
            match opts.preset {
                QualityPreset::Lean => 2,
                QualityPreset::Artisan => if is_carve { 5 } else { 3 },
                QualityPreset::Master => if is_carve { 8 } else { 5 },
            }
        };
        let carve_limit_cap = s3b_cap.saturating_sub(rem_roi_reserve);
        for ti in 0..tip_pairs {
            if all_layers.len() + 2 > carve_limit_cap {
                break;
            }
            let added = stage3_oc.insert_opposite_carve_tip(
                &mut all_layers,
                locked_prefix,
                locked_suffix,
                carve_limit_cap,
                subject_roi,
                full_seeds + 12,
                770001u64 + (ti as u64) * 31337,
                SemanticGroup::FrontHair,
                "发丝尖角削尖",
            );
            if added == 0 {
                break;
            }
        }

        // 2) 成对细线补充（仅限剩余 paired_carve_cap 配额）
        let extra_line_pairs = (rem_carve_for_s3b / 2).min(if opts.preset == QualityPreset::Master { 8 } else { 4 });
        if opts.outline_width > 0.25 && draft.lineart_style != LineartStyle::None {
            for li in 0..extra_line_pairs {
                if all_layers.len() + 2 > carve_limit_cap {
                    break;
                }
                let added = stage3_oc.insert_paired_carved_thin_line(
                    &mut all_layers,
                    locked_prefix,
                    locked_suffix,
                    carve_limit_cap,
                    subject_roi,
                    full_seeds,
                    840001u64 + (li as u64) * 43271,
                    SemanticGroup::Accessories,
                    "锐利细线裁切",
                    true,
                );
                if added == 0 {
                    break;
                }
            }
        }

        // 3) 仅将高光与唇线置于最顶层保护；对被遮挡/闭眼 ROI 禁止盲雕眼睛
        let mut deferred_roi_widgets: Vec<ArtisanSticker> = Vec::new();
        let ins_roi_pos = all_layers.len().saturating_sub(locked_suffix);
        let mut roi_inserted = 0usize;
        let roi_hard_limit = s3b_cap;
        for item in top_roi_seeds {
            if all_layers.len() + deferred_roi_widgets.len() >= roi_hard_limit {
                break;
            }
            if OptCanvas::is_top_protected_widget(item.meta.role.as_str()) {
                deferred_roi_widgets.push(item);
            } else {
                all_layers.insert(ins_roi_pos + roi_inserted, item);
                roi_inserted += 1;
            }
        }

        let detail_rois: Vec<FeatureRoi> = oc_full
            .feature_rois
            .iter()
            .filter(|r| {
                if r.name == "face" {
                    return false;
                }
                if r.name == "left_eye" || r.name == "right_eye" {
                    return active_open_eyes.iter().any(|e| e == &r.name);
                }
                true
            })
            .cloned()
            .collect();
        if subject_total_budget >= 40 {
            for (ri, roi) in detail_rois.iter().enumerate() {
                let roi_iters = match opts.preset {
                    QualityPreset::Lean => 1,
                    QualityPreset::Artisan => (roi.budget_hint / 4).clamp(1, 2),
                    QualityPreset::Master => (roi.budget_hint / 3).clamp(1, 3),
                };
                let grp = if roi.name.contains("eye") {
                    SemanticGroup::Eyes
                } else {
                    SemanticGroup::FaceLineart
                };
                let slot = if roi.name.contains("eye") {
                    ColorSlot::Eyes
                } else {
                    ColorSlot::Lineart
                };
                for step_i in 0..roi_iters {
                    if all_layers.len() + deferred_roi_widgets.len() >= s3b_cap {
                        break;
                    }
                    let added = stage3_oc.insert_depth_aware_solid(
                        &mut all_layers,
                        locked_prefix,
                        locked_suffix,
                        s3b_cap.saturating_sub(deferred_roi_widgets.len()),
                        roi.bbox,
                        roi.min_prim_px.max(10.0),
                        roi.max_prim_px.max(24.0),
                        4,
                        full_seeds,
                        8,
                        false,
                        880001u64 + (ri as u64) * 99991 + (step_i as u64) * 13331,
                        grp,
                        slot.clone(),
                        "五官特征精雕",
                        gpu_stage3_ctx,
                    );
                    if added == 0 {
                        break;
                    }
                }
            }
        }

        // 4) 区域引导残差分裂补足剩余预算至 100%，并在高能连通域耗尽后以深度感知补全填满至 rem_cap
        let rem_cap = s3b_cap.saturating_sub(deferred_roi_widgets.len());
        let max_tail_splits = if subject_total_budget < 40 {
            2
        } else {
            rem_cap.saturating_sub(all_layers.len())
        };
        let mut tail_added = 0usize;
        while all_layers.len() < rem_cap && tail_added < max_tail_splits {
            let step_max = (rem_cap - all_layers.len()).min(max_tail_splits - tail_added).min(12);
            let added = stage3_oc.region_guided_residual_split(
                &mut all_layers,
                locked_prefix,
                locked_suffix,
                rem_cap,
                subject_roi,
                step_max,
                is_carve,
                gpu_stage3_ctx,
            );
            tail_added += added;
            if added == 0 {
                break;
            }
        }
        let mut fill_step = 0u64;
        let mut fill_misses = 0usize;
        while all_layers.len() < rem_cap && tail_added < max_tail_splits && fill_misses < 3 {
            let frac = fill_step as f64 / max_tail_splits.max(1) as f64;
            let (min_sz, max_sz) = if frac < 0.45 { (10.0, 96.0) } else { (10.0, 48.0) };
            let added = stage3_oc.insert_depth_aware_solid(
                &mut all_layers,
                locked_prefix,
                locked_suffix,
                rem_cap,
                subject_roi,
                min_sz,
                max_sz,
                5,
                full_seeds,
                10,
                false,
                910001u64 + fill_step.wrapping_mul(17389),
                SemanticGroup::FrontHair,
                ColorSlot::HairBase,
                "残差深度精修补面",
                gpu_stage3_ctx,
            );
            fill_step += 1;
            tail_added += added;
            if added == 0 {
                fill_misses += 1;
            } else {
                fill_misses = 0;
            }
        }

        // 将完整五官微件组（睫毛→眼白→虹膜→亮半月→瞳孔→唇线→高光）保护在主体最上层，绝不被 L2/L3 或残差补面盖死
        let hi_ins = all_layers.len().saturating_sub(locked_suffix);
        for (hi_i, item) in deferred_roi_widgets.into_iter().enumerate() {
            if all_layers.len() < s3b_cap {
                all_layers.insert(hi_ins + hi_i, item);
            }
        }

        // ---------------------------------------------------------------------
        // Stage 4：GPU 可微连续 SDF Adam 联合精修 + aa_eps 退火 + 滑窗 Z 序 + 残差分裂重生
        //   Master 全程 1280×960 (`scale = 1.0`)；Artisan/Lean 在 640×480 优化后投影回 1280×960
        // ---------------------------------------------------------------------
        let raw_rounds = opts
            .sdf_rounds_override
            .unwrap_or_else(|| opts.preset.refine_rounds());
        let rounds = if opts.cpu_only && opts.preset == QualityPreset::Master && opts.sdf_rounds_override.is_none() {
            3
        } else {
            raw_rounds
        }
        .clamp(1, 8);

        let adam_steps = match opts.preset {
            QualityPreset::Lean => 5,
            QualityPreset::Artisan => 8,
            QualityPreset::Master => if opts.cpu_only { 8 } else { 10 },
        };
        let respawn_rounds = match opts.preset {
            QualityPreset::Lean => 0,
            QualityPreset::Artisan => 1,
            QualityPreset::Master => if opts.cpu_only { 1 } else { 2 },
        };
        let z_window = match opts.preset {
            QualityPreset::Lean => 1,
            QualityPreset::Artisan => 2,
            QualityPreset::Master => 3,
        };

        let refine_oc = stage3_oc;
        let refine_sess = stage3_sess;
        let mut prev_weighted_psnr = {
            let c = refine_oc.render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
            refine_oc.compute_weighted_psnr(&c)
        };
        let mut low_delta_streak = 0usize;

        for r in 0..rounds {
            let contribs = refine_oc.gpu_adam_joint_refine(
                &mut all_layers,
                locked_prefix,
                locked_suffix,
                r,
                rounds,
                adam_steps,
                z_window,
                &self.accelerator,
                refine_sess,
            );

            if r < respawn_rounds && all_layers.len() > locked_prefix + locked_suffix + 8 {
                let pruned_r =
                    refine_oc.prune_dead_layers(&mut all_layers, locked_prefix, locked_suffix);
                let active_end = all_layers.len().saturating_sub(locked_suffix);
                if pruned_r == 0 && active_end > locked_prefix + 16 && subject_total_budget >= 40 {
                    // 温和淘汰贡献最低的 2~8 层普通填充向区域残差重生
                    let mut idxs: Vec<usize> = (locked_prefix..active_end)
                        .filter(|&k| {
                            let role = all_layers[k].meta.role.as_str();
                            !all_layers[k].meta.locked
                                && !all_layers[k].meta.is_glaze
                                && !role.starts_with("roi_")
                                && role != "paired_carve"
                                && role != "paired_carve_ellipse"
                                && role != "smooth_arc_crescent"
                                && role != "l0_arc_crescent"
                                && role != "opposite_carve_base"
                                && role != "opposite_carve_cut"
                        })
                        .collect();
                    idxs.sort_by(|&a, &b| {
                        let sa = contribs[a] * (1.0 + 0.0004 * all_layers[a].sticker.area());
                        let sb = contribs[b] * (1.0 + 0.0004 * all_layers[b].sticker.area());
                        sa.total_cmp(&sb)
                    });
                    let n_drop = (idxs.len() / 20).clamp(2, 8);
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
                }

                let max_respawn = (s3b_cap.saturating_sub(all_layers.len())).min(
                    if subject_total_budget < 40 { 1 } else { 12 },
                );
                if max_respawn > 0 {
                    let added_res = refine_oc.region_guided_residual_split(
                        &mut all_layers,
                        locked_prefix,
                        locked_suffix,
                        s3b_cap,
                        subject_roi,
                        max_respawn,
                        is_carve,
                        gpu_stage3_ctx,
                    );
                    if added_res < max_respawn && subject_total_budget >= 40 {
                        for (ri, roi) in detail_rois.iter().enumerate() {
                            if all_layers.len() >= s3b_cap {
                                break;
                            }
                            let _ = refine_oc.insert_depth_aware_solid(
                                &mut all_layers,
                                locked_prefix,
                                locked_suffix,
                                s3b_cap,
                                roi.bbox,
                                roi.min_prim_px.max(10.0),
                                roi.max_prim_px.max(24.0),
                                4,
                                full_seeds,
                                8,
                                false,
                                970001u64 + (r as u64) * 100003 + (ri as u64) * 19997,
                                SemanticGroup::Accessories,
                                ColorSlot::OutfitMain,
                                "纯实色热点重生",
                                gpu_stage3_ctx,
                            );
                        }
                    }
                    let mut sub_step = 0u64;
                    while all_layers.len() < s3b_cap && sub_step < 4 {
                        let added_sub = refine_oc.insert_depth_aware_solid(
                            &mut all_layers,
                            locked_prefix,
                            locked_suffix,
                            s3b_cap,
                            subject_roi,
                            10.0,
                            64.0,
                            4,
                            full_seeds,
                            8,
                            false,
                            990001u64 + (r as u64) * 100003 + sub_step * 27193,
                            SemanticGroup::FrontHair,
                            ColorSlot::HairBase,
                            "全局热点补全重生",
                            gpu_stage3_ctx,
                        );
                        sub_step += 1;
                        if added_sub == 0 {
                            break;
                        }
                    }
                }

                // 仅保持眼神高光圆点与薄唇线位于当前活跃层顶层（不把眼白/虹膜拉到前发之上）
                let active_end_now = all_layers.len().saturating_sub(locked_suffix);
                if active_end_now > locked_prefix {
                    let mut normal_mid = Vec::with_capacity(active_end_now - locked_prefix);
                    let mut top_hi = Vec::new();
                    for item in all_layers.drain(locked_prefix..active_end_now) {
                        if OptCanvas::is_top_protected_widget(item.meta.role.as_str()) {
                            top_hi.push(item);
                        } else {
                            normal_mid.push(item);
                        }
                    }
                    let mut rebuilt = Vec::with_capacity(normal_mid.len() + top_hi.len());
                    rebuilt.extend(normal_mid);
                    rebuilt.extend(top_hi);
                    all_layers.splice(locked_prefix..locked_prefix, rebuilt);
                }
            }

            let cur_r = refine_oc
                .render_all(&all_layers.iter().map(|x| x.sticker.clone()).collect::<Vec<_>>());
            let psnr_r = refine_oc.compute_psnr(&cur_r);
            let w_psnr_r = refine_oc.compute_weighted_psnr(&cur_r);
            let delta_w = w_psnr_r - prev_weighted_psnr;
            prev_weighted_psnr = w_psnr_r;

            let pct = 56.0 + 36.0 * ((r + 1) as f32 / rounds.max(1) as f32);
            progress_cb(SolveProgress {
                stage: "stage4_sdf".into(),
                stage_name: "GPU 可微 SDF Adam 连续精修与 Z 序重排".into(),
                percent: pct.min(92.0),
                layers: all_layers.len(),
                max_layers: max_total,
                psnr: psnr_r,
                backend: backend_label.clone(),
                message: format!(
                    "第 {}/{} 轮 GPU Adam 连续精修完成（{} 层，保真 {:.2} dB，加权 PSNR {:.2} dB，Δ={:+.3} dB）",
                    r + 1,
                    rounds,
                    all_layers.len(),
                    psnr_r,
                    w_psnr_r,
                    delta_w
                ),
            });

            if r >= 2 && r >= respawn_rounds {
                if delta_w < 0.01 {
                    low_delta_streak += 1;
                    if low_delta_streak >= 2 {
                        break;
                    }
                } else {
                    low_delta_streak = 0;
                }
            }
        }

        // ---------------------------------------------------------------------
        // Stage 5：1280×960 全分辨率精确可见性剪枝（兜底 >= 1 层）+ 硬预算校对 + V1 Codec 校验
        // ---------------------------------------------------------------------
        let pruned = oc_full.prune_dead_layers(&mut all_layers, locked_prefix, locked_suffix);
        if !deferred_die_cut.is_empty() {
            let dc_ins = l0_end.min(all_layers.len());
            for (di, item) in deferred_die_cut.into_iter().enumerate() {
                if all_layers.len() < max_total {
                    all_layers.insert(dc_ins + di, item);
                }
            }
        }
        // 硬配额终极守卫：确保任何情况下 1 <= layers.len() <= max_total
        while all_layers.len() > max_total && all_layers.len() > 1 {
            if let Some(pos) = all_layers.iter().rposition(|l| {
                !l.meta.locked && !l.meta.role.starts_with("roi_")
            }) {
                all_layers.remove(pos);
            } else {
                all_layers.pop();
            }
        }

        // 强制兜底：极端纯白极简图也必须保留 >= 1 层合法贴纸
        if all_layers.is_empty() {
            let fallback_pid = PALETTE_IDS[find_nearest_palette_idx(draft.bg_rgb)];
            all_layers.push(ArtisanSticker {
                sticker: Sticker::new_centered(
                    SHAPE_RECT,
                    fallback_pid,
                    CANVAS_W as f64 * 0.5,
                    CANVAS_H as f64 * 0.5,
                    64.0,
                    64.0,
                    0,
                    100,
                ),
                meta: SemanticLayerMeta::default_for_index(0),
            });
        }

        // 按覆盖区域从 CelDraft 为主体贴纸精准归属语义 ColorSlot 与 SemanticGroup
        let active_end_meta = all_layers.len().saturating_sub(locked_suffix);
        let mut tmp_spans = Vec::with_capacity(512);
        for item in &mut all_layers[locked_prefix.min(active_end_meta)..active_end_meta] {
            if item.meta.locked
                || item.meta.group == SemanticGroup::Background
                || item.meta.group == SemanticGroup::Frame
                || item.meta.group == SemanticGroup::SkinGlaze
                || item.meta.role == "paired_carve"
                || item.meta.role.starts_with("roi_")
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
                    if rid < 0 {
                        continue;
                    }
                    let reg = &draft.regions[rid as usize];
                    let d2 = zx_core::palette::perceptual_dist_sq(s_rgb, reg.avg_rgb) as f64;
                    let w_vote = 1.0 / (1.0 + d2 / 1200.0);
                    *slot_votes.entry(reg.slot.clone()).or_insert(0.0) += w_vote;
                    total_vote += w_vote;
                }
            }
            let hair_frac =
                slot_votes.get(&ColorSlot::HairBase).copied().unwrap_or(0.0) / total_vote.max(1e-6);
            let chosen_slot = if item.sticker.paster_id == 364341
                && item.sticker.transparency == 100
                && hair_frac >= 0.45
                && !draft
                    .face
                    .as_ref()
                    .map(|f| {
                        let (cx, cy) = item.sticker.center();
                        let w_f = (f.face_box[2] - f.face_box[0]) as f64;
                        let h_f = (f.face_box[3] - f.face_box[1]) as f64;
                        cx >= f.face_box[0] as f64 + 0.18 * w_f
                            && cx <= f.face_box[2] as f64 - 0.18 * w_f
                            && cy >= f.face_box[1] as f64 + 0.22 * h_f
                            && cy <= f.face_box[3] as f64 - 0.18 * h_f
                    })
                    .unwrap_or(false)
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
            if opts.skin_pink_alpha == 0 && !item.meta.is_glaze {
                item.sticker.transparency = 100;
            }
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
                "完成！共 {} 层（精简 {} 废层），纯实色遮挡色稿保真 {:.2} dB，官方 V1 校验 100% 通过。",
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
                "preset={:?}, mode={:?}, backend={}, cel_psnr={:.2}dB, pruned={}",
                opts.preset,
                opts.solver_mode,
                self.accelerator.info().backend,
                final_psnr,
                pruned
            ),
        })
    }

    /// 局部框选 ROI 纯实色精修：仅针对相交于 `roi=[x0,y0,x1,y1]` 的贴纸做 `GpuCanvasSession` 精细贴边，
    /// 并补充 ≤6 层纯实色 (`Transparency = 100`) 细节，保持公开 API 严格兼容。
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
                solver_mode: opts.solver_mode,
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
            opts.solver_mode,
            &[],
            None,
        );
        let sess = if !opts.cpu_only && self.accelerator.is_gpu_active() {
            self.accelerator.create_canvas_session(
                oc.w as u32,
                oc.h as u32,
                &oc.target,
                &oc.weight,
                transparent_mode,
            )
        } else {
            None
        };
        let gpu_ctx = Some((&self.accelerator, sess.as_ref()));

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
            if !overlaps
                || l.meta.group == SemanticGroup::Background
                || l.meta.group == SemanticGroup::Frame
            {
                l.meta.locked = true;
            }
        }

        let target_n = (layers.len() + 6).min(opts.max_layers.clamp(1, MAX_LAYERS));
        let budget_rem = target_n.saturating_sub(layers.len());
        let mut added = oc.region_guided_residual_split(
            &mut layers,
            0,
            0,
            target_n,
            roi,
            budget_rem,
            opts.solver_mode == SolverMode::FineCarve,
            gpu_ctx,
        );
        if added > 0 {
            let mut step = 0u64;
            while layers.len() < target_n {
                let inc = oc.insert_depth_aware_solid(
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
                    false,
                    555001u64 + step * 31337,
                    SemanticGroup::Other,
                    ColorSlot::OutfitMain,
                    "局部框选纯实色精修",
                    gpu_ctx,
                );
                step += 1;
                if inc == 0 {
                    break;
                }
                added += inc;
            }
        }
        if added > 0 || layers.len() > 2 {
            oc.gpu_adam_joint_refine(
                &mut layers,
                0,
                0,
                1,
                2,
                10,
                2,
                &self.accelerator,
                sess.as_ref(),
            );
        }

        let use_tone_stack = opts.effective_tone_stack();
        for (i, l) in layers.iter_mut().enumerate() {
            let keep_tone_alpha =
                use_tone_stack && matches!(l.meta.role.as_str(), "tone_stack" | "soft_blush");
            if opts.skin_pink_alpha == 0 && !l.meta.is_glaze && !keep_tone_alpha {
                l.sticker.transparency = 100;
            }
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

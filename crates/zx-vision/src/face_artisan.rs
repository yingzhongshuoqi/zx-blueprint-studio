//! 去刚性五官模板引导引擎（`face_artisan`）：
//!
//! 彻底移除“同心圆眼球 + 固定三角眼尾 + 72% 腮红/10×10 鼻点”刚性五官图章，
//! 改为基于像素残差与局部语义的 `FeatureRoi` 显著性引导与带非对称自动豁免的 `SymmetryPairHint`，
//! 由纯实色几何求解器在 ROI 内自底向顶真实拟合双眼、嘴唇、鼻尖与眉毛。

use crate::cel_compiler::CelDraft;
use serde::{Deserialize, Serialize};
use zx_core::palette::{ColorSlot, SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W};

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

    // 1. 脸部总 ROI（轮廓线保护权重 16..=28×）
    let face_ang = estimate_roi_angularity(draft, face.face_box, 0.30);
    bundle.feature_rois.push(FeatureRoi {
        name: "face".to_string(),
        bbox: face.face_box,
        weight_mul: (20.0 * scale_boost).clamp(16.0, 28.0),
        min_prim_px: 12.0,
        max_prim_px: (fw as f64 * 0.45).clamp(24.0, 80.0),
        budget_hint: if face_frac < 0.04 { 18 } else { 14 },
        angularity: face_ang,
    });

    // 2. 双眼 ROI（高显著性倍率 60..=110×，允许 10px 最小图元进入纯实色像素级拟合）
    for (name, opt_box) in [("left_eye", face.left_eye), ("right_eye", face.right_eye)] {
        if let Some(eb) = opt_box {
            let ew = eb[2].saturating_sub(eb[0]).max(1) as f64;
            let eh = eb[3].saturating_sub(eb[1]).max(1) as f64;
            let ang = estimate_roi_angularity(draft, eb, face_ang * 0.7);
            bundle.feature_rois.push(FeatureRoi {
                name: name.to_string(),
                bbox: eb,
                weight_mul: (76.0 * scale_boost).clamp(60.0, 110.0),
                min_prim_px: 10.0,
                max_prim_px: (ew.max(eh) * 0.85).clamp(24.0, 80.0),
                budget_hint: if face_frac < 0.04 { 12 } else { 10 },
                angularity: ang,
            });
        }
    }

    // 3. 嘴部 ROI（高显著性倍率 45..=70×）
    if let Some(mb) = face.mouth_box {
        let mw = mb[2].saturating_sub(mb[0]).max(1) as f64;
        let mh = mb[3].saturating_sub(mb[1]).max(1) as f64;
        let ang = estimate_roi_angularity(draft, mb, face_ang * 0.65);
        bundle.feature_rois.push(FeatureRoi {
            name: "mouth".to_string(),
            bbox: mb,
            weight_mul: (52.0 * scale_boost).clamp(45.0, 70.0),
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

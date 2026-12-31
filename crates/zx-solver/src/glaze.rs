//! 可控肤色罩层模块（`glaze`）：
//! 1. **默认 100% 纯实色铁律**：当 `skin_glaze_alpha == 0`（默认）时，完全不插入任何半透明罩色层，
//!    全部图层保持 `Transparency = 100` 纯实色遮挡。
//! 2. **显式可控肤色微调特例**：仅当用户显式传入 `skin_glaze_alpha > 0`（`1..=35`）且人脸肤色与
//!    官方 20 色最近实色 ΔE2000 > 8.0 时，才允许在 `L2` 脸底之上、`L3` 前发/双眼/衣领**下方**
//!    插入至多 1 层严格位于 `FaceBase` 内部、零溢出的洁净椭圆肤罩。
//! 3. **禁用其余独立半透明罩层**：`insert_shared_canonical_glazes` 默认全部禁用，返回 `0`。

use zx_core::palette::{
    clamp_sticker, delta_e2000, eval_shape_sdf, find_nearest_palette_idx_lab, ColorSlot,
    SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_W, PALETTE_RGB, SHAPE_ELLIPSE,
};
use zx_vision::{ArtisanSticker, CelDraft, DepthPlan};

/// 仅当 `skin_glaze_alpha > 0`（`1..=35`）且肤色 ΔE2000 > 8.0 时，在 `L2` 脸底之上、`L3` 前发/五官下方
/// 插入**至多 1 张**严格位于 `FaceBase` 内部的洁净肤罩（绝不外溢到下巴/衣领）。
pub fn insert_shared_skin_glaze(
    layers: &mut Vec<ArtisanSticker>,
    draft: &CelDraft,
    max_total_layers: usize,
) -> usize {
    if draft.skin_glaze_alpha <= 0
        || layers.len() >= max_total_layers
        || layers.iter().any(|l| l.meta.group == SemanticGroup::SkinGlaze)
    {
        return 0;
    }

    let mut sx0 = CANVAS_W;
    let mut sy0 = CANVAS_H;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    let mut has_skin = false;
    let mut skin_below_face = 0usize;
    let mut skin_rgb_sum = [0u64; 3];
    let mut skin_rgb_area = 0u64;

    for reg in &draft.regions {
        if (reg.is_skin_glaze_member || reg.slot == ColorSlot::Skin) && reg.area >= 260 {
            if let Some(f) = &draft.face {
                let fw = f.face_box[2].saturating_sub(f.face_box[0]);
                let fh = f.face_box[3].saturating_sub(f.face_box[1]);
                let in_head_neck = reg.bbox[2] > f.face_box[0].saturating_sub(fw / 6)
                    && reg.bbox[0] < (f.face_box[2] + fw / 6).min(CANVAS_W)
                    && reg.bbox[3] > f.face_box[1].saturating_sub(fh / 8)
                    && reg.bbox[1] < (f.face_box[3] + (fh * 75) / 100).min(CANVAS_H);
                if !in_head_neck {
                    continue;
                }
                if reg.bbox[1] >= f.face_box[3].saturating_sub(12) {
                    skin_below_face += reg.area;
                }
            }
            has_skin = true;
            sx0 = sx0.min(reg.bbox[0]);
            sy0 = sy0.min(reg.bbox[1]);
            sx1 = sx1.max(reg.bbox[2]);
            sy1 = sy1.max(reg.bbox[3]);
            let a = reg.area as u64;
            skin_rgb_sum[0] += reg.avg_rgb[0] as u64 * a;
            skin_rgb_sum[1] += reg.avg_rgb[1] as u64 * a;
            skin_rgb_sum[2] += reg.avg_rgb[2] as u64 * a;
            skin_rgb_area += a;
        }
    }
    if skin_rgb_area > 0 {
        let avg_skin = [
            (skin_rgb_sum[0] / skin_rgb_area) as u8,
            (skin_rgb_sum[1] / skin_rgb_area) as u8,
            (skin_rgb_sum[2] / skin_rgb_area) as u8,
        ];
        let nearest = PALETTE_RGB[find_nearest_palette_idx_lab(avg_skin)];
        if delta_e2000(avg_skin, nearest) <= 8.0 {
            return 0;
        }
    }
    if let Some(f) = &draft.face {
        if !has_skin {
            return 0;
        }
        let fw = f.face_box[2].saturating_sub(f.face_box[0]);
        let fh = f.face_box[3].saturating_sub(f.face_box[1]);
        sx0 = sx0.max(f.face_box[0].saturating_sub(fw / 8));
        sy0 = sy0.max(f.face_box[1].saturating_sub(fh / 10));
        sx1 = sx1.min((f.face_box[2] + fw / 8).min(CANVAS_W));
        if skin_below_face >= 1_200 {
            sy1 = sy1.min((f.face_box[3] + (fh * 72) / 100).min(CANVAS_H));
        } else {
            sy1 = sy1.min(f.face_box[3].saturating_sub(4));
        }
    }
    if !has_skin || sx1 <= sx0 + 12 || sy1 <= sy0 + 12 {
        return 0;
    }

    let mut insert_idx = 0usize;
    let mut found_face = false;
    for (i, item) in layers.iter().enumerate() {
        match item.meta.group {
            SemanticGroup::FaceBase | SemanticGroup::FaceShadow | SemanticGroup::FaceLineart => {
                insert_idx = i + 1;
                found_face = true;
            }
            SemanticGroup::Eyes
            | SemanticGroup::FrontHair
            | SemanticGroup::Accessories
            | SemanticGroup::Frame
                if found_face =>
            {
                break;
            }
            _ => {}
        }
    }
    if !found_face {
        return 0;
    }

    let glaze_pid = draft.skin_glaze_paster_id;
    let glaze_alpha = draft.skin_glaze_alpha.clamp(1, 35);
    let base_cx = 0.5 * (sx0 + sx1) as f64;
    let base_cy = 0.5 * (sy0 + sy1) as f64;
    let base_w = ((sx1 - sx0) as f64 * 0.98).max(16.0);
    let base_h = ((sy1 - sy0) as f64 * 0.98).max(16.0);
    let rot = draft
        .face
        .as_ref()
        .map(|f| f.eye_tilt_deg.round() as i32)
        .unwrap_or(0);

    // 严格位于 FaceBase 内部的三态掩码拟合（绝不外溢到下巴外沿/衣领/背景！）
    let pad = 32u32;
    let bx0 = sx0.saturating_sub(pad);
    let by0 = sy0.saturating_sub(pad);
    let bx1 = (sx1 + pad).min(CANVAS_W);
    let by1 = (sy1 + pad).min(CANVAS_H);
    let step = 4usize;
    let mut best_s = Sticker::new_centered(
        SHAPE_ELLIPSE,
        glaze_pid,
        base_cx,
        base_cy,
        base_w,
        base_h,
        rot,
        glaze_alpha,
    );
    let score_skin_glaze = |s: &Sticker| -> (f64, usize, usize) {
        let (cx, cy) = s.center();
        let mut hit_in = 0usize;
        let mut miss_in = 0usize;
        let mut hit_out = 0usize;
        let mut pen_out = 0.0f64;
        let mut y = by0 as usize;
        while y < by1 as usize {
            let row = y * CANVAS_W as usize;
            let mut x = bx0 as usize;
            while x < bx1 as usize {
                let rid = draft.label_map[row + x];
                let (state, out_w) = if rid < 0 {
                    (0u8, 1.5f64)
                } else {
                    let reg = &draft.regions[rid as usize];
                    if reg.is_skin_glaze_member
                        || reg.slot == ColorSlot::Skin
                        || reg.slot == ColorSlot::SkinShadow
                    {
                        (1u8, 0.0)
                    } else if reg.is_lineart
                        || reg.slot == ColorSlot::HairBase
                        || reg.slot == ColorSlot::HairShadow
                        || reg.slot == ColorSlot::Eyes
                        || reg.slot == ColorSlot::OutfitAccent
                    {
                        (2u8, 0.0)
                    } else if reg.slot == ColorSlot::OutfitMain {
                        (0u8, 2.5)
                    } else {
                        (0u8, 1.5)
                    }
                };
                let inside = eval_shape_sdf(
                    s.shape_id,
                    x as f32 + 0.5,
                    y as f32 + 0.5,
                    cx as f32,
                    cy as f32,
                    s.size_x as f32,
                    s.size_y as f32,
                    s.rotation as f32,
                ) <= 0.0;
                if state == 1 {
                    if inside {
                        hit_in += 1;
                    } else {
                        miss_in += 1;
                    }
                } else if state == 0 && inside {
                    hit_out += 1;
                    pen_out += out_w;
                }
                x += step;
            }
            y += step;
        }
        let sc = (hit_in as f64) * 4.5 - (miss_in as f64) * 4.8 - pen_out * 30.0;
        (sc, hit_in, hit_out)
    };

    let (mut best_sc, mut best_hit, mut best_out) = score_skin_glaze(&best_s);
    for &(kw, kh) in &[(0.72, 0.72), (0.82, 0.82), (0.90, 0.90), (0.98, 0.96), (1.04, 1.02)] {
        let mut c = Sticker::new_centered(
            SHAPE_ELLIPSE,
            glaze_pid,
            base_cx,
            base_cy,
            (base_w * kw).max(16.0),
            (base_h * kh).max(16.0),
            rot,
            glaze_alpha,
        );
        clamp_sticker(&mut c);
        let (sc, hi, ho) = score_skin_glaze(&c);
        if sc > best_sc {
            best_sc = sc;
            best_s = c;
            best_hit = hi;
            best_out = ho;
        }
    }
    for &d in &[16.0f64, 8.0, 4.0, 2.0, 1.0] {
        for _ in 0..2 {
            let mut imp = false;
            let (cx, cy) = best_s.center();
            let props = [
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy, (best_s.size_x + d * 1.4).max(16.0), best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy, (best_s.size_x - d * 1.4).max(16.0), best_s.size_y, best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy, best_s.size_x, (best_s.size_y + d * 1.4).max(16.0), best_s.rotation, glaze_alpha),
                Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy, best_s.size_x, (best_s.size_y - d * 1.4).max(16.0), best_s.rotation, glaze_alpha),
            ];
            for mut c in props {
                clamp_sticker(&mut c);
                let (sc, hi, ho) = score_skin_glaze(&c);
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

    if best_hit < 12 || best_out * 100 > (best_hit + best_out).max(1) * 8 {
        return 0;
    }

    let meta = SemanticLayerMeta {
        id: "skin_shared_glaze_0".to_string(),
        name: format!("可控洁净肤罩（{}%）", glaze_alpha),
        group: SemanticGroup::SkinGlaze,
        color_slot: ColorSlot::Skin,
        visible: true,
        locked: true,
        is_glaze: true,
        role: "shared_skin_glaze".to_string(),
    };

    layers.insert(insert_idx, ArtisanSticker { sticker: best_s, meta });
    1
}

/// 纯实色几何遮挡管线下全面禁用独立半透明规范罩色层，保留签名兼容并返回 `0`。
pub fn insert_shared_canonical_glazes(
    _layers: &mut Vec<ArtisanSticker>,
    _draft: &CelDraft,
    _plan: &DepthPlan,
    _max_total_layers: usize,
) -> usize {
    0
}

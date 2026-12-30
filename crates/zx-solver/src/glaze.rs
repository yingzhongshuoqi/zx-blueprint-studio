//! 共享罩色层优化（`glaze`）：
//! 1. **白言言经典肤色共享罩层**：脸底、脸影、鼻影、暖深红微笑微线统一用 100% 不透明象牙白打底，
//!    顶层仅放 1 张柔润半透明樱粉/暖米罩层（位于 `Z7 眉眼高光` 与 `Z8 前发刘海` 之下），
//!    彻底杜绝拼缝与冷白胶布印！
//! 2. **通用整区非重叠共享罩层**：对皇家蓝衣帽（`藏蓝 + 固定%玫红`）、统一冰蓝发影（`象牙白 + 固定%藏蓝`）等
//!    双层规范配方，底层全部用 100% 不透明基底色铺满（重叠 100% 隐形），上方仅叠加严格互不重叠的
//!    固定透明度罩色层（严禁越出 `fg_mask` 且严禁两张罩层互相叠压变黑！），呈现出丝绒般统一的极净色面。

use zx_core::palette::{
    clamp_sticker, eval_shape_sdf, ColorSlot, SemanticGroup, SemanticLayerMeta, Sticker, CANVAS_H,
    CANVAS_W, PALETTE_IDS, SHAPE_ELLIPSE, SHAPE_HEXAGON, SHAPE_PARALLELOGRAM, SHAPE_RECT,
    SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use zx_vision::{ArtisanSticker, CelDraft, DepthPlan};

const GLAZE_SHAPES: [i32; 6] = [
    SHAPE_RECT,
    SHAPE_ELLIPSE,
    SHAPE_TRIANGLE,
    SHAPE_TRAPEZOID,
    SHAPE_HEXAGON,
    SHAPE_PARALLELOGRAM,
];

/// 在 `FaceBase / FaceShadow / FaceLineart` 之上、`Eyes / FrontHair` 之下插入共享肤色罩色层。
pub fn insert_shared_skin_glaze(
    layers: &mut Vec<ArtisanSticker>,
    draft: &CelDraft,
    max_total_layers: usize,
) -> usize {
    if draft.skin_glaze_alpha < 4 || layers.len() >= max_total_layers {
        return 0;
    }

    let mut sx0 = CANVAS_W;
    let mut sy0 = CANVAS_H;
    let mut sx1 = 0u32;
    let mut sy1 = 0u32;
    let mut has_skin = false;

    for reg in &draft.regions {
        if reg.is_skin_glaze_member || reg.slot == ColorSlot::Skin {
            has_skin = true;
            sx0 = sx0.min(reg.bbox[0]);
            sy0 = sy0.min(reg.bbox[1]);
            sx1 = sx1.max(reg.bbox[2]);
            sy1 = sy1.max(reg.bbox[3]);
        }
    }
    if !has_skin {
        if let Some(f) = &draft.face {
            [sx0, sy0, sx1, sy1] = f.face_box;
            has_skin = true;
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
            SemanticGroup::Eyes | SemanticGroup::FrontHair | SemanticGroup::Accessories if found_face => {
                break;
            }
            _ => {}
        }
    }
    if !found_face {
        return 0;
    }

    let glaze_pid = draft.skin_glaze_paster_id;
    let glaze_alpha = draft.skin_glaze_alpha.clamp(6, 45);
    let cx = 0.5 * (sx0 + sx1) as f64;
    let cy = 0.5 * (sy0 + sy1) as f64;
    let w = ((sx1 - sx0) as f64 * 0.96).max(16.0);
    let h = ((sy1 - sy0) as f64 * 0.96).max(16.0);
    let rot = draft
        .face
        .as_ref()
        .map(|f| f.eye_tilt_deg.round() as i32)
        .unwrap_or(0);

    let s_glaze = Sticker::new_centered(SHAPE_ELLIPSE, glaze_pid, cx, cy, w, h, rot, glaze_alpha);
    let meta = SemanticLayerMeta {
        id: "skin_shared_glaze_0".to_string(),
        name: format!("共享肤色罩层（{}%柔润）", glaze_alpha),
        group: SemanticGroup::SkinGlaze,
        color_slot: ColorSlot::Skin,
        visible: true,
        locked: false,
        is_glaze: true,
        role: "shared_skin_glaze".to_string(),
    };

    layers.insert(insert_idx, ArtisanSticker { sticker: s_glaze, meta });
    1
}

/// 为非肤色的双层规范配方（如统一皇家蓝衣帽、统一冰蓝发影、统一薰衣草紫）生成严格互不重叠的共享罩色层！
/// 罩层只覆盖所属色面（允许溢出到上方不透明遮挡区 `M_free`，严禁溢出到透明背景或与另一张罩层重叠变脏！）。
pub fn insert_shared_canonical_glazes(
    layers: &mut Vec<ArtisanSticker>,
    draft: &CelDraft,
    plan: &DepthPlan,
    max_total_layers: usize,
) -> usize {
    if layers.len() >= max_total_layers {
        return 0;
    }
    let w = (CANVAS_W / 2) as usize; // 640×480 半分辨率精确拟合，毫秒级完成
    let h = (CANVAS_H / 2) as usize;
    let n = w * h;
    let mut total_added = 0usize;

    for (rec_idx, rec) in draft.recipes.iter().enumerate() {
        let Some(glaze_ci) = rec.glaze_idx else {
            continue;
        };
        if rec.is_shared_skin_glaze || rec.glaze_alpha < 8 || layers.len() >= max_total_layers {
            continue;
        }

        // 收集使用该规范双层配方的所有区域及其最高 Z 序位置
        let mut group_regions: Vec<usize> = Vec::new();
        let mut total_area = 0usize;
        let mut max_z_rank = 0usize;
        let mut primary_group = SemanticGroup::Outfit;
        let mut primary_slot = ColorSlot::OutfitMain;
        let mut max_reg_area = 0usize;

        for lp in &plan.ordered {
            let reg = &draft.regions[lp.region_id];
            if reg.recipe_idx == rec_idx && !reg.is_lineart {
                group_regions.push(lp.region_id);
                total_area += reg.area;
                if lp.z_order > max_z_rank {
                    max_z_rank = lp.z_order;
                }
                if reg.area > max_reg_area {
                    max_reg_area = reg.area;
                    primary_group = lp.group;
                    primary_slot = reg.slot.clone();
                }
            }
        }
        if total_area < 2400 || group_regions.is_empty() || primary_slot == ColorSlot::HairShadow || primary_slot == ColorSlot::Skin {
            continue;
        }

        // 构建该配方组在 640×480 上的三态掩码：
        // 1 = 需罩色的目标像素；2 = 上方更高不透明层覆盖的 M_free（零惩罚）；0 = 禁止溢出（含透明背景与他色）
        let mut state = vec![0u8; n];
        let mut rem_in = 0usize;
        for sy in 0..h {
            let fy = sy * 2;
            let row_f = fy * CANVAS_W as usize;
            let row_s = sy * w;
            for sx in 0..w {
                let fx = sx * 2;
                let rid = draft.label_map[row_f + fx];
                if rid < 0 {
                    continue;
                }
                let ru = rid as usize;
                if draft.regions[ru].recipe_idx == rec_idx && !draft.regions[ru].is_lineart {
                    state[row_s + sx] = 1;
                    rem_in += 1;
                } else if plan.region_z_rank[ru] > max_z_rank {
                    state[row_s + sx] = 2;
                }
            }
        }
        let init_in = rem_in;
        if init_in < 300 {
            continue;
        }

        // 严格拟合最多 3 张互不重叠的罩色贴纸（每贴 1 张后，已覆盖像素立即标为 0=禁止重叠，杜绝叠黑拼缝！）
        let glaze_pid = PALETTE_IDS[glaze_ci];
        let mut glaze_stickers: Vec<Sticker> = Vec::new();
        let max_glazes = if total_area > 45_000 { 3 } else { 2 };

        for _ in 0..max_glazes {
            if rem_in < 240 || layers.len() + glaze_stickers.len() >= max_total_layers {
                break;
            }
            // 计算未覆盖目标的包围盒与质心
            let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
            for y in 0..h {
                for x in 0..w {
                    if state[y * w + x] == 1 {
                        if x < x0 { x0 = x; }
                        if y < y0 { y0 = y; }
                        if x + 1 > x1 { x1 = x + 1; }
                        if y + 1 > y1 { y1 = y + 1; }
                    }
                }
            }
            if x1 <= x0 + 6 || y1 <= y0 + 6 {
                break;
            }

            let bw = ((x1 - x0) * 2) as f64;
            let bh = ((y1 - y0) * 2) as f64;
            let bcx = (x0 + x1) as f64;
            let bcy = (y0 + y1) as f64;

            let score_glaze = |s: &Sticker| -> (f64, usize) {
                let (cx, cy) = s.center();
                let rad = 0.5 * s.size_x.hypot(s.size_y) + 2.0;
                let gx0 = ((cx - rad) * 0.5).floor().max(0.0) as usize;
                let gy0 = ((cy - rad) * 0.5).floor().max(0.0) as usize;
                let gx1 = ((cx + rad) * 0.5).ceil().min(w as f64) as usize;
                let gy1 = ((cy + rad) * 0.5).ceil().min(h as f64) as usize;
                let mut hit = 0usize;
                let mut out = 0usize;
                for y in (gy0..gy1).step_by(2) {
                    let py = y as f32 * 2.0 + 1.0;
                    for x in (gx0..gx1).step_by(2) {
                        let d = eval_shape_sdf(
                            s.shape_id,
                            x as f32 * 2.0 + 1.0,
                            py,
                            cx as f32,
                            cy as f32,
                            s.size_x as f32,
                            s.size_y as f32,
                            s.rotation as f32,
                        );
                        if d <= 0.0 {
                            let st = state[y * w + x];
                            if st == 1 {
                                hit += 1;
                            } else if st == 0 {
                                out += 1;
                            }
                        }
                    }
                }
                // 强惩罚越界或重复叠压（out * 2.6），保证绝对互不重叠且不碰透明背景！
                (hit as f64 - 2.6 * out as f64, hit * 4)
            };

            let mut best_s = Sticker::new_centered(SHAPE_RECT, glaze_pid, bcx, bcy, bw, bh, 0, rec.glaze_alpha);
            let mut best_sc = -1e18f64;
            let mut best_hit = 0usize;

            for &sh in &GLAZE_SHAPES {
                for &rot in &[0, 30, 60, 90, 120, 150] {
                    for &scale_f in &[0.65, 0.92] {
                        let s = Sticker::new_centered(
                            sh,
                            glaze_pid,
                            bcx,
                            bcy,
                            (bw * scale_f).max(12.0),
                            (bh * scale_f).max(12.0),
                            rot,
                            rec.glaze_alpha,
                        );
                        let (sc, hit) = score_glaze(&s);
                        if sc > best_sc {
                            best_sc = sc;
                            best_s = s;
                            best_hit = hit;
                        }
                    }
                }
            }

            if best_sc <= 40.0 || best_hit < 180 {
                break;
            }

            // 精细贴合坐标微调
            for &(d, dr) in &[(18.0f64, 10i32), (8.0, 4), (3.0, 2)] {
                for _ in 0..2 {
                    let mut imp = false;
                    let (cx, cy) = best_s.center();
                    let props = [
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx + d, cy, best_s.size_x, best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx - d, cy, best_s.size_x, best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy + d, best_s.size_x, best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy - d, best_s.size_x, best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, (best_s.size_x + d * 1.5).max(12.0), best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, (best_s.size_x - d * 1.5).max(12.0), best_s.size_y, best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, best_s.size_x, (best_s.size_y + d * 1.5).max(12.0), best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, best_s.size_x, (best_s.size_y - d * 1.5).max(12.0), best_s.rotation, rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation + dr).rem_euclid(360), rec.glaze_alpha),
                        Sticker::new_centered(best_s.shape_id, glaze_pid, cx, cy, best_s.size_x, best_s.size_y, (best_s.rotation - dr).rem_euclid(360), rec.glaze_alpha),
                    ];
                    for mut c in props {
                        clamp_sticker(&mut c);
                        let (sc, _) = score_glaze(&c);
                        if sc > best_sc + 1.0 {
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

            // 将本张罩层覆盖过的像素标记为 0（严禁后续罩层再次叠压变黑！）
            let (cx, cy) = best_s.center();
            let rad = 0.5 * best_s.size_x.hypot(best_s.size_y) + 2.0;
            let gx0 = ((cx - rad) * 0.5).floor().max(0.0) as usize;
            let gy0 = ((cy - rad) * 0.5).floor().max(0.0) as usize;
            let gx1 = ((cx + rad) * 0.5).ceil().min(w as f64) as usize;
            let gy1 = ((cy + rad) * 0.5).ceil().min(h as f64) as usize;
            for y in gy0..gy1 {
                let py = y as f32 * 2.0 + 1.0;
                for x in gx0..gx1 {
                    if state[y * w + x] != 1 {
                        continue;
                    }
                    let d = eval_shape_sdf(
                        best_s.shape_id,
                        x as f32 * 2.0 + 1.0,
                        py,
                        cx as f32,
                        cy as f32,
                        best_s.size_x as f32,
                        best_s.size_y as f32,
                        best_s.rotation as f32,
                    );
                    if d <= 0.5 {
                        state[y * w + x] = 0; // 已罩色，锁定禁止叠压！
                        rem_in = rem_in.saturating_sub(1);
                    }
                }
            }
            glaze_stickers.push(best_s);
        }

        // 严格防半罩接缝守门：若共享罩层无法干净覆盖 >= 78% 的色组区域，放弃半罩，防止衣面出现巨大拼块接缝！
        let covered = init_in.saturating_sub(rem_in);
        if glaze_stickers.is_empty() || covered * 100 < init_in * 78 {
            continue;
        }

        // 找该色组最后一张底层贴纸的精确插入位置（位于本组底色之上、上层不透明遮挡组之下！）
        let base_pid = PALETTE_IDS[rec.base_idx];
        let mut ins_pos = layers.len();
        for (i, item) in layers.iter().enumerate() {
            if item.meta.group == primary_group
                && item.sticker.paster_id == base_pid
                && !item.meta.is_glaze
            {
                ins_pos = i + 1;
            }
        }
        for (gi, gs) in glaze_stickers.into_iter().enumerate() {
            if layers.len() >= max_total_layers {
                break;
            }
            layers.insert(
                ins_pos + gi,
                ArtisanSticker {
                    sticker: gs,
                    meta: SemanticLayerMeta {
                        id: format!("canon_glaze_{rec_idx}_{gi}"),
                        name: format!("{}·共享罩色", rec.name),
                        group: primary_group,
                        color_slot: primary_slot.clone(),
                        visible: true,
                        locked: false,
                        is_glaze: true,
                        role: "shared_canonical_glaze".to_string(),
                    },
                },
            );
            total_added += 1;
        }
    }

    total_added
}

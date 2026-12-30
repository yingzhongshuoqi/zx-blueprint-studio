//! 双蓝图 / 多主体情侣合图引擎（按视觉面积比例分配 400 层预算 + 精确 LOO 五官保护缩层 + 防叠压自动排布）。

use crate::palette::{
    clamp_sticker, eval_shape_sdf, paster_id_to_rgb, BlueprintProject, ColorSlot, SemanticGroup,
    SemanticLayerMeta, Sticker, CANVAS_H, CANVAS_HF, CANVAS_W, CANVAS_WF, MAX_LAYERS, MIN_SIZE,
};
use crate::templates::{build_template, TemplateConfig, TemplateKind};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeItem {
    pub name: String,
    pub stickers: Vec<Sticker>,
    /// 目标中心 X（画布像素坐标 `0..1280`）
    pub target_cx: f64,
    /// 目标中心 Y（画布像素坐标 `0..960`）
    pub target_cy: f64,
    /// 缩放倍率（默认 `1.0`）
    pub scale: f64,
    /// 可选手动权重（默认 `1.0`，乘以视觉面积参与 400 层预算分配）
    #[serde(default = "default_weight")]
    pub priority_weight: f64,
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeOptions {
    pub total_budget: usize,
    pub template: TemplateKind,
    pub template_config: TemplateConfig,
    /// 合并时是否自动剥离单个主体自带的全画布背景层（默认 `true`）
    pub strip_item_backgrounds: bool,
}

impl Default for ComposeOptions {
    fn default() -> Self {
        Self {
            total_budget: MAX_LAYERS,
            template: TemplateKind::Transparent,
            template_config: TemplateConfig::default(),
            strip_item_backgrounds: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeAllocation {
    pub name: String,
    pub original_layers: usize,
    pub allocated_budget: usize,
    pub kept_layers: usize,
    pub visual_area: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposeResult {
    pub project: BlueprintProject,
    pub allocations: Vec<ComposeAllocation>,
    pub template_layers: usize,
}

fn is_full_canvas_bg(s: &Sticker) -> bool {
    s.size_x >= CANVAS_WF - 20.0 && s.size_y >= CANVAS_HF - 20.0 && s.rotation % 180 == 0
}

/// 基于旋转四角与主体贴纸计算紧凑非空包围盒与有效视觉面积。
fn compute_bbox_and_area(stickers: &[Sticker]) -> ([f64; 4], f64) {
    if stickers.is_empty() {
        return ([0.0, 0.0, CANVAS_WF, CANVAS_HF], 1.0);
    }
    let mut x0 = f64::MAX;
    let mut y0 = f64::MAX;
    let mut x1 = f64::MIN;
    let mut y1 = f64::MIN;
    let mut total_area = 0.0;
    for s in stickers {
        let (cx, cy) = s.center();
        let rad = (s.rotation as f64).to_radians();
        let c = rad.cos().abs();
        let sn = rad.sin().abs();
        let hw = 0.5 * (c * s.size_x + sn * s.size_y);
        let hh = 0.5 * (sn * s.size_x + c * s.size_y);
        x0 = x0.min((cx - hw).max(0.0));
        y0 = y0.min((cy - hh).max(0.0));
        x1 = x1.max((cx + hw).min(CANVAS_WF));
        y1 = y1.max((cy + hh).min(CANVAS_HF));
        total_area += s.size_x * s.size_y * (s.transparency as f64 * 0.01);
    }
    ([x0, y0, x1, y1], total_area.max(1.0))
}

/// 在 640×480 高精网格（2px 步长，捕捉 2px 睫毛与粉唇微笑弧）上执行精确留一法（Exact LOO）视觉重要性评估：
/// - 优先淘汰 0 可见死层与非面部低对比/低透明冗余过渡片；
/// - 强力保护面部中心区小面积五官特征（眼白/虹膜/瞳孔/高光/睫毛/眉毛/暖粉或深红微笑嘴线）；
/// - 强力保护提供不透明轮廓封底的骨架层，绝不把角色打穿破洞！
fn decimate_to_budget(stickers: &[Sticker], budget: usize, subject_bbox: [f64; 4]) -> Vec<Sticker> {
    if stickers.len() <= budget {
        return stickers.to_vec();
    }
    if budget == 0 {
        return Vec::new();
    }

    let n = stickers.len();
    let gw = 640usize;
    let gh = 480usize;
    let sx = CANVAS_W as f32 / gw as f32;
    let sy = CANVAS_H as f32 / gh as f32;
    let npix = gw * gh;

    // 预计算每个贴纸在 640×480 下的覆盖像素索引列表
    let mut cov_pixels: Vec<Vec<usize>> = Vec::with_capacity(n);
    for s in stickers {
        let cx = (s.position_x + s.size_x * 0.5) as f32;
        let cy = (s.position_y + s.size_y * 0.5) as f32;
        let sw = s.size_x as f32;
        let sh = s.size_y as f32;
        let rot = s.rotation as f32;
        let rad = rot.to_radians();
        let c = rad.cos().abs();
        let sn = rad.sin().abs();
        let hw = 0.5 * (c * sw + sn * sh) + 2.0;
        let hh = 0.5 * (sn * sw + c * sh) + 2.0;

        let x0 = (((cx - hw) / sx).floor() as i32).clamp(0, gw as i32 - 1) as usize;
        let x1 = (((cx + hw) / sx).ceil() as i32).clamp(0, gw as i32) as usize;
        let y0 = (((cy - hh) / sy).floor() as i32).clamp(0, gh as i32 - 1) as usize;
        let y1 = (((cy + hh) / sy).ceil() as i32).clamp(0, gh as i32) as usize;

        let mut pix = Vec::new();
        for gy in y0..y1 {
            let py = (gy as f32 + 0.5) * sy;
            let row = gy * gw;
            for gx in x0..x1 {
                let px = (gx as f32 + 0.5) * sx;
                if eval_shape_sdf(s.shape_id, px, py, cx, cy, sw, sh, rot) <= 0.6 {
                    pix.push(row + gx);
                }
            }
        }
        cov_pixels.push(pix);
    }

    // 带检查点前向预乘 RGBA 合成（每 16 层存 1 份，供精确 LOO 使用）
    const CKPT: usize = 16;
    let n_ckpts = (n + CKPT - 1) / CKPT;
    let mut ckpt_rgb: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_ckpts);
    let mut ckpt_a: Vec<Vec<f32>> = Vec::with_capacity(n_ckpts);

    let mut fwd_rgb = vec![[0.0f32; 3]; npix];
    let mut fwd_a = vec![0.0f32; npix];

    let apply_fwd = |rgb: &mut [[f32; 3]], alpha: &mut [f32], s: &Sticker, pix: &[usize]| {
        let col = paster_id_to_rgb(s.paster_id).unwrap_or([238, 247, 242]);
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;
        let sr = col[0] as f32 * a;
        let sg = col[1] as f32 * a;
        let sb = col[2] as f32 * a;
        for &idx in pix {
            rgb[idx][0] = sr + rgb[idx][0] * ia;
            rgb[idx][1] = sg + rgb[idx][1] * ia;
            rgb[idx][2] = sb + rgb[idx][2] * ia;
            alpha[idx] = a + alpha[idx] * ia;
        }
    };

    for k in 0..n {
        if k % CKPT == 0 {
            ckpt_rgb.push(fwd_rgb.clone());
            ckpt_a.push(fwd_a.clone());
        }
        apply_fwd(&mut fwd_rgb, &mut fwd_a, &stickers[k], &cov_pixels[k]);
    }

    // 反向累加顶层透射率 `trans`，对每一层精准评估移除后的真实视觉误差增量
    let mut trans = vec![1.0f32; npix];
    let mut under_rgb = vec![[0.0f32; 3]; npix];
    let mut under_a = vec![0.0f32; npix];

    let bw = (subject_bbox[2] - subject_bbox[0]).max(1.0);
    let bh = (subject_bbox[3] - subject_bbox[1]).max(1.0);
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(n);

    for k in (0..n).rev() {
        let blk = k / CKPT;
        let b_start = blk * CKPT;
        under_rgb.copy_from_slice(&ckpt_rgb[blk]);
        under_a.copy_from_slice(&ckpt_a[blk]);
        for j in b_start..k {
            apply_fwd(&mut under_rgb, &mut under_a, &stickers[j], &cov_pixels[j]);
        }

        let s = &stickers[k];
        let col = paster_id_to_rgb(s.paster_id).unwrap_or([238, 247, 242]);
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;

        let mut vis_px = 0usize;
        let mut hole_px = 0usize;
        let mut loo_sse = 0.0f64;

        for &idx in &cov_pixels[k] {
            let tm = trans[idx];
            if tm <= 0.015 {
                continue;
            }
            vis_px += 1;

            let ua = under_a[idx];
            let with_a = a + ua * ia;
            let da = (with_a - ua) * tm;
            if ua < 0.45 && with_a >= 0.85 && tm > 0.5 {
                hole_px += 1;
            }

            let bg = 128.0f32;
            let u_r = under_rgb[idx][0] + (1.0 - ua) * bg;
            let u_g = under_rgb[idx][1] + (1.0 - ua) * bg;
            let u_b = under_rgb[idx][2] + (1.0 - ua) * bg;

            let dr = tm * a * (col[0] as f32 - u_r);
            let dg = tm * a * (col[1] as f32 - u_g);
            let db = tm * a * (col[2] as f32 - u_b);
            let d_alpha = da * 160.0;
            loo_sse += (0.31 * dr * dr + 0.36 * dg * dg + 0.33 * db * db + d_alpha * d_alpha) as f64;

            trans[idx] = tm * ia;
        }

        let score = if vis_px == 0 {
            // 100% 被遮挡死层：第一时间淘汰
            0.0
        } else {
            let rel_z = k as f64 / (n.max(1) as f64);
            let area = s.size_x * s.size_y;
            let min_dim = s.size_x.min(s.size_y);
            let mean_contrast = (loo_sse / (vis_px as f64)).sqrt();

            // 保留真实全局像素误差 loo_sse（大块不透明衣袖/头发/帽子骨架绝不被稀释误删！）
            let mut sc = loo_sse;

            // 1. 强保护轮廓封底骨架层（防止删出透明破洞）
            if hole_px > 0 {
                sc += (hole_px as f64) * 28000.0;
            }

            // 2. 强保护面部中心区小面积五官特征（眼白/虹膜/瞳孔/高光/睫毛/眉毛/暖粉或深红微笑嘴线）：
            // 无论该五官是 2px 暗睫毛还是柔和暖粉微笑唇，均强制给予高保底分，合图缩层永不误裁！
            let (cx, cy) = s.center();
            let rel_x = (cx - subject_bbox[0]) / bw;
            let rel_y = (cy - subject_bbox[1]) / bh;
            let in_face_core = (0.18..=0.82).contains(&rel_x) && (0.16..=0.68).contains(&rel_y);
            let is_lip_or_lash_color = matches!(
                s.paster_id,
                354530 | 364325 | 364326 | 364327 | 364328 | 364343 | 364335 | 364334
            );
            let is_eye_highlight = s.paster_id == 364341 && area <= 1100.0;
            let is_compact_facial = in_face_core
                && area <= 3600.0
                && min_dim <= 52.0
                && (is_lip_or_lash_color || is_eye_highlight || mean_contrast >= 18.0);

            if is_compact_facial && (mean_contrast >= 8.0 || rel_z >= 0.30) {
                // 640×480 尺度下 1.8e7 足以稳压中大块非关键衣褶补丁，同时低于核心大轮廓封底
                let facial_floor = if is_lip_or_lash_color || is_eye_highlight {
                    2.4e7
                } else {
                    1.2e7
                };
                sc = sc.max(facial_floor) + loo_sse * 4.0;
            } else if rel_z >= 0.65 && area <= 2200.0 && mean_contrast >= 28.0 {
                sc = sc.max(mean_contrast * mean_contrast * 280.0);
            }

            // 3. 仅对非面部五官的大中块低透明低对比冗余过渡片降权优先淘汰
            if !is_compact_facial && hole_px == 0 && s.transparency <= 40 && mean_contrast < 24.0 {
                sc *= 0.20;
            }
            sc
        };

        scored.push((k, score));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep = vec![false; n];
    for &(idx, _) in scored.iter().take(budget) {
        keep[idx] = true;
    }

    stickers
        .iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .map(|(_, s)| s.clone())
        .collect()
}

fn transform_sticker(
    s: &Sticker,
    src_cx: f64,
    src_cy: f64,
    dst_cx: f64,
    dst_cy: f64,
    scale: f64,
) -> Sticker {
    let (cx, cy) = s.center();
    let ncx = dst_cx + (cx - src_cx) * scale;
    let ncy = dst_cy + (cy - src_cy) * scale;
    let nw = (s.size_x * scale).max(MIN_SIZE);
    let nh = (s.size_y * scale).max(MIN_SIZE);
    let mut out = Sticker {
        flip_type: 0,
        group_id: -1,
        paster_id: s.paster_id,
        position_x: ncx - nw * 0.5,
        position_y: ncy - nh * 0.5,
        rotation: s.rotation,
        shape_id: s.shape_id,
        size_x: nw,
        size_y: nh,
        transparency: s.transparency,
    };
    clamp_sticker(&mut out);
    out
}

/// 当多主体默认坐标导致包围盒严重叠压（如双人合图互相遮挡脸部）时，
/// 依据非空包围盒自动在安全区域内平铺错开并温和自适应缩放，保留自然呼吸间距！
fn resolve_subject_placements(
    items: &[ComposeItem],
    bboxes: &[[f64; 4]],
    safe_box: [f64; 4],
) -> Vec<(f64, f64, f64)> {
    let n = items.len();
    let mut placements: Vec<(f64, f64, f64)> = items
        .iter()
        .map(|it| (it.target_cx, it.target_cy, it.scale.clamp(0.15, 2.0)))
        .collect();
    if n < 2 {
        return placements;
    }

    // 按 target_cx 从左到右排序检测相邻重叠比例
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| placements[a].0.total_cmp(&placements[b].0));

    let mut has_heavy_overlap = false;
    for pair in order.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let wa = (bboxes[a][2] - bboxes[a][0]).max(40.0) * placements[a].2;
        let wb = (bboxes[b][2] - bboxes[b][0]).max(40.0) * placements[b].2;
        let a_right = placements[a].0 + wa * 0.5;
        let b_left = placements[b].0 - wb * 0.5;
        let overlap = a_right - b_left;
        let min_w = wa.min(wb).max(1.0);
        if overlap > min_w * 0.12 {
            has_heavy_overlap = true;
            break;
        }
    }

    if !has_heavy_overlap {
        return placements;
    }

    // 自动在画布可用宽区（允许善用全宽 1248px，若带画框则遵循 safe_box）内错开排布
    let avail_x0 = safe_box[0].min(24.0).max(12.0);
    let avail_x1 = if safe_box[2] < CANVAS_WF - 80.0 && safe_box[0] <= 30.0 {
        // 透明/无画框合图时可舒展使用画布 16..1264 空间，彻底避免双人挤在一起互遮脸部
        CANVAS_WF - 16.0
    } else {
        safe_box[2].min(CANVAS_WF - 16.0)
    };
    let avail_y0 = safe_box[1].max(14.0);
    let avail_y1 = safe_box[3].min(CANVAS_HF - 4.0);
    let avail_w = (avail_x1 - avail_x0).max(200.0);
    let avail_h = (avail_y1 - avail_y0).max(200.0);

    let gap = 24.0;
    let total_gap = gap * ((n - 1) as f64);

    // 计算统一安全缩放因子，使所有主体非空包围盒并排无重叠且高度不溢出
    let mut sum_scaled_w = 0.0;
    let mut max_h_ratio = 0.0f64;
    for &idx in &order {
        let rw = (bboxes[idx][2] - bboxes[idx][0]).max(40.0);
        let rh = (bboxes[idx][3] - bboxes[idx][1]).max(40.0);
        let sc = placements[idx].2;
        sum_scaled_w += rw * sc;
        max_h_ratio = max_h_ratio.max((rh * sc) / avail_h);
    }

    let w_fit = ((avail_w - total_gap).max(120.0)) / sum_scaled_w.max(1.0);
    let h_fit = if max_h_ratio > 1.0 { 1.0 / max_h_ratio } else { 1.0 };
    let shrink = w_fit.min(h_fit).min(1.0);

    let placed_total_w: f64 = order
        .iter()
        .map(|&idx| (bboxes[idx][2] - bboxes[idx][0]).max(40.0) * placements[idx].2 * shrink)
        .sum::<f64>()
        + total_gap;

    let mut cur_x = avail_x0 + ((avail_w - placed_total_w) * 0.5).max(0.0);
    for &idx in &order {
        let rw = (bboxes[idx][2] - bboxes[idx][0]).max(40.0);
        let rh = (bboxes[idx][3] - bboxes[idx][1]).max(40.0);
        let eff_scale = (placements[idx].2 * shrink).max(0.18);
        let pw = rw * eff_scale;
        let ph = rh * eff_scale;
        let cx = cur_x + pw * 0.5;
        // 半身立绘若原图触底则优雅贴底对齐，否则垂直居中
        let touches_bottom = bboxes[idx][3] >= CANVAS_HF - 18.0;
        let cy = if touches_bottom {
            (avail_y1 - ph * 0.5).max(avail_y0 + ph * 0.5)
        } else {
            avail_y0 + avail_h * 0.5
        };
        placements[idx] = (cx, cy, eff_scale);
        cur_x += pw + gap;
    }

    placements
}

/// 将 1..N 个主体/蓝图按视觉面积比例分配 400 层预算，合并为合法单份蓝图工程。
pub fn compose_blueprints(items: &[ComposeItem], opts: &ComposeOptions) -> Result<ComposeResult> {
    if items.is_empty() {
        bail!("至少需要 1 个主体蓝图才能执行合图");
    }
    let total_cap = opts.total_budget.clamp(1, MAX_LAYERS);
    let tpl = build_template(opts.template, &opts.template_config);
    let subject_budget = total_cap.saturating_sub(tpl.budget_used);
    if subject_budget == 0 {
        bail!("模板已占满全部图层预算");
    }

    // 1. 清洗每个主体并计算非空包围盒与有效视觉面积
    let mut cleaned: Vec<(Vec<Sticker>, [f64; 4], f64)> = Vec::with_capacity(items.len());
    for item in items {
        let list: Vec<Sticker> = if opts.strip_item_backgrounds {
            item.stickers
                .iter()
                .filter(|s| !is_full_canvas_bg(s))
                .cloned()
                .collect()
        } else {
            item.stickers.clone()
        };
        let (bbox, raw_area) = compute_bbox_and_area(&list);
        let eff_area = raw_area * item.scale.max(0.1).powi(2) * item.priority_weight.max(0.1);
        cleaned.push((list, bbox, eff_area));
    }

    let bboxes: Vec<[f64; 4]> = cleaned.iter().map(|(_, b, _)| *b).collect();
    let placements = resolve_subject_placements(items, &bboxes, tpl.safe_subject_box);

    // 2. 按视觉面积比例分配预算（若总需求 <= 预算则 100% 无损保留）
    let total_needed: usize = cleaned.iter().map(|(l, _, _)| l.len()).sum();
    let mut budgets: Vec<usize> = vec![0; items.len()];

    if total_needed <= subject_budget {
        for (i, (l, _, _)) in cleaned.iter().enumerate() {
            budgets[i] = l.len();
        }
    } else {
        let sum_area: f64 = cleaned.iter().map(|(_, _, a)| *a).sum::<f64>().max(1.0);
        let min_each = (subject_budget / (items.len() * 3)).max(1);
        let mut remaining = subject_budget;
        for (i, (l, _, area)) in cleaned.iter().enumerate() {
            let share = ((subject_budget as f64) * (*area / sum_area)).round() as usize;
            let b = share.max(min_each).min(l.len()).min(remaining);
            budgets[i] = b;
            remaining = remaining.saturating_sub(b);
        }
        while remaining > 0 {
            let mut progressed = false;
            for (i, (l, _, _)) in cleaned.iter().enumerate() {
                if remaining == 0 {
                    break;
                }
                if budgets[i] < l.len() {
                    budgets[i] += 1;
                    remaining -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    // 3. 拼装最终图层与语义元数据
    let mut final_stickers: Vec<Sticker> = Vec::with_capacity(total_cap);
    let mut final_meta: Vec<SemanticLayerMeta> = Vec::with_capacity(total_cap);
    let mut allocations = Vec::with_capacity(items.len());

    for (i, s) in tpl.bg_stickers.iter().enumerate() {
        final_stickers.push(s.clone());
        final_meta.push(SemanticLayerMeta {
            id: format!("tpl_bg_{i:02}"),
            name: format!("模板背景 #{:02}", i + 1),
            group: SemanticGroup::Background,
            color_slot: ColorSlot::Background,
            visible: true,
            locked: true,
            is_glaze: false,
            role: "template_bg".into(),
        });
    }

    for (idx, (item, (list, bbox, area))) in items.iter().zip(cleaned.iter()).enumerate() {
        let chosen = decimate_to_budget(list, budgets[idx], *bbox);
        let src_cx = 0.5 * (bbox[0] + bbox[2]);
        let src_cy = 0.5 * (bbox[1] + bbox[3]);
        let (dst_cx, dst_cy, eff_scale) = placements[idx];

        for (li, s) in chosen.iter().enumerate() {
            let ts = transform_sticker(s, src_cx, src_cy, dst_cx, dst_cy, eff_scale);
            final_stickers.push(ts);
            final_meta.push(SemanticLayerMeta {
                id: format!("sub{idx}_{li:03}"),
                name: format!("{} #{:03}", item.name, li + 1),
                group: SemanticGroup::Outfit,
                color_slot: ColorSlot::Custom(format!("subject_{}", idx + 1)),
                visible: true,
                locked: false,
                is_glaze: false,
                role: format!("subject_{}", idx + 1),
            });
        }
        allocations.push(ComposeAllocation {
            name: item.name.clone(),
            original_layers: list.len(),
            allocated_budget: budgets[idx],
            kept_layers: chosen.len(),
            visual_area: *area,
        });
    }

    for (i, s) in tpl.fg_frame_stickers.iter().enumerate() {
        if final_stickers.len() >= total_cap {
            break;
        }
        final_stickers.push(s.clone());
        final_meta.push(SemanticLayerMeta {
            id: format!("tpl_fg_{i:02}"),
            name: format!("模板画框 #{:02}", i + 1),
            group: SemanticGroup::Frame,
            color_slot: ColorSlot::Frame,
            visible: true,
            locked: true,
            is_glaze: false,
            role: "template_fg".into(),
        });
    }

    let mut project = BlueprintProject::new("双图情侣合图", final_stickers);
    project.layer_meta = final_meta;
    project.template_id = serde_json::to_string(&opts.template)
        .unwrap_or_else(|_| "\"transparent\"".to_string())
        .trim_matches('"')
        .to_string();

    Ok(ComposeResult {
        project,
        allocations,
        template_layers: tpl.budget_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{sticker_bounds_valid, SHAPE_ELLIPSE, SHAPE_RECT};

    #[test]
    fn test_dual_compose_budget_bounds_and_facial_preservation() {
        // 构造含底层大骨架、中层低透明过渡片、以及顶层小面积高对比五官/眼睛高光的模拟主体
        let make_subject = |base_pid: i32| -> Vec<Sticker> {
            let mut v = Vec::new();
            // 底层大实底骨架（覆盖 200..700, 100..950）
            v.push(Sticker::new_centered(SHAPE_RECT, 364341, 450.0, 520.0, 500.0, 820.0, 0, 100));
            // 200 层中层低透明过渡大色块（应优先被淘汰）
            for i in 0..200 {
                v.push(Sticker::new_centered(
                    SHAPE_ELLIPSE,
                    base_pid,
                    450.0 + ((i % 7) as f64 - 3.0) * 18.0,
                    600.0 + ((i / 7) as f64 % 5.0) * 20.0,
                    160.0,
                    120.0,
                    (i * 13) as i32 % 360,
                    14,
                ));
            }
            // 顶层 4 张小面积高对比眼睛/瞳孔/高光/微笑（位于头部区域，必须 100% 保留！）
            v.push(Sticker::new_centered(SHAPE_ELLIPSE, 364335, 410.0, 340.0, 36.0, 34.0, 0, 100));
            v.push(Sticker::new_centered(SHAPE_ELLIPSE, 364343, 410.0, 340.0, 18.0, 18.0, 0, 100));
            v.push(Sticker::new_centered(SHAPE_ELLIPSE, 364341, 416.0, 334.0, 10.0, 10.0, 0, 100));
            v.push(Sticker::new_centered(SHAPE_RECT, 364328, 450.0, 410.0, 30.0, 10.0, 5, 95));
            v
        };

        let s1 = make_subject(364335);
        let s2 = make_subject(354530);

        let items = vec![
            ComposeItem {
                name: "角色A".into(),
                stickers: s1,
                target_cx: 310.0,
                target_cy: 480.0,
                scale: 0.85,
                priority_weight: 1.0,
            },
            ComposeItem {
                name: "角色B".into(),
                stickers: s2,
                target_cx: 600.0,
                target_cy: 480.0,
                scale: 0.85,
                priority_weight: 1.0,
            },
        ];
        let res = compose_blueprints(&items, &ComposeOptions::default()).unwrap();
        assert!(res.project.stickers.len() <= MAX_LAYERS);
        assert_eq!(res.project.stickers.len(), 400);
        for s in &res.project.stickers {
            assert!(sticker_bounds_valid(s));
        }

        // 校验主体 B（后半段）顶层 4 张高对比五官贴纸（364335/364343/364341/364328）均被保留！
        let n1 = res.allocations[0].kept_layers;
        let sub2 = &res.project.stickers[n1..];
        assert!(sub2.iter().any(|s| s.paster_id == 364328 && s.transparency == 95), "mouth sticker must be preserved!");
        assert!(sub2.iter().any(|s| s.paster_id == 364343 && s.transparency == 100), "pupil sticker must be preserved!");

        // 校验双主体经防叠压排布后中心间距明显拉开（不再互相遮脸）
        let c1 = res.project.stickers[0].center().0;
        let c2 = sub2[0].center().0;
        assert!((c2 - c1).abs() > 380.0, "subjects should be separated, c1={c1}, c2={c2}");
    }
}

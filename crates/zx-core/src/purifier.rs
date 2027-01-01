//! 已有 `.info` 逆向提纯、一键瘦身去底、0 秒语义换色与未知 PasterId 探针。

use crate::palette::{
    clamp_sticker, eval_shape_sdf, BlueprintProject, ColorSlot, Sticker, CANVAS_H, CANVAS_HF,
    CANVAS_W, CANVAS_WF, PALETTE_IDS,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PurifyOptions {
    /// 剔除被上方不透明层 100% 遮挡的死层（精确可见性测试）
    pub cull_occluded: bool,
    /// 清理低透明微小杂色碎块（例如面积 < min_clutter_area 且透明度 <= max_clutter_alpha）
    pub remove_tiny_clutter: bool,
    pub min_clutter_area: f64,
    pub max_clutter_alpha: i32,
    pub min_visible_pixels: usize,
    /// 一键剥离底部纯色全画布/铺边背景矩形变透底
    pub remove_solid_bg: bool,
    /// 顺带将所有越界贴纸安全拉回 1280×960 画布内
    pub fix_bounds: bool,
}

impl Default for PurifyOptions {
    fn default() -> Self {
        Self {
            cull_occluded: true,
            remove_tiny_clutter: true,
            min_clutter_area: 260.0,
            max_clutter_alpha: 24,
            min_visible_pixels: 8,
            remove_solid_bg: false,
            fix_bounds: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PurifyReport {
    pub original_count: usize,
    pub final_count: usize,
    pub removed_bg_layers: usize,
    pub removed_occluded_layers: usize,
    pub removed_clutter_layers: usize,
    pub fixed_bounds_count: usize,
    pub unknown_paster_ids: Vec<i32>,
}

/// 扫描蓝图中不在官方 V1 20 色表内的未知/扩展 `PasterId`。
pub fn probe_unknown_paster_ids(stickers: &[Sticker]) -> Vec<i32> {
    let mut set = BTreeSet::new();
    for s in stickers {
        if !PALETTE_IDS.contains(&s.paster_id) {
            set.insert(s.paster_id);
        }
    }
    set.into_iter().collect()
}

/// 在 320×240 网格上自顶向下执行精确遮挡可见性评估（速度快且准确捕获死层）。
fn compute_visible_pixels(stickers: &[Sticker]) -> Vec<usize> {
    let gw = 320usize;
    let gh = 240usize;
    let sx = CANVAS_W as f32 / gw as f32;
    let sy = CANVAS_H as f32 / gh as f32;
    let mut trans = vec![1.0f32; gw * gh];
    let mut vis_counts = vec![0usize; stickers.len()];

    for idx in (0..stickers.len()).rev() {
        let s = &stickers[idx];
        let cx = (s.position_x + s.size_x * 0.5) as f32;
        let cy = (s.position_y + s.size_y * 0.5) as f32;
        let sw = s.size_x as f32;
        let sh = s.size_y as f32;
        let rot = s.rotation as f32;
        let a = (s.transparency.clamp(1, 100) as f32) * 0.01;
        let ia = 1.0 - a;

        // 旋转包围盒加速裁剪
        let rad = rot.to_radians();
        let c = rad.cos().abs();
        let sn = rad.sin().abs();
        let half_w = 0.5 * (c * sw + sn * sh) + 4.0;
        let half_h = 0.5 * (sn * sw + c * sh) + 4.0;

        let x0 = (((cx - half_w) / sx).floor() as i32).clamp(0, gw as i32 - 1) as usize;
        let x1 = (((cx + half_w) / sx).ceil() as i32).clamp(0, gw as i32) as usize;
        let y0 = (((cy - half_h) / sy).floor() as i32).clamp(0, gh as i32 - 1) as usize;
        let y1 = (((cy + half_h) / sy).ceil() as i32).clamp(0, gh as i32) as usize;

        let mut vis = 0usize;
        for gy in y0..y1 {
            let py = (gy as f32 + 0.5) * sy;
            let row = gy * gw;
            for gx in x0..x1 {
                let t = trans[row + gx];
                if t <= 0.015 {
                    continue;
                }
                let px = (gx as f32 + 0.5) * sx;
                if eval_shape_sdf(s.shape_id, px, py, cx, cy, sw, sh, rot) <= 0.5 {
                    vis += 1;
                    trans[row + gx] = t * ia;
                }
            }
        }
        // 换算回 1280×960 近似可见像素数（×16）
        vis_counts[idx] = vis * 16;
    }
    vis_counts
}

fn is_solid_background_candidate(s: &Sticker) -> bool {
    let covers_canvas = s.size_x >= CANVAS_WF * 0.92 && s.size_y >= CANVAS_HF * 0.92;
    let big_edge_strip =
        (s.size_x >= CANVAS_WF * 0.85 || s.size_y >= CANVAS_HF * 0.85)
            && (s.position_x <= 2.0
                || s.position_y <= 2.0
                || s.position_x + s.size_x >= CANVAS_WF - 2.0
                || s.position_y + s.size_y >= CANVAS_HF - 2.0);
    covers_canvas || (big_edge_strip && s.size_x * s.size_y >= CANVAS_WF * CANVAS_HF * 0.45)
}

/// 对已有贴纸列表执行逆向提纯、遮挡死层剔除、碎斑清理与一键去底。
pub fn purify_stickers(stickers: &[Sticker], opts: &PurifyOptions) -> (Vec<Sticker>, PurifyReport) {
    let original_count = stickers.len();
    let unknown_paster_ids = probe_unknown_paster_ids(stickers);

    let mut work: Vec<Sticker> = stickers.to_vec();
    let mut fixed_bounds_count = 0usize;
    if opts.fix_bounds {
        for s in &mut work {
            let before = s.clone();
            clamp_sticker(s);
            if *s != before {
                fixed_bounds_count += 1;
            }
        }
    }

    // 1. 一键剥离底部连续纯色背景层
    let mut removed_bg_layers = 0usize;
    if opts.remove_solid_bg {
        let mut first_fg = 0usize;
        while first_fg < work.len() && first_fg < 4 && is_solid_background_candidate(&work[first_fg]) {
            first_fg += 1;
        }
        if first_fg > 0 && first_fg < work.len() {
            removed_bg_layers = first_fg;
            work.drain(0..first_fg);
        }
    }

    // 2. 精确可见性遮挡剔除与微小低透明杂色清理（豁免合法同形混色栈与同心软腮红）
    let vis_px = compute_visible_pixels(&work);
    let cls = crate::audit::classify_translucent_structures(&work);
    let mut stack_base_has_visible_top = vec![false; work.len()];
    for (i, &is_top) in cls.is_stack_top.iter().enumerate() {
        if is_top && vis_px[i] > 0 {
            if let Some(base_idx) = cls.stack_base_of[i] {
                stack_base_has_visible_top[base_idx] = true;
            }
        }
    }

    let mut kept = Vec::with_capacity(work.len());
    let mut removed_occluded_layers = 0usize;
    let mut removed_clutter_layers = 0usize;

    for (i, s) in work.into_iter().enumerate() {
        let vp = vis_px[i];
        let keep_stack_base = cls.is_stack_base[i] && stack_base_has_visible_top[i];
        if opts.cull_occluded && vp == 0 && !keep_stack_base {
            removed_occluded_layers += 1;
            continue;
        }
        let protected_translucent = cls.is_stack_top[i] || cls.is_blush[i] || keep_stack_base;
        if opts.remove_tiny_clutter && !protected_translucent {
            let tiny_faint = s.area() <= opts.min_clutter_area && s.transparency <= opts.max_clutter_alpha;
            let micro_visible = vp < opts.min_visible_pixels && s.transparency < 50;
            if tiny_faint || micro_visible {
                removed_clutter_layers += 1;
                continue;
            }
        }
        kept.push(s);
    }

    // 至少保留 1 层避免空蓝图
    if kept.is_empty() && !stickers.is_empty() {
        kept.push(stickers[0].clone());
    }

    let report = PurifyReport {
        original_count,
        final_count: kept.len(),
        removed_bg_layers,
        removed_occluded_layers,
        removed_clutter_layers,
        fixed_bounds_count,
        unknown_paster_ids,
    };
    (kept, report)
}

/// 0 秒语义色槽全局一键换色：将指定 `ColorSlot` 下全部非锁定图层替换为 `new_paster_id`。
pub fn apply_color_slot_remap(
    project: &mut BlueprintProject,
    slot: &ColorSlot,
    new_paster_id: i32,
) -> usize {
    project.ensure_meta_synced();
    let mut changed = 0usize;
    for (s, meta) in project.stickers.iter_mut().zip(project.layer_meta.iter()) {
        if &meta.color_slot == slot && !meta.locked {
            if s.paster_id != new_paster_id {
                s.paster_id = new_paster_id;
                changed += 1;
            }
        }
    }
    if let Ok(key) = serde_json::to_string(slot) {
        project
            .color_slots
            .insert(key.trim_matches('"').to_string(), new_paster_id);
    }
    changed
}

/// 直接按原 `PasterId` 批量全局换色（适用于无语义元数据的外部 `.info`）。
pub fn remap_paster_id(stickers: &mut [Sticker], from_id: i32, to_id: i32) -> usize {
    let mut changed = 0usize;
    for s in stickers.iter_mut() {
        if s.paster_id == from_id {
            s.paster_id = to_id;
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{SHAPE_ELLIPSE, SHAPE_RECT};

    #[test]
    fn test_purify_bg_occluded_and_clutter() {
        let stickers = vec![
            // 全画布背景
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            // 完全被下一层盖住的死层
            Sticker::new_centered(SHAPE_ELLIPSE, 364326, 400.0, 400.0, 80.0, 80.0, 0, 100),
            // 盖死上面层的更大不透明层
            Sticker::new_centered(SHAPE_RECT, 364335, 400.0, 400.0, 200.0, 200.0, 0, 100),
            // 微小低透明噪点
            Sticker::new_centered(SHAPE_ELLIPSE, 364330, 800.0, 300.0, 12.0, 12.0, 0, 10),
        ];
        let mut opts = PurifyOptions::default();
        opts.remove_solid_bg = true;
        let (kept, rep) = purify_stickers(&stickers, &opts);
        assert_eq!(rep.removed_bg_layers, 1);
        assert_eq!(rep.removed_occluded_layers, 1);
        assert_eq!(rep.removed_clutter_layers, 1);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].paster_id, 364335);
    }

    #[test]
    fn test_purify_preserves_same_shape_stack_and_blush_but_removes_clutter() {
        let stickers = vec![
            // 背景
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            // 3 层小尺寸同形混色栈（12x12, 含 tr=21/22 <= 24 且 area=144 <= 260），必须完整保留
            Sticker::new_centered(SHAPE_ELLIPSE, 364341, 400.0, 300.0, 12.0, 12.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364336, 400.0, 300.0, 12.0, 12.0, 0, 21),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 400.0, 300.0, 12.0, 12.0, 0, 22),
            // 2 层极高不透明度同形栈 (100 + 99)，底层即便在网格上被顶层遮至 vp==0 也应保留
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 500.0, 350.0, 100.0, 100.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364341, 500.0, 350.0, 100.0, 100.0, 0, 99),
            // 3 层同心缩圈软腮红（含内圈 14x14 tr=9），必须保留
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 620.0, 480.0, 40.0, 36.0, 0, 12),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 620.2, 480.1, 24.0, 22.0, 0, 10),
            Sticker::new_centered(SHAPE_ELLIPSE, 364325, 620.3, 480.0, 14.0, 14.0, 0, 9),
            // 孤立无配对的低透明噪点（12x12 tr=10），必须被清理
            Sticker::new_centered(SHAPE_ELLIPSE, 364330, 820.0, 260.0, 12.0, 12.0, 0, 10),
        ];

        let opts = PurifyOptions::default();
        let (kept, rep) = purify_stickers(&stickers, &opts);
        assert_eq!(rep.removed_occluded_layers, 0);
        assert_eq!(rep.removed_clutter_layers, 1);
        assert_eq!(kept.len(), 9);
        assert!(kept.iter().all(|s| !(s.paster_id == 364330 && s.transparency == 10)));
    }
}

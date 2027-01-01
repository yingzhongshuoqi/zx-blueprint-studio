//! 导出前 5 项防翻车体检绿灯 + 《诛仙世界》本地游戏蓝图目录自动探测。

use crate::codec::encode_v1;
use crate::palette::{
    find_nearest_palette_idx, is_solid_sticker, perceptual_dist_sq, sticker_bounds_valid,
    sticker_outside, Sticker, CANVAS_HF, CANVAS_WF, MAX_LAYERS, PALETTE_IDS, PALETTE_RGB,
    SHAPE_ELLIPSE, SHAPE_RECT, SHAPE_STAR,
};
use crate::renderer::{compute_contour_smoothness, compute_ms_ssim};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditItem {
    pub key: String,
    pub title: String,
    pub status: AuditStatus,
    pub summary: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub ready_to_export: bool,
    pub layers: usize,
    pub outside_count: usize,
    pub star_count: usize,
    pub unknown_palette_count: usize,
    pub items: Vec<AuditItem>,
}

/// 执行导出前 5 项防翻车体检（绿灯 / 黄灯提醒 / 红灯拦截）。
pub fn audit_blueprint(stickers: &[Sticker], rendered_rgba: Option<&RgbaImage>) -> AuditReport {
    let n = stickers.len();
    let mut items = Vec::with_capacity(5);

    // 1. 图层预算体检
    let layer_item = if n == 0 || n > MAX_LAYERS {
        AuditItem {
            key: "layer_budget".into(),
            title: "图层数量合规".into(),
            status: AuditStatus::Fail,
            summary: format!("{n} / {MAX_LAYERS} 层（超出合法范围 1..400）"),
            detail: "《诛仙世界》V1 个人主页蓝图要求贴纸数在 1 至 400 层之间。".into(),
        }
    } else if n <= 280 {
        AuditItem {
            key: "layer_budget".into(),
            title: "图层数量合规".into(),
            status: AuditStatus::Pass,
            summary: format!("{n} / {MAX_LAYERS} 层（精炼高效，保留充足编辑余量）"),
            detail: format!("当前剩余 {} 层预算，适合后续添加模板画框或手调细节。", MAX_LAYERS - n),
        }
    } else {
        AuditItem {
            key: "layer_budget".into(),
            title: "图层数量合规".into(),
            status: AuditStatus::Pass,
            summary: format!("{n} / {MAX_LAYERS} 层（在合法上限内）"),
            detail: "已通过 1..400 层游戏硬约束检查。".into(),
        }
    };
    items.push(layer_item);

    // 2. 旋转越界与几何尺寸守恒体检
    let mut outside_count = 0usize;
    let mut invalid_geom = 0usize;
    for s in stickers {
        if sticker_outside(s) {
            outside_count += 1;
        }
        if !sticker_bounds_valid(s) || s.flip_type != 0 || s.group_id != -1 {
            invalid_geom += 1;
        }
    }
    let bounds_item = if outside_count == 0 && invalid_geom == 0 {
        AuditItem {
            key: "bounds_guard".into(),
            title: "画布与旋转四角守恒".into(),
            status: AuditStatus::Pass,
            summary: "0 越界 · 全部满足 10×10 最小尺寸与旋转安全区".into(),
            detail: "全部贴纸均严格落在 1280×960 画布及官方容差内，导入绝不报错。".into(),
        }
    } else {
        AuditItem {
            key: "bounds_guard".into(),
            title: "画布与旋转四角守恒".into(),
            status: AuditStatus::Fail,
            summary: format!("发现 {outside_count} 张旋转越界 / {invalid_geom} 张几何非法"),
            detail: "请先执行一键提纯/边界修复再导出，否则游戏客户端将拒绝导入。".into(),
        }
    };
    items.push(bounds_item);

    // 3. 美学与纯实色遮挡纯净度体检（星形污染 / 低透明碎斑 / 非预期半透明层 / 非标准色板）
    let star_count = stickers.iter().filter(|s| s.shape_id == SHAPE_STAR).count();
    let cls = classify_translucent_structures(stickers);
    let unknown_palette_count = stickers
        .iter()
        .filter(|s| !PALETTE_IDS.contains(&s.paster_id))
        .count();

    let mut stack_top_count = 0usize;
    let mut blush_count = 0usize;
    let mut remaining_translucent: Vec<&Sticker> = Vec::new();
    for (i, s) in stickers.iter().enumerate() {
        if s.transparency < 100 {
            if cls.is_stack_top[i] {
                stack_top_count += 1;
            } else if cls.is_blush[i] {
                blush_count += 1;
            } else {
                remaining_translucent.push(s);
            }
        }
    }

    // 合法 --skin-glaze 特例：至多 1 层合规独立肤色罩层（1..=45 透明度、非微碎斑、肤色系/椭矩）
    let has_single_legal_skin_glaze = remaining_translucent.len() == 1 && {
        let g = remaining_translucent[0];
        g.area() >= 800.0
            && (1..=45).contains(&g.transparency)
            && matches!(g.paster_id, 354530 | 364336 | 364341)
            && matches!(g.shape_id, SHAPE_ELLIPSE | SHAPE_RECT)
    };
    let skin_glaze_idx = if has_single_legal_skin_glaze {
        stickers
            .iter()
            .position(|s| std::ptr::eq(s, remaining_translucent[0]))
    } else {
        None
    };

    // 仅惩罚不属于合法同形混色栈、合规同心软腮红或合法单层肤色罩层的无序半透明碎斑
    let tiny_faint_count = stickers
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            !cls.is_stack_top[*i]
                && !cls.is_blush[*i]
                && skin_glaze_idx != Some(*i)
                && s.area() <= 220.0
                && s.transparency <= 22
        })
        .count();

    let unexpected_translucent_count = if has_single_legal_skin_glaze {
        0
    } else {
        remaining_translucent.len()
    };
    let unexpected_translucent_pct = if n > 0 {
        unexpected_translucent_count as f64 * 100.0 / n as f64
    } else {
        0.0
    };

    let purity_item = if unknown_palette_count > 0 {
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Warn,
            summary: format!(
                "含 {unknown_palette_count} 张扩展 PasterId、{star_count} 张星形、{tiny_faint_count} 处微弱碎斑、{unexpected_translucent_count} 张非预期半透明层 ({unexpected_translucent_pct:.1}%)"
            ),
            detail: "检测到非默认 20 色表 PasterId，请确认客户端已拥有对应扩展贴纸。".into(),
        }
    } else if unexpected_translucent_count > 0 {
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Warn,
            summary: format!(
                "检测到 {unexpected_translucent_count} 张非预期半透明层（占比 {unexpected_translucent_pct:.1}%）· 星形 {star_count} 张 · 微弱碎斑 {tiny_faint_count} 处"
            ),
            detail: "实色遮挡方案建议保持主体 100% 纯实色（Transparency = 100）以防叠色糊边；仍允许导出，可按需提纯。".into(),
        }
    } else if star_count > 3 || tiny_faint_count > 12 {
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Warn,
            summary: format!("星形 {star_count} 张 · 微弱碎斑 {tiny_faint_count} 处（建议轻度提纯）"),
            detail: "建议点击「一键瘦身提纯」清理多余微弱噪点，画面会更干净利落。".into(),
        }
    } else {
        let solid_note = if stack_top_count == 0 && blush_count == 0 {
            if has_single_legal_skin_glaze {
                "纯实色遮挡 + 合规肤色微调层".to_string()
            } else {
                "100% 纯实色遮挡".to_string()
            }
        } else {
            let mut parts = vec!["纯实色主体".to_string()];
            if stack_top_count > 0 {
                parts.push(format!(
                    "合规同形混色栈 {stack_top_count} 层（{} 组）",
                    cls.stack_group_count
                ));
            }
            if blush_count > 0 {
                parts.push(format!(
                    "同心软腮红 {blush_count} 层（{} 组）",
                    cls.blush_group_count
                ));
            }
            if has_single_legal_skin_glaze {
                parts.push("合规肤色微调层".to_string());
            }
            parts.join(" + ")
        };
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Pass,
            summary: format!("{solid_note} · 星形 {star_count} 张 · 微弱碎斑 {tiny_faint_count} 处 · 官方 20 色"),
            detail: "无非预期半透明混色糊边、星形畸变或低透明杂斑。".into(),
        }
    };
    items.push(purity_item);

    // 4. V1 Codec 往返字节一致性体检
    let codec_item = match encode_v1(stickers) {
        Ok(encoded) => AuditItem {
            key: "codec_roundtrip".into(),
            title: "官方 V1 Codec 往返校验".into(),
            status: AuditStatus::Pass,
            summary: format!("VERIFIED OK · 输出约 {:.1} KB", encoded.len() as f64 / 1024.0),
            detail: "编码 → 解码 → 全字段逐项比对 100% 一致，可直接导入《诛仙世界》。".into(),
        },
        Err(e) => AuditItem {
            key: "codec_roundtrip".into(),
            title: "官方 V1 Codec 往返校验".into(),
            status: AuditStatus::Fail,
            summary: "V1 编码校验未通过".into(),
            detail: e.to_string(),
        },
    };
    items.push(codec_item);

    // 5. 游戏主页 UI 遮挡安全区提醒（左个人资料菜单 x<240 / 右 3D 角色立绘 x>940）
    let (left_overlap_pct, right_overlap_pct) = estimate_ui_overlap(stickers, rendered_rgba);
    let ui_item = if right_overlap_pct > 28.0 {
        AuditItem {
            key: "homepage_safe_zone".into(),
            title: "主页 UI / 3D 立绘避让".into(),
            status: AuditStatus::Warn,
            summary: format!("右侧 3D 角色区重叠 {right_overlap_pct:.1}%（左侧菜单区 {left_overlap_pct:.1}%）"),
            detail: "游戏主页右侧通常显示 3D 角色立绘，若主体关键部分位于右侧建议左移或增大右侧留白。".into(),
        }
    } else {
        AuditItem {
            key: "homepage_safe_zone".into(),
            title: "主页 UI / 3D 立绘避让".into(),
            status: AuditStatus::Pass,
            summary: format!("构图避让良好（右 3D 区占 {right_overlap_pct:.1}% · 左菜单区 {left_overlap_pct:.1}%）"),
            detail: "主体与主页右侧 3D 角色立绘错位舒展，视觉遮挡风险低。".into(),
        }
    };
    items.push(ui_item);

    let ready_to_export = items.iter().all(|it| it.status != AuditStatus::Fail);

    AuditReport {
        ready_to_export,
        layers: n,
        outside_count,
        star_count,
        unknown_palette_count,
        items,
    }
}

/// 合法半透明结构分类结果：同形叠色混色栈 (`SameShapeColorStack`) 与同心缩圈软腮红 (`ConcentricSoftBlush`)。
#[derive(Debug, Clone)]
pub(crate) struct TranslucentStructureClassification {
    pub is_stack_base: Vec<bool>,
    pub is_stack_top: Vec<bool>,
    pub stack_base_of: Vec<Option<usize>>,
    pub is_blush: Vec<bool>,
    pub stack_group_count: usize,
    pub blush_group_count: usize,
}

#[inline]
pub(crate) fn same_shape_geometry(a: &Sticker, b: &Sticker) -> bool {
    if a.shape_id != b.shape_id {
        return false;
    }
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    if (ax - bx).abs() > 0.05
        || (ay - by).abs() > 0.05
        || (a.size_x - b.size_x).abs() > 0.05
        || (a.size_y - b.size_y).abs() > 0.05
    {
        return false;
    }
    let d = (a.rotation - b.rotation).rem_euclid(360);
    let rot_diff = d.min(360 - d) as f64;
    rot_diff <= 0.05
}

#[inline]
fn rotated_aabb(s: &Sticker) -> (f64, f64, f64, f64) {
    let (cx, cy) = s.center();
    let rad = (s.rotation as f64).to_radians();
    let c = rad.cos().abs();
    let sn = rad.sin().abs();
    let hw = 0.5 * (c * s.size_x + sn * s.size_y);
    let hh = 0.5 * (sn * s.size_x + c * s.size_y);
    (cx - hw, cy - hh, cx + hw, cy + hh)
}

#[inline]
fn rotated_bboxes_overlap(a: &Sticker, b: &Sticker) -> bool {
    let (ax0, ay0, ax1, ay1) = rotated_aabb(a);
    let (bx0, by0, bx1, by1) = rotated_aabb(b);
    ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
}

/// 精准识别蓝图中的 2~3 层同形叠色混色栈 (`SameShapeColorStack`) 与同心缩圈软腮红 (`ConcentricSoftBlush`)。
pub(crate) fn classify_translucent_structures(
    stickers: &[Sticker],
) -> TranslucentStructureClassification {
    let n = stickers.len();
    let mut is_stack_base = vec![false; n];
    let mut is_stack_top = vec![false; n];
    let mut stack_base_of = vec![None; n];
    let mut stack_top_counts = vec![0usize; n];
    let mut is_blush = vec![false; n];

    // 1. 识别 2~3 层同形叠色混色栈（底层 tr == 100 + 1~2 个顶层 tr in 1..=99，中间无不同几何重叠遮挡层）
    for j in 0..n {
        let sj = &stickers[j];
        if !(1..=99).contains(&sj.transparency) {
            continue;
        }
        let mut i = j;
        while i > 0 {
            i -= 1;
            let si = &stickers[i];
            if !same_shape_geometry(si, sj) {
                continue;
            }
            if si.transparency == 100 {
                // 允许 2 层 (100 + top) 或 3 层 (100 + top1 + top2)
                if stack_top_counts[i] < 2 {
                    let blocked = ((i + 1)..j).any(|m| {
                        let sm = &stickers[m];
                        !same_shape_geometry(si, sm) && rotated_bboxes_overlap(si, sm)
                    });
                    if !blocked {
                        is_stack_base[i] = true;
                        is_stack_top[j] = true;
                        stack_base_of[j] = Some(i);
                        stack_top_counts[i] += 1;
                    }
                }
                break;
            } else if !is_stack_top[i] {
                // 前方存在未配对的同形半透明层，不再越过它向上溯源
                break;
            }
        }
    }

    let stack_group_count = is_stack_base.iter().filter(|&&b| b).count();

    // 2. 识别同心缩圈软腮红（0 樱粉 / 1 玫红椭圆、tr in 4..=25、中心距 <= 2.0px、面积逐层递减、同侧 2..=8 层）
    let mut blush_seqs: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        if is_stack_top[i] {
            continue;
        }
        let s = &stickers[i];
        if s.shape_id != SHAPE_ELLIPSE
            || !matches!(s.paster_id, 354530 | 364325)
            || !(4..=25).contains(&s.transparency)
        {
            continue;
        }
        let (cx, cy) = s.center();
        let area = s.area();

        let mut best_seq: Option<(usize, f64)> = None;
        for (si, seq) in blush_seqs.iter().enumerate() {
            let last_idx = *seq.last().unwrap();
            let last = &stickers[last_idx];
            let (lx, ly) = last.center();
            let dist = (cx - lx).hypot(cy - ly);
            if dist <= 2.0 && area < last.area() - 1e-3 {
                let occluded_between = ((last_idx + 1)..i).any(|m| {
                    stickers[m].transparency >= 100 && rotated_bboxes_overlap(&stickers[m], s)
                });
                if !occluded_between
                    && best_seq.map(|(_, bd)| dist < bd).unwrap_or(true)
                {
                    best_seq = Some((si, dist));
                }
            }
        }

        if let Some((si, _)) = best_seq {
            blush_seqs[si].push(i);
        } else {
            blush_seqs.push(vec![i]);
        }
    }

    let mut blush_group_count = 0usize;
    for seq in blush_seqs {
        if (2..=8).contains(&seq.len()) {
            blush_group_count += 1;
            for idx in seq {
                is_blush[idx] = true;
            }
        }
    }

    TranslucentStructureClassification {
        is_stack_base,
        is_stack_top,
        stack_base_of,
        is_blush,
        stack_group_count,
        blush_group_count,
    }
}

fn estimate_ui_overlap(stickers: &[Sticker], rendered_rgba: Option<&RgbaImage>) -> (f64, f64) {
    if let Some(rgba) = rendered_rgba {
        let (w, h) = rgba.dimensions();
        let mut fg_total = 0u64;
        let mut left_fg = 0u64;
        let mut right_fg = 0u64;
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(4) {
                if rgba.get_pixel(x, y).0[3] > 20 {
                    fg_total += 1;
                    if x < 240 {
                        left_fg += 1;
                    }
                    if x > 940 {
                        right_fg += 1;
                    }
                }
            }
        }
        if fg_total > 0 {
            return (
                left_fg as f64 * 100.0 / fg_total as f64,
                right_fg as f64 * 100.0 / fg_total as f64,
            );
        }
    }

    // 回退：基于非全画布贴纸面积估算
    let mut total_a = 0.0f64;
    let mut left_a = 0.0f64;
    let mut right_a = 0.0f64;
    for s in stickers {
        if s.size_x >= CANVAS_WF * 0.92 && s.size_y >= CANVAS_HF * 0.92 {
            continue;
        }
        let a = s.area();
        total_a += a;
        let (cx, _) = s.center();
        if cx < 240.0 {
            left_a += a;
        }
        if cx > 940.0 {
            right_a += a;
        }
    }
    if total_a <= 1.0 {
        (0.0, 0.0)
    } else {
        (left_a * 100.0 / total_a, right_a * 100.0 / total_a)
    }
}

/// 统计 `Transparency == 100` 纯实色贴纸数量及占比（0.0..=100.0；空切片返回 `(0, 0.0)`）。
pub fn count_opaque_solid_layers(stickers: &[Sticker]) -> (usize, f64) {
    if stickers.is_empty() {
        return (0, 0.0);
    }
    let solid = stickers.iter().filter(|s| is_solid_sticker(s)).count();
    let pct = solid as f64 * 100.0 / stickers.len() as f64;
    (solid, pct)
}

/// 判定非空蓝图是否 100% 全部由 `Transparency == 100` 纯实色贴纸构成。
pub fn is_all_opaque_solid(stickers: &[Sticker]) -> bool {
    !stickers.is_empty() && stickers.iter().all(is_solid_sticker)
}

/// 面向“人类画感 / 贴纸感”的多维定量评估结果（纯算法，零外置模型依赖）。
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct HumanCraftMetrics {
    /// 多尺度结构相似度 (MS-SSIM, 0.0..=1.0)
    pub ms_ssim: f64,
    /// 大块色块覆盖完整度：按容差聚类（ΔE/RGB 阈值聚类，消除 JPEG/抗锯齿微噪影响）提取面积 >= 0.4% 画布
    ///（或 >= 280 px 等价尺度）的前景大块连通域后的无漏块/无空洞覆盖率 (0.0..=1.0)
    pub macro_block_completeness: f64,
    /// 前景轮廓离散曲率连续平滑度（Gestalt Good Continuation，0.0..=1.0）
    pub contour_smoothness: f64,
    /// 非 ROI 小面积 (< 40 px) 碎斑贴纸与孤立噪点污染率（0.0..=1.0，越低越干净）
    pub speckle_fragmentation_ratio: f64,
    /// 综合“人类画感 / 贴纸感”评分 (0.0..=100.0)
    pub human_craft_score: f64,
}

/// 计算面向“人类画感 / 贴纸感”的多维质量指标（MS-SSIM、容差聚类大块完整度、轮廓平滑度、非 ROI 碎斑率与综合分）。
pub fn evaluate_human_craft_metrics(
    orig_rgba: &RgbaImage,
    rendered_rgba: &RgbaImage,
    fg_mask: &[u8],
    stickers: &[Sticker],
    roi_mask: Option<&[u8]>,
) -> HumanCraftMetrics {
    let (w_u32, h_u32) = orig_rgba.dimensions();
    let w = w_u32 as usize;
    let h = h_u32 as usize;
    let n = w * h;
    if w == 0 || h == 0 || rendered_rgba.dimensions() != (w_u32, h_u32) {
        return HumanCraftMetrics::default();
    }

    let raw_o = orig_rgba.as_raw();
    let raw_r = rendered_rgba.as_raw();
    let has_fg_slice = fg_mask.len() >= n;

    let is_fg = |idx: usize| -> bool {
        if has_fg_slice {
            fg_mask[idx] >= 128
        } else {
            raw_o[idx * 4 + 3] >= 128
        }
    };
    let orig_fg_cnt = (0..n).filter(|&i| is_fg(i)).count();
    let r_fg_cnt_pre = raw_r.chunks_exact(4).filter(|p| p[3] >= 128).count();
    let no_render = orig_fg_cnt > 0 && (stickers.is_empty() || r_fg_cnt_pre == 0);
    let fg_cov_ratio = if orig_fg_cnt > 0 {
        if no_render {
            0.0
        } else {
            (r_fg_cnt_pre as f64 / orig_fg_cnt as f64).clamp(0.0, 1.0)
        }
    } else if r_fg_cnt_pre == 0 {
        1.0
    } else {
        0.0
    };

    // 1. 多尺度结构相似度 (MS-SSIM)：若处于透明背景模式且 orig_rgba 自身不带透明通道，则将 fg_mask 同步写入有效 alpha；
    //    并在前景缺漏/空白画布时按前景覆盖率缩放，防止纯平零方差画布虚高
    let raw_ms_ssim = if has_fg_slice && fg_mask[..n].iter().any(|&v| v < 128) {
        let mut eff_buf = raw_o.clone();
        for i in 0..n {
            let a_idx = i * 4 + 3;
            eff_buf[a_idx] = eff_buf[a_idx].min(fg_mask[i]);
        }
        let eff_img = RgbaImage::from_raw(w_u32, h_u32, eff_buf).expect("valid eff rgba");
        compute_ms_ssim(&eff_img, rendered_rgba)
    } else {
        compute_ms_ssim(orig_rgba, rendered_rgba)
    };
    let ms_ssim = if orig_fg_cnt > 0 && fg_cov_ratio < 0.85 {
        raw_ms_ssim * (fg_cov_ratio / 0.85).clamp(0.0, 1.0)
    } else {
        raw_ms_ssim
    };

    // 2. 容差颜色聚类提取原图前景大块连通域，评估大块无漏块/无空洞覆盖率 (0.0..=1.0)
    //    采用 0.4% 画布面积下限（在 1280×960 下封顶 480 px，兼顾 >=280px 等价尺度与测试小图 16..262px）
    let macro_min_px = (n as f64 * 0.004).clamp(16.0, 480.0).round() as usize;

    let mut vis = vec![false; n];
    let mut queue = VecDeque::with_capacity(1024);
    let mut macro_total = 0usize;
    let mut macro_matched = 0usize;

    for i in 0..n {
        if vis[i] || !is_fg(i) {
            vis[i] = true;
            continue;
        }
        let o0 = i * 4;
        let seed_rgb = [raw_o[o0], raw_o[o0 + 1], raw_o[o0 + 2]];
        vis[i] = true;
        queue.push_back(i);
        let mut comp = Vec::with_capacity(256);

        while let Some(c) = queue.pop_front() {
            comp.push(c);
            let co = c * 4;
            let cur_rgb = [raw_o[co], raw_o[co + 1], raw_o[co + 2]];
            let x = c % w;
            let y = c / w;
            let nbs = [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < w { Some(c + 1) } else { None },
                if y > 0 { Some(c - w) } else { None },
                if y + 1 < h { Some(c + w) } else { None },
            ];
            for nb in nbs.into_iter().flatten() {
                if vis[nb] || !is_fg(nb) {
                    continue;
                }
                let no = nb * 4;
                let nb_rgb = [raw_o[no], raw_o[no + 1], raw_o[no + 2]];
                // 双门限容差聚类：既吸收 JPEG 噪点与平缓过渡（<=360），又在边界跳变处精准截断（<=140）
                if perceptual_dist_sq(nb_rgb, seed_rgb) <= 360.0
                    && perceptual_dist_sq(nb_rgb, cur_rgb) <= 140.0
                {
                    vis[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        if comp.len() >= macro_min_px {
            macro_total += comp.len();
            for &pi in &comp {
                let ro = pi * 4;
                if raw_r[ro + 3] < 128 {
                    continue;
                }
                let orig_rgb = [raw_o[ro], raw_o[ro + 1], raw_o[ro + 2]];
                let ren_rgb = [raw_r[ro], raw_r[ro + 1], raw_r[ro + 2]];
                let pal_rgb = PALETTE_RGB[find_nearest_palette_idx(orig_rgb)];
                let min_pal_sq = perceptual_dist_sq(orig_rgb, pal_rgb);
                let ren_sq = perceptual_dist_sq(orig_rgb, ren_rgb);
                // 在官方 20 色不可消色差基础上允许合理抗锯齿/聚类容差；漏块、空洞或异色吞噬将被严厉判定为未覆盖
                if ren_sq <= min_pal_sq + 950.0 {
                    macro_matched += 1;
                }
            }
        }
    }

    let macro_block_completeness = if macro_total > 0 {
        (macro_matched as f64 / macro_total as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // 3. 前景轮廓连续平滑度 (0.0..=1.0)：空画布或无贴纸输出不得凭借“无边缘”白拿 1.0 平滑分
    let contour_smoothness = if no_render {
        0.0
    } else if orig_fg_cnt > 0 && fg_cov_ratio < 0.50 {
        compute_contour_smoothness(rendered_rgba) * (fg_cov_ratio / 0.50).clamp(0.0, 1.0)
    } else {
        compute_contour_smoothness(rendered_rgba)
    };

    // 4. 非 ROI 小面积碎斑贴纸与孤立 (< 40 px) 像素碎斑污染率 (0.0..=1.0)
    let in_roi = |px: usize, py: usize| -> bool {
        if let Some(rm) = roi_mask {
            if rm.len() >= n && px < w && py < h {
                return rm[py * w + px] > 0;
            }
        }
        false
    };

    let sticker_frag_ratio = if stickers.is_empty() {
        0.0
    } else {
        let tiny_cnt = stickers
            .iter()
            .filter(|s| {
                let (cx, cy) = s.center();
                let ix = (cx.round() as isize).clamp(0, w.saturating_sub(1) as isize) as usize;
                let iy = (cy.round() as isize).clamp(0, h.saturating_sub(1) as isize) as usize;
                !in_roi(ix, iy) && s.area() < 400.0
            })
            .count();
        tiny_cnt as f64 / stickers.len() as f64
    };

    // 扫描渲染前景中完全陷入同色平滑背景内部的 < 40 px 孤立非 ROI 碎斑像素（避免误伤正常双色抗锯齿过渡带）
    let mut r_vis = vec![false; n];
    let mut r_fg_cnt = 0usize;
    let mut r_speckle_px = 0usize;
    for i in 0..n {
        if r_vis[i] || raw_r[i * 4 + 3] < 128 {
            r_vis[i] = true;
            continue;
        }
        r_fg_cnt += 1;
        let x0 = i % w;
        let y0 = i / w;
        if in_roi(x0, y0) {
            r_vis[i] = true;
            continue;
        }
        let ro = i * 4;
        let seed_rgb = [raw_r[ro], raw_r[ro + 1], raw_r[ro + 2]];
        r_vis[i] = true;
        queue.push_back(i);
        let mut comp = Vec::with_capacity(64);
        let mut surrounding_colors: Vec<[u8; 3]> = Vec::with_capacity(16);

        while let Some(c) = queue.pop_front() {
            comp.push(c);
            let x = c % w;
            let y = c / w;
            let nbs = [
                if x > 0 { Some(c - 1) } else { None },
                if x + 1 < w { Some(c + 1) } else { None },
                if y > 0 { Some(c - w) } else { None },
                if y + 1 < h { Some(c + w) } else { None },
            ];
            for nb in nbs.into_iter().flatten() {
                let no = nb * 4;
                if raw_r[no + 3] < 128 {
                    continue;
                }
                let nb_rgb = [raw_r[no], raw_r[no + 1], raw_r[no + 2]];
                if perceptual_dist_sq(nb_rgb, seed_rgb) <= 200.0 {
                    if !r_vis[nb] && !in_roi(nb % w, nb / w) {
                        r_vis[nb] = true;
                        queue.push_back(nb);
                    }
                } else if comp.len() < 40 && surrounding_colors.len() < 16 {
                    surrounding_colors.push(nb_rgb);
                }
            }
        }
        if comp.len() < 40 && surrounding_colors.len() >= 2 {
            let ref_col = surrounding_colors[0];
            let surrounded_by_single_region = surrounding_colors
                .iter()
                .all(|&c| perceptual_dist_sq(c, ref_col) <= 220.0);
            if surrounded_by_single_region {
                r_speckle_px += comp.len();
            }
        }
    }
    let pixel_speckle_norm = if r_fg_cnt > 0 {
        ((r_speckle_px as f64 / r_fg_cnt as f64) * 20.0).min(1.0)
    } else {
        0.0
    };
    let speckle_fragmentation_ratio = if stickers.is_empty() {
        pixel_speckle_norm
    } else {
        (0.70 * sticker_frag_ratio + 0.30 * pixel_speckle_norm).clamp(0.0, 1.0)
    };

    // 5. 综合“人类画感 / 贴纸感”评分 (0.0..=100.0)：对空画布或严重欠覆盖施以门控惩罚
    let raw_score = (0.35 * macro_block_completeness
        + 0.28 * contour_smoothness
        + 0.25 * ms_ssim
        + 0.12 * (1.0 - speckle_fragmentation_ratio))
        .clamp(0.0, 1.0)
        * 100.0;
    let human_craft_score = if no_render {
        0.0
    } else if orig_fg_cnt > 0 && (macro_block_completeness < 0.25 || fg_cov_ratio < 0.25) {
        let gate = (macro_block_completeness.min(fg_cov_ratio) / 0.25).clamp(0.0, 1.0);
        raw_score * (0.20 + 0.80 * gate)
    } else {
        raw_score
    };

    HumanCraftMetrics {
        ms_ssim,
        macro_block_completeness,
        contour_smoothness,
        speckle_fragmentation_ratio,
        human_craft_score,
    }
}

/// 自动扫描本机常见《诛仙世界》个人主页本地蓝图目录。
pub fn discover_game_blueprint_dirs() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(&profile);
        candidates.push(p.join("Documents").join("ZXSJ").join("Blueprint"));
        candidates.push(p.join("Documents").join("诛仙世界").join("Blueprint"));
        candidates.push(p.join("Documents").join("诛仙世界").join("个人主页蓝图"));
        candidates.push(p.join("AppData").join("Local").join("ZXSJ").join("Saved").join("Blueprint"));
        candidates.push(p.join("AppData").join("Local").join("ZhuXianWorld").join("Saved").join("Blueprint"));
    }

    for drive in ["C:", "D:", "E:", "F:"] {
        let root = PathBuf::from(format!("{drive}\\"));
        candidates.push(root.join("Program Files").join("ZhuXianWorld").join("Saved").join("Blueprint"));
        candidates.push(root.join("Program Files (x86)").join("ZhuXianWorld").join("Saved").join("Blueprint"));
        candidates.push(root.join("Games").join("ZhuXianWorld").join("Saved").join("Blueprint"));
        candidates.push(root.join("Games").join("诛仙世界").join("Saved").join("Blueprint"));
        candidates.push(root.join("WeGameApps").join("rail_apps").join("诛仙世界").join("Saved").join("Blueprint"));
        candidates.push(root.join("PerfectWorld").join("ZhuXianWorld").join("Saved").join("Blueprint"));
    }

    let mut found = Vec::new();
    for dir in candidates {
        if dir.is_dir() && !found.contains(&dir) {
            found.push(dir);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{SHAPE_ELLIPSE, SHAPE_RECT};

    #[test]
    fn test_audit_green_light() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 460.0, 480.0, 500.0, 600.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 460.0, 460.0, 220.0, 260.0, 0, 28),
        ];
        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export);
        assert_eq!(rep.items.len(), 5);
        assert_eq!(rep.outside_count, 0);
        assert_eq!(rep.star_count, 0);
    }

    #[test]
    fn test_audit_translucent_warns_not_fails() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_RECT, 364335, 500.0, 450.0, 200.0, 120.0, 0, 60),
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 600.0, 480.0, 180.0, 100.0, 0, 45),
        ];
        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export, "unexpected translucent layers must warn, never fail");
        assert_eq!(rep.items.len(), 5);
        let purity = rep.items.iter().find(|it| it.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Warn);
        assert!(purity.summary.contains("66.7%"));
    }

    #[test]
    fn test_audit_pure_solid_passes() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 640.0, 480.0, 300.0, 300.0, 0, 100),
        ];
        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export);
        let purity = rep.items.iter().find(|it| it.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Pass);
    }

    #[test]
    fn test_opaque_solid_count_helpers() {
        assert_eq!(count_opaque_solid_layers(&[]), (0, 0.0));
        assert!(!is_all_opaque_solid(&[]));

        let all_solid = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 640.0, 480.0, 300.0, 300.0, 0, 100),
        ];
        assert_eq!(count_opaque_solid_layers(&all_solid), (2, 100.0));
        assert!(is_all_opaque_solid(&all_solid));

        let mixed = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 640.0, 480.0, 300.0, 300.0, 0, 50),
        ];
        assert_eq!(count_opaque_solid_layers(&mixed), (1, 50.0));
        assert!(!is_all_opaque_solid(&mixed));
    }

    #[test]
    fn test_evaluate_human_craft_metrics_macro_clustering_and_speckle() {
        use image::Rgba;

        let w = 128u32;
        let h = 128u32;
        let n = (w * h) as usize;
        let mut orig = RgbaImage::from_pixel(w, h, Rgba([238, 247, 242, 255]));
        let mut rendered = RgbaImage::from_pixel(w, h, Rgba([238, 247, 242, 255]));

        // 在左半部构建带模拟 JPEG 轻微噪点 (±4) 的大块藏蓝服饰色块，右半部构建樱粉圆形大块
        for y in 16..112 {
            for x in 12..60 {
                let jitter = ((x * 7 + y * 13) % 9) as i16 - 4;
                let r = (20 + jitter).clamp(0, 255) as u8;
                let g = (74 + jitter).clamp(0, 255) as u8;
                let b = (116 + jitter).clamp(0, 255) as u8;
                orig.put_pixel(x, y, Rgba([r, g, b, 255]));
                // 渲染图用官方纯实色 364335 (20, 74, 116) 完整覆盖
                rendered.put_pixel(x, y, Rgba([20, 74, 116, 255]));
            }
        }
        for y in 0..h {
            for x in 64..w {
                let dx = x as f64 - 92.0;
                let dy = y as f64 - 64.0;
                if dx.hypot(dy) <= 28.0 {
                    orig.put_pixel(x, y, Rgba([242, 180, 178, 255]));
                    // 渲染图用官方纯实色 354530 (239, 175, 173) 完整覆盖
                    rendered.put_pixel(x, y, Rgba([239, 175, 173, 255]));
                }
            }
        }

        let fg_mask = vec![255u8; n];
        let clean_stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 64.0, 64.0, 128.0, 128.0, 0, 100),
            Sticker::new_centered(SHAPE_RECT, 364335, 36.0, 64.0, 48.0, 96.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 92.0, 64.0, 56.0, 56.0, 0, 100),
        ];

        let m_clean = evaluate_human_craft_metrics(&orig, &rendered, &fg_mask, &clean_stickers, None);
        assert!(
            m_clean.macro_block_completeness >= 0.99,
            "macro_block_completeness={}",
            m_clean.macro_block_completeness
        );
        assert!(m_clean.ms_ssim >= 0.92, "ms_ssim={}", m_clean.ms_ssim);
        assert!(
            m_clean.contour_smoothness >= 0.85,
            "contour_smoothness={}",
            m_clean.contour_smoothness
        );
        assert!(
            m_clean.speckle_fragmentation_ratio <= 0.01,
            "speckle={}",
            m_clean.speckle_fragmentation_ratio
        );
        assert!(
            m_clean.human_craft_score >= 90.0,
            "score={}",
            m_clean.human_craft_score
        );

        // 漏掉左半大块色块：macro_block_completeness 必须显著下跌
        let mut missing = rendered.clone();
        for y in 16..112 {
            for x in 12..60 {
                missing.put_pixel(x, y, Rgba([238, 247, 242, 255]));
            }
        }
        let m_miss = evaluate_human_craft_metrics(&orig, &missing, &fg_mask, &clean_stickers, None);
        assert!(
            m_miss.macro_block_completeness < 0.75
                && m_miss.macro_block_completeness + 0.25 < m_clean.macro_block_completeness,
            "missing macro should drop completeness, got {}",
            m_miss.macro_block_completeness
        );
        assert!(m_miss.human_craft_score + 10.0 < m_clean.human_craft_score);

        // 非 ROI 碎斑贴纸 + 孤立噪点污染 vs ROI 保护免罚
        let mut speckled = rendered.clone();
        for dy in 0..3 {
            for dx in 0..3 {
                speckled.put_pixel(90 + dx, 62 + dy, Rgba([31, 38, 35, 255]));
            }
        }
        let mut noisy_stickers = clean_stickers.clone();
        for k in 0..6 {
            noisy_stickers.push(Sticker::new_centered(
                SHAPE_ELLIPSE,
                364343,
                90.0 + k as f64 * 0.5,
                62.0,
                12.0,
                12.0,
                0,
                100,
            ));
        }
        let m_noisy = evaluate_human_craft_metrics(&orig, &speckled, &fg_mask, &noisy_stickers, None);
        assert!(
            m_noisy.speckle_fragmentation_ratio > 0.40,
            "non-ROI tiny stickers + speckle should raise ratio, got {}",
            m_noisy.speckle_fragmentation_ratio
        );

        // 将 (90, 62) 附近纳入 roi_mask 后，碎斑污染率应回到 0.0
        let mut roi = vec![0u8; n];
        for y in 56..72 {
            for x in 84..100 {
                roi[y * w as usize + x] = 255;
            }
        }
        let m_roi =
            evaluate_human_craft_metrics(&orig, &speckled, &fg_mask, &noisy_stickers, Some(&roi));
        assert!(
            m_roi.speckle_fragmentation_ratio < 0.05,
            "ROI-protected micro details must not be penalized, got {}",
            m_roi.speckle_fragmentation_ratio
        );

        // 空渲染 / stickers = [] 对抗纯实色前景：禁止拿到高 MS-SSIM / 1.0 平滑分，总分必须 < 25.0
        let solid_red = RgbaImage::from_pixel(w, h, Rgba([237, 72, 69, 255]));
        let blank_render = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 0]));
        let m_empty = evaluate_human_craft_metrics(&solid_red, &blank_render, &fg_mask, &[], None);
        assert_eq!(m_empty.macro_block_completeness, 0.0);
        assert_eq!(m_empty.contour_smoothness, 0.0);
        assert!(
            m_empty.ms_ssim < 0.05 && m_empty.human_craft_score < 20.0,
            "empty render must score < 20.0, got score={}, ms_ssim={}",
            m_empty.human_craft_score,
            m_empty.ms_ssim
        );

        // 极低覆盖（仅 1 个 10×10 贴纸盖在纯红大前景上）：同样不得虚高，总分必须 < 20.0
        let mut tiny_only = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 0]));
        for y in 0..10 {
            for x in 0..10 {
                tiny_only.put_pixel(x, y, Rgba([237, 72, 69, 255]));
            }
        }
        let one_tiny = vec![Sticker::new_centered(
            SHAPE_RECT,
            364326,
            5.0,
            5.0,
            10.0,
            10.0,
            0,
            100,
        )];
        let m_tiny =
            evaluate_human_craft_metrics(&solid_red, &tiny_only, &fg_mask, &one_tiny, None);
        assert!(
            m_tiny.human_craft_score < 20.0,
            "tiny coverage must score < 20.0, got {}",
            m_tiny.human_craft_score
        );
    }

    #[test]
    fn test_audit_same_shape_color_stack_2_and_3_layers_pass() {
        let stickers = vec![
            // 背景底色
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            // 2 层同形混色栈：象牙白(100) + 樱粉(30)
            Sticker::new_centered(SHAPE_ELLIPSE, 364341, 400.0, 420.0, 160.0, 200.0, 15, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 400.02, 419.98, 160.01, 200.0, 15, 30),
            // 3 层同形混色栈（含小微件 12x12，验证不触发 tiny_faint）：象牙白(100) + 米黄(21) + 樱粉(22)
            Sticker::new_centered(SHAPE_ELLIPSE, 364341, 700.0, 300.0, 12.0, 12.0, 345, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364336, 700.0, 300.0, 12.0, 12.0, 345, 21),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 700.03, 299.97, 12.02, 12.0, 345, 22),
        ];
        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export);
        let purity = rep.items.iter().find(|it| it.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Pass, "summary={}", purity.summary);
        assert!(purity.summary.contains("合规同形混色栈 3 层"));
        assert!(purity.summary.contains("微弱碎斑 0 处"));
    }

    #[test]
    fn test_audit_concentric_soft_blush_pass() {
        let mut stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
        ];
        // 左脸颊 5 层同心缩圈软腮红（含最小圈 <= 220 area & tr <= 22，不应被误判碎斑）
        for (k, (w, h, tr)) in [
            (84.0, 78.0, 12),
            (66.0, 60.0, 11),
            (50.0, 46.0, 10),
            (32.0, 28.0, 9),
            (14.0, 14.0, 8),
        ]
        .into_iter()
        .enumerate()
        {
            let pid = if k == 4 { 364325 } else { 354530 };
            stickers.push(Sticker::new_centered(
                SHAPE_ELLIPSE,
                pid,
                420.0 + (k as f64) * 0.3,
                490.0 - (k as f64) * 0.2,
                w,
                h,
                0,
                tr,
            ));
        }
        // 右脸颊 3 层同心缩圈软腮红
        for (w, h, tr) in [(80.0, 72.0, 14), (56.0, 50.0, 11), (34.0, 30.0, 7)] {
            stickers.push(Sticker::new_centered(
                SHAPE_ELLIPSE,
                354530,
                620.0,
                490.0,
                w,
                h,
                0,
                tr,
            ));
        }

        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export);
        let purity = rep.items.iter().find(|it| it.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Pass, "summary={}", purity.summary);
        assert!(purity.summary.contains("同心软腮红 8 层"));
        assert!(purity.summary.contains("微弱碎斑 0 处"));
    }

    #[test]
    fn test_audit_unordered_translucent_clutter_still_warns() {
        let stickers = vec![
            Sticker::new_centered(SHAPE_RECT, 364341, 640.0, 480.0, 1280.0, 960.0, 0, 100),
            // 非同心递增/漂移且色号不在樱粉/玫红之列的小块半透明碎斑
            Sticker::new_centered(SHAPE_ELLIPSE, 364330, 300.0, 300.0, 12.0, 12.0, 0, 15),
            // 漂移中心 > 2.0px 的低透明樱粉小块，不能伪装成同心腮红
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 500.0, 400.0, 14.0, 14.0, 0, 12),
            Sticker::new_centered(SHAPE_ELLIPSE, 354530, 512.0, 400.0, 12.0, 12.0, 0, 10),
        ];
        let rep = audit_blueprint(&stickers, None);
        assert!(rep.ready_to_export);
        let purity = rep.items.iter().find(|it| it.key == "aesthetic_purity").unwrap();
        assert_eq!(purity.status, AuditStatus::Warn);
        assert!(purity.summary.contains("3 张非预期半透明层"));
        assert!(purity.summary.contains("微弱碎斑 3 处"));
    }
}

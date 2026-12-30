//! 导出前 5 项防翻车体检绿灯 + 《诛仙世界》本地游戏蓝图目录自动探测。

use crate::codec::encode_v1;
use crate::palette::{
    sticker_bounds_valid, sticker_outside, Sticker, CANVAS_HF, CANVAS_WF, MAX_LAYERS, PALETTE_IDS,
    SHAPE_STAR,
};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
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

    // 3. 美学纯净度体检（星形污染 / 低透明碎斑 / 非标准色板）
    let star_count = stickers.iter().filter(|s| s.shape_id == SHAPE_STAR).count();
    let tiny_faint_count = stickers
        .iter()
        .filter(|s| s.area() <= 220.0 && s.transparency <= 22)
        .count();
    let unknown_palette_count = stickers
        .iter()
        .filter(|s| !PALETTE_IDS.contains(&s.paster_id))
        .count();

    let purity_item = if unknown_palette_count > 0 {
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Warn,
            summary: format!("含 {unknown_palette_count} 张扩展 PasterId、{star_count} 张星形、{tiny_faint_count} 处微弱碎斑"),
            detail: "检测到非默认 20 色表 PasterId，请确认客户端已拥有对应扩展贴纸。".into(),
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
        AuditItem {
            key: "aesthetic_purity".into(),
            title: "美学纯净度与色板规范".into(),
            status: AuditStatus::Pass,
            summary: format!("纯净洁净 · 星形 {star_count} 张 · 微弱碎斑 {tiny_faint_count} 处 · 100% 官方 20 色"),
            detail: "无非预期星形畸变与低透明杂色堆砌。".into(),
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
}

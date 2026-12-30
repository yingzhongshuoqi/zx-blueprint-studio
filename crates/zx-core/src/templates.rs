//! 截断救星 · 11 套客单画框与背景模板（全部采用合法 8 形状 + 官方 20 色参数化生成）。

use crate::palette::{
    find_optimal_solid_bg, Sticker, CANVAS_HF, CANVAS_WF, SHAPE_ELLIPSE, SHAPE_HEXAGON,
    SHAPE_PARALLELOGRAM, SHAPE_RECT, SHAPE_TRAPEZOID, SHAPE_TRIANGLE,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateKind {
    Transparent,
    Solid,
    PolkaDots,
    DiagonalStripes,
    SoftGrid,
    Polaroid,
    ComicPanels,
    ChineseRoundWindow,
    FoldingFan,
    MagazineFrame,
    AuraGlow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateInfo {
    pub id: TemplateKind,
    pub name: String,
    pub category: String,
    pub description: String,
    pub estimated_layers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateConfig {
    /// 主背景色（默认象牙白 `[238, 247, 242]`）
    pub primary_rgb: [u8; 3],
    /// 点缀/波点/边框色 PasterId（默认樱粉 `354530`）
    pub accent_paster_id: i32,
    /// 辅助/深色线条 PasterId（默认藏蓝 `364335`）
    pub secondary_paster_id: i32,
    /// 右侧主页 3D 角色避让留白比例（默认 `0.25`）
    pub right_margin: f64,
}

impl Default for TemplateConfig {
    fn default() -> Self {
        Self {
            primary_rgb: [238, 247, 242],
            accent_paster_id: 354530,
            secondary_paster_id: 364335,
            right_margin: 0.25,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateResult {
    pub kind: TemplateKind,
    /// 垫在主体下方的背景贴纸
    pub bg_stickers: Vec<Sticker>,
    /// 盖在主体上方的画框/遮边贴纸（完美消化半身/侧边截断！）
    pub fg_frame_stickers: Vec<Sticker>,
    /// 建议主体摆放安全框 `[x0, y0, x1, y1]`
    pub safe_subject_box: [f64; 4],
    /// 模板总计占用贴纸层数（自动计入 400 层预算）
    pub budget_used: usize,
}

pub fn list_templates() -> Vec<TemplateInfo> {
    vec![
        TemplateInfo {
            id: TemplateKind::Transparent,
            name: "纯净无底透底".into(),
            category: "基础".into(),
            description: "0 张背景贴纸，纯人物立绘抠图直接融入游戏主页。".into(),
            estimated_layers: 0,
        },
        TemplateInfo {
            id: TemplateKind::Solid,
            name: "智能纯色底".into(),
            category: "基础".into(),
            description: "自动匹配 1~2 层高纯度柔和纯色底板。".into(),
            estimated_layers: 1,
        },
        TemplateInfo {
            id: TemplateKind::PolkaDots,
            name: "白言言波点底".into(),
            category: "客单背景".into(),
            description: "经典柔和底色叠加错落大波点，少女感与可爱客单百搭。".into(),
            estimated_layers: 18,
        },
        TemplateInfo {
            id: TemplateKind::DiagonalStripes,
            name: "清新斜纹底".into(),
            category: "客单背景".into(),
            description: "糖果色斜向宽条纹衬底，轻盈透气有设计感。".into(),
            estimated_layers: 11,
        },
        TemplateInfo {
            id: TemplateKind::SoftGrid,
            name: "手账柔和网格".into(),
            category: "客单背景".into(),
            description: "低透明精致网格线衬底，适合二次元 Q 版与手账风。".into(),
            estimated_layers: 14,
        },
        TemplateInfo {
            id: TemplateKind::Polaroid,
            name: "拍立得复古相纸".into(),
            category: "截断救星".into(),
            description: "四周宽白边与底部宽相纸留白，一键拯救半身截断图！".into(),
            estimated_layers: 8,
        },
        TemplateInfo {
            id: TemplateKind::ComicPanels,
            name: "日漫分镜画格".into(),
            category: "截断救星".into(),
            description: "利落分镜边框与角标色块，破框动感十足。".into(),
            estimated_layers: 9,
        },
        TemplateInfo {
            id: TemplateKind::ChineseRoundWindow,
            name: "中式月洞圆窗".into(),
            category: "国风画框".into(),
            description: "国风园林圆窗构图，四角雅致框边巧妙遮盖边缘截断。".into(),
            estimated_layers: 12,
        },
        TemplateInfo {
            id: TemplateKind::FoldingFan,
            name: "国风折扇扇面".into(),
            category: "国风画框".into(),
            description: "典雅折扇底衬与扇骨装饰，仙侠国风立绘绝配。".into(),
            estimated_layers: 11,
        },
        TemplateInfo {
            id: TemplateKind::MagazineFrame,
            name: "时尚杂志封面框".into(),
            category: "截断救星".into(),
            description: "极简高定杂志边框、顶部色条与底部视觉配重块。".into(),
            estimated_layers: 9,
        },
        TemplateInfo {
            id: TemplateKind::AuraGlow,
            name: "柔光背光光环".into(),
            category: "氛围背光".into(),
            description: "无需铺满全画布，仅在主体背后衬托柔和同心光晕与几何星轨。".into(),
            estimated_layers: 6,
        },
    ]
}

pub fn build_template(kind: TemplateKind, cfg: &TemplateConfig) -> TemplateResult {
    let rm = cfg.right_margin.clamp(0.0, 0.40);
    let active_w = CANVAS_WF * (1.0 - rm);
    let mut bg = Vec::new();
    let mut fg = Vec::new();
    let mut safe_box = [24.0, 20.0, active_w - 20.0, CANVAS_HF - 12.0];

    let push_solid_base = |out: &mut Vec<Sticker>, rgb: [u8; 3]| {
        let (layers, _) = find_optimal_solid_bg(rgb);
        for (pid, alpha) in layers {
            out.push(Sticker::new_centered(
                SHAPE_RECT,
                pid,
                CANVAS_WF * 0.5,
                CANVAS_HF * 0.5,
                CANVAS_WF,
                CANVAS_HF,
                0,
                alpha,
            ));
        }
    };

    match kind {
        TemplateKind::Transparent => {}
        TemplateKind::Solid => {
            push_solid_base(&mut bg, cfg.primary_rgb);
        }
        TemplateKind::PolkaDots => {
            push_solid_base(&mut bg, cfg.primary_rgb);
            // 错落柔和波点（白言言客单同款：4 行 × 4 列大圆点，低透明不抢主角）
            let cols = 4usize;
            let rows = 4usize;
            let dx = CANVAS_WF / (cols as f64);
            let dy = CANVAS_HF / (rows as f64);
            for r in 0..rows {
                for c in 0..cols {
                    let shift = if r % 2 == 1 { dx * 0.45 } else { 0.0 };
                    let cx = (c as f64 + 0.35) * dx + shift;
                    let cy = (r as f64 + 0.5) * dy;
                    if cx < 80.0 || cx > CANVAS_WF - 80.0 {
                        continue;
                    }
                    let sz = if (r + c) % 2 == 0 { 118.0 } else { 86.0 };
                    bg.push(Sticker::new_centered(
                        SHAPE_ELLIPSE,
                        cfg.accent_paster_id,
                        cx,
                        cy,
                        sz,
                        sz,
                        0,
                        28,
                    ));
                }
            }
        }
        TemplateKind::DiagonalStripes => {
            push_solid_base(&mut bg, cfg.primary_rgb);
            for i in 0..9 {
                let cx = 110.0 + (i as f64) * 135.0;
                bg.push(Sticker::new_centered(
                    SHAPE_PARALLELOGRAM,
                    cfg.accent_paster_id,
                    cx,
                    CANVAS_HF * 0.5,
                    110.0,
                    920.0,
                    0,
                    20,
                ));
            }
        }
        TemplateKind::SoftGrid => {
            push_solid_base(&mut bg, cfg.primary_rgb);
            for i in 1..=7 {
                let x = (i as f64) * (CANVAS_WF / 8.0);
                bg.push(Sticker::new_centered(
                    SHAPE_RECT,
                    cfg.secondary_paster_id,
                    x,
                    CANVAS_HF * 0.5,
                    10.0,
                    CANVAS_HF,
                    0,
                    10,
                ));
            }
            for j in 1..=5 {
                let y = (j as f64) * (CANVAS_HF / 6.0);
                bg.push(Sticker::new_centered(
                    SHAPE_RECT,
                    cfg.secondary_paster_id,
                    CANVAS_WF * 0.5,
                    y,
                    CANVAS_WF,
                    10.0,
                    0,
                    10,
                ));
            }
        }
        TemplateKind::Polaroid => {
            // 拍立得相纸定位在左侧安全区，用 4 条不透明相纸白框优雅吃掉截断边缘
            let fx0 = 48.0;
            let fy0 = 42.0;
            let fw = (active_w - 96.0).clamp(520.0, 820.0);
            let fh = 876.0;
            let border = 36.0;
            let bottom_bar = 148.0;

            // 投影底片 + 相纸内衬底色
            bg.push(Sticker::new_centered(
                SHAPE_RECT,
                364343,
                fx0 + fw * 0.5 + 14.0,
                fy0 + fh * 0.5 + 14.0,
                fw,
                fh,
                0,
                22,
            ));
            bg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + fw * 0.5,
                fy0 + fh * 0.5,
                fw,
                fh,
                0,
                100,
            ));
            bg.push(Sticker::new_centered(
                SHAPE_RECT,
                cfg.accent_paster_id,
                fx0 + fw * 0.5,
                fy0 + border + (fh - border - bottom_bar) * 0.5,
                fw - border * 2.0,
                fh - border - bottom_bar,
                0,
                16,
            ));

            // 前景四边相纸压边（完美遮住截断！）
            fg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + fw * 0.5,
                fy0 + border * 0.5,
                fw,
                border,
                0,
                100,
            ));
            fg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + fw * 0.5,
                fy0 + fh - bottom_bar * 0.5,
                fw,
                bottom_bar,
                0,
                100,
            ));
            fg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + border * 0.5,
                fy0 + fh * 0.5,
                border,
                fh,
                0,
                100,
            ));
            fg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + fw - border * 0.5,
                fy0 + fh * 0.5,
                border,
                fh,
                0,
                100,
            ));
            // 底部装饰细条
            fg.push(Sticker::new_centered(
                SHAPE_RECT,
                cfg.secondary_paster_id,
                fx0 + fw * 0.5,
                fy0 + fh - bottom_bar * 0.45,
                fw * 0.36,
                10.0,
                0,
                65,
            ));

            safe_box = [
                fx0 + border,
                fy0 + border,
                fx0 + fw - border,
                fy0 + fh - bottom_bar,
            ];
        }
        TemplateKind::ComicPanels => {
            let fx0 = 36.0;
            let fy0 = 36.0;
            let fw = (active_w - 72.0).clamp(560.0, 860.0);
            let fh = 888.0;
            let stroke = 14.0;

            bg.push(Sticker::new_centered(
                SHAPE_RECT,
                364341,
                fx0 + fw * 0.5,
                fy0 + fh * 0.5,
                fw,
                fh,
                0,
                100,
            ));
            // 漫画右上角斜角装饰色块
            bg.push(Sticker::new_centered(
                SHAPE_TRIANGLE,
                cfg.accent_paster_id,
                fx0 + fw - 110.0,
                fy0 + 110.0,
                180.0,
                180.0,
                45,
                45,
            ));
            // 4 条利落漫画黑框压边
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw * 0.5, fy0 + stroke * 0.5, fw, stroke, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw * 0.5, fy0 + fh - stroke * 0.5, fw, stroke, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + stroke * 0.5, fy0 + fh * 0.5, stroke, fh, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw - stroke * 0.5, fy0 + fh * 0.5, stroke, fh, 0, 100));
            // 内衬细线与左下点缀色条
            fg.push(Sticker::new_centered(SHAPE_RECT, cfg.secondary_paster_id, fx0 + 140.0, fy0 + fh - 38.0, 210.0, 16.0, 0, 88));
            fg.push(Sticker::new_centered(SHAPE_RECT, cfg.accent_paster_id, fx0 + 275.0, fy0 + fh - 38.0, 42.0, 16.0, 0, 92));

            safe_box = [fx0 + stroke, fy0 + stroke, fx0 + fw - stroke, fy0 + fh - stroke];
        }
        TemplateKind::ChineseRoundWindow => {
            let cx = active_w * 0.5;
            let cy = CANVAS_HF * 0.5;
            let diam = active_w.min(CANVAS_HF) * 0.86;
            // 外圈金古环 + 雅致底圆
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364338, cx, cy, diam + 28.0, diam + 28.0, 0, 100));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364341, cx, cy, diam, diam, 0, 100));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, cfg.accent_paster_id, cx, cy, diam - 24.0, diam - 24.0, 0, 16));
            // 窗格远山/横棂雅饰
            bg.push(Sticker::new_centered(SHAPE_RECT, 364338, cx, cy + diam * 0.28, diam * 0.78, 10.0, 0, 32));
            bg.push(Sticker::new_centered(SHAPE_RECT, 364338, cx, cy - diam * 0.28, diam * 0.78, 10.0, 0, 24));
            // 前景中式角饰与下部压边流苏（消化腰部截断）
            fg.push(Sticker::new_centered(SHAPE_HEXAGON, 364338, cx, cy + diam * 0.46, 160.0, 34.0, 0, 95));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364327, cx, cy + diam * 0.46, 92.0, 14.0, 0, 90));
            fg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364338, cx - diam * 0.46, cy, 24.0, 24.0, 0, 88));
            fg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364338, cx + diam * 0.46, cy, 24.0, 24.0, 0, 88));

            let r = diam * 0.46;
            safe_box = [cx - r, cy - r, cx + r, cy + r];
        }
        TemplateKind::FoldingFan => {
            let cx = active_w * 0.5;
            let cy = CANVAS_HF * 0.52;
            let fw = (active_w - 60.0).min(860.0);
            // 折扇扇面（上宽下窄倒梯形 + 顶部柔和圆弧 + 金色扇骨）
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364338, cx, cy - 60.0, fw, 680.0, 0, 92));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364341, cx, cy - 52.0, fw - 28.0, 646.0, 0, 100));
            bg.push(Sticker::new_centered(SHAPE_TRAPEZOID, cfg.accent_paster_id, cx, cy + 40.0, fw * 0.82, 420.0, 180, 18));
            // 扇骨放射装饰线
            for deg in [-36, -18, 0, 18, 36] {
                bg.push(Sticker::new_centered(SHAPE_RECT, 364338, cx, cy + 60.0, 10.0, 520.0, deg, 24));
            }
            // 前景扇轴压底
            fg.push(Sticker::new_centered(SHAPE_TRAPEZOID, 364328, cx, CANVAS_HF - 68.0, 240.0, 120.0, 180, 95));
            fg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364337, cx, CANVAS_HF - 40.0, 32.0, 32.0, 0, 100));

            safe_box = [cx - fw * 0.40, 80.0, cx + fw * 0.40, CANVAS_HF - 96.0];
        }
        TemplateKind::MagazineFrame => {
            let fx0 = 32.0;
            let fy0 = 28.0;
            let fw = (active_w - 64.0).clamp(560.0, 860.0);
            let fh = 904.0;
            bg.push(Sticker::new_centered(SHAPE_RECT, 364341, fx0 + fw * 0.5, fy0 + fh * 0.5, fw, fh, 0, 100));
            bg.push(Sticker::new_centered(SHAPE_RECT, cfg.accent_paster_id, fx0 + fw * 0.5, fy0 + 78.0, fw - 44.0, 96.0, 0, 32));
            // 四边极简细框
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw * 0.5, fy0 + 12.0, fw, 12.0, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw * 0.5, fy0 + fh - 12.0, fw, 12.0, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + 12.0, fy0 + fh * 0.5, 12.0, fh, 0, 100));
            fg.push(Sticker::new_centered(SHAPE_RECT, 364343, fx0 + fw - 12.0, fy0 + fh * 0.5, 12.0, fh, 0, 100));
            // 底部色条配重
            fg.push(Sticker::new_centered(SHAPE_RECT, cfg.secondary_paster_id, fx0 + 150.0, fy0 + fh - 52.0, 240.0, 26.0, 0, 90));
            fg.push(Sticker::new_centered(SHAPE_RECT, cfg.accent_paster_id, fx0 + fw - 96.0, fy0 + 56.0, 110.0, 22.0, 0, 92));

            safe_box = [fx0 + 20.0, fy0 + 24.0, fx0 + fw - 20.0, fy0 + fh - 24.0];
        }
        TemplateKind::AuraGlow => {
            let cx = active_w * 0.48;
            let cy = CANVAS_HF * 0.46;
            // 不铺全画布：多层柔光同心圆环 + 几何菱形星轨
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, cfg.accent_paster_id, cx, cy, 680.0, 680.0, 0, 14));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, cfg.accent_paster_id, cx, cy, 520.0, 520.0, 0, 22));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364341, cx, cy, 380.0, 380.0, 0, 48));
            bg.push(Sticker::new_centered(SHAPE_HEXAGON, 364336, cx, cy, 590.0, 590.0, 15, 16));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, cfg.secondary_paster_id, cx - 260.0, cy - 220.0, 46.0, 46.0, 0, 42));
            bg.push(Sticker::new_centered(SHAPE_ELLIPSE, 364337, cx + 250.0, cy + 180.0, 34.0, 34.0, 0, 58));
        }
    }

    let budget_used = bg.len() + fg.len();
    TemplateResult {
        kind,
        bg_stickers: bg,
        fg_frame_stickers: fg,
        safe_subject_box: safe_box,
        budget_used,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::sticker_bounds_valid;

    #[test]
    fn test_all_11_templates_valid() {
        let all = list_templates();
        assert_eq!(all.len(), 11);
        let cfg = TemplateConfig::default();
        for info in all {
            let res = build_template(info.id, &cfg);
            assert_eq!(res.budget_used, res.bg_stickers.len() + res.fg_frame_stickers.len());
            assert!(res.budget_used <= 40, "template {:?} used too many layers", info.id);
            for s in res.bg_stickers.iter().chain(res.fg_frame_stickers.iter()) {
                assert!(sticker_bounds_valid(s), "invalid sticker in template {:?}", info.id);
            }
        }
    }
}

//! 官方 20 色调色盘、8 形状精确顶点与解析 SDF、边界守恒与扩展色板注册表。

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

pub const CANVAS_W: u32 = 1280;
pub const CANVAS_H: u32 = 960;
pub const CANVAS_WF: f64 = 1280.0;
pub const CANVAS_HF: f64 = 960.0;
pub const MAX_LAYERS: usize = 400;
pub const MIN_SIZE: f64 = 10.0;
pub const SAFETY_MARGIN: f64 = 0.25;

pub const SHAPE_RECT: i32 = 361360;
pub const SHAPE_TRIANGLE: i32 = 361361;
pub const SHAPE_ELLIPSE: i32 = 361362;
pub const SHAPE_HEXAGON: i32 = 361363;
pub const SHAPE_TRAPEZOID: i32 = 361364;
pub const SHAPE_PARALLELOGRAM: i32 = 361365;
pub const SHAPE_HEART: i32 = 361366;
pub const SHAPE_STAR: i32 = 361367;

/// 模切贴纸外描边类型（复刻卡比/山田凉双层彩白粗边或纯白贴纸粗边）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DieCutBorderKind {
    /// 无额外模切外边
    #[default]
    None,
    /// 单层纯象牙白粗描边（+white_expand_px）
    White,
    /// 双层外彩内白粗描边（外层点缀彩边 + 内层象牙白边）
    DoubleAccentWhite,
}

pub const PALETTE_IDS: [i32; 20] = [
    354530, 364325, 364326, 364327, 364328,
    364329, 364330, 364331, 364332, 364333,
    364334, 364335, 364336, 364337, 364338,
    364339, 364340, 364341, 364342, 364343,
];

pub const PALETTE_RGB: [[u8; 3]; 20] = [
    [239, 175, 173], [195,  86, 145], [237,  72,  69], [172,  31,  24], [ 72,  30,  28],
    [164, 202, 182], [163, 189,  19], [102, 193, 140], [ 65, 179,  73], [ 26, 104,  64],
    [ 87, 195, 194], [ 20,  74, 116], [247, 232, 170], [252, 211,  55], [192, 147,  81],
    [255, 153,   0], [193, 101,  26], [238, 247, 242], [115, 124, 123], [ 31,  38,  35],
];

pub const PALETTE_NAMES: [&str; 20] = [
    "樱粉", "玫红", "朱红", "绯红", "栗褐",
    "灰绿", "嫩绿", "翠青", "草绿", "墨绿",
    "碧青", "藏蓝", "米黄", "明黄", "古金",
    "橙黄", "焦橙", "象牙白", "烟灰", "炭黑",
];

pub const SHAPE_IDS: [i32; 8] = [
    361360, 361361, 361362, 361363, 361364, 361365, 361366, 361367,
];

pub const SHAPE_NAMES: [&str; 8] = [
    "矩形", "等腰三角形", "椭圆", "六边形", "梯形", "平行四边形", "心形", "五角星",
];

const HEART_HALF: [(f64, f64); 23] = [
    (0.0, -17.5), (1.5, -22.0), (3.5, -26.0), (6.5, -29.0), (9.5, -31.5), (13.0, -33.2),
    (16.5, -34.1), (20.5, -34.3), (24.5, -34.0), (28.0, -33.2), (31.5, -31.8),
    (35.0, -29.4), (38.0, -26.4), (40.5, -22.3), (42.2, -18.0), (43.0, -13.0), (42.6, -8.0),
    (41.0, -2.8), (38.0, 3.3), (33.5, 9.4), (28.0, 15.4), (21.0, 20.9), (0.0, 34.5),
];

/// 单张贴纸结构（严格匹配游戏 V1 `.info` 的 10 个 PascalCase 字段）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct Sticker {
    pub flip_type: i32,
    pub group_id: i32,
    pub paster_id: i32,
    pub position_x: f64,
    pub position_y: f64,
    pub rotation: i32,
    pub shape_id: i32,
    pub size_x: f64,
    pub size_y: f64,
    pub transparency: i32,
}

impl Sticker {
    /// 以中心点与尺寸构建贴纸，并自动执行安全边界收敛。
    pub fn new_centered(
        shape_id: i32,
        paster_id: i32,
        cx: f64,
        cy: f64,
        w: f64,
        h: f64,
        rotation: i32,
        transparency: i32,
    ) -> Self {
        let mut s = Self {
            flip_type: 0,
            group_id: -1,
            paster_id,
            position_x: cx - w * 0.5,
            position_y: cy - h * 0.5,
            rotation: rotation.rem_euclid(360),
            shape_id,
            size_x: w,
            size_y: h,
            transparency: transparency.clamp(1, 100),
        };
        clamp_sticker(&mut s);
        s
    }

    pub fn center(&self) -> (f64, f64) {
        (self.position_x + self.size_x * 0.5, self.position_y + self.size_y * 0.5)
    }

    pub fn area(&self) -> f64 {
        self.size_x * self.size_y
    }

    pub fn is_outside(&self) -> bool {
        sticker_outside(self)
    }
}

/// 语义色槽标签（用于 0 秒全局一键换色）。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSlot {
    HairBase,
    HairShadow,
    Skin,
    SkinShadow,
    Eyes,
    OutfitMain,
    OutfitAccent,
    Lineart,
    Background,
    Frame,
    Highlight,
    Custom(String),
}

impl ColorSlot {
    pub fn display_name(&self) -> String {
        match self {
            Self::HairBase => "发色主体".to_string(),
            Self::HairShadow => "发丝阴影".to_string(),
            Self::Skin => "面部肤色".to_string(),
            Self::SkinShadow => "肤色阴影".to_string(),
            Self::Eyes => "瞳孔眼色".to_string(),
            Self::OutfitMain => "服饰主色".to_string(),
            Self::OutfitAccent => "服饰点缀".to_string(),
            Self::Lineart => "轮廓线稿".to_string(),
            Self::Background => "画布背景".to_string(),
            Self::Frame => "客单画框".to_string(),
            Self::Highlight => "高光提亮".to_string(),
            Self::Custom(s) => s.clone(),
        }
    }
}

/// 语义 Z 轴图层分组。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticGroup {
    Background,
    BackHair,
    Outfit,
    FaceBase,
    FaceShadow,
    FaceLineart,
    SkinGlaze,
    Eyes,
    FrontHair,
    Accessories,
    Frame,
    Other,
}

impl SemanticGroup {
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Background => "Z0 背景底板",
            Self::BackHair => "Z1 后发与轮廓",
            Self::Outfit => "Z2 服饰主体",
            Self::FaceBase => "Z3 脸部底色",
            Self::FaceShadow => "Z4 脸影与红晕",
            Self::FaceLineart => "Z5 嘴鼻微线",
            Self::SkinGlaze => "Z6 肤色共享罩层",
            Self::Eyes => "Z7 眉眼高光",
            Self::FrontHair => "Z8 前发刘海",
            Self::Accessories => "Z9 头饰与手部",
            Self::Frame => "Z10 客单画框",
            Self::Other => "未分组图层",
        }
    }
}

/// 单张贴纸对应的语义元数据（供前端图层树、一键换色、可见性/锁定控制）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticLayerMeta {
    pub id: String,
    pub name: String,
    pub group: SemanticGroup,
    pub color_slot: ColorSlot,
    pub visible: bool,
    pub locked: bool,
    #[serde(default)]
    pub is_glaze: bool,
    #[serde(default)]
    pub role: String,
}

impl SemanticLayerMeta {
    pub fn default_for_index(idx: usize) -> Self {
        Self {
            id: format!("layer_{idx:03}"),
            name: format!("贴纸 #{:03}", idx + 1),
            group: SemanticGroup::Other,
            color_slot: ColorSlot::OutfitMain,
            visible: true,
            locked: false,
            is_glaze: false,
            role: String::new(),
        }
    }
}

/// 完整的《诛仙绘境》工程文档。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintProject {
    pub name: String,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub stickers: Vec<Sticker>,
    pub layer_meta: Vec<SemanticLayerMeta>,
    #[serde(default)]
    pub template_id: String,
    #[serde(default)]
    pub color_slots: HashMap<String, i32>,
    #[serde(default)]
    pub notes: String,
}

impl BlueprintProject {
    pub fn new(name: impl Into<String>, stickers: Vec<Sticker>) -> Self {
        let layer_meta = (0..stickers.len())
            .map(SemanticLayerMeta::default_for_index)
            .collect();
        Self {
            name: name.into(),
            canvas_w: CANVAS_W,
            canvas_h: CANVAS_H,
            stickers,
            layer_meta,
            template_id: "transparent".to_string(),
            color_slots: HashMap::new(),
            notes: String::new(),
        }
    }

    pub fn ensure_meta_synced(&mut self) {
        while self.layer_meta.len() < self.stickers.len() {
            self.layer_meta
                .push(SemanticLayerMeta::default_for_index(self.layer_meta.len()));
        }
        self.layer_meta.truncate(self.stickers.len());
    }

    pub fn visible_stickers(&self) -> Vec<Sticker> {
        self.stickers
            .iter()
            .enumerate()
            .filter(|(i, _)| self.layer_meta.get(*i).map(|m| m.visible).unwrap_or(true))
            .map(|(_, s)| s.clone())
            .collect()
    }
}

/// 画师调色配方（如白言言经典肤色：象牙白 364341 + 28% 樱粉 354530）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtisanRecipe {
    pub id: String,
    pub name: String,
    pub base_paster_id: i32,
    pub glaze_paster_id: Option<i32>,
    pub glaze_alpha: i32,
    pub effective_rgb: [u8; 3],
    pub category: String,
}

/// 内置精选画师调色配方库。
pub fn builtin_artisan_recipes() -> Vec<ArtisanRecipe> {
    let make = |id: &str, name: &str, base: i32, glaze: Option<i32>, alpha: i32, cat: &str| {
        let base_rgb = paster_id_to_rgb(base).unwrap_or([238, 247, 242]);
        let eff = match glaze {
            Some(g) => {
                let top_rgb = paster_id_to_rgb(g).unwrap_or(base_rgb);
                blend_rgb_over(base_rgb, top_rgb, alpha)
            }
            None => base_rgb,
        };
        ArtisanRecipe {
            id: id.to_string(),
            name: name.to_string(),
            base_paster_id: base,
            glaze_paster_id: glaze,
            glaze_alpha: alpha,
            effective_rgb: eff,
            category: cat.to_string(),
        }
    };

    vec![
        make("bai_skin_classic", "经典动漫粉肌（象牙白+28%樱粉）", 364341, Some(354530), 28, "skin"),
        make("bai_skin_ivory", "清透象牙肌（象牙白+18%樱粉）", 364341, Some(354530), 18, "skin"),
        make("bai_skin_warm", "暖阳米肌（象牙白+22%米黄）", 364341, Some(364336), 22, "skin"),
        make("bai_skin_shadow", "暖粉肤影（樱粉+28%米黄）", 354530, Some(364336), 28, "skin"),
        make("ice_hair_pale", "冰瓷白发浅影（藏蓝+82%象牙白）", 364335, Some(364341), 82, "hair"),
        make("ice_hair_mid", "清冷蓝灰发影（藏蓝+64%象牙白）", 364335, Some(364341), 64, "hair"),
        make("royal_blue", "皇家靛蓝（藏蓝+22%玫红）", 364335, Some(364325), 22, "outfit"),
        make("navy_shadow", "深蓝暗面（藏蓝+46%炭黑）", 364335, Some(364343), 46, "outfit"),
        make("lavender_light", "薰衣草浅紫（玫红+42%碧青）", 364325, Some(364334), 42, "outfit"),
        make("violet_deep", "紫罗兰深紫（玫红+48%藏蓝）", 364325, Some(364335), 48, "outfit"),
        make("gold_warm", "暖金饰边（明黄+40%橙黄）", 364337, Some(364339), 40, "accent"),
        make("warm_lineart", "暖系深红微线（栗褐）", 364328, None, 100, "lineart"),
        make("cool_lineart", "冷系炭黑勾线（炭黑）", 364343, None, 100, "lineart"),
        make("cel_blue_lineart", "赛璐璐深蓝描线（藏蓝）", 364335, None, 100, "lineart"),
    ]
}

/// 扩展色板条目（支持探针发现的外部样本新 PasterId）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaletteEntry {
    pub paster_id: i32,
    pub rgb: [u8; 3],
    pub name: String,
    pub official_v1: bool,
}

/// 可扩展色板注册表（读写 `palette_registry.json`，默认严格 V1 20 色导出）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaletteRegistry {
    pub strict_v1_export: bool,
    pub entries: Vec<PaletteEntry>,
}

impl Default for PaletteRegistry {
    fn default() -> Self {
        let entries = (0..20)
            .map(|i| PaletteEntry {
                paster_id: PALETTE_IDS[i],
                rgb: PALETTE_RGB[i],
                name: PALETTE_NAMES[i].to_string(),
                official_v1: true,
            })
            .collect();
        Self {
            strict_v1_export: true,
            entries,
        }
    }
}

impl PaletteRegistry {
    pub fn load_or_default(path: &Path) -> Self {
        if let Ok(text) = fs::read_to_string(path) {
            if let Ok(reg) = serde_json::from_str::<Self>(&text) {
                return reg;
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(path, text)
    }

    pub fn register_external(&mut self, paster_id: i32, rgb: [u8; 3], name: impl Into<String>) {
        if self.entries.iter().any(|e| e.paster_id == paster_id) {
            return;
        }
        self.entries.push(PaletteEntry {
            paster_id,
            rgb,
            name: name.into(),
            official_v1: false,
        });
    }

    pub fn rgb_of(&self, paster_id: i32) -> Option<[u8; 3]> {
        self.entries
            .iter()
            .find(|e| e.paster_id == paster_id)
            .map(|e| e.rgb)
    }

    pub fn exportable_entries(&self) -> Vec<&PaletteEntry> {
        if self.strict_v1_export {
            self.entries.iter().filter(|e| e.official_v1).collect()
        } else {
            self.entries.iter().collect()
        }
    }
}

pub fn paster_id_to_index(paster_id: i32) -> Option<usize> {
    PALETTE_IDS.iter().position(|&id| id == paster_id)
}

pub fn paster_id_to_rgb(paster_id: i32) -> Option<[u8; 3]> {
    paster_id_to_index(paster_id).map(|i| PALETTE_RGB[i])
}

pub fn shape_id_to_index(shape_id: i32) -> Option<usize> {
    if (361360..=361367).contains(&shape_id) {
        Some((shape_id - 361360) as usize)
    } else if (0..=7).contains(&shape_id) {
        Some(shape_id as usize)
    } else {
        None
    }
}

/// 计算标准 `source-over` 叠色（`alpha_pct` ∈ 1..=100）。
pub fn blend_rgb_over(base: [u8; 3], top: [u8; 3], alpha_pct: i32) -> [u8; 3] {
    let a = (alpha_pct.clamp(0, 100) as f32) * 0.01;
    let ia = 1.0 - a;
    [
        (base[0] as f32 * ia + top[0] as f32 * a).round().clamp(0.0, 255.0) as u8,
        (base[1] as f32 * ia + top[1] as f32 * a).round().clamp(0.0, 255.0) as u8,
        (base[2] as f32 * ia + top[2] as f32 * a).round().clamp(0.0, 255.0) as u8,
    ]
}

/// 感知加权欧氏色差平方（权值 `[0.31, 0.36, 0.33]`）。
pub fn perceptual_dist_sq(a: [u8; 3], b: [u8; 3]) -> f32 {
    let dr = a[0] as f32 - b[0] as f32;
    let dg = a[1] as f32 - b[1] as f32;
    let db = a[2] as f32 - b[2] as f32;
    0.31 * dr * dr + 0.36 * dg * dg + 0.33 * db * db
}

pub fn find_nearest_palette_idx(rgb: [u8; 3]) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f32::MAX;
    for (i, &c) in PALETTE_RGB.iter().enumerate() {
        let d = perceptual_dist_sq(rgb, c);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

/// 为任意目标背景色寻找最优 1 层或 2 层全画布贴纸组合，返回 `Vec<(paster_id, alpha)>`。
pub fn find_optimal_solid_bg(target: [u8; 3]) -> (Vec<(i32, i32)>, [u8; 3]) {
    let best1 = find_nearest_palette_idx(target);
    let e1 = perceptual_dist_sq(target, PALETTE_RGB[best1]).sqrt();
    if e1 <= 5.5 {
        return (vec![(PALETTE_IDS[best1], 100)], PALETTE_RGB[best1]);
    }

    let mut best_e2 = e1;
    let mut best_pair: Option<(usize, usize, i32, [u8; 3])> = None;
    for c1 in 0..20 {
        for c2 in 0..20 {
            if c1 == c2 {
                continue;
            }
            for ai in (4..=96).step_by(2) {
                let mix = blend_rgb_over(PALETTE_RGB[c1], PALETTE_RGB[c2], ai);
                let e = perceptual_dist_sq(target, mix).sqrt();
                if e < best_e2 {
                    best_e2 = e;
                    best_pair = Some((c1, c2, ai, mix));
                }
            }
        }
    }

    if let Some((c1, c2, ai, mix)) = best_pair {
        if e1 - best_e2 >= 3.5 {
            return (
                vec![(PALETTE_IDS[c1], 100), (PALETTE_IDS[c2], ai)],
                mix,
            );
        }
    }
    (vec![(PALETTE_IDS[best1], 100)], PALETTE_RGB[best1])
}

/// 返回官方 8 种形状的归一化顶点列表（严格对照 `v2_engine/palette.py`）。
pub fn shape_verts(shape_id_or_idx: i32, ellipse_segments: usize) -> Vec<[f64; 2]> {
    let sid = if (0..=7).contains(&shape_id_or_idx) {
        shape_id_or_idx + 361360
    } else {
        shape_id_or_idx
    };
    match sid {
        361360 => vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        361361 => vec![[0.0, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        361362 => {
            let n = ellipse_segments.max(16);
            (0..n)
                .map(|i| {
                    let ang = 2.0 * PI * (i as f64) / (n as f64);
                    [0.5 * ang.cos(), 0.5 * ang.sin()]
                })
                .collect()
        }
        361363 => vec![
            [-0.25, -0.433013],
            [0.25, -0.433013],
            [0.5, 0.0],
            [0.25, 0.433013],
            [-0.25, 0.433013],
            [-0.5, 0.0],
        ],
        361364 => vec![[-0.3, -0.3], [0.3, -0.3], [0.5, 0.3], [-0.5, 0.3]],
        361365 => vec![
            [-0.5, -0.3125],
            [1.0 / 6.0, -0.3125],
            [0.5, 0.3125],
            [-1.0 / 6.0, 0.3125],
        ],
        361366 => {
            let mut pts = Vec::with_capacity(HEART_HALF.len() * 2 - 2);
            for &(x, y) in &HEART_HALF {
                pts.push([x / 86.0, y / 86.0]);
            }
            for &(x, y) in HEART_HALF[1..HEART_HALF.len() - 1].iter().rev() {
                pts.push([-x / 86.0, y / 86.0]);
            }
            pts
        }
        361367 => vec![
            [0.0, -0.475528],
            [0.118034, -0.112257],
            [0.5, -0.112257],
            [0.190983, 0.112257],
            [0.309017, 0.475528],
            [0.0, 0.251014],
            [-0.309017, 0.475528],
            [-0.190983, 0.112257],
            [-0.5, -0.112257],
            [-0.118034, -0.112257],
        ],
        _ => vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
    }
}

/// 精确解析有符号距离场（像素单位：`< 0` 为形状内部，`> 0` 为外部，`0` 为边界）。
///
/// 与 `zx-solver` 的 WGSL Compute Shader 保持同构解析口径，支持全部 8 种官方形状。
pub fn eval_shape_sdf(
    shape_id: i32,
    px: f32,
    py: f32,
    cx: f32,
    cy: f32,
    sx: f32,
    sy: f32,
    rot_deg: f32,
) -> f32 {
    let rad = rot_deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    let dx = px - cx;
    let dy = py - cy;
    // 逆旋转至贴纸局部像素坐标系
    let lx = dx * c + dy * s;
    let ly = -dx * s + dy * c;

    let sid = if (0..=7).contains(&shape_id) {
        shape_id + 361360
    } else {
        shape_id
    };

    let hw = (sx * 0.5).max(1e-4);
    let hh = (sy * 0.5).max(1e-4);

    match sid {
        // 矩形：精确解析 SDF
        361360 => {
            let qx = lx.abs() - hw;
            let qy = ly.abs() - hh;
            let out_d = qx.max(0.0).hypot(qy.max(0.0));
            let in_d = qx.max(qy).min(0.0);
            out_d + in_d
        }
        // 椭圆：高精度梯度归一化解析 SDF（在边界附近具有精确一阶像素距离）
        361362 => {
            let nx = lx / hw;
            let ny = ly / hh;
            let k0 = nx.hypot(ny);
            if k0 < 1e-6 {
                return -hw.min(hh);
            }
            let k1 = (lx / (hw * hw)).hypot(ly / (hh * hh));
            k0 * (k0 - 1.0) / k1.max(1e-6)
        }
        // 其余 6 种精确多边形（等腰三角、六边形、梯形、平行四边形、心形、五角星）
        _ => {
            let verts = shape_verts(sid, 32);
            polygon_sdf_local(lx, ly, sx, sy, &verts)
        }
    }
}

fn polygon_sdf_local(lx: f32, ly: f32, sx: f32, sy: f32, verts: &[[f64; 2]]) -> f32 {
    let n = verts.len();
    if n < 3 {
        return f32::MAX;
    }
    let mut min_d2 = f32::MAX;
    let mut inside = false;

    let mut j = n - 1;
    for i in 0..n {
        let ax = verts[j][0] as f32 * sx;
        let ay = verts[j][1] as f32 * sy;
        let bx = verts[i][0] as f32 * sx;
        let by = verts[i][1] as f32 * sy;

        let ex = bx - ax;
        let ey = by - ay;
        let wx = lx - ax;
        let wy = ly - ay;
        let e2 = ex * ex + ey * ey;
        let t = if e2 > 1e-10 {
            ((wx * ex + wy * ey) / e2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = wx - ex * t;
        let cy = wy - ey * t;
        let d2 = cx * cx + cy * cy;
        if d2 < min_d2 {
            min_d2 = d2;
        }

        // 射线法奇偶判定内外
        let cond = (ay > ly) != (by > ly);
        if cond {
            let x_int = ax + (ly - ay) * (bx - ax) / (by - ay);
            if lx < x_int {
                inside = !inside;
            }
        }
        j = i;
    }

    let dist = min_d2.sqrt();
    if inside { -dist } else { dist }
}

/// 与官方 `app/本地重绘/生成器.html` 中 `stickerOutside(p)` 100% 等价的旋转四角越界检查。
pub fn sticker_outside(p: &Sticker) -> bool {
    let t = (p.rotation as f64) * PI / 180.0;
    let c = t.cos();
    let s = t.sin();
    let a = p.size_x * 0.5;
    let b = p.size_y * 0.5;
    let cx = p.position_x + a;
    let cy = p.position_y + b;
    for &dx in &[-a, a] {
        for &dy in &[-b, b] {
            let x = cx + c * dx - s * dy;
            let y = cy + s * dx + c * dy;
            if x < -0.0005 || x > 1280.0005 || y < -0.0005 || y > 960.0005 {
                return true;
            }
        }
    }
    false
}

/// 完整几何合法性检查（未旋转框 + 尺寸 >= 10 + 旋转四角）。
pub fn sticker_bounds_valid(p: &Sticker) -> bool {
    if !p.size_x.is_finite()
        || !p.size_y.is_finite()
        || !p.position_x.is_finite()
        || !p.position_y.is_finite()
    {
        return false;
    }
    if p.size_x < MIN_SIZE || p.size_y < MIN_SIZE {
        return false;
    }
    if p.position_x < 0.0
        || p.position_y < 0.0
        || p.position_x + p.size_x > CANVAS_WF
        || p.position_y + p.size_y > CANVAS_HF
    {
        return false;
    }
    !sticker_outside(p)
}

/// 严格将贴纸收敛至 `[0.25, 1279.75] × [0.25, 959.75]` 安全边界内，保证 100% 通过官方校验。
pub fn clamp_sticker(s: &mut Sticker) {
    s.flip_type = 0;
    s.group_id = -1;
    s.rotation = s.rotation.rem_euclid(360);
    s.transparency = s.transparency.clamp(1, 100);
    if !(361360..=361367).contains(&s.shape_id) {
        s.shape_id = SHAPE_RECT;
    }

    let mut w = if s.size_x.is_finite() {
        s.size_x.clamp(MIN_SIZE, CANVAS_WF)
    } else {
        MIN_SIZE
    };
    let mut h = if s.size_y.is_finite() {
        s.size_y.clamp(MIN_SIZE, CANVAS_HF)
    } else {
        MIN_SIZE
    };
    let mut cx = if s.position_x.is_finite() {
        s.position_x + s.size_x * 0.5
    } else {
        CANVAS_WF * 0.5
    };
    let mut cy = if s.position_y.is_finite() {
        s.position_y + s.size_y * 0.5
    } else {
        CANVAS_HF * 0.5
    };

    if s.rotation % 180 == 0 {
        cx = cx.clamp(w * 0.5, CANVAS_WF - w * 0.5);
        cy = cy.clamp(h * 0.5, CANVAS_HF - h * 0.5);
    } else {
        let t = (s.rotation as f64) * PI / 180.0;
        let c = t.cos().abs();
        let v = t.sin().abs();
        let mut a = c * w + v * h;
        let mut b = v * w + c * h;
        let max_w = CANVAS_WF - 2.0 * SAFETY_MARGIN;
        let max_h = CANVAS_HF - 2.0 * SAFETY_MARGIN;
        if a > max_w || b > max_h {
            let bound = MIN_SIZE * (c + v);
            let r1 = if a > max_w {
                (max_w - bound) / (a - bound).max(1e-9)
            } else {
                1.0
            };
            let r2 = if b > max_h {
                (max_h - bound) / (b - bound).max(1e-9)
            } else {
                1.0
            };
            let ratio = r1.min(r2).clamp(0.0, 1.0);
            w = (MIN_SIZE + (w - MIN_SIZE) * ratio).max(MIN_SIZE);
            h = (MIN_SIZE + (h - MIN_SIZE) * ratio).max(MIN_SIZE);
            a = c * w + v * h;
            b = v * w + c * h;
        }
        let rx = (w * 0.5).max(a * 0.5 + SAFETY_MARGIN);
        let ry = (h * 0.5).max(b * 0.5 + SAFETY_MARGIN);
        cx = if rx >= CANVAS_WF * 0.5 {
            CANVAS_WF * 0.5
        } else {
            cx.clamp(rx, CANVAS_WF - rx)
        };
        cy = if ry >= CANVAS_HF * 0.5 {
            CANVAS_HF * 0.5
        } else {
            cy.clamp(ry, CANVAS_HF - ry)
        };
    }

    let round6 = |v: f64| (v * 1_000_000.0).round() / 1_000_000.0;
    s.size_x = round6(w).max(MIN_SIZE);
    s.size_y = round6(h).max(MIN_SIZE);
    s.position_x = round6((cx - s.size_x * 0.5).clamp(0.0, CANVAS_WF - s.size_x));
    s.position_y = round6((cy - s.size_y * 0.5).clamp(0.0, CANVAS_HF - s.size_y));

    // 二次兜底：极罕见浮点舍入若仍贴边则微缩 0.5px 居中回拉
    if !sticker_bounds_valid(s) {
        s.size_x = (s.size_x - 0.5).max(MIN_SIZE);
        s.size_y = (s.size_y - 0.5).max(MIN_SIZE);
        let rcx = cx.clamp(s.size_x * 0.5 + 1.0, CANVAS_WF - s.size_x * 0.5 - 1.0);
        let rcy = cy.clamp(s.size_y * 0.5 + 1.0, CANVAS_HF - s.size_y * 0.5 - 1.0);
        s.position_x = round6((rcx - s.size_x * 0.5).clamp(0.0, CANVAS_WF - s.size_x));
        s.position_y = round6((rcy - s.size_y * 0.5).clamp(0.0, CANVAS_HF - s.size_y));
    }
}

/// 判定贴纸是否为 100% 纯实色（非半透明混色）。
#[inline]
pub fn is_solid_sticker(s: &Sticker) -> bool {
    s.transparency >= 100
}

/// 判定是否为官方 V1 默认 20 色 PasterId。
#[inline]
pub fn is_official_palette_id(paster_id: i32) -> bool {
    paster_id_to_index(paster_id).is_some()
}

/// 判定是否为官方 8 种形状 ID（361360..=361367）。
#[inline]
pub fn is_official_shape_id(shape_id: i32) -> bool {
    (361360..=361367).contains(&shape_id)
}

/// 统计贴纸序列中 8 种官方形状（索引 0..8）各自的数量分布。
pub fn shape_distribution_counts(stickers: &[Sticker]) -> [usize; 8] {
    let mut counts = [0usize; 8];
    for s in stickers {
        if let Some(idx) = shape_id_to_index(s.shape_id) {
            counts[idx] += 1;
        }
    }
    counts
}

/// 将任意角度归一化至 `[0, 359]`。
#[inline]
pub fn normalize_rotation(rot_deg: i32) -> i32 {
    rot_deg.rem_euclid(360)
}

/// 计算尺寸为 `size_x × size_y` 的贴纸旋转 `rot_deg` 度后的轴对齐包围盒宽高 `(aabb_w, aabb_h)`。
#[inline]
pub fn rotated_aabb_size(size_x: f64, size_y: f64, rot_deg: i32) -> (f64, f64) {
    let rad = (normalize_rotation(rot_deg) as f64) * PI / 180.0;
    let c = rad.cos().abs();
    let s = rad.sin().abs();
    (c * size_x + s * size_y, s * size_x + c * size_y)
}

/// 将 sRGB (`[0..255]`) 转换为标准 D65 CIELAB `[L*, a*, b*]`。
pub fn rgb_to_lab(rgb: [u8; 3]) -> [f64; 3] {
    let to_lin = |c: u8| -> f64 {
        let s = c as f64 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = to_lin(rgb[0]);
    let g = to_lin(rgb[1]);
    let b = to_lin(rgb[2]);

    // sRGB D65 -> XYZ (normalized to D65 white point: Xn=0.95047, Yn=1.00000, Zn=1.08883)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let f = |t: f64| -> f64 {
        if t > 216.0 / 24389.0 {
            t.cbrt()
        } else {
            (24389.0 / 27.0 * t + 16.0) / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// 标准 CIEDE2000 色差 (`kL = kC = kH = 1.0`)。
pub fn delta_e2000_lab(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let [l1, a1, b1] = lab1;
    let [l2, a2, b2] = lab2;

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let p25_7 = 25.0f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + p25_7)).sqrt());

    let a1_p = (1.0 + g) * a1;
    let a2_p = (1.0 + g) * a2;
    let c1_p = a1_p.hypot(b1);
    let c2_p = a2_p.hypot(b2);

    let h_prime = |ap: f64, b: f64| -> f64 {
        if ap == 0.0 && b == 0.0 {
            0.0
        } else {
            let deg = b.atan2(ap).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    };
    let h1_p = h_prime(a1_p, b1);
    let h2_p = h_prime(a2_p, b2);

    let d_lp = l2 - l1;
    let d_cp = c2_p - c1_p;

    let d_hp_deg = if c1_p * c2_p == 0.0 {
        0.0
    } else {
        let diff = h2_p - h1_p;
        if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };
    let d_hp = 2.0 * (c1_p * c2_p).sqrt() * (d_hp_deg * 0.5).to_radians().sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1_p + c2_p);

    let h_bar_p = if c1_p * c2_p == 0.0 {
        h1_p + h2_p
    } else if (h1_p - h2_p).abs() <= 180.0 {
        0.5 * (h1_p + h2_p)
    } else if h1_p + h2_p < 360.0 {
        0.5 * (h1_p + h2_p + 360.0)
    } else {
        0.5 * (h1_p + h2_p - 360.0)
    };

    let t = 1.0
        - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-((h_bar_p - 275.0) / 25.0).powi(2)).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let r_c = 2.0 * (c_bar_p7 / (c_bar_p7 + p25_7)).sqrt();
    let l_term = (l_bar_p - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * l_term) / (20.0 + l_term).sqrt();
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let dl = d_lp / s_l;
    let dc = d_cp / s_c;
    let dh = d_hp / s_h;
    (dl * dl + dc * dc + dh * dh + r_t * dc * dh).max(0.0).sqrt()
}

/// 计算两个 sRGB 像素的 CIEDE2000 感知色差。
#[inline]
pub fn delta_e2000(rgb_a: [u8; 3], rgb_b: [u8; 3]) -> f64 {
    if rgb_a == rgb_b {
        return 0.0;
    }
    delta_e2000_lab(rgb_to_lab(rgb_a), rgb_to_lab(rgb_b))
}

/// 按 CIEDE2000 感知色差从官方 20 色中寻找最接近的纯实色索引 (`0..20`)。
pub fn find_nearest_palette_idx_lab(rgb: [u8; 3]) -> usize {
    let lab = rgb_to_lab(rgb);
    let mut best_i = 0usize;
    let mut best_d = f64::MAX;
    for (i, &c) in PALETTE_RGB.iter().enumerate() {
        let d = delta_e2000_lab(lab, rgb_to_lab(c));
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

/// 将一组平滑主体图形做同心等距外扩 `expand_px`，生成严格合法且不越界的描边/模切底形列表。
///
/// 针对不同官方形状的归一化跨度自动补偿 X/Y 扩展量（例如梯形/平行四边形/六边形/三角形），
/// 保证视觉描边宽度在各方向均匀光滑，并强制 `Transparency = 100` 且经 `clamp_sticker` 守恒。
pub fn build_concentric_offset_stickers(
    base_stickers: &[Sticker],
    expand_px: f64,
    paster_id: i32,
) -> Vec<Sticker> {
    let exp = expand_px.max(0.0);
    let mut out = Vec::with_capacity(base_stickers.len());
    for s in base_stickers {
        let (cx, cy) = s.center();
        let (kx, ky) = match s.shape_id {
            SHAPE_TRAPEZOID => (1.0, 1.0 / 0.6),
            SHAPE_PARALLELOGRAM => (1.0, 1.0 / 0.625),
            SHAPE_HEXAGON => (1.0, 1.0 / 0.866026),
            SHAPE_TRIANGLE => (1.18, 1.15),
            SHAPE_HEART => (1.04, 1.22),
            SHAPE_STAR => (1.05, 1.05),
            _ => (1.0, 1.0),
        };
        let nw = (s.size_x + 2.0 * exp * kx).max(MIN_SIZE);
        let nh = (s.size_y + 2.0 * exp * ky).max(MIN_SIZE);
        let mut expanded = Sticker {
            flip_type: 0,
            group_id: -1,
            paster_id,
            position_x: cx - nw * 0.5,
            position_y: cy - nh * 0.5,
            rotation: s.rotation,
            shape_id: s.shape_id,
            size_x: nw,
            size_y: nh,
            transparency: 100,
        };
        clamp_sticker(&mut expanded);
        out.push(expanded);
    }
    out
}

/// 一键生成模切贴纸外描边底层序列（按 Z 轴由底到顶排好：双层模式下先外彩边、再内白边）。
pub fn build_die_cut_border_stickers(
    base_stickers: &[Sticker],
    kind: DieCutBorderKind,
    accent_paster_id: i32,
    white_expand_px: f64,
    accent_expand_px: f64,
) -> Vec<Sticker> {
    match kind {
        DieCutBorderKind::None => Vec::new(),
        DieCutBorderKind::White => {
            build_concentric_offset_stickers(base_stickers, white_expand_px, 364341)
        }
        DieCutBorderKind::DoubleAccentWhite => {
            let mut out = build_concentric_offset_stickers(
                base_stickers,
                accent_expand_px.max(white_expand_px + 4.0),
                accent_paster_id,
            );
            out.extend(build_concentric_offset_stickers(
                base_stickers,
                white_expand_px,
                364341,
            ));
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sdf_basic_shapes() {
        // 矩形中心深度 = -min(hw, hh)
        let d_rect = eval_shape_sdf(SHAPE_RECT, 100.0, 100.0, 100.0, 100.0, 40.0, 20.0, 0.0);
        assert!((d_rect + 10.0).abs() < 1e-4, "d_rect={d_rect}");
        let d_rect_out = eval_shape_sdf(SHAPE_RECT, 125.0, 100.0, 100.0, 100.0, 40.0, 20.0, 0.0);
        assert!((d_rect_out - 5.0).abs() < 1e-4, "d_rect_out={d_rect_out}");

        // 椭圆中心与外点
        let d_ell_in = eval_shape_sdf(SHAPE_ELLIPSE, 100.0, 100.0, 100.0, 100.0, 40.0, 20.0, 0.0);
        assert!(d_ell_in < -9.0);
        let d_ell_out = eval_shape_sdf(SHAPE_ELLIPSE, 130.0, 100.0, 100.0, 100.0, 40.0, 20.0, 0.0);
        assert!(d_ell_out > 8.0);

        // 全部 8 种形状中心点都在内部（SDF < 0）
        for &sid in &SHAPE_IDS {
            let d = eval_shape_sdf(sid, 200.0, 200.0, 200.0, 200.0, 60.0, 60.0, 35.0);
            assert!(d < 0.0, "shape {sid} center should be inside, got {d}");
        }
    }

    #[test]
    fn test_clamp_rotated_corners() {
        let mut s = Sticker {
            flip_type: 1,
            group_id: 9,
            paster_id: 364341,
            position_x: -50.0,
            position_y: -30.0,
            rotation: 45,
            shape_id: SHAPE_RECT,
            size_x: 1200.0,
            size_y: 900.0,
            transparency: 150,
        };
        clamp_sticker(&mut s);
        assert!(sticker_bounds_valid(&s));
        assert!(!sticker_outside(&s));
        assert_eq!(s.flip_type, 0);
        assert_eq!(s.group_id, -1);
        assert_eq!(s.transparency, 100);
    }

    #[test]
    fn test_bai_skin_recipe() {
        let recipes = builtin_artisan_recipes();
        let skin = recipes.iter().find(|r| r.id == "bai_skin_classic").unwrap();
        assert_eq!(skin.base_paster_id, 364341);
        assert_eq!(skin.glaze_paster_id, Some(354530));
        assert_eq!(skin.glaze_alpha, 28);
        assert_eq!(skin.effective_rgb, [238, 227, 223]);
    }

    #[test]
    fn test_concentric_offset_and_die_cut() {
        let base = vec![
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 20.0, 20.0, 40.0, 40.0, 25, 100),
            Sticker::new_centered(SHAPE_TRAPEZOID, 354530, 500.0, 450.0, 120.0, 80.0, 15, 100),
            Sticker::new_centered(SHAPE_TRIANGLE, 364337, 620.0, 320.0, 90.0, 110.0, 310, 100),
        ];
        let outlined = build_concentric_offset_stickers(&base, 8.0, 364343);
        assert_eq!(outlined.len(), base.len());
        for (orig, exp) in base.iter().zip(outlined.iter()) {
            assert_eq!(exp.paster_id, 364343);
            assert_eq!(exp.transparency, 100);
            assert!(exp.size_x >= orig.size_x);
            assert!(exp.size_y >= orig.size_y);
            assert!(sticker_bounds_valid(exp));
            assert!(!sticker_outside(exp));
        }
        let double = build_die_cut_border_stickers(&base, DieCutBorderKind::DoubleAccentWhite, 364337, 14.0, 22.0);
        assert_eq!(double.len(), base.len() * 2);
        assert_eq!(double[0].paster_id, 364337);
        assert_eq!(double[base.len()].paster_id, 364341);
        for s in &double {
            assert!(sticker_bounds_valid(s));
        }
    }

    #[test]
    fn test_solid_rotation_and_ciede2000_helpers() {
        let s_solid = Sticker::new_centered(SHAPE_RECT, 364341, 200.0, 200.0, 40.0, 20.0, -30, 100);
        let s_trans = Sticker::new_centered(SHAPE_RECT, 364341, 200.0, 200.0, 40.0, 20.0, 0, 50);
        assert!(is_solid_sticker(&s_solid));
        assert!(!is_solid_sticker(&s_trans));
        assert_eq!(normalize_rotation(-30), 330);
        assert_eq!(s_solid.rotation, 330);

        let (aw, ah) = rotated_aabb_size(100.0, 50.0, 90);
        assert!((aw - 50.0).abs() < 1e-6 && (ah - 100.0).abs() < 1e-6);

        // Sharma et al. (2005) 标准 CIEDE2000 基准测试对
        assert!((delta_e2000_lab([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]) - 2.0425).abs() < 1e-3);
        assert!((delta_e2000_lab([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485]) - 2.8615).abs() < 1e-3);
        assert_eq!(delta_e2000([238, 247, 242], [238, 247, 242]), 0.0);
        assert_eq!(PALETTE_IDS[find_nearest_palette_idx_lab([238, 247, 242])], 364341);
    }

    #[test]
    fn test_official_id_checks_and_shape_distribution() {
        assert!(is_official_palette_id(364341));
        assert!(!is_official_palette_id(999999));
        assert!(is_official_shape_id(SHAPE_ELLIPSE));
        assert!(!is_official_shape_id(123456));

        let stickers = vec![
            Sticker::new_centered(SHAPE_ELLIPSE, 364341, 200.0, 200.0, 40.0, 40.0, 0, 100),
            Sticker::new_centered(SHAPE_ELLIPSE, 364335, 240.0, 200.0, 40.0, 40.0, 0, 100),
            Sticker::new_centered(SHAPE_TRIANGLE, 354530, 300.0, 200.0, 40.0, 40.0, 0, 100),
        ];
        let dist = shape_distribution_counts(&stickers);
        assert_eq!(dist[2], 2); // 椭圆
        assert_eq!(dist[1], 1); // 等腰三角形
        assert_eq!(dist.iter().sum::<usize>(), 3);
    }
}

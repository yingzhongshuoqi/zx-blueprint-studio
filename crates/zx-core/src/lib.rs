//! 《诛仙绘境》ZX Blueprint Studio — 核心基础库 (`zx-core`)
//!
//! 涵盖官方 20 色与 8 形状几何解析 SDF、V1 `.info` 严格编解码、
//! 2× 超采样 Rayon 渲染器与逐层构建 GIF 导出、11 套客单模板、
//! 双蓝图合图引擎、已有 `.info` 逆向提纯与 5 项导出体检。

pub mod audit;
pub mod codec;
pub mod composer;
pub mod palette;
pub mod purifier;
pub mod renderer;
pub mod templates;

pub use audit::{
    audit_blueprint, discover_game_blueprint_dirs, evaluate_human_craft_metrics, AuditItem,
    AuditReport, AuditStatus, HumanCraftMetrics,
};
pub use codec::{
    decode_v1, decode_v1_from_file, encode_v1, encode_v1_to_file, format_decimal_v1, verify_v1,
    BlueprintDoc, CodecError, ModuleEntry,
};
pub use composer::{compose_blueprints, ComposeItem, ComposeOptions, ComposeResult};
pub use palette::{
    blend_rgb_over, build_concentric_offset_stickers, build_die_cut_border_stickers,
    builtin_artisan_recipes, clamp_sticker, eval_shape_sdf, find_nearest_palette_idx,
    find_optimal_solid_bg, paster_id_to_index, paster_id_to_rgb, shape_id_to_index, shape_verts,
    sticker_bounds_valid, sticker_outside, ArtisanRecipe, BlueprintProject, ColorSlot,
    DieCutBorderKind, PaletteEntry, PaletteRegistry, SemanticGroup, SemanticLayerMeta, Sticker,
    CANVAS_H, CANVAS_W, MAX_LAYERS, MIN_SIZE, PALETTE_IDS, PALETTE_NAMES, PALETTE_RGB, SHAPE_IDS,
    SHAPE_NAMES,
};
pub use purifier::{
    apply_color_slot_remap, probe_unknown_paster_ids, purify_stickers, remap_paster_id,
    PurifyOptions, PurifyReport,
};
pub use renderer::{
    composite_checkerboard, composite_on_color, compute_l1_mae, compute_l1_mae_masked,
    compute_rmse_psnr, compute_roi_rmse_psnr, export_timelapse_gif, render_focus_compare_4x,
    render_rgba, TimelapseBg, TimelapseStats,
};
pub use templates::{
    build_template, list_templates, TemplateConfig, TemplateInfo, TemplateKind, TemplateResult,
};

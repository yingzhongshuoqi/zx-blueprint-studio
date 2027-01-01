//! 进程内 Axum REST / SSE 本地服务与离线前端资源托管。

use anyhow::{anyhow, Context, Result};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use futures_util::stream::Stream;
use image::{DynamicImage, ImageFormat, RgbImage, RgbaImage};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::convert::Infallible;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;
use uuid::Uuid;

use zx_ai::{
    builtin_stylize_prompts, compose_prompt, load_user_config, probe_directml_status,
    save_user_config, stylize_image_via_api, zx_official_palette_constraint_text, Img2ImgConfig,
    Img2ImgProvider, MirrorChoice, ModelHub, ModelId, ModelTier, VlmConfig, VlmPlannerClient,
    VlmProviderPreset,
};
use zx_core::{
    apply_color_slot_remap, audit_blueprint, clamp_sticker, composite_on_color, compose_blueprints,
    decode_v1, discover_game_blueprint_dirs, encode_v1, encode_v1_to_file, export_timelapse_gif,
    list_templates, purify_stickers, render_focus_compare_4x, render_rgba, AuditItem, AuditReport,
    AuditStatus, BlueprintProject, ColorSlot, ComposeItem, ComposeOptions, DieCutBorderKind,
    PurifyOptions, SemanticGroup, SemanticLayerMeta, Sticker, TemplateConfig, TemplateKind,
    TimelapseBg, CANVAS_H, CANVAS_W, MAX_LAYERS,
};
use zx_solver::{ArtisanEngine, QualityPreset, SolveOptions};
use zx_vision::{BgMode, ComposeConfig, DraftOptions, LayoutMode, LineartStyle, SolverMode};

#[derive(RustEmbed)]
#[folder = "../../ui"]
struct UiAssets;

#[derive(Debug, Clone, Serialize)]
pub struct JobEvent {
    pub event: String,
    pub payload: serde_json::Value,
}

pub struct JobChannel {
    pub tx: broadcast::Sender<JobEvent>,
    pub history: RwLock<Vec<JobEvent>>,
}

impl JobChannel {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            tx,
            history: RwLock::new(Vec::new()),
        }
    }

    pub async fn emit(&self, event: &str, payload: serde_json::Value) {
        let ev = JobEvent {
            event: event.to_string(),
            payload,
        };
        self.history.write().await.push(ev.clone());
        let _ = self.tx.send(ev);
    }
}

pub struct AppState {
    pub config_path: PathBuf,
    pub model_hub: Arc<ModelHub>,
    pub engine: Arc<ArtisanEngine>,
    pub cpu_threads: usize,
    pub headless: bool,
    pub jobs: RwLock<HashMap<String, Arc<JobChannel>>>,
    pub model_tasks: RwLock<HashMap<String, Arc<JobChannel>>>,
}

fn dir_has_valid_onnx(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.extension()
                .map(|e| e.eq_ignore_ascii_case("onnx"))
                .unwrap_or(false)
        {
            if let Ok(meta) = ent.metadata() {
                if meta.len() > 100 * 1024 {
                    return true;
                }
            }
        }
    }
    false
}

fn resolve_desktop_models_dir(base_dir: &Path) -> PathBuf {
    // 1. ZX_MODELS_DIR 环境变量优先
    if let Ok(env_dir) = std::env::var("ZX_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return p;
            }
        }
    }
    // 2. base_dir/models（兼容绿色便携包）
    let base_models = base_dir.join("models");
    if dir_has_valid_onnx(&base_models) {
        return base_models;
    }
    // 3. <cwd>/models 及向上最多 3 级
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..=3 {
            if let Some(dir) = cur {
                let cand = dir.join("models");
                if dir_has_valid_onnx(&cand) {
                    return cand;
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    // 4. <exe_dir>/models 及向上最多 4 级
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..=4 {
            if let Some(dir) = cur {
                let cand = dir.join("models");
                if dir_has_valid_onnx(&cand) {
                    return cand;
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    base_models
}

impl AppState {
    pub fn new(base_dir: PathBuf, headless: bool) -> Self {
        let models_dir = resolve_desktop_models_dir(&base_dir);
        let config_path = base_dir.join("user_config.json");
        let engine = Arc::new(ArtisanEngine::new(false));
        let cpu_threads = rayon::current_num_threads();
        Self {
            config_path,
            model_hub: Arc::new(ModelHub::new(models_dir)),
            engine,
            cpu_threads,
            headless,
            jobs: RwLock::new(HashMap::new()),
            model_tasks: RwLock::new(HashMap::new()),
        }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        // Embedded Offline UI
        .route("/", get(serve_index))
        .route("/index.html", get(serve_index))
        .route("/styles.css", get(serve_asset_styles))
        .route("/app.js", get(serve_asset_app))
        // Health & System
        .route("/api/health", get(api_health))
        .route("/api/templates", get(api_templates))
        .route("/api/system/game-dirs", get(api_game_dirs))
        .route("/api/system/open-dir", post(api_open_dir))
        // Studio Core Pipeline
        .route("/api/draft", post(api_draft))
        .route("/api/generate", post(api_generate))
        .route("/api/jobs/{job_id}/events", get(api_job_events))
        .route("/api/project/recolor", post(api_recolor))
        .route("/api/project/refine-roi", post(api_refine_roi))
        // Audit & Exports
        .route("/api/audit", post(api_audit))
        .route("/api/export/info", post(api_export_info))
        .route("/api/export/gif", post(api_export_gif))
        // Purifier & Couple Composer
        .route("/api/purify/inspect", post(api_purify_inspect))
        .route("/api/purify/apply", post(api_purify_apply))
        .route("/api/compose", post(api_compose))
        // 3-Tier Domestic Model Hub
        .route("/api/models/status", get(api_models_status))
        .route("/api/models/install-tier", post(api_models_install_tier))
        .route("/api/models/events/{task_id}", get(api_model_task_events))
        .route("/api/models/import", post(api_models_import))
        .route("/api/models/clear", post(api_models_clear))
        // VLM Artisan Planner
        .route("/api/vlm/config", get(api_vlm_get_config).post(api_vlm_save_config))
        .route("/api/vlm/plan", post(api_vlm_plan))
        // Flat Vector Stylize Assistant (Doubao Prompts + Direct Img2Img API)
        .route("/api/stylize/prompts", get(api_stylize_prompts))
        .route(
            "/api/stylize/config",
            get(api_stylize_get_config).post(api_stylize_save_config),
        )
        .route("/api/stylize/run", post(api_stylize_run))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

// ---------- Static UI ----------

fn serve_embedded(path: &str) -> Response {
    match UiAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path).first_or_octet_stream();
            let ct = if mime.type_() == "text" || mime.subtype() == "javascript" {
                format!("{}; charset=utf-8", mime.essence_str())
            } else {
                mime.essence_str().to_string()
            };
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, HeaderValue::from_str(&ct).unwrap()),
                    (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
                ],
                content.data.into_owned(),
            )
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "UI Asset Not Found").into_response(),
    }
}

async fn serve_index() -> Response {
    serve_embedded("index.html")
}
async fn serve_asset_styles() -> Response {
    serve_embedded("styles.css")
}
async fn serve_asset_app() -> Response {
    serve_embedded("app.js")
}

// ---------- Helpers ----------

fn err_json(code: StatusCode, msg: impl ToString) -> (StatusCode, Json<serde_json::Value>) {
    (code, Json(serde_json::json!({ "error": msg.to_string() })))
}

fn decode_data_url_image(raw: &str) -> Result<RgbaImage> {
    let payload = match raw.find(',') {
        Some(pos) if raw.starts_with("data:") => &raw[pos + 1..],
        _ => raw,
    };
    let bytes = B64
        .decode(payload.trim())
        .context("图片 Base64 解码失败")?;
    let dyn_img = image::load_from_memory(&bytes).context("无法解析上传图片格式")?;
    Ok(dyn_img.to_rgba8())
}

fn encode_rgba_png_data_url(img: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.clone()).write_to(&mut buf, ImageFormat::Png)?;
    Ok(format!("data:image/png;base64,{}", B64.encode(buf.into_inner())))
}

fn encode_rgb_png_data_url(img: &RgbImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone()).write_to(&mut buf, ImageFormat::Png)?;
    Ok(format!("data:image/png;base64,{}", B64.encode(buf.into_inner())))
}

fn parse_template_kind(s: &str) -> TemplateKind {
    match s {
        "solid" => TemplateKind::Solid,
        "polka_dots" => TemplateKind::PolkaDots,
        "diagonal_stripes" => TemplateKind::DiagonalStripes,
        "soft_grid" => TemplateKind::SoftGrid,
        "polaroid" => TemplateKind::Polaroid,
        "comic_panels" => TemplateKind::ComicPanels,
        "chinese_round_window" => TemplateKind::ChineseRoundWindow,
        "folding_fan" => TemplateKind::FoldingFan,
        "magazine_frame" => TemplateKind::MagazineFrame,
        "aura_glow" => TemplateKind::AuraGlow,
        _ => TemplateKind::Transparent,
    }
}

fn parse_lineart_style(s: &str) -> LineartStyle {
    match s {
        "charcoal" | "black" | "cool_black" => LineartStyle::Black,
        "crimson" | "warm_crimson" => LineartStyle::Crimson,
        "navy" | "cel_blue" => LineartStyle::Navy,
        "none" => LineartStyle::None,
        _ => LineartStyle::Auto,
    }
}

fn parse_preset(s: &str) -> QualityPreset {
    match s.to_ascii_lowercase().as_str() {
        "lean" | "fast" => QualityPreset::Lean,
        "master" | "ultra" => QualityPreset::Master,
        "artisan" | "balanced" | "standard" => QualityPreset::Artisan,
        _ => QualityPreset::Artisan,
    }
}

fn parse_solver_mode(s: &str) -> SolverMode {
    match s {
        "carve" | "fine_carve" => SolverMode::FineCarve,
        _ => SolverMode::SmoothVector,
    }
}

fn parse_die_cut(s: &str) -> DieCutBorderKind {
    match s {
        "white" => DieCutBorderKind::White,
        "double" | "double_accent_white" => DieCutBorderKind::DoubleAccentWhite,
        _ => DieCutBorderKind::None,
    }
}

fn parse_color_slot(s: &str) -> ColorSlot {
    match s {
        "hair_base" => ColorSlot::HairBase,
        "hair_shadow" => ColorSlot::HairShadow,
        "skin" => ColorSlot::Skin,
        "skin_shadow" => ColorSlot::SkinShadow,
        "eyes" => ColorSlot::Eyes,
        "outfit_main" => ColorSlot::OutfitMain,
        "outfit_accent" => ColorSlot::OutfitAccent,
        "lineart" => ColorSlot::Lineart,
        "background" => ColorSlot::Background,
        "frame" => ColorSlot::Frame,
        "highlight" => ColorSlot::Highlight,
        other => ColorSlot::Custom(other.to_string()),
    }
}

fn build_draft_options(
    hub: &ModelHub,
    template: TemplateKind,
    solver_mode: SolverMode,
    lineart: LineartStyle,
    skin_glaze_alpha: i32,
    soft_gradient: bool,
    already_composed_1280x960: bool,
) -> DraftOptions {
    let bg_mode = match template {
        TemplateKind::Transparent => BgMode::Transparent,
        TemplateKind::Solid => BgMode::Solid,
        _ => BgMode::Transparent,
    };
    let compose = if already_composed_1280x960 {
        ComposeConfig {
            bg_mode,
            layout: LayoutMode::Fit,
            right_margin: 0.0,
            ..Default::default()
        }
    } else {
        ComposeConfig {
            bg_mode,
            layout: LayoutMode::Left,
            right_margin: 0.25,
            ..Default::default()
        }
    };
    DraftOptions {
        compose,
        lineart_style: lineart,
        solver_mode,
        skin_pink_alpha: skin_glaze_alpha.clamp(0, 35),
        soft_gradient,
        template_kind: template,
        template_cfg: TemplateConfig::default(),
        onnx_matting_model: hub.active_matting_model(),
        onnx_landmarks_model: hub.active_landmarks_model(),
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct UiMetaItem {
    group: String,
    color_slot: String,
    visible: bool,
    locked: bool,
}

fn project_to_ui_json(project: &BlueprintProject) -> serde_json::Value {
    let semantic_meta: Vec<UiMetaItem> = (0..project.stickers.len())
        .map(|i| {
            if let Some(m) = project.layer_meta.get(i) {
                let slot_str = serde_json::to_string(&m.color_slot)
                    .unwrap_or_default()
                    .trim_matches('"')
                    .to_string();
                UiMetaItem {
                    group: m.group.display_name().to_string(),
                    color_slot: slot_str,
                    visible: m.visible,
                    locked: m.locked,
                }
            } else {
                UiMetaItem {
                    group: SemanticGroup::Other.display_name().to_string(),
                    color_slot: String::new(),
                    visible: true,
                    locked: false,
                }
            }
        })
        .collect();

    serde_json::json!({
        "name": project.name,
        "stickers": project.stickers,
        "semantic_meta": semantic_meta,
        "template_id": project.template_id,
    })
}

fn audit_to_ui_json(report: &AuditReport) -> serde_json::Value {
    let checks: Vec<serde_json::Value> = report
        .items
        .iter()
        .map(|it: &AuditItem| {
            let st = match it.status {
                AuditStatus::Pass => "pass",
                AuditStatus::Warn => "warn",
                AuditStatus::Fail => "fail",
            };
            serde_json::json!({
                "key": it.key,
                "name": it.title,
                "status": st,
                "detail": format!("{} — {}", it.summary, it.detail),
            })
        })
        .collect();
    serde_json::json!({
        "ready_to_export": report.ready_to_export,
        "layers": report.layers,
        "outside_count": report.outside_count,
        "star_count": report.star_count,
        "checks": checks,
    })
}

// ---------- Health & System ----------

async fn api_health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let dml = probe_directml_status();
    let gpu = state.engine.gpu_info();
    Json(serde_json::json!({
        "status": "ok",
        "app": "诛仙绘境 ZX Blueprint Studio",
        "version": env!("CARGO_PKG_VERSION"),
        "gpu_backend": if gpu.available { Some(gpu.backend.clone()) } else { None },
        "gpu_name": gpu.name,
        "cpu_threads": state.cpu_threads,
        "directml_ready": dml.runtime_ready,
        "directml_label": dml.provider_label,
        "directml_note": dml.note,
        "matting_model_active": state.model_hub.active_matting_model().is_some(),
        "landmarks_model_active": state.model_hub.active_landmarks_model().is_some(),
    }))
}

async fn api_templates() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "templates": list_templates() }))
}

async fn api_game_dirs() -> Json<serde_json::Value> {
    let dirs: Vec<String> = discover_game_blueprint_dirs()
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    Json(serde_json::json!({ "dirs": dirs }))
}

#[derive(Deserialize)]
struct OpenDirReq {
    path: String,
}

async fn api_open_dir(
    Json(req): Json<OpenDirReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let p = Path::new(&req.path);
    if !p.exists() {
        return Err(err_json(StatusCode::NOT_FOUND, "目录不存在"));
    }
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer.exe").arg(p).spawn();
    }
    Ok(Json(serde_json::json!({ "ok": true })))
}

// ---------- Core Draft / Generate / Refine ----------

#[derive(Deserialize)]
struct DraftReq {
    image_base64: String,
    #[serde(default)]
    template: String,
    #[serde(default)]
    solver_mode: String,
    #[serde(default)]
    lineart_mode: String,
    #[serde(default = "default_glaze")]
    skin_glaze_alpha: i32,
    #[serde(default)]
    soft_gradient: bool,
}
fn default_glaze() -> i32 {
    0
}
fn default_outline_w() -> f32 {
    3.5
}

async fn api_draft(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DraftReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let rgba = decode_data_url_image(&req.image_base64)
        .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let is_canvas = rgba.dimensions() == (CANVAS_W, CANVAS_H);
    let draft_opts = build_draft_options(
        &state.model_hub,
        parse_template_kind(&req.template),
        parse_solver_mode(&req.solver_mode),
        parse_lineart_style(&req.lineart_mode),
        req.skin_glaze_alpha,
        req.soft_gradient,
        is_canvas,
    );

    let engine = state.engine.clone();
    let draft = tokio::task::spawn_blocking(move || engine.compile_cel_draft(&rgba, &draft_opts))
        .await
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let preview = encode_rgba_png_data_url(&draft.cel_preview_rgba)
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "draft_png_base64": preview,
        "region_count": draft.regions.len(),
        "recipe_count": draft.recipes.len(),
        "lineart_chosen": format!("{:?}", draft.lineart_style),
        "matting_method": draft.matting_method,
        "color_slots": draft.color_slots,
        "face": draft.face,
    })))
}

#[derive(Deserialize)]
struct GenerateReq {
    #[serde(default = "default_name")]
    name: String,
    image_base64: String,
    #[serde(default)]
    template: String,
    #[serde(default = "default_preset")]
    preset: String,
    #[serde(default)]
    solver_mode: String,
    #[serde(default)]
    die_cut_border: String,
    #[serde(default)]
    die_cut_accent_paster_id: Option<i32>,
    #[serde(default = "default_outline_w")]
    outline_width: f32,
    #[serde(default)]
    lineart_mode: String,
    #[serde(default = "default_glaze")]
    skin_glaze_alpha: i32,
    #[serde(default)]
    soft_gradient: bool,
    #[serde(default)]
    tone_stack: Option<bool>,
    #[serde(default)]
    solid_only: bool,
    #[serde(default)]
    cpu_only: bool,
}
fn default_name() -> String {
    "zx_blueprint".into()
}
fn default_preset() -> String {
    "artisan".into()
}

async fn api_generate(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let rgba = decode_data_url_image(&req.image_base64)
        .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let job_id = Uuid::new_v4().simple().to_string()[..12].to_string();
    let chan = Arc::new(JobChannel::new());
    state.jobs.write().await.insert(job_id.clone(), chan.clone());

    let tpl_kind = parse_template_kind(&req.template);
    let lineart = parse_lineart_style(&req.lineart_mode);
    let preset = parse_preset(&req.preset);
    let solver_mode = parse_solver_mode(&req.solver_mode);
    let die_cut_border = parse_die_cut(&req.die_cut_border);
    let is_canvas = rgba.dimensions() == (CANVAS_W, CANVAS_H);
    let draft_opts = build_draft_options(
        &state.model_hub,
        tpl_kind,
        solver_mode,
        lineart,
        req.skin_glaze_alpha,
        req.soft_gradient,
        is_canvas,
    );
    let solve_opts = SolveOptions {
        preset,
        solver_mode,
        die_cut_border,
        die_cut_accent_paster_id: req.die_cut_accent_paster_id,
        outline_width: req.outline_width.clamp(0.0, 8.0),
        max_layers: MAX_LAYERS,
        template_kind: tpl_kind,
        template_cfg: TemplateConfig::default(),
        cpu_only: req.cpu_only,
        soft_gradient: req.soft_gradient,
        lineart_style: lineart,
        skin_pink_alpha: req.skin_glaze_alpha.clamp(0, 35),
        project_name: req.name.clone(),
        sdf_rounds_override: None,
        tone_stack: req.tone_stack,
        solid_only: req.solid_only,
        ..Default::default()
    };

    let engine = state.engine.clone();
    let rt_handle = tokio::runtime::Handle::current();

    tokio::task::spawn_blocking(move || {
        let emit_sync = |ev: &str, payload: serde_json::Value| {
            let c = chan.clone();
            let ev_s = ev.to_string();
            rt_handle.block_on(async move {
                c.emit(&ev_s, payload).await;
            });
        };

        emit_sync(
            "progress",
            serde_json::json!({
                "stage": "draft",
                "percent": 5.0,
                "message": "Stage 1: 正在编译 20 色画师赛璐璐色稿与五官锚点..."
            }),
        );

        let draft = match engine.compile_cel_draft(&rgba, &draft_opts) {
            Ok(d) => d,
            Err(e) => {
                emit_sync("error", serde_json::json!({ "error": e.to_string() }));
                return;
            }
        };

        let project = match engine.generate_blueprint(&draft, &solve_opts, |p| {
            emit_sync(
                "progress",
                serde_json::json!({
                    "stage": p.stage,
                    "stage_name": p.stage_name,
                    "percent": p.percent,
                    "layers": p.layers,
                    "max_layers": p.max_layers,
                    "psnr": p.psnr,
                    "backend": p.backend,
                    "message": p.message,
                }),
            );
        }) {
            Ok(p) => p,
            Err(e) => {
                emit_sync("error", serde_json::json!({ "error": e.to_string() }));
                return;
            }
        };

        let rendered_rgba = render_rgba(&project.stickers, None, 2);
        let audit = audit_blueprint(&project.stickers, Some(&rendered_rgba));
        let draft_png = encode_rgba_png_data_url(&draft.cel_preview_rgba).ok();

        // 自动生成 4× 嘴巴/双眼高清对比图
        let orig_white = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
        let rend_white = composite_on_color(&rendered_rgba, [255, 255, 255]);
        let mut focus_boxes: Vec<(&str, [u32; 4])> = Vec::new();
        if let Some(ref f) = draft.face {
            if let Some(b) = f.mouth_box {
                focus_boxes.push(("mouth", b));
            }
            if let Some(b) = f.left_eye {
                focus_boxes.push(("left_eye", b));
            }
            if let Some(b) = f.right_eye {
                focus_boxes.push(("right_eye", b));
            }
            if focus_boxes.is_empty() {
                focus_boxes.push(("face", f.face_box));
            }
        }
        let closeup_img = render_focus_compare_4x(&orig_white, &rend_white, &focus_boxes);
        let closeup_png = encode_rgb_png_data_url(&closeup_img).ok();

        emit_sync(
            "done",
            serde_json::json!({
                "project": project_to_ui_json(&project),
                "audit": audit_to_ui_json(&audit),
                "draft_png_base64": draft_png,
                "closeup_png_base64": closeup_png,
            }),
        );
    });

    Ok(Json(serde_json::json!({ "job_id": job_id })))
}

async fn stream_channel_sse(
    chan: Arc<JobChannel>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let history = chan.history.read().await.clone();
    let rx = chan.tx.subscribe();
    let initial = tokio_stream::iter(history.into_iter().map(|ev| {
        Ok(Event::default()
            .event(ev.event)
            .data(ev.payload.to_string()))
    }));
    let live = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(ev) => Some(Ok(Event::default()
            .event(ev.event)
            .data(ev.payload.to_string()))),
        Err(_) => None,
    });
    Sse::new(initial.chain(live)).keep_alive(KeepAlive::default())
}

async fn api_job_events(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, Json<serde_json::Value>)> {
    let chan = state
        .jobs
        .read()
        .await
        .get(&job_id)
        .cloned()
        .ok_or_else(|| err_json(StatusCode::NOT_FOUND, "任务不存在"))?;
    Ok(stream_channel_sse(chan).await)
}

#[derive(Deserialize)]
struct UiProjectInput {
    #[serde(default = "default_name")]
    name: String,
    stickers: Vec<Sticker>,
    #[serde(default)]
    semantic_meta: Vec<UiMetaItem>,
}

impl UiProjectInput {
    fn into_core(self) -> BlueprintProject {
        let mut proj = BlueprintProject::new(self.name, self.stickers);
        proj.layer_meta = self
            .semantic_meta
            .into_iter()
            .enumerate()
            .map(|(i, m)| SemanticLayerMeta {
                id: format!("layer_{i:03}"),
                name: format!("贴纸 #{:03}", i + 1),
                group: SemanticGroup::Other,
                color_slot: parse_color_slot(&m.color_slot),
                visible: m.visible,
                locked: m.locked,
                is_glaze: false,
                role: m.group,
            })
            .collect();
        proj.ensure_meta_synced();
        proj
    }
}

#[derive(Deserialize)]
struct RecolorReq {
    project: UiProjectInput,
    slot: String,
    target_paster_id: i32,
}

async fn api_recolor(Json(req): Json<RecolorReq>) -> Json<serde_json::Value> {
    let mut proj = req.project.into_core();
    let slot = parse_color_slot(&req.slot);
    let changed = apply_color_slot_remap(&mut proj, &slot, req.target_paster_id);
    Json(serde_json::json!({
        "ok": true,
        "changed": changed,
        "stickers": proj.stickers,
    }))
}

#[derive(Deserialize)]
struct RefineRoiReq {
    project: UiProjectInput,
    roi: [u32; 4],
    #[serde(default)]
    image_base64: Option<String>,
}

async fn api_refine_roi(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RefineRoiReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let mut proj = req.project.into_core();
    let target_rgba = match req.image_base64 {
        Some(ref b64) => decode_data_url_image(b64)
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?,
        None => render_rgba(&proj.stickers, None, 1),
    };
    let roi = req.roi;
    let engine = state.engine.clone();
    let (proj, touched) = tokio::task::spawn_blocking(move || -> Result<(BlueprintProject, usize)> {
        let opts = SolveOptions::default();
        let n = engine.refine_region(&mut proj, &target_rgba, roi, &opts)?;
        Ok((proj, n))
    })
    .await
    .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let audit = audit_blueprint(&proj.stickers, None);
    Ok(Json(serde_json::json!({
        "ok": true,
        "refined_layers": touched,
        "project": project_to_ui_json(&proj),
        "audit": audit_to_ui_json(&audit),
    })))
}

// ---------- Audit & Export ----------

#[derive(Deserialize)]
struct AuditReq {
    stickers: Vec<Sticker>,
}

async fn api_audit(Json(req): Json<AuditReq>) -> Json<serde_json::Value> {
    let rendered = render_rgba(&req.stickers, None, 1);
    let report = audit_blueprint(&req.stickers, Some(&rendered));
    Json(audit_to_ui_json(&report))
}

#[derive(Deserialize)]
struct ExportInfoReq {
    #[serde(default = "default_name")]
    name: String,
    stickers: Vec<Sticker>,
    #[serde(default)]
    use_dialog: bool,
}

async fn api_export_info(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ExportInfoReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    for s in &mut req.stickers {
        clamp_sticker(s);
    }
    let encoded = encode_v1(&req.stickers).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;

    if req.use_dialog && !state.headless {
        let default_fname = format!("{}.info", req.name);
        let init_dir = discover_game_blueprint_dirs().into_iter().next();
        let saved = tokio::task::spawn_blocking(move || {
            let mut dlg = rfd::FileDialog::new()
                .set_file_name(&default_fname)
                .add_filter("诛仙世界蓝图", &["info"]);
            if let Some(d) = init_dir {
                dlg = dlg.set_directory(d);
            }
            dlg.save_file()
        })
        .await
        .ok()
        .flatten();

        if let Some(path) = saved {
            encode_v1_to_file(&req.stickers, &path)
                .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
            return Ok(Json(serde_json::json!({
                "ok": true,
                "saved_path": path.to_string_lossy(),
                "bytes": encoded.len(),
                "layers": req.stickers.len(),
            })));
        }
    }

    Ok(Json(serde_json::json!({
        "ok": true,
        "info_content": encoded,
        "bytes": encoded.len(),
        "layers": req.stickers.len(),
    })))
}

#[derive(Deserialize)]
struct ExportGifReq {
    #[serde(default = "default_name")]
    name: String,
    stickers: Vec<Sticker>,
    #[serde(default)]
    bg: String,
}

async fn api_export_gif(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ExportGifReq>,
) -> Result<Response, (StatusCode, Json<serde_json::Value>)> {
    let bg = if req.bg == "dark" {
        TimelapseBg::DarkChecker
    } else {
        TimelapseBg::White
    };
    let tmp_path = std::env::temp_dir().join(format!("zx_timelapse_{}.gif", Uuid::new_v4().simple()));
    let tmp_clone = tmp_path.clone();
    let stickers = req.stickers;

    let _stats = tokio::task::spawn_blocking(move || {
        export_timelapse_gif(&stickers, &tmp_clone, bg, 8.0)
    })
    .await
    .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    if !state.headless {
        let fname = format!("{}_8s.gif", req.name);
        let target = tokio::task::spawn_blocking(move || {
            rfd::FileDialog::new()
                .set_file_name(&fname)
                .add_filter("GIF 动图", &["gif"])
                .save_file()
        })
        .await
        .ok()
        .flatten();
        if let Some(dest) = target {
            std::fs::copy(&tmp_path, &dest)
                .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
            let _ = std::fs::remove_file(&tmp_path);
            return Ok(Json(serde_json::json!({
                "ok": true,
                "saved_path": dest.to_string_lossy(),
            }))
            .into_response());
        }
    }

    let bytes = std::fs::read(&tmp_path).map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let _ = std::fs::remove_file(&tmp_path);
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("image/gif")),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"zx_timelapse_8s.gif\""),
            ),
        ],
        bytes,
    )
        .into_response())
}

// ---------- Purifier ----------

#[derive(Deserialize)]
struct PurifyInspectReq {
    info_content: String,
    #[serde(default)]
    filename: String,
}

async fn api_purify_inspect(
    Json(req): Json<PurifyInspectReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let doc = decode_v1(&req.info_content).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let stickers = doc.paster_data;
    let (_, dry_report) = purify_stickers(
        &stickers,
        &PurifyOptions {
            cull_occluded: true,
            remove_tiny_clutter: true,
            remove_solid_bg: true,
            ..Default::default()
        },
    );
    Ok(Json(serde_json::json!({
        "ok": true,
        "filename": req.filename,
        "total_layers": dry_report.original_count,
        "occluded_dead_layers": dry_report.removed_occluded_layers,
        "tiny_debris_layers": dry_report.removed_clutter_layers,
        "detected_bg_layers": dry_report.removed_bg_layers,
        "unknown_paster_ids": dry_report.unknown_paster_ids,
        "stickers": stickers,
    })))
}

#[derive(Deserialize)]
struct PurifyApplyReq {
    info_content: String,
    #[serde(default = "default_true")]
    remove_dead: bool,
    #[serde(default = "default_true")]
    remove_debris: bool,
    #[serde(default)]
    strip_solid_bg: bool,
}
fn default_true() -> bool {
    true
}

async fn api_purify_apply(
    Json(req): Json<PurifyApplyReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let doc = decode_v1(&req.info_content).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let (cleaned, report) = purify_stickers(
        &doc.paster_data,
        &PurifyOptions {
            cull_occluded: req.remove_dead,
            remove_tiny_clutter: req.remove_debris,
            remove_solid_bg: req.strip_solid_bg,
            fix_bounds: true,
            ..Default::default()
        },
    );
    Ok(Json(serde_json::json!({
        "ok": true,
        "before_layers": report.original_count,
        "after_layers": report.final_count,
        "report": report,
        "stickers": cleaned,
    })))
}

// ---------- Couple / Dual Composer ----------

#[derive(Deserialize)]
struct ComposeItemReq {
    kind: String, // "info" | "image"
    data: String,
    #[serde(default)]
    offset_x: f64,
    #[serde(default)]
    offset_y: f64,
    #[serde(default = "default_scale")]
    scale: f64,
}
fn default_scale() -> f64 {
    1.0
}

#[derive(Deserialize)]
struct ComposeReq {
    #[serde(default)]
    template: String,
    #[serde(default = "default_preset")]
    preset: String,
    items: Vec<ComposeItemReq>,
}

async fn api_compose(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ComposeReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let engine = state.engine.clone();
    let hub = state.model_hub.clone();
    let tpl_kind = parse_template_kind(&req.template);
    let preset = parse_preset(&req.preset);

    let (result, audit) = tokio::task::spawn_blocking(move || -> Result<_> {
        let count = req.items.len().max(1);
        let per_budget = (MAX_LAYERS / count).clamp(60, 220);
        let mut compose_items = Vec::new();
        for (idx, it) in req.items.into_iter().enumerate() {
            let stickers = if it.kind == "info" {
                decode_v1(&it.data)
                    .with_context(|| format!("第 {} 个 .info 无效", idx + 1))?
                    .paster_data
            } else {
                let rgba = decode_data_url_image(&it.data)?;
                let draft_opts = build_draft_options(
                    &hub,
                    TemplateKind::Transparent,
                    SolverMode::SmoothVector,
                    LineartStyle::Auto,
                    0,
                    false,
                    false,
                );
                let draft = engine.compile_cel_draft(&rgba, &draft_opts)?;
                let solve_opts = SolveOptions {
                    preset,
                    max_layers: per_budget,
                    template_kind: TemplateKind::Transparent,
                    ..Default::default()
                };
                engine.generate_blueprint(&draft, &solve_opts, |_| {})?.stickers
            };
            compose_items.push(ComposeItem {
                name: format!("主体 {}", idx + 1),
                stickers,
                target_cx: (CANVAS_W as f64) * 0.5 + it.offset_x,
                target_cy: (CANVAS_H as f64) * 0.5 + it.offset_y,
                scale: it.scale.clamp(0.25, 2.0),
                priority_weight: 1.0,
            });
        }
        let opts = ComposeOptions {
            total_budget: MAX_LAYERS,
            template: tpl_kind,
            template_config: TemplateConfig::default(),
            strip_item_backgrounds: true,
        };
        let result = compose_blueprints(&compose_items, &opts)?;
        let rendered = render_rgba(&result.project.stickers, None, 1);
        let audit = audit_blueprint(&result.project.stickers, Some(&rendered));
        Ok((result, audit))
    })
    .await
    .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;

    Ok(Json(serde_json::json!({
        "ok": true,
        "project": project_to_ui_json(&result.project),
        "allocations": result.allocations,
        "audit": audit_to_ui_json(&audit),
    })))
}

// ---------- 3-Tier Domestic Model Hub ----------

async fn api_models_status(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let tiers = state.model_hub.list_tiers();
    let models: Vec<serde_json::Value> = state
        .model_hub
        .list_models()
        .into_iter()
        .map(|m| {
            serde_json::json!({
                "id": m.spec.id,
                "display_name": m.spec.name,
                "size_mb": m.spec.approx_size_mb,
                "installed": m.installed,
                "enabled": m.enabled,
                "path": m.local_path.to_string_lossy(),
            })
        })
        .collect();
    Json(serde_json::json!({
        "active_mirror": "ModelScope / HF-Mirror 国内自动测速",
        "models_dir": state.model_hub.models_dir().to_string_lossy(),
        "tiers": tiers,
        "models": models,
    }))
}

#[derive(Deserialize)]
struct InstallTierReq {
    tier: String,
    #[serde(default)]
    mirror: Option<String>,
}

async fn api_models_install_tier(
    State(state): State<Arc<AppState>>,
    Json(req): Json<InstallTierReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let tier = match req.tier.as_str() {
        "light" => ModelTier::Light,
        "medium" => ModelTier::Medium,
        "high" => ModelTier::High,
        other => return Err(err_json(StatusCode::BAD_REQUEST, format!("未知档位: {other}"))),
    };
    let mirror = match req.mirror.as_deref() {
        Some("modelscope") => MirrorChoice::ModelScope,
        Some("hf_mirror") => MirrorChoice::HfMirror,
        _ => MirrorChoice::Auto,
    };

    let task_id = Uuid::new_v4().simple().to_string()[..12].to_string();
    let chan = Arc::new(JobChannel::new());
    state
        .model_tasks
        .write()
        .await
        .insert(task_id.clone(), chan.clone());

    let hub = state.model_hub.clone();
    tokio::spawn(async move {
        let mut rx = hub.subscribe();
        let chan_fwd = chan.clone();
        let fwd = tokio::spawn(async move {
            while let Ok(p) = rx.recv().await {
                chan_fwd
                    .emit(
                        "progress",
                        serde_json::json!({
                            "model": p.model_name,
                            "mirror": p.mirror,
                            "percent": p.percent,
                            "speed_kbps": p.speed_kbps,
                            "message": p.message,
                        }),
                    )
                    .await;
            }
        });

        match hub.download_tier(tier, mirror).await {
            Ok(list) => {
                fwd.abort();
                chan.emit("done", serde_json::json!({ "ok": true, "installed": list.len() }))
                    .await;
            }
            Err(e) => {
                fwd.abort();
                chan.emit("error", serde_json::json!({ "error": e.to_string() }))
                    .await;
            }
        }
    });

    Ok(Json(serde_json::json!({ "task_id": task_id })))
}

async fn api_model_task_events(
    State(state): State<Arc<AppState>>,
    AxumPath(task_id): AxumPath<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, Json<serde_json::Value>)> {
    let chan = state
        .model_tasks
        .read()
        .await
        .get(&task_id)
        .cloned()
        .ok_or_else(|| err_json(StatusCode::NOT_FOUND, "下载任务不存在"))?;
    Ok(stream_channel_sse(chan).await)
}

async fn api_models_import(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    if state.headless {
        return Err(err_json(StatusCode::BAD_REQUEST, "无头模式下不支持文件弹窗"));
    }
    let picked = tokio::task::spawn_blocking(|| {
        rfd::FileDialog::new()
            .add_filter("ONNX 模型", &["onnx"])
            .pick_file()
    })
    .await
    .ok()
    .flatten();

    let Some(path) = picked else {
        return Ok(Json(serde_json::json!({ "imported": null })));
    };
    let lower = path
        .file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let id = if lower.contains("hrnet") || lower.contains("face") || lower.contains("landmark") {
        ModelId::HrnetAnimeFace
    } else if lower.contains("biref") {
        ModelId::BiRefNetGeneral
    } else if lower.contains("u2net") || lower.contains("rmbg") {
        ModelId::U2NetLight
    } else {
        ModelId::IsnetAnime
    };
    let st = state
        .model_hub
        .import_local_onnx(id, &path)
        .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(serde_json::json!({ "imported": st.spec.name, "id": st.spec.id })))
}

async fn api_models_clear(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let freed = state
        .model_hub
        .clear_all_cache()
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(serde_json::json!({ "ok": true, "freed_bytes": freed })))
}

// ---------- VLM Artisan Planner ----------

async fn api_vlm_get_config(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let cfg = load_user_config(&state.config_path);
    let has_key = !cfg.vlm.api_key.trim().is_empty();
    let red = cfg.vlm.redacted();
    let provider_str = match red.provider {
        VlmProviderPreset::Gemini => "gemini",
        VlmProviderPreset::QwenVl => "qwen",
        VlmProviderPreset::DeepSeek => "deepseek",
        VlmProviderPreset::Ollama => "ollama",
        VlmProviderPreset::Custom => "custom",
    };
    Json(serde_json::json!({
        "provider": provider_str,
        "base_url": red.base_url,
        "model": red.model,
        "has_api_key": has_key,
    }))
}

#[derive(Deserialize)]
struct SaveVlmReq {
    provider: String,
    base_url: String,
    model: String,
    #[serde(default)]
    api_key: String,
}

async fn api_vlm_save_config(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SaveVlmReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let mut cfg = load_user_config(&state.config_path);
    let provider = match req.provider.as_str() {
        "gemini" => VlmProviderPreset::Gemini,
        "qwen" | "qwen_vl" => VlmProviderPreset::QwenVl,
        "deepseek" => VlmProviderPreset::DeepSeek,
        "ollama" => VlmProviderPreset::Ollama,
        _ => VlmProviderPreset::Custom,
    };
    let key = if req.api_key.trim().is_empty() {
        cfg.vlm.api_key.clone()
    } else {
        req.api_key.trim().to_string()
    };
    cfg.vlm = VlmConfig {
        enabled: true,
        provider,
        base_url: if req.base_url.trim().is_empty() {
            provider.default_base_url().to_string()
        } else {
            req.base_url.trim().to_string()
        },
        model: if req.model.trim().is_empty() {
            provider.default_model().to_string()
        } else {
            req.model.trim().to_string()
        },
        api_key: key,
    };
    save_user_config(&state.config_path, &cfg)
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

#[derive(Deserialize)]
struct VlmPlanReq {
    image_base64: String,
    #[serde(default)]
    hint: String,
}

async fn api_vlm_plan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<VlmPlanReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let cfg = load_user_config(&state.config_path);
    let img = decode_data_url_image(&req.image_base64)
        .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let client = VlmPlannerClient::new(cfg.vlm);
    let plan = client
        .plan_for_image(&img, &req.hint)
        .await
        .map_err(|e| err_json(StatusCode::BAD_GATEWAY, anyhow!("VLM 调用失败: {e}")))?;
    Ok(Json(serde_json::to_value(plan).unwrap_or_default()))
}

// ---------- Flat Vector Stylize Assistant (Doubao Prompts + Img2Img API) ----------

async fn api_stylize_prompts() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "prompts": builtin_stylize_prompts(),
        "palette_constraint": zx_official_palette_constraint_text(),
    }))
}

async fn api_stylize_get_config(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let cfg = load_user_config(&state.config_path);
    let has_key = !cfg.img2img.api_key.trim().is_empty();
    let red = cfg.img2img.redacted();
    let provider_str = match red.provider {
        Img2ImgProvider::OpenAiImages => "openai_images",
        Img2ImgProvider::GeminiImage => "gemini_image",
        Img2ImgProvider::SiliconFlow => "silicon_flow",
        Img2ImgProvider::DoubaoArk => "doubao_ark",
        Img2ImgProvider::Custom => "custom",
    };
    Json(serde_json::json!({
        "provider": provider_str,
        "base_url": red.base_url,
        "model": red.model,
        "size": red.size,
        "strength": red.strength,
        "has_api_key": has_key,
    }))
}

#[derive(Deserialize)]
struct SaveImg2ImgReq {
    provider: String,
    base_url: String,
    model: String,
    #[serde(default)]
    api_key: String,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    strength: Option<f32>,
}

async fn api_stylize_save_config(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SaveImg2ImgReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let mut cfg = load_user_config(&state.config_path);
    let provider = match req.provider.as_str() {
        "openai_images" | "openai" => Img2ImgProvider::OpenAiImages,
        "gemini_image" | "gemini" => Img2ImgProvider::GeminiImage,
        "silicon_flow" | "siliconflow" => Img2ImgProvider::SiliconFlow,
        "doubao_ark" | "doubao" => Img2ImgProvider::DoubaoArk,
        _ => Img2ImgProvider::Custom,
    };
    let key = if req.api_key.trim().is_empty() {
        cfg.img2img.api_key.clone()
    } else {
        req.api_key.trim().to_string()
    };
    cfg.img2img = Img2ImgConfig {
        enabled: true,
        provider,
        base_url: if req.base_url.trim().is_empty() {
            provider.default_base_url().to_string()
        } else {
            req.base_url.trim().to_string()
        },
        model: if req.model.trim().is_empty() {
            provider.default_model().to_string()
        } else {
            req.model.trim().to_string()
        },
        api_key: key,
        size: req
            .size
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cfg.img2img.size.clone()),
        strength: req.strength.unwrap_or(cfg.img2img.strength).clamp(0.1, 1.0),
    };
    save_user_config(&state.config_path, &cfg)
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

#[derive(Deserialize)]
struct StylizeRunReq {
    image_base64: String,
    prompt: String,
    #[serde(default)]
    include_zx_palette: bool,
}

async fn api_stylize_run(
    State(state): State<Arc<AppState>>,
    Json(req): Json<StylizeRunReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let cfg = load_user_config(&state.config_path);
    let img = decode_data_url_image(&req.image_base64)
        .map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
    let already_has_constraint = req.prompt.contains("官方纯色色卡") || req.prompt.contains("官方 20 色");
    let final_prompt = compose_prompt(&req.prompt, req.include_zx_palette && !already_has_constraint);
    let out_img = stylize_image_via_api(&img, &cfg.img2img, &final_prompt)
        .await
        .map_err(|e| err_json(StatusCode::BAD_GATEWAY, anyhow!("扁平矢量重绘失败: {e}")))?;
    let data_url = encode_rgba_png_data_url(&out_img)
        .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "width": out_img.width(),
        "height": out_img.height(),
        "image_base64": data_url,
    })))
}

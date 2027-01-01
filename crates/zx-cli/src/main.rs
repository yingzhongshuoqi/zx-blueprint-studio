//! 《诛仙绘境》ZX Blueprint Studio — 伴随命令行工具 (`zx-cli`)。

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

use zx_ai::{
    builtin_stylize_prompts, compose_prompt, probe_directml_status,
    zx_official_palette_constraint_text, ModelHub,
};
use zx_core::{
    apply_color_slot_remap, audit_blueprint, composite_checkerboard, composite_on_color,
    compose_blueprints, compute_rmse_psnr, decode_v1_from_file, discover_game_blueprint_dirs,
    encode_v1_to_file, export_timelapse_gif, purify_stickers, render_focus_compare_4x,
    render_rgba, verify_v1, BlueprintProject, ColorSlot, ComposeItem, ComposeOptions,
    DieCutBorderKind, PurifyOptions, TemplateConfig, TemplateKind, TimelapseBg, CANVAS_H, CANVAS_W,
    MAX_LAYERS,
};
use zx_solver::{enumerate_gpu_devices, ArtisanEngine, QualityPreset, SolveOptions};
use zx_vision::{BgMode, ComposeConfig, DraftOptions, LayoutMode, LineartStyle, SolverMode};

#[derive(Parser, Debug)]
#[command(
    name = "zx-cli",
    version,
    about = "《诛仙绘境》ZX Blueprint Studio 命令行工具"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// 生成客单级 .info 蓝图（支持 lean / artisan / master 与 11 套模板）
    Generate {
        /// 输入图片路径
        input: PathBuf,
        /// 输出 .info 文件路径
        #[arg(short, long)]
        out: PathBuf,
        /// 档位：lean/fast (<=156) / artisan/balanced/standard (<=296) / master/ultra (<=396)
        #[arg(long, default_value = "artisan")]
        preset: String,
        /// 求解模式：smooth (实色平滑遮挡，默认) / carve (实色精细雕刻)
        #[arg(long, default_value = "smooth")]
        mode: String,
        /// 模切贴纸外描边：none / white / double
        #[arg(long, default_value = "none")]
        die_cut: String,
        /// 双层模切彩白边外层自定义点缀色 PasterId（可选，默认自动挑选）
        #[arg(long)]
        die_cut_accent: Option<i32>,
        /// 同形统一粗描边宽度（像素，默认 3.5，0 为无描边）
        #[arg(long, default_value_t = 3.5)]
        outline_width: f32,
        /// 11 套模板之一（transparent / solid / polka_dots / polaroid 等）
        #[arg(long, default_value = "transparent")]
        template: String,
        /// 背景模式覆盖（auto / transparent / solid / keep）
        #[arg(long, default_value = "auto")]
        bg: String,
        /// 构图模式（left / center / fit / fill）
        #[arg(long, default_value = "left")]
        layout: String,
        /// 右侧主页 3D 立绘留白比例（0.0..0.45，默认 0.25）
        #[arg(long, default_value_t = 0.25)]
        right_margin: f64,
        /// 贴纸层数硬上限（1..400，默认 400）
        #[arg(long, default_value_t = 400)]
        max_layers: usize,
        /// 冷暖线稿模式（auto / charcoal / crimson / navy / none）
        #[arg(long, default_value = "auto")]
        lineart: String,
        /// 可选肤色罩层不透明度（0..35，默认 0 为 100% 纯实色遮挡）
        #[arg(long, default_value_t = 0)]
        skin_glaze: i32,
        /// 启用色块内部柔和渐变
        #[arg(long)]
        soft_gradient: bool,
        /// 显式开启同形叠色混色栈与同心软腮红升格（balanced/artisan 档可手动启用）
        #[arg(long)]
        tone_stack: bool,
        /// 强制 100% 纯实色输出（Transparency = 100，优先级高于 tone_stack，master 档下也回退纯实色）
        #[arg(long)]
        solid_only: bool,
        /// 强制使用 Rayon CPU 多核回退（禁用 wgpu GPU）
        #[arg(long)]
        cpu_only: bool,
        /// 可选语义一键换色（格式 slot=paster_id，例如 hair_base=354530，可重复）
        #[arg(long)]
        recolor: Vec<String>,
        /// 可选同时输出预览图、4× 对比图、layers.json、project.json 与体检报告目录
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// 秒级编译 20 色画师赛璐璐色稿预审图 (CelDraft)
    Draft {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value = "smooth")]
        mode: String,
        #[arg(long, default_value = "transparent")]
        template: String,
        #[arg(long, default_value = "auto")]
        bg: String,
        #[arg(long, default_value = "left")]
        layout: String,
        #[arg(long, default_value_t = 0.25)]
        right_margin: f64,
        #[arg(long, default_value = "auto")]
        lineart: String,
        #[arg(long, default_value_t = 0)]
        skin_glaze: i32,
        #[arg(long)]
        soft_gradient: bool,
    },
    /// 对已保存的 project.json 执行 0 秒语义色槽全局换色并导出新 .info
    Recolor {
        /// project.json 路径（由 generate --out-dir 产出）
        project: PathBuf,
        /// 语义色槽（hair_base / hair_shadow / skin / eyes / outfit_main / lineart 等）
        #[arg(long)]
        slot: String,
        /// 目标官方 PasterId（例如 354530 樱粉 / 364335 藏蓝）
        #[arg(long)]
        paster_id: i32,
        /// 输出换色后的 .info 路径
        #[arg(short, long)]
        out: PathBuf,
        /// 可选同时输出换色预览 PNG
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// 逆向提纯已有 .info：剔除遮挡死层、清理碎斑、可选一键去纯色底
    Purify {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// 一键剥离底部连续纯色背景层变透底
        #[arg(long)]
        strip_bg: bool,
        /// 保留低透明微小碎斑
        #[arg(long)]
        keep_clutter: bool,
    },
    /// 双蓝图 / 情侣合图（支持 .info 或原图，按视觉面积自动分配 400 层预算）
    Compose {
        /// 输入 2 个及以上 .info 蓝图或图片路径
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value = "transparent")]
        template: String,
        /// 各主体缩放比例（默认 0.82）
        #[arg(long, default_value_t = 0.82)]
        scale: f64,
        /// 当输入为图片时的预设档位
        #[arg(long, default_value = "artisan")]
        preset: String,
        /// 可选输出合图预览 PNG
        #[arg(long)]
        preview: Option<PathBuf>,
    },
    /// 严格执行《诛仙世界》官方 V1 .info 编解码与越界校验
    Verify { input: PathBuf },
    /// 导出白言言同款 8 秒逐层构建解压 GIF
    Gif {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// 背景底色：white / dark
        #[arg(long, default_value = "white")]
        bg: String,
        /// 目标时长秒数（默认 8.0）
        #[arg(long, default_value_t = 8.0)]
        duration: f32,
    },
    /// 执行导出前 5 项防翻车体检绿灯并输出报告
    Audit {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// 探测本机 wgpu (DX12/Vulkan) 显卡、DirectML 与 CPU 核数及游戏蓝图目录
    Devices,
    /// 列出 3 套豆包/即梦扁平矢量黄金提示词模板（可选附带官方 20 色色卡约束）
    Prompts {
        /// 附带《诛仙世界》官方 20 色纯色色卡约束
        #[arg(long)]
        with_palette: bool,
        /// 输出 JSON 格式
        #[arg(long)]
        json: bool,
    },
}

fn parse_template(s: &str) -> TemplateKind {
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

fn parse_lineart(s: &str) -> LineartStyle {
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

fn parse_layout(s: &str) -> LayoutMode {
    match s {
        "center" => LayoutMode::Center,
        "fit" => LayoutMode::Fit,
        "fill" => LayoutMode::Fill,
        _ => LayoutMode::Left,
    }
}

fn parse_bg_mode(bg: &str, tpl: TemplateKind) -> BgMode {
    match bg {
        "transparent" => BgMode::Transparent,
        "solid" => BgMode::Solid,
        "keep" => BgMode::Keep,
        _ => match tpl {
            TemplateKind::Solid => BgMode::Solid,
            _ => BgMode::Transparent,
        },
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

fn dir_has_valid_onnx(dir: &std::path::Path) -> bool {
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

fn resolve_models_dir() -> PathBuf {
    // 1. 若环境变量 ZX_MODELS_DIR 已设置且指向有效目录，优先使用
    if let Ok(env_dir) = std::env::var("ZX_MODELS_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return p;
            }
        }
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));

    // 2. <exe_dir>/models（优先兼容绿色便携包旁放模型！若其中已有有效 .onnx 文件则直接使用）
    if let Some(ref d) = exe_dir {
        let cand = d.join("models");
        if dir_has_valid_onnx(&cand) {
            return cand;
        }
    }

    // 3. <cwd>/models 及 <cwd> 向上最多 3 级父目录的 models/（若存在有效 .onnx 文件）
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&std::path::Path> = Some(cwd.as_path());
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

    // 4. <exe_dir> 向上最多 4 级父目录的 models/（例如 target\release\zx-cli.exe -> 仓库根目录 models/）
    if let Some(ref d) = exe_dir {
        let mut cur: Option<&std::path::Path> = Some(d.as_path());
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

    // 5. 默认回退至 <exe_dir>/models（保持绿色便携行为）
    exe_dir
        .map(|d| d.join("models"))
        .unwrap_or_else(|| PathBuf::from("models"))
}

fn model_name_or_none(p: &Option<PathBuf>) -> String {
    p.as_ref()
        .and_then(|path| path.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "none(纯Rust兜底)".to_string())
}

fn default_model_hub() -> ModelHub {
    ModelHub::new(resolve_models_dir())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Devices => {
            let gpu_list = enumerate_gpu_devices();
            let dml = probe_directml_status();
            let game_dirs = discover_game_blueprint_dirs();
            let hub = default_model_hub();
            let out = serde_json::json!({
                "cpu_threads": rayon::current_num_threads(),
                "wgpu_adapters": gpu_list,
                "directml": dml,
                "models_dir": hub.models_dir(),
                "active_matting_model": hub.active_matting_model(),
                "active_landmarks_model": hub.active_landmarks_model(),
                "game_blueprint_dirs": game_dirs,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }

        Commands::Prompts { with_palette, json } => {
            let templates = builtin_stylize_prompts();
            if json {
                let out = serde_json::json!({
                    "prompts": templates,
                    "palette_constraint": zx_official_palette_constraint_text(),
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                for (i, t) in templates.iter().enumerate() {
                    println!(
                        "=== [{}] {} ({}) | {} ===",
                        i + 1,
                        t.title,
                        t.id,
                        t.target_layers
                    );
                    println!("{}\n", compose_prompt(&t.prompt, with_palette));
                }
            }
        }

        Commands::Draft {
            input,
            out,
            mode,
            template,
            bg,
            layout,
            right_margin,
            lineart,
            skin_glaze,
            soft_gradient,
        } => {
            let t0 = Instant::now();
            let img = image::open(&input)
                .with_context(|| format!("读取图片失败: {}", input.display()))?
                .to_rgba8();
            let tpl_kind = parse_template(&template);
            let hub = default_model_hub();
            let matting_model = hub.active_matting_model();
            let landmarks_model = hub.active_landmarks_model();
            println!(
                "[诛仙绘境] 模型目录: {} | 抠图模型={} | 五官模型={}",
                hub.models_dir().display(),
                model_name_or_none(&matting_model),
                model_name_or_none(&landmarks_model),
            );
            let opts = DraftOptions {
                compose: ComposeConfig {
                    bg_mode: parse_bg_mode(&bg, tpl_kind),
                    layout: parse_layout(&layout),
                    right_margin: right_margin.clamp(0.0, 0.45),
                    ..Default::default()
                },
                lineart_style: parse_lineart(&lineart),
                solver_mode: parse_solver_mode(&mode),
                skin_pink_alpha: skin_glaze.clamp(0, 35),
                soft_gradient,
                template_kind: tpl_kind,
                template_cfg: TemplateConfig::default(),
                onnx_matting_model: matting_model,
                onnx_landmarks_model: landmarks_model,
            };
            let engine = ArtisanEngine::new(true);
            let draft = engine.compile_cel_draft(&img, &opts)?;
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            draft.cel_preview_rgba.save(&out)?;
            let face_source = draft
                .face
                .as_ref()
                .map(|f| f.source.as_str())
                .unwrap_or("none");
            println!(
                "CelDraft 编译完成 ({:.2}s): regions={}, recipes={}, lineart={:?}, matting={}, face={}, face_source={}, out={}",
                t0.elapsed().as_secs_f32(),
                draft.regions.len(),
                draft.recipes.len(),
                draft.lineart_style,
                draft.matting_method,
                draft.face.is_some(),
                face_source,
                out.display()
            );
        }

        Commands::Generate {
            input,
            out,
            preset,
            mode,
            die_cut,
            die_cut_accent,
            outline_width,
            template,
            bg,
            layout,
            right_margin,
            max_layers,
            lineart,
            skin_glaze,
            soft_gradient,
            tone_stack,
            solid_only,
            cpu_only,
            recolor,
            out_dir,
        } => {
            let t0 = Instant::now();
            let img = image::open(&input)
                .with_context(|| format!("读取图片失败: {}", input.display()))?
                .to_rgba8();
            let tpl_kind = parse_template(&template);
            let lineart_style = parse_lineart(&lineart);
            let preset_enum = parse_preset(&preset);
            let solver_mode = parse_solver_mode(&mode);
            let die_cut_border = parse_die_cut(&die_cut);
            let hub = default_model_hub();
            let matting_model = hub.active_matting_model();
            let landmarks_model = hub.active_landmarks_model();

            let engine = ArtisanEngine::new(cpu_only);
            let gpu_info = engine.gpu_info().clone();
            println!(
                "[诛仙绘境] 加速引擎: {} ({}) | mode={:?} die_cut={:?} outline={:.1}px preset={:?} template={:?}",
                gpu_info.backend, gpu_info.name, solver_mode, die_cut_border, outline_width, preset_enum, tpl_kind
            );
            println!(
                "[诛仙绘境] 模型目录: {} | 抠图模型={} | 五官模型={}",
                hub.models_dir().display(),
                model_name_or_none(&matting_model),
                model_name_or_none(&landmarks_model),
            );

            let draft_opts = DraftOptions {
                compose: ComposeConfig {
                    bg_mode: parse_bg_mode(&bg, tpl_kind),
                    layout: parse_layout(&layout),
                    right_margin: right_margin.clamp(0.0, 0.45),
                    ..Default::default()
                },
                lineart_style,
                solver_mode,
                skin_pink_alpha: skin_glaze.clamp(0, 35),
                soft_gradient,
                template_kind: tpl_kind,
                template_cfg: TemplateConfig {
                    right_margin: right_margin.clamp(0.0, 0.40),
                    ..Default::default()
                },
                onnx_matting_model: matting_model,
                onnx_landmarks_model: landmarks_model,
            };
            let draft = engine.compile_cel_draft(&img, &draft_opts)?;
            let face_source = draft
                .face
                .as_ref()
                .map(|f| f.source.as_str())
                .unwrap_or("none");
            println!(
                "[诛仙绘境] Stage1 色稿完成: regions={}, matting_method={}, face={}, face_source={}",
                draft.regions.len(),
                draft.matting_method,
                draft.face.is_some(),
                face_source,
            );

            let name = input
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "zx_blueprint".into());
            let solve_opts = SolveOptions {
                preset: preset_enum,
                solver_mode,
                die_cut_border,
                die_cut_accent_paster_id: die_cut_accent,
                outline_width: outline_width.clamp(0.0, 8.0),
                max_layers: max_layers.clamp(1, MAX_LAYERS),
                template_kind: tpl_kind,
                template_cfg: draft_opts.template_cfg.clone(),
                cpu_only,
                soft_gradient,
                lineart_style,
                skin_pink_alpha: skin_glaze.clamp(0, 35),
                project_name: name,
                sdf_rounds_override: None,
                tone_stack: if tone_stack { Some(true) } else { None },
                solid_only,
                ..Default::default()
            };

            let mut project = engine.generate_blueprint(&draft, &solve_opts, |p| {
                println!(
                    "PROGRESS {}",
                    serde_json::to_string(&p).unwrap_or_default()
                );
            })?;

            // 可选命令行语义一键换色
            for spec in &recolor {
                if let Some((slot_s, pid_s)) = spec.split_once('=') {
                    let pid: i32 = pid_s
                        .trim()
                        .parse()
                        .with_context(|| format!("无效的 PasterId: {pid_s}"))?;
                    let slot = parse_color_slot(slot_s.trim());
                    let changed = apply_color_slot_remap(&mut project, &slot, pid);
                    println!("[Recolor] {} -> {} (替换 {} 层)", slot_s.trim(), pid, changed);
                }
            }

            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let encoded_len = encode_v1_to_file(&project.stickers, &out)?;
            let rendered_rgba = render_rgba(&project.stickers, None, 2);
            let orig_white = composite_on_color(&draft.canvas_rgba, [255, 255, 255]);
            let rend_white = composite_on_color(&rendered_rgba, [255, 255, 255]);
            let rend_dark = composite_checkerboard(&rendered_rgba, 24);
            let (rmse, psnr) = compute_rmse_psnr(&orig_white, &rend_white);
            let audit = audit_blueprint(&project.stickers, Some(&rendered_rgba));

            if let Some(dir) = out_dir {
                std::fs::create_dir_all(&dir)?;
                rendered_rgba.save(dir.join("preview_rgba.png"))?;
                rend_white.save(dir.join("preview_white.png"))?;
                rend_dark.save(dir.join("preview_dark.png"))?;
                draft.cel_preview_rgba.save(dir.join("draft_cel.png"))?;
                orig_white.save(dir.join("target_orig.png"))?;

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
                let cmp4x = render_focus_compare_4x(&orig_white, &rend_white, &focus_boxes);
                cmp4x.save(dir.join("compare_4x.png"))?;

                std::fs::write(
                    dir.join("layers.json"),
                    serde_json::to_string_pretty(&project.stickers)?,
                )?;
                std::fs::write(
                    dir.join("project.json"),
                    serde_json::to_string_pretty(&project)?,
                )?;
                std::fs::write(
                    dir.join("audit.json"),
                    serde_json::to_string_pretty(&audit)?,
                )?;
            }

            println!(
                "[OK] 生成完成 ({:.2}s) | {} / {} 层 | RMSE={:.2} PSNR={:.2} dB | Outside={} | Stars={} | {} B -> {}",
                t0.elapsed().as_secs_f32(),
                project.stickers.len(),
                MAX_LAYERS,
                rmse,
                psnr,
                audit.outside_count,
                audit.star_count,
                encoded_len,
                out.display()
            );
        }

        Commands::Recolor {
            project,
            slot,
            paster_id,
            out,
            preview,
        } => {
            let txt = std::fs::read_to_string(&project)?;
            let mut proj: BlueprintProject = serde_json::from_str(&txt)?;
            let slot_enum = parse_color_slot(&slot);
            let changed = apply_color_slot_remap(&mut proj, &slot_enum, paster_id);
            encode_v1_to_file(&proj.stickers, &out)?;
            if let Some(p_out) = preview {
                let rgba = render_rgba(&proj.stickers, None, 2);
                rgba.save(&p_out)?;
            }
            println!(
                "语义换色完成: slot={} -> PasterId={} (更新 {} 层) -> {}",
                slot,
                paster_id,
                changed,
                out.display()
            );
        }

        Commands::Verify { input } => {
            let doc = decode_v1_from_file(&input)
                .with_context(|| format!("解码失败: {}", input.display()))?;
            verify_v1(&doc, true)?;
            println!(
                "VERIFIED OK!\n  Layers : {} / {}\n  Input  : {}",
                doc.paster_data.len(),
                MAX_LAYERS,
                input.display()
            );
        }

        Commands::Audit { input, json } => {
            let doc = decode_v1_from_file(&input)?;
            let rgba = render_rgba(&doc.paster_data, None, 1);
            let report = audit_blueprint(&doc.paster_data, Some(&rgba));
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "=== 5 项防翻车体检 ({}) ===",
                    if report.ready_to_export { "全部放行" } else { "存在阻断项" }
                );
                for it in &report.items {
                    println!("  [{:?}] {}: {}", it.status, it.title, it.summary);
                }
            }
        }

        Commands::Purify {
            input,
            out,
            strip_bg,
            keep_clutter,
        } => {
            let doc = decode_v1_from_file(&input)?;
            let (cleaned, report) = purify_stickers(
                &doc.paster_data,
                &PurifyOptions {
                    cull_occluded: true,
                    remove_tiny_clutter: !keep_clutter,
                    remove_solid_bg: strip_bg,
                    fix_bounds: true,
                    ..Default::default()
                },
            );
            encode_v1_to_file(&cleaned, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            println!("已写出提纯蓝图: {}", out.display());
        }

        Commands::Compose {
            inputs,
            out,
            template,
            scale,
            preset,
            preview,
        } => {
            if inputs.is_empty() {
                bail!("请提供至少 1 份输入 .info 蓝图或图片");
            }
            let n = inputs.len();
            let engine = ArtisanEngine::new(false);
            let hub = default_model_hub();
            let preset_enum = parse_preset(&preset);
            let per_budget = (MAX_LAYERS / n).clamp(60, 220);

            let mut items = Vec::with_capacity(n);
            for (i, path) in inputs.iter().enumerate() {
                let is_info = path
                    .extension()
                    .map(|e| e.eq_ignore_ascii_case("info"))
                    .unwrap_or(false);
                let stickers = if is_info {
                    decode_v1_from_file(path)
                        .with_context(|| format!("读取蓝图失败: {}", path.display()))?
                        .paster_data
                } else {
                    let img = image::open(path)
                        .with_context(|| format!("读取图片失败: {}", path.display()))?
                        .to_rgba8();
                    let draft_opts = DraftOptions {
                        compose: ComposeConfig {
                            bg_mode: BgMode::Transparent,
                            layout: LayoutMode::Center,
                            right_margin: 0.0,
                            ..Default::default()
                        },
                        onnx_matting_model: hub.active_matting_model(),
                        onnx_landmarks_model: hub.active_landmarks_model(),
                        ..Default::default()
                    };
                    let draft = engine.compile_cel_draft(&img, &draft_opts)?;
                    let solve_opts = SolveOptions {
                        preset: preset_enum,
                        max_layers: per_budget,
                        template_kind: TemplateKind::Transparent,
                        ..Default::default()
                    };
                    engine.generate_blueprint(&draft, &solve_opts, |_| {})?.stickers
                };
                let frac = (i as f64 + 0.5) / (n as f64);
                let cx = (CANVAS_W as f64) * (0.06 + 0.72 * frac);
                items.push(ComposeItem {
                    name: path
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| format!("item_{i}")),
                    stickers,
                    target_cx: cx,
                    target_cy: (CANVAS_H as f64) * 0.5,
                    scale,
                    priority_weight: 1.0,
                });
            }
            let res = compose_blueprints(
                &items,
                &ComposeOptions {
                    total_budget: MAX_LAYERS,
                    template: parse_template(&template),
                    template_config: TemplateConfig::default(),
                    strip_item_backgrounds: true,
                },
            )?;
            encode_v1_to_file(&res.project.stickers, &out)?;
            if let Some(p_out) = preview {
                let rgba = render_rgba(&res.project.stickers, None, 2);
                rgba.save(&p_out)?;
            }
            println!("{}", serde_json::to_string_pretty(&res.allocations)?);
            println!(
                "双人/多主体合图完成: {} 层 -> {}",
                res.project.stickers.len(),
                out.display()
            );
        }

        Commands::Gif {
            input,
            out,
            bg,
            duration,
        } => {
            let doc = decode_v1_from_file(&input)?;
            let tbg = if bg == "dark" {
                TimelapseBg::DarkChecker
            } else {
                TimelapseBg::White
            };
            let stats = export_timelapse_gif(&doc.paster_data, &out, tbg, duration)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
            println!("逐层解压 GIF 已导出: {}", out.display());
        }
    }

    Ok(())
}

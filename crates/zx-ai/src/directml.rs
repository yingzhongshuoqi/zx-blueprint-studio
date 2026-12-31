//! 跨 N卡 / A卡 / Intel 核显 ONNX Runtime + DirectML 动态加载推理封装。
//!
//! 采用 `ort` `load-dynamic` + `api-19` 兼容模式：
//! - 自动探测可执行文件旁、`runtime/`、`dist/*/`、`ORT_DYLIB_PATH` 与 `PATH` 中的 `onnxruntime.dll`；
//! - 支持 RTX / RX / Intel 核显 DirectML GPU 加速，缺 DLL 或驱动异常时优雅降级绝不崩溃；
//! - 内置精确模型预处理与 Session 缓存：
//!   - `isnet_anime.onnx` (`skytnt/anime-seg`)：等比方框补边 1024×1024 + `[0, 1]` 归一化；
//!   - `u2netp_light.onnx` (`briaai/RMBG-1.4`)：1024×1024 + `[-0.5, 0.5]` 归一化；
//!   - `birefnet_general.onnx` (`BiRefNet_lite`)：1024×1024 + ImageNet 归一化；
//!   - `anime_face_detect.onnx` + `hrnet_anime_face.onnx`：DeepGHS 640×480 人脸检框 + hysts HRNetV2 256×256 原图/镜像双推理 28 点亚像素热图解码。

use anyhow::{anyhow, bail, Result};
use image::{imageops::FilterType, GrayImage, Luma, RgbaImage};
use ort::environment::Environment;
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectMlStatus {
    pub ort_dll_found: bool,
    pub ort_dll_path: Option<String>,
    pub directml_dll_found: bool,
    pub runtime_ready: bool,
    pub provider_label: String,
    pub note: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LandmarkPoint {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceLandmarks {
    pub face_box: [f32; 4],
    pub left_eye: LandmarkPoint,
    pub right_eye: LandmarkPoint,
    pub nose: LandmarkPoint,
    pub mouth_left: LandmarkPoint,
    pub mouth_center: LandmarkPoint,
    pub mouth_right: LandmarkPoint,
    pub left_brow: Vec<LandmarkPoint>,
    pub right_brow: Vec<LandmarkPoint>,
    pub confidence: f32,
    /// 原始 28 点（或模型全部输出点）精确坐标，供下游做精准眼眶/嘴弧/下颌线拟合
    #[serde(default)]
    pub all_points: Vec<LandmarkPoint>,
    /// 左眼紧凑包围盒 `[x0, y0, x1, y1]`
    #[serde(default)]
    pub left_eye_box: [f32; 4],
    /// 右眼紧凑包围盒 `[x0, y0, x1, y1]`
    #[serde(default)]
    pub right_eye_box: [f32; 4],
    /// 嘴部紧凑包围盒 `[x0, y0, x1, y1]`
    #[serde(default)]
    pub mouth_box: [f32; 4],
}

static ORT_ENV: OnceLock<Result<(Arc<Environment>, String), String>> = OnceLock::new();
static SESSION_CACHE: OnceLock<Mutex<HashMap<(PathBuf, bool), Arc<Mutex<Session>>>>> = OnceLock::new();
static DML_DISABLED: AtomicBool = AtomicBool::new(false);

fn session_cache() -> &'static Mutex<HashMap<(PathBuf, bool), Arc<Mutex<Session>>>> {
    SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn search_in_dir_and_dist(base: &Path, dll_name: &str) -> Option<PathBuf> {
    let direct = base.join(dll_name);
    if direct.is_file() {
        return Some(direct);
    }
    let rt = base.join("runtime").join(dll_name);
    if rt.is_file() {
        return Some(rt);
    }
    let rt_dlls = base.join("runtime_dlls").join(dll_name);
    if rt_dlls.is_file() {
        return Some(rt_dlls);
    }
    let dist_dir = base.join("dist");
    if dist_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&dist_dir) {
            for ent in entries.flatten() {
                let cand = ent.path().join(dll_name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn find_dll_in_search_paths(dll_name: &str) -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(&env_path);
        if dll_name.eq_ignore_ascii_case("onnxruntime.dll") && p.is_file() {
            return Some(p);
        }
        if let Some(dir) = p.parent() {
            let sibling = dir.join(dll_name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                if let Some(found) = search_in_dir_and_dist(dir, dll_name) {
                    return Some(found);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        for _ in 0..3 {
            if let Some(dir) = cur {
                if let Some(found) = search_in_dir_and_dist(dir, dll_name) {
                    return Some(found);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            // 跳过 Windows 系统目录中的旧版 WinML inbox onnxruntime.dll（与 ort api-19 不兼容）
            if dll_name.eq_ignore_ascii_case("onnxruntime.dll") {
                let lower = dir.to_string_lossy().to_ascii_lowercase();
                if lower.contains("\\windows\\system32") || lower.contains("\\windows\\syswow64") {
                    continue;
                }
            }
            let p = dir.join(dll_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn directml_dll_present() -> bool {
    find_dll_in_search_paths("DirectML.dll").is_some()
        || Path::new(r"C:\Windows\System32\DirectML.dll").is_file()
}

fn ensure_ort_env() -> Result<(Arc<Environment>, String)> {
    let res = ORT_ENV.get_or_init(|| {
        let Some(dll_path) = find_dll_in_search_paths("onnxruntime.dll") else {
            return Err("未检测到 onnxruntime.dll，已自动使用纯 Rust 原生算法运行".to_string());
        };
        let builder = ort::init_from(&dll_path)
            .map_err(|e| format!("动态加载 onnxruntime.dll 失败: {e}"))?;
        // 挂载静默自定义日志并将遥测关闭，防止 DirectML/ORT 探测失败时向 stderr 打印冗余异常堆栈
        let silent_logger: ort::logging::LoggerFunction = Arc::new(|level, category, _id, _loc, msg| {
            if matches!(level, ort::logging::LogLevel::Fatal | ort::logging::LogLevel::Error) {
                tracing::debug!(target: "ort", category = category, "ORT: {msg}");
            }
        });
        let env = builder
            .with_name("zx-blueprint-studio")
            .with_telemetry(false)
            .with_logger(silent_logger)
            .build()
            .map_err(|e| format!("初始化 ONNX Runtime 环境失败: {e}"))?;
        env.set_log_level(ort::logging::LogLevel::Fatal);
        Ok((Arc::new(env), dll_path.to_string_lossy().into_owned()))
    });
    match res {
        Ok((env, p)) => Ok((env.clone(), p.clone())),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

/// 探测本机 `onnxruntime.dll` 与 `DirectML.dll` 可用状态（静默优雅降级，绝不崩溃或刷屏）。
pub fn probe_directml_status() -> DirectMlStatus {
    let ort_path = find_dll_in_search_paths("onnxruntime.dll");
    let dml_found = directml_dll_present();

    if ort_path.is_none() {
        return DirectMlStatus {
            ort_dll_found: false,
            ort_dll_path: None,
            directml_dll_found: dml_found,
            runtime_ready: false,
            provider_label: "纯 Rust 原生引擎".into(),
            note: "未放置 onnxruntime.dll（开箱纯 Rust 抠图与五官引擎仍完全可用）".into(),
        };
    }

    match ensure_ort_env() {
        Ok((_, path_str)) => {
            let dml_ep_ready = dml_found && !DML_DISABLED.load(Ordering::Relaxed) && ep::directml::api().is_some();
            DirectMlStatus {
                ort_dll_found: true,
                ort_dll_path: Some(path_str),
                directml_dll_found: dml_found,
                runtime_ready: true,
                provider_label: if dml_ep_ready {
                    "DirectML GPU (DX12 跨显卡)".into()
                } else {
                    "ONNX Runtime CPU".into()
                },
                note: if dml_ep_ready {
                    "ONNX Runtime + DirectML 已就绪，下载模型后即开启跨显卡加速。".into()
                } else {
                    "ONNX Runtime CPU 已就绪（DirectML GPU 不可用，已静默回退至 CPU）。".into()
                },
            }
        }
        Err(e) => DirectMlStatus {
            ort_dll_found: true,
            ort_dll_path: ort_path.map(|p| p.to_string_lossy().into_owned()),
            directml_dll_found: dml_found,
            runtime_ready: false,
            provider_label: "纯 Rust 原生引擎（回退）".into(),
            note: e.to_string(),
        },
    }
}

fn get_or_load_session(model_path: &Path, prefer_directml: bool) -> Result<(Arc<Mutex<Session>>, &'static str)> {
    // 必须先初始化 ONNX Runtime 环境（ensure_ort_env -> ort::init_from），
    // 绝不能在此前调用 ep::directml::api() 或任何 ort API，否则会触发默认加载系统目录旧版 DLL 并 panic。
    let (env, _) = ensure_ort_env()?;
    if !model_path.is_file() {
        bail!("ONNX 模型文件不存在: {}", model_path.display());
    }

    let use_dml = prefer_directml
        && !DML_DISABLED.load(Ordering::Relaxed)
        && directml_dll_present()
        && ep::directml::api().is_some();
    let canonical = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    {
        let cache = session_cache().lock().map_err(|_| anyhow!("Session 缓存锁异常"))?;
        if let Some(sess) = cache.get(&(canonical.clone(), use_dml)) {
            return Ok((sess.clone(), if use_dml { "DirectML/Cached" } else { "CPU/Cached" }));
        }
    }

    let load_cpu = || -> Result<Session> {
        let mut cpu_b = Session::builder(&env)
            .map_err(|e| anyhow!("创建 CPU Session Builder 失败: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow!("设置 CPU 优化等级失败: {e}"))?;
        cpu_b
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("加载 ONNX 模型失败 ({}): {e}", model_path.display()))
    };

    let (session, provider_tag, actual_dml) = if !use_dml {
        (load_cpu()?, "CPU", false)
    } else {
        // DirectML 推荐关闭 memory_pattern / parallel_execution，并使用 Level1 基础图优化避免布局算子异常
        let make_dml_builder = || -> Result<ort::session::builder::SessionBuilder> {
            Session::builder(&env)
                .map_err(|e| anyhow!("创建 ONNX Session Builder 失败: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level1)
                .map_err(|e| anyhow!("设置 DirectML 优化等级失败: {e}"))?
                .with_memory_pattern(false)
                .map_err(|e| anyhow!("关闭 DirectML memory_pattern 失败: {e}"))?
                .with_parallel_execution(false)
                .map_err(|e| anyhow!("关闭 DirectML parallel_execution 失败: {e}"))
        };

        let try_dml_hp = make_dml_builder()
            .and_then(|b| {
                b.with_execution_providers([
                    ep::DirectML::default()
                        .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                        .build(),
                    ep::CPU::default().build(),
                ])
                .map_err(|e| anyhow!("{e}"))
            })
            .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| anyhow!("{e}")));

        match try_dml_hp {
            Ok(s) => (s, "DirectML-GPU", true),
            Err(e_hp) => {
                tracing::debug!("DirectML HighPerformance 加载 {} 失败 ({e_hp})，尝试 device_id=0", model_path.display());
                let try_dml_0 = make_dml_builder()
                    .and_then(|b| {
                        b.with_execution_providers([
                            ep::DirectML::default().with_device_id(0).build(),
                            ep::CPU::default().build(),
                        ])
                        .map_err(|e| anyhow!("{e}"))
                    })
                    .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| anyhow!("{e}")));
                match try_dml_0 {
                    Ok(s) => (s, "DirectML-GPU0", true),
                    Err(e_d0) => {
                        DML_DISABLED.store(true, Ordering::Relaxed);
                        tracing::debug!("DirectML device 0 加载 {} 失败 ({e_d0})，已静默回退 ONNX Runtime CPU", model_path.display());
                        (load_cpu()?, "CPU-Fallback", false)
                    }
                }
            }
        }
    };

    let arc_sess = Arc::new(Mutex::new(session));
    if let Ok(mut cache) = session_cache().lock() {
        cache.insert((canonical, actual_dml), arc_sess.clone());
    }
    Ok((arc_sess, provider_tag))
}

#[derive(Debug, Clone, Copy)]
enum MattingNorm {
    /// ISNet-Anime (`skytnt/anime-seg`): 等比补齐正方形 + `[0, 1]`
    IsnetZeroOneSquarePad,
    /// RMBG-1.4 (`briaai/RMBG-1.4`): 直接缩放 1024×1024 + `[-0.5, 0.5]`
    RmbgHalfCenter,
    /// BiRefNet: 1024×1024 + ImageNet `(x/255 - mean)/std`
    ImageNet,
}

/// 使用本地 ONNX 抠图模型（ISNet-Anime / RMBG-1.4 / BiRefNet）在 DirectML GPU 上推理精确前景 Alpha 掩码。
pub fn run_matting_onnx(img: &RgbaImage, model_path: &Path) -> Result<GrayImage> {
    let (sess_arc, _) = get_or_load_session(model_path, true)?;
    let (orig_w, orig_h) = img.dimensions();

    let fname = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (in_size, norm) = if fname.contains("isnet") {
        (1024usize, MattingNorm::IsnetZeroOneSquarePad)
    } else if fname.contains("birefnet") {
        (1024usize, MattingNorm::ImageNet)
    } else {
        // u2netp_light.onnx 对应 RMBG-1.4 量化版，标准输入 1024×1024 且归一化 [-0.5, 0.5]
        (1024usize, MattingNorm::RmbgHalfCenter)
    };

    let (pad_w, pad_h, off_x, off_y, work_img) = match norm {
        MattingNorm::IsnetZeroOneSquarePad => {
            // 等比缩放至最长边 = in_size，居中贴到 in_size × in_size 画布（防止人物被拉伸变形）
            let scale = (in_size as f32) / (orig_w.max(orig_h).max(1) as f32);
            let rw = ((orig_w as f32 * scale).round() as u32).clamp(1, in_size as u32);
            let rh = ((orig_h as f32 * scale).round() as u32).clamp(1, in_size as u32);
            let resized = image::imageops::resize(img, rw, rh, FilterType::Triangle);
            let ox = ((in_size as u32) - rw) / 2;
            let oy = ((in_size as u32) - rh) / 2;
            let mut canvas = RgbaImage::new(in_size as u32, in_size as u32);
            // 用四边背景角点色填充补边，避免黑边干扰边缘分割
            let bg_px = *img.get_pixel(0, 0);
            for p in canvas.pixels_mut() {
                *p = bg_px;
            }
            image::imageops::overlay(&mut canvas, &resized, ox as i64, oy as i64);
            (rw, rh, ox, oy, canvas)
        }
        MattingNorm::RmbgHalfCenter | MattingNorm::ImageNet => {
            let resized =
                image::imageops::resize(img, in_size as u32, in_size as u32, FilterType::Triangle);
            (in_size as u32, in_size as u32, 0u32, 0u32, resized)
        }
    };

    let plane = in_size * in_size;
    let mut buf = vec![0.0f32; 3 * plane];
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..in_size {
        for x in 0..in_size {
            let p = work_img.get_pixel(x as u32, y as u32).0;
            let idx = y * in_size + x;
            match norm {
                MattingNorm::IsnetZeroOneSquarePad => {
                    buf[idx] = p[0] as f32 / 255.0;
                    buf[plane + idx] = p[1] as f32 / 255.0;
                    buf[2 * plane + idx] = p[2] as f32 / 255.0;
                }
                MattingNorm::RmbgHalfCenter => {
                    buf[idx] = p[0] as f32 / 255.0 - 0.5;
                    buf[plane + idx] = p[1] as f32 / 255.0 - 0.5;
                    buf[2 * plane + idx] = p[2] as f32 / 255.0 - 0.5;
                }
                MattingNorm::ImageNet => {
                    for c in 0..3 {
                        buf[c * plane + idx] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
                    }
                }
            }
        }
    }

    let run_infer = |s_arc: &Arc<Mutex<Session>>, data_buf: Vec<f32>| -> Result<(Vec<i64>, Vec<f32>)> {
        let mut session = s_arc.lock().map_err(|_| anyhow!("锁定抠图 Session 失败"))?;
        let tensor = Tensor::from_array(([1usize, 3, in_size, in_size], data_buf))
            .map_err(|e| anyhow!("构造抠图输入张量失败: {e}"))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "img".to_string());
        let outputs = session
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| anyhow!("ONNX 抠图前向推理失败: {e}"))?;
        let (_, first_out) = outputs
            .iter()
            .next()
            .ok_or_else(|| anyhow!("ONNX 抠图模型无输出张量"))?;
        let (shape, data) = first_out
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("提取抠图输出 f32 张量失败: {e}"))?;
        Ok((shape.iter().copied().collect(), data.to_vec()))
    };

    let (shape, data) = match run_infer(&sess_arc, buf.clone()) {
        Ok(res) => res,
        Err(e_dml) => {
            tracing::warn!("DirectML 抠图推理异常 ({e_dml})，自动切至 CPU Session 重试");
            let (cpu_arc, _) = get_or_load_session(model_path, false)?;
            run_infer(&cpu_arc, buf)?
        }
    };

    let (oh, ow) = if shape.len() >= 2 {
        (shape[shape.len() - 2] as usize, shape[shape.len() - 1] as usize)
    } else {
        (in_size, in_size)
    };
    if oh == 0 || ow == 0 || data.len() < oh * ow {
        bail!("抠图输出张量维度异常: {:?}", shape);
    }

    let slice = &data[..oh * ow];
    let mut min_v = f32::MAX;
    let mut max_v = f32::MIN;
    for &v in slice {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
    }
    // BiRefNet 输出 logits（范围通常 [-10, 10]），ISNet/RMBG 已过 sigmoid（范围 [0, 1]）
    let need_sigmoid = min_v < -0.15 || max_v > 1.15;

    let mut mask_sq = GrayImage::new(ow as u32, oh as u32);
    let denom = (max_v - min_v).max(1e-6);
    for y in 0..oh {
        for x in 0..ow {
            let v = slice[y * ow + x];
            let prob = if need_sigmoid {
                1.0 / (1.0 + (-v).exp())
            } else if matches!(norm, MattingNorm::IsnetZeroOneSquarePad) {
                v.clamp(0.0, 1.0)
            } else {
                ((v - min_v) / denom).clamp(0.0, 1.0)
            };
            mask_sq.put_pixel(x as u32, y as u32, Luma([(prob * 255.0).round() as u8]));
        }
    }

    let cropped = if matches!(norm, MattingNorm::IsnetZeroOneSquarePad) && (pad_w < in_size as u32 || pad_h < in_size as u32) {
        let sx = ow as f32 / in_size as f32;
        let sy = oh as f32 / in_size as f32;
        let cx0 = ((off_x as f32 * sx).round() as u32).min(ow as u32 - 1);
        let cy0 = ((off_y as f32 * sy).round() as u32).min(oh as u32 - 1);
        let cw = ((pad_w as f32 * sx).round() as u32).clamp(1, (ow as u32).saturating_sub(cx0));
        let ch = ((pad_h as f32 * sy).round() as u32).clamp(1, (oh as u32).saturating_sub(cy0));
        image::imageops::crop_imm(&mask_sq, cx0, cy0, cw, ch).to_image()
    } else {
        mask_sq
    };

    let full = image::imageops::resize(&cropped, orig_w, orig_h, FilterType::Triangle);
    Ok(full)
}

#[derive(Debug, Clone, Copy)]
struct DetectedFaceBox {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    score: f32,
}

/// 第一阶段：使用同目录下的 DeepGHS `anime_face_detect.onnx`（或 `model.onnx`）精准定位动漫人脸框。
/// （注：该 12MB YOLO 检测模型的动态 Resize 节点在部分 DirectML 驱动上不兼容，直接使用多核 CPU 稳定 ~25ms 完成！）
fn detect_anime_face_box(img: &RgbaImage, detector_path: &Path) -> Result<Option<DetectedFaceBox>> {
    let (sess_arc, _) = get_or_load_session(detector_path, false)?;
    let mut session = sess_arc.lock().map_err(|_| anyhow!("锁定人脸检测 Session 失败"))?;
    let (orig_w, orig_h) = img.dimensions();

    // 标准 640×480 输入，float32 [0, 1] RGB CHW（严格对照 landmark-runner.cjs）
    let dw = 640usize;
    let dh = 480usize;
    let resized = image::imageops::resize(img, dw as u32, dh as u32, FilterType::Triangle);
    let plane = dw * dh;
    let mut buf = vec![0.0f32; 3 * plane];
    for y in 0..dh {
        for x in 0..dw {
            let p = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * dw + x;
            buf[idx] = p[0] as f32 / 255.0;
            buf[plane + idx] = p[1] as f32 / 255.0;
            buf[2 * plane + idx] = p[2] as f32 / 255.0;
        }
    }

    let tensor = Tensor::from_array(([1usize, 3, dh, dw], buf))
        .map_err(|e| anyhow!("构造人脸检测输入张量失败: {e}"))?;
    let input_name = session
        .inputs()
        .first()
        .map(|i| i.name().to_string())
        .unwrap_or_else(|| "images".to_string());

    let outputs = session
        .run(ort::inputs![input_name.as_str() => tensor])
        .map_err(|e| anyhow!("ONNX 人脸检测推理失败: {e}"))?;
    let (_, first_out) = outputs
        .iter()
        .next()
        .ok_or_else(|| anyhow!("人脸检测模型无输出"))?;
    let (_shape, data) = first_out
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("提取人脸检测输出失败: {e}"))?;

    if data.len() < 5 || data.len() % 5 != 0 {
        return Ok(None);
    }
    let n = data.len() / 5;
    let sx = orig_w as f32 / dw as f32;
    let sy = orig_h as f32 / dh as f32;

    let mut found: Vec<DetectedFaceBox> = Vec::new();
    for i in 0..n {
        let score = data[4 * n + i];
        if score < 0.278 {
            continue;
        }
        let cx = data[i] * sx;
        let cy = data[n + i] * sy;
        let w = data[2 * n + i] * sx;
        let h = data[3 * n + i] * sy;
        let ratio = w / h.max(1.0);
        if w.min(h) >= 32.0 && ratio > 0.42 && ratio < 2.1 {
            found.push(DetectedFaceBox { cx, cy, w, h, score });
        }
    }
    found.sort_by(|a, b| b.score.total_cmp(&a.score));

    // NMS 选得分最高且尺寸合理的主脸
    let mut kept: Vec<DetectedFaceBox> = Vec::new();
    for p in found {
        let overlaps = kept.iter().any(|q| {
            let ox = (0.5 * (p.w + q.w) - (p.cx - q.cx).abs()).min(p.w).min(q.w).max(0.0);
            let oy = (0.5 * (p.h + q.h) - (p.cy - q.cy).abs()).min(p.h).min(q.h).max(0.0);
            let inter = ox * oy;
            let union = p.w * p.h + q.w * q.h - inter;
            inter > 0.35 * union
        });
        if !overlaps {
            kept.push(p);
            if kept.len() >= 4 {
                break;
            }
        }
    }

    Ok(kept.into_iter().next())
}

fn crop_hrnet_256(img: &RgbaImage, cx: f32, cy: f32, side: f32, flip_x: bool) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let wi = w as i32;
    let hi = h as i32;
    let raw = img.as_raw();
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let plane = 256 * 256;
    let mut out = vec![0.0f32; 3 * plane];

    for v in 0..256usize {
        for u in 0..256usize {
            let uu = if flip_x { 255 - u } else { u };
            let ax = cx + (uu as f32 - 128.0) * side / 256.0 - 0.5;
            let by = cy + (v as f32 - 128.0) * side / 256.0 - 0.5;
            let x0 = ax.floor() as i32;
            let y0 = by.floor() as i32;
            let dx = ax - x0 as f32;
            let dy = by - y0 as f32;
            let inside = x0 >= 0 && y0 >= 0 && x0 < wi - 1 && y0 < hi - 1;
            let idx = v * 256 + u;
            for k in 0..3 {
                let val = if inside {
                    let row0 = (y0 as usize * w as usize + x0 as usize) * 4 + k;
                    let row1 = ((y0 + 1) as usize * w as usize + x0 as usize) * 4 + k;
                    let top = (1.0 - dx) * raw[row0] as f32 + dx * raw[row0 + 4] as f32;
                    let bot = (1.0 - dx) * raw[row1] as f32 + dx * raw[row1 + 4] as f32;
                    (1.0 - dy) * top + dy * bot
                } else {
                    0.0
                };
                out[k * plane + idx] = (val / 255.0 - mean[k]) / std[k];
            }
        }
    }
    out
}

fn bounds_of_pts(pts: &[LandmarkPoint], pad_x: f32, pad_y: f32, w: f32, h: f32) -> [f32; 4] {
    if pts.is_empty() {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mut x0 = f32::MAX;
    let mut y0 = f32::MAX;
    let mut x1 = f32::MIN;
    let mut y1 = f32::MIN;
    for p in pts {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    [
        (x0 - pad_x).max(0.0),
        (y0 - pad_y).max(0.0),
        (x1 + pad_x).min(w),
        (y1 + pad_y).min(h),
    ]
}

/// 使用本地 DeepGHS 人脸检测 + hysts HRNetV2 (28 点) 在 DirectML GPU 上推理精准动漫五官锚点。
///
/// 严格复刻官方 `landmark-runner.cjs` 管线：自动定位主脸方框 (`side = max(w,h) * 1.375`) →
/// 256×256 ImageNet 归一化双线性裁切 → 原图与水平镜像双前向推理 → 28 点对称热图融合与亚像素峰值细化。
pub fn run_face_landmarks_onnx(img: &RgbaImage, model_path: &Path) -> Result<FaceLandmarks> {
    let (orig_w, orig_h) = img.dimensions();
    let owf = orig_w as f32;
    let ohf = orig_h as f32;

    // 1. 尝试调用同目录下的 DeepGHS anime_face_detect.onnx / model.onnx 定位精确人脸框
    let mut det_box: Option<DetectedFaceBox> = None;
    if let Some(dir) = model_path.parent() {
        for cand_name in ["anime_face_detect.onnx", "model.onnx"] {
            let cand = dir.join(cand_name);
            if cand.is_file() {
                if let Ok(found) = detect_anime_face_box(img, &cand) {
                    if found.is_some() {
                        det_box = found;
                        break;
                    }
                }
            }
        }
    }

    let (crop_cx, crop_cy, crop_side, det_face_box) = if let Some(b) = det_box {
        let side = b.w.max(b.h) * 1.375;
        (
            b.cx,
            b.cy,
            side,
            [
                (b.cx - b.w * 0.5).max(0.0),
                (b.cy - b.h * 0.5).max(0.0),
                (b.cx + b.w * 0.5).min(owf),
                (b.cy + b.h * 0.5).min(ohf),
            ],
        )
    } else {
        // 无独立人脸检测器时，退化为中心方形裁切
        let side = owf.min(ohf) * 0.85;
        (owf * 0.5, ohf * 0.45, side, [0.0, 0.0, owf, ohf])
    };

    // 2. HRNetV2 原图 + 镜像双前向推理（优先 DirectML GPU，运行异常自动回退 CPU）
    let (sess_arc, _) = get_or_load_session(model_path, true)?;

    let run_pair = |s_arc: &Arc<Mutex<Session>>| -> Result<(Vec<i64>, Vec<f32>, Vec<f32>)> {
        let mut session = s_arc.lock().map_err(|_| anyhow!("锁定 HRNet Session 失败"))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());

        let mut run_once = |buf: Vec<f32>| -> Result<(Vec<i64>, Vec<f32>)> {
            let tensor = Tensor::from_array(([1usize, 3, 256, 256], buf))
                .map_err(|e| anyhow!("构造 HRNet 输入张量失败: {e}"))?;
            let outputs = session
                .run(ort::inputs![input_name.as_str() => tensor])
                .map_err(|e| anyhow!("HRNet 推理失败: {e}"))?;
            let (_, first_out) = outputs
                .iter()
                .next()
                .ok_or_else(|| anyhow!("HRNet 模型无输出张量"))?;
            let (shape, data) = first_out
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("提取 HRNet 输出张量失败: {e}"))?;
            Ok((shape.iter().copied().collect(), data.to_vec()))
        };

        let (sa, ha) = run_once(crop_hrnet_256(img, crop_cx, crop_cy, crop_side, false))?;
        let (_sb, hb) = run_once(crop_hrnet_256(img, crop_cx, crop_cy, crop_side, true))?;
        Ok((sa, ha, hb))
    };

    let (shape_a, hm_a, hm_b) = match run_pair(&sess_arc) {
        Ok(res) => res,
        Err(e_dml) => {
            tracing::warn!("DirectML HRNet 推理异常 ({e_dml})，自动切至 CPU 重试");
            let (cpu_arc, _) = get_or_load_session(model_path, false)?;
            run_pair(&cpu_arc)?
        }
    };

    if shape_a.len() != 4 {
        bail!("HRNet 输出维度异常（期望 4D 热图）: {:?}", shape_a);
    }
    let num_k = shape_a[1] as usize;
    let hm_h = shape_a[2] as usize;
    let hm_w = shape_a[3] as usize;
    let hm_area = hm_h * hm_w;
    if num_k < 5 || hm_a.len() < num_k * hm_area {
        bail!("HRNet 热图尺寸不足: {:?}", shape_a);
    }

    // hysts 28 点严格水平镜像索引表
    const MIRROR_28: [usize; 28] = [
        4, 3, 2, 1, 0, 10, 9, 8, 7, 6, 5, 19, 18, 17, 22, 21, 20, 13, 12, 11, 16, 15, 14, 23, 26,
        25, 24, 27,
    ];

    let mut pts: Vec<LandmarkPoint> = Vec::with_capacity(num_k);
    let mut scores: Vec<f32> = Vec::with_capacity(num_k);

    for k in 0..num_k {
        let j = if num_k == 28 { MIRROR_28[k] } else { k };
        let left = &hm_a[k * hm_area..(k + 1) * hm_area];
        let right = &hm_b[j * hm_area..(j + 1) * hm_area];

        let mut merged = vec![0.0f32; hm_area];
        let mut best_val = f32::MIN;
        let mut best_idx = 0usize;
        for y in 0..hm_h {
            let row = y * hm_w;
            for x in 0..hm_w {
                let rx = (hm_w - x).min(hm_w - 1);
                let v = 0.5 * (left[row + x] + right[row + rx]);
                merged[row + x] = v;
                if v > best_val {
                    best_val = v;
                    best_idx = row + x;
                }
            }
        }

        // ±4 局部窗口二次方加权亚像素质心细化（完全对齐 landmark-runner.cjs）
        let py_peak = (best_idx / hm_w) as i32;
        let px_peak = (best_idx % hm_w) as i32;
        let thresh = 0.05 * best_val;
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut wsum = 0.0f32;
        for yy in (py_peak - 4).max(0)..=(py_peak + 4).min(hm_h as i32 - 1) {
            for xx in (px_peak - 4).max(0)..=(px_peak + 4).min(hm_w as i32 - 1) {
                let w = (merged[yy as usize * hm_w + xx as usize] - thresh).max(0.0);
                let w2 = w * w;
                wsum += w2;
                sx += xx as f32 * w2;
                sy += yy as f32 * w2;
            }
        }
        let fx = if wsum > 1e-9 { sx / wsum } else { px_peak as f32 };
        let fy = if wsum > 1e-9 { sy / wsum } else { py_peak as f32 };

        let x_img = (crop_cx + (fx - hm_w as f32 * 0.5) * crop_side / hm_w as f32).clamp(0.0, owf);
        let y_img = (crop_cy + (fy - hm_h as f32 * 0.5) * crop_side / hm_h as f32).clamp(0.0, ohf);
        pts.push(LandmarkPoint { x: x_img, y: y_img });
        scores.push(best_val.max(0.0));
    }

    let avg_pt = |indices: &[usize]| -> LandmarkPoint {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut cnt = 0usize;
        for &i in indices {
            if let Some(p) = pts.get(i) {
                sx += p.x;
                sy += p.y;
                cnt += 1;
            }
        }
        let d = cnt.max(1) as f32;
        LandmarkPoint { x: sx / d, y: sy / d }
    };

    let (left_eye, right_eye, nose, mouth_left, mouth_center, mouth_right, left_brow, right_brow, le_box, re_box, m_box) =
        if pts.len() >= 28 {
            let le_pts = &pts[11..=16];
            let re_pts = &pts[17..=22];
            let m_pts = &pts[24..=27];
            let eye_pad = (crop_side * 0.045).clamp(6.0, 26.0);
            let mouth_pad = (crop_side * 0.040).clamp(6.0, 22.0);
            (
                avg_pt(&[11, 12, 13, 14, 15, 16]),
                avg_pt(&[17, 18, 19, 20, 21, 22]),
                pts[23],
                pts[24],
                avg_pt(&[25, 27]),
                pts[26],
                pts[5..=7].to_vec(),
                pts[8..=10].to_vec(),
                bounds_of_pts(le_pts, eye_pad, eye_pad, owf, ohf),
                bounds_of_pts(re_pts, eye_pad, eye_pad, owf, ohf),
                bounds_of_pts(m_pts, mouth_pad, mouth_pad, owf, ohf),
            )
        } else {
            (
                pts[0],
                pts[1],
                pts[2],
                pts[3],
                LandmarkPoint { x: 0.5 * (pts[3].x + pts[4].x), y: 0.5 * (pts[3].y + pts[4].y) },
                pts[4],
                Vec::new(),
                Vec::new(),
                bounds_of_pts(&[pts[0]], 18.0, 14.0, owf, ohf),
                bounds_of_pts(&[pts[1]], 18.0, 14.0, owf, ohf),
                bounds_of_pts(&pts[3..=4], 16.0, 12.0, owf, ohf),
            )
        };

    let face_box = if det_box.is_some() {
        det_face_box
    } else {
        bounds_of_pts(&pts, 14.0, 18.0, owf, ohf)
    };
    let avg_conf = (scores.iter().sum::<f32>() / (scores.len().max(1) as f32)).clamp(0.0, 1.0);

    Ok(FaceLandmarks {
        face_box,
        left_eye,
        right_eye,
        nose,
        mouth_left,
        mouth_center,
        mouth_right,
        left_brow,
        right_brow,
        confidence: avg_conf,
        all_points: pts,
        left_eye_box: le_box,
        right_eye_box: re_box,
        mouth_box: m_box,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_does_not_panic() {
        let st = probe_directml_status();
        assert!(!st.provider_label.is_empty());
        // 验证缺失模型时走优雅错误返回而非 panic
        let missing = PathBuf::from("nonexistent_model_for_test.onnx");
        assert!(get_or_load_session(&missing, true).is_err());
    }

    #[test]
    fn test_directml_session_load_order_no_panic() {
        // 直接以 prefer_directml = true 触发首次 Session 加载（不预先调用 probe_directml_status 或 detect_anime_face_box），
        // 验证不会在 ort::init_from 之前调用 ep::directml::api() 导致加载旧版系统 DLL 并 panic。
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let isnet = root.join("models").join("isnet_anime.onnx");
        if isnet.is_file() && find_dll_in_search_paths("onnxruntime.dll").is_some() {
            let (sess, tag) = get_or_load_session(&isnet, true)
                .expect("isnet session should load cleanly via DirectML or CPU fallback");
            assert!(!tag.is_empty());
            assert!(sess.lock().is_ok());
        } else {
            let missing = PathBuf::from("nonexistent_directml_order_test.onnx");
            assert!(get_or_load_session(&missing, true).is_err());
        }
    }

    #[test]
    #[ignore]
    fn test_rtx4090_directml_matting_and_landmarks() {
        use std::time::Instant;
        let st = probe_directml_status();
        println!("DirectML Status: {st:?}");
        assert!(st.runtime_ready, "Expected onnxruntime.dll + DirectML to be ready");

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let models = root.join("models");
        let isnet = models.join("isnet_anime.onnx");
        let rmbg = models.join("u2netp_light.onnx");
        let hrnet = models.join("hrnet_anime_face.onnx");
        let out_dir = root.join("runs").join("_dml_verify");
        let _ = std::fs::create_dir_all(&out_dir);

        let samples = [
            (
                "cat_ear",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798621316483_0ebf15fc.jpg",
            ),
            (
                "chibi_furina",
                r"C:\Users\34535\.gemini\antigravity\brain\2fdd3dfd-d020-4693-a9c8-aee44e73fc41\.user_uploaded\media_1798618601595_21ad9f66.jpg",
            ),
        ];

        for (tag, img_path) in samples {
            let img = image::open(img_path).expect("open sample").to_rgba8();
            let (w, h) = img.dimensions();

            let t0 = Instant::now();
            let mask_isnet = run_matting_onnx(&img, &isnet).expect("isnet matting");
            let dt_isnet = t0.elapsed().as_secs_f32() * 1000.0;
            let fg_pct = mask_isnet.pixels().filter(|p| p.0[0] >= 128).count() as f32
                * 100.0
                / (w * h) as f32;
            mask_isnet.save(out_dir.join(format!("{tag}_isnet_mask.png"))).unwrap();

            // 合成暗棋盘格方便肉眼核验边缘与猫耳/爱心完整性
            let mut cut_dark = image::RgbImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let a = mask_isnet.get_pixel(x, y).0[0] as f32 / 255.0;
                    let p = img.get_pixel(x, y).0;
                    let bg = if ((y / 24) + (x / 24)) % 2 == 0 {
                        [30.0f32, 36.0, 48.0]
                    } else {
                        [44.0f32, 52.0, 68.0]
                    };
                    cut_dark.put_pixel(
                        x,
                        y,
                        image::Rgb([
                            (p[0] as f32 * a + bg[0] * (1.0 - a)).round() as u8,
                            (p[1] as f32 * a + bg[1] * (1.0 - a)).round() as u8,
                            (p[2] as f32 * a + bg[2] * (1.0 - a)).round() as u8,
                        ]),
                    );
                }
            }
            cut_dark.save(out_dir.join(format!("{tag}_isnet_dark.png"))).unwrap();

            let t1 = Instant::now();
            let mask_rmbg = run_matting_onnx(&img, &rmbg).expect("rmbg matting");
            let dt_rmbg = t1.elapsed().as_secs_f32() * 1000.0;
            let fg_pct_r = mask_rmbg.pixels().filter(|p| p.0[0] >= 128).count() as f32
                * 100.0
                / (w * h) as f32;

            let t2 = Instant::now();
            let lm = run_face_landmarks_onnx(&img, &hrnet).expect("hrnet landmarks");
            let dt_lm = t2.elapsed().as_secs_f32() * 1000.0;

            println!(
                "[{tag}] {w}x{h} | ISNet-Anime={dt_isnet:.0}ms (fg={fg_pct:.1}%) | RMBG-1.4={dt_rmbg:.0}ms (fg={fg_pct_r:.1}%) | FaceDet+HRNet={dt_lm:.0}ms (pts={}, conf={:.2})",
                lm.all_points.len(),
                lm.confidence
            );
            println!(
                "  face={:?} L_eye=({:.1},{:.1}) R_eye=({:.1},{:.1}) nose=({:.1},{:.1}) mouth=({:.1},{:.1}) m_box={:?}",
                lm.face_box,
                lm.left_eye.x, lm.left_eye.y,
                lm.right_eye.x, lm.right_eye.y,
                lm.nose.x, lm.nose.y,
                lm.mouth_center.x, lm.mouth_center.y,
                lm.mouth_box
            );
            assert!(fg_pct > 10.0 && fg_pct < 92.0, "unexpected fg_pct={fg_pct}");
            assert_eq!(lm.all_points.len(), 28);
            assert!(lm.confidence > 0.3);
        }
    }
}
